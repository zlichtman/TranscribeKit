import Accelerate
import CoreML

/// The few things the runtime does to `MLMultiArray` storage, written against the arrays' strides (Core ML may
/// return outputs with padded rows) and without the `Float16` type (unavailable on Intel Macs): float16 is
/// converted with vImage.
package enum MultiArrays {
    /// A new array whose strides are those of a dense row-major array of `shape`.
    package static func make(_ shape: [Int], _ type: MLMultiArrayDataType) throws(TranscriptionError) -> MLMultiArray {
        let array: MLMultiArray
        do {
            array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: type)
        } catch {
            throw .predictionFailed(model: "MLMultiArray", reason: "cannot allocate \(shape) \(type.name): \(error.localizedDescription)")
        }
        precondition(array.strides.map(\.intValue) == denseStrides(shape),
                     "MLMultiArray(shape:dataType:) gave strides \(array.strides) for \(shape)")
        return array
    }

    /// Row-major strides, in elements, of a dense array of `shape`.
    package static func denseStrides(_ shape: [Int]) -> [Int] {
        var strides = [Int](repeating: 1, count: shape.count)
        for axis in shape.indices.dropLast().reversed() {
            strides[axis] = strides[axis + 1] * shape[axis + 1]
        }
        return strides
    }

    /// Sets every byte of the array's storage to 0 (0.0 in every float type).
    package static func zero(_ array: MLMultiArray) {
        array.withUnsafeMutableBytes { bytes, _ in
            guard let base = bytes.baseAddress else { return }
            memset(base, 0, bytes.count)
        }
    }

    /// Writes `values` as `rows` rows of `columns` into a float32 or float16 array whose last two axes are rows and
    /// columns (leading axes of size 1), and zeros every row at and after `rows`.
    package static func setRows(_ array: MLMultiArray, _ values: UnsafeBufferPointer<Float>, rows: Int, columns: Int) {
        let shape = array.shape.map(\.intValue)
        precondition(shape.count >= 2 && shape.dropLast(2).allSatisfy { $0 == 1 } && shape.last == columns
            && rows <= shape[shape.count - 2] && values.count == rows * columns,
            "\(rows) x \(columns) values do not fit an array of shape \(shape)")
        let type = array.dataType
        zero(array)
        array.withUnsafeMutableBytes { bytes, strides in
            let rowStride = strides[strides.count - 2], columnStride = strides[strides.count - 1]
            for row in 0 ..< rows {
                let source = UnsafeBufferPointer(rebasing: values[row * columns ..< (row + 1) * columns])
                let target = bytes.baseAddress! + row * rowStride * type.byteCount
                store(source, to: target, stride: columnStride, type: type)
            }
        }
    }

    /// The first `rows` rows of a float32 or float16 array whose last two axes are rows and columns (leading axes
    /// of size 1), as float32, row-major.
    package static func rows(of array: MLMultiArray, count rows: Int) -> [Float] {
        let shape = array.shape.map(\.intValue)
        precondition(shape.count >= 2 && shape.dropLast(2).allSatisfy { $0 == 1 } && rows <= shape[shape.count - 2],
                     "cannot read \(rows) rows of an array of shape \(shape)")
        let columns = shape[shape.count - 1]
        let type = array.dataType
        var result = [Float](repeating: 0, count: rows * columns)
        array.withUnsafeBytes { bytes in
            let strides = array.strides.map(\.intValue)
            let rowStride = strides[strides.count - 2], columnStride = strides[strides.count - 1]
            result.withUnsafeMutableBufferPointer { target in
                for row in 0 ..< rows {
                    let source = bytes.baseAddress! + row * rowStride * type.byteCount
                    load(from: source, stride: columnStride, type: type,
                         into: UnsafeMutableBufferPointer(rebasing: target[row * columns ..< (row + 1) * columns]))
                }
            }
        }
        return result
    }

    /// Copies a decoder's new cache slot (`[L, H, 1, D]`) into slot `position` of the cache (`[L, H, N, D]`), byte
    /// for byte, both arrays of the same element type. This is docs/model-contract.md section 2.3: the caller
    /// writes `new_keys` and `new_values` at `position` after each call.
    package static func copySlot(_ slot: MLMultiArray, into cache: MLMultiArray, at position: Int) {
        let slotShape = slot.shape.map(\.intValue), cacheShape = cache.shape.map(\.intValue)
        precondition(slotShape.count == 4 && cacheShape.count == 4 && slotShape[0] == cacheShape[0]
            && slotShape[1] == cacheShape[1] && slotShape[2] == 1 && slotShape[3] == cacheShape[3]
            && (0 ..< cacheShape[2]).contains(position) && slot.dataType == cache.dataType,
            "cannot copy a slot \(slotShape) \(slot.dataType.name) into \(cacheShape) \(cache.dataType.name) at \(position)")
        let elementSize = slot.dataType.byteCount
        let slotStrides = slot.strides.map(\.intValue)
        slot.withUnsafeBytes { source in
            cache.withUnsafeMutableBytes { target, cacheStrides in
                let width = slotShape[3]
                let contiguous = slotStrides[3] == 1 && cacheStrides[3] == 1
                for layer in 0 ..< slotShape[0] {
                    for head in 0 ..< slotShape[1] {
                        let from = source.baseAddress! + (layer * slotStrides[0] + head * slotStrides[1]) * elementSize
                        let to = target.baseAddress!
                            + (layer * cacheStrides[0] + head * cacheStrides[1] + position * cacheStrides[2]) * elementSize
                        if contiguous {
                            memcpy(to, from, width * elementSize)
                        } else {
                            for i in 0 ..< width {
                                memcpy(to + i * cacheStrides[3] * elementSize, from + i * slotStrides[3] * elementSize, elementSize)
                            }
                        }
                    }
                }
            }
        }
    }

    /// Converts `values` to `type` (float32 or float16) and stores them every `stride` elements from `target`.
    private static func store(_ values: UnsafeBufferPointer<Float>, to target: UnsafeMutableRawPointer, stride: Int,
                              type: MLMultiArrayDataType) {
        switch type {
        case .float32:
            let output = target.assumingMemoryBound(to: Float.self)
            for (i, value) in values.enumerated() { output[i * stride] = value }
        case .float16:
            var halves = [UInt16](repeating: 0, count: values.count)
            halves.withUnsafeMutableBufferPointer { halves in
                var source = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: values.baseAddress!), height: 1,
                                           width: vImagePixelCount(values.count), rowBytes: values.count * 4)
                var destination = vImage_Buffer(data: halves.baseAddress!, height: 1,
                                                width: vImagePixelCount(values.count), rowBytes: values.count * 2)
                // Rounds to nearest even, as a float16 cast does.
                vImageConvert_PlanarFtoPlanar16F(&source, &destination, vImage_Flags(kvImageNoFlags))
            }
            let output = target.assumingMemoryBound(to: UInt16.self)
            for (i, half) in halves.enumerated() { output[i * stride] = half }
        default:
            preconditionFailure("cannot store float values in a \(type.name) array")
        }
    }

    /// Reads `output.count` float32 or float16 values every `stride` elements from `source` into `output`.
    private static func load(from source: UnsafeRawPointer, stride: Int, type: MLMultiArrayDataType,
                             into output: UnsafeMutableBufferPointer<Float>) {
        switch type {
        case .float32:
            let input = source.assumingMemoryBound(to: Float.self)
            for i in output.indices { output[i] = input[i * stride] }
        case .float16:
            let input = source.assumingMemoryBound(to: UInt16.self)
            var halves = (0 ..< output.count).map { input[$0 * stride] }
            halves.withUnsafeMutableBufferPointer { halves in
                var from = vImage_Buffer(data: halves.baseAddress!, height: 1, width: vImagePixelCount(output.count),
                                         rowBytes: output.count * 2)
                var to = vImage_Buffer(data: output.baseAddress!, height: 1, width: vImagePixelCount(output.count),
                                       rowBytes: output.count * 4)
                vImageConvert_Planar16FtoPlanarF(&from, &to, vImage_Flags(kvImageNoFlags))
            }
        default:
            preconditionFailure("cannot read float values from a \(type.name) array")
        }
    }
}
