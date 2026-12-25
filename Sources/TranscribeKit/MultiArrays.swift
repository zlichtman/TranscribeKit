import Accelerate
import CoreML
import CoreVideo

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

    /// A float16 array of rank 2 or more whose storage is an IOSurface (a pixel buffer of half floats, one row per
    /// element of the last axis's rows), zeroed; for any other type or rank, `make`.
    ///
    /// Core ML hands such an array to the Neural Engine and the GPU without copying it, and writes an output
    /// straight into one given as an output backing. Measured on an M5 Pro with the `nano-8bit` decoder on the
    /// Neural Engine: 0.93 ms a step with the cache and the cross-attention inputs in such arrays, against 1.12 ms
    /// with heap arrays (11 MB copied to the Neural Engine at every step). The rows of a pixel buffer may be
    /// padded, so read and write these arrays by their strides, as everything in this type does.
    package static func makeShared(_ shape: [Int], _ type: MLMultiArrayDataType) throws(TranscriptionError) -> MLMultiArray {
        guard type == .float16, shape.count >= 2, shape.allSatisfy({ $0 > 0 }) else { return try make(shape, type) }
        let width = shape[shape.count - 1]
        let height = shape.dropLast().reduce(1, *)
        var buffer: CVPixelBuffer?
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary
        let status = CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_OneComponent16Half,
                                         attributes, &buffer)
        // No pixel buffer of this size (or none at all): the heap array works everywhere, only slower.
        guard status == kCVReturnSuccess, let buffer else { return try make(shape, type) }
        let array = MLMultiArray(pixelBuffer: buffer, shape: shape.map { NSNumber(value: $0) })
        zero(array)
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
        precondition(slot.shape.count == 4 && slot.shape[2].intValue == 1, "a slot is [L, H, 1, D], not \(slot.shape)")
        copySlots(slot, count: 1, into: cache, at: position)
    }

    /// Copies the first `count` rows of every plane of `source` (`[L, H, M, D]`) into rows `position ..< position +
    /// count` of the same plane of `target` (`[L, H, N, D]`), byte for byte, both arrays of the same element type:
    /// the prompt's cache slots after one call fed it whole, or a cache moved into a longer one.
    package static func copySlots(_ source: MLMultiArray, count: Int, into target: MLMultiArray, at position: Int) {
        let sourceShape = source.shape.map(\.intValue), targetShape = target.shape.map(\.intValue)
        precondition(sourceShape.count == 4 && targetShape.count == 4 && sourceShape[0] == targetShape[0]
            && sourceShape[1] == targetShape[1] && sourceShape[3] == targetShape[3]
            && count >= 0 && count <= sourceShape[2] && position >= 0 && position + count <= targetShape[2]
            && source.dataType == target.dataType,
            "cannot copy \(count) slots of \(sourceShape) \(source.dataType.name) into \(targetShape) \(target.dataType.name) at \(position)")
        let elementSize = source.dataType.byteCount
        let sourceStrides = source.strides.map(\.intValue)
        source.withUnsafeBytes { from in
            target.withUnsafeMutableBytes { to, targetStrides in
                let width = sourceShape[3]
                let contiguous = sourceStrides[3] == 1 && targetStrides[3] == 1
                // Whole rows at once when both arrays hold their rows back to back.
                let packed = contiguous && sourceStrides[2] == width && targetStrides[2] == width
                for layer in 0 ..< sourceShape[0] {
                    for head in 0 ..< sourceShape[1] {
                        let sourcePlane = from.baseAddress! + (layer * sourceStrides[0] + head * sourceStrides[1]) * elementSize
                        let targetPlane = to.baseAddress!
                            + (layer * targetStrides[0] + head * targetStrides[1] + position * targetStrides[2]) * elementSize
                        if packed {
                            memcpy(targetPlane, sourcePlane, count * width * elementSize)
                            continue
                        }
                        for row in 0 ..< count {
                            let sourceRow = sourcePlane + row * sourceStrides[2] * elementSize
                            let targetRow = targetPlane + row * targetStrides[2] * elementSize
                            if contiguous {
                                memcpy(targetRow, sourceRow, width * elementSize)
                            } else {
                                for i in 0 ..< width {
                                    memcpy(targetRow + i * targetStrides[3] * elementSize,
                                           sourceRow + i * sourceStrides[3] * elementSize, elementSize)
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Copies the first `rows` rows of `source` into `target` and zeroes the rest of `target`: both arrays are rows
    /// by columns in their last two axes (leading axes of size 1), with the same columns and element type. How an
    /// encoder output reaches the decoder input of another length.
    package static func copyRows(_ source: MLMultiArray, into target: MLMultiArray, rows: Int) {
        let sourceShape = source.shape.map(\.intValue), targetShape = target.shape.map(\.intValue)
        precondition(sourceShape.count >= 2 && targetShape.count >= 2
            && sourceShape.dropLast(2).allSatisfy { $0 == 1 } && targetShape.dropLast(2).allSatisfy { $0 == 1 }
            && sourceShape.last == targetShape.last && source.dataType == target.dataType
            && rows >= 0 && rows <= sourceShape[sourceShape.count - 2] && rows <= targetShape[targetShape.count - 2],
            "cannot copy \(rows) rows of \(sourceShape) \(source.dataType.name) into \(targetShape) \(target.dataType.name)")
        let elementSize = source.dataType.byteCount
        let width = sourceShape[sourceShape.count - 1]
        let sourceStrides = source.strides.map(\.intValue)
        zero(target)
        source.withUnsafeBytes { from in
            target.withUnsafeMutableBytes { to, targetStrides in
                let sourceRow = sourceStrides[sourceStrides.count - 2], sourceColumn = sourceStrides[sourceStrides.count - 1]
                let targetRow = targetStrides[targetStrides.count - 2], targetColumn = targetStrides[targetStrides.count - 1]
                for row in 0 ..< rows {
                    let a = from.baseAddress! + row * sourceRow * elementSize
                    let b = to.baseAddress! + row * targetRow * elementSize
                    if sourceColumn == 1 && targetColumn == 1 {
                        memcpy(b, a, width * elementSize)
                    } else {
                        for i in 0 ..< width {
                            memcpy(b + i * targetColumn * elementSize, a + i * sourceColumn * elementSize, elementSize)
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
