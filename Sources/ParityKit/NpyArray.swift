import Foundation

/// An array read from a NumPy `.npy` file: format version 1.0, little-endian, C order (the layout of the
/// parity dumps and test fixtures, docs/model-contract.md section 5).
package struct NpyArray: Sendable {
    /// The element types this reader understands, by their NumPy `descr`.
    package enum ElementType: String, Sendable {
        case float16 = "<f2"
        case float32 = "<f4"
        case float64 = "<f8"
        case int32 = "<i4"
        case int64 = "<i8"

        var byteCount: Int {
            switch self {
            case .float16: 2
            case .float32, .int32: 4
            case .float64, .int64: 8
            }
        }
    }

    package enum ReadError: Error, Equatable, Sendable {
        case notNpy
        case unsupportedVersion(major: UInt8, minor: UInt8)
        case malformedHeader(String)
        case unsupportedElementType(String)
        case fortranOrder
        case sizeMismatch(expectedBytes: Int, actualBytes: Int)
        case wrongElementKind(ElementType)
    }

    package let shape: [Int]
    package let elementType: ElementType
    /// The raw little-endian element bytes, C order.
    package let bytes: Data

    /// Number of elements (the product of `shape`; 1 for a 0-d array).
    package var count: Int { shape.reduce(1, *) }

    package init(contentsOf url: URL) throws {
        try self.init(data: try Data(contentsOf: url))
    }

    package init(data: Data) throws {
        let magic: [UInt8] = [0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59]  // "\x93NUMPY"
        guard data.count >= 10, Array(data.prefix(6)) == magic else { throw ReadError.notNpy }
        let base = data.startIndex
        let (major, minor) = (data[base + 6], data[base + 7])
        guard major == 1, minor == 0 else { throw ReadError.unsupportedVersion(major: major, minor: minor) }
        let headerLength = Int(data[base + 8]) | Int(data[base + 9]) << 8
        guard data.count >= 10 + headerLength,
              let header = String(data: data.subdata(in: base + 10 ..< base + 10 + headerLength), encoding: .ascii)
        else { throw ReadError.malformedHeader("truncated header") }

        let descr = try Self.value(of: "descr", in: header)
        guard descr.count >= 3, descr.first == "'", descr.last == "'" else { throw ReadError.malformedHeader(header) }
        let typeName = String(descr.dropFirst().dropLast())
        guard let elementType = ElementType(rawValue: typeName) else { throw ReadError.unsupportedElementType(typeName) }
        switch try Self.value(of: "fortran_order", in: header) {
        case "False": break
        case "True": throw ReadError.fortranOrder
        default: throw ReadError.malformedHeader(header)
        }
        let shapeText = try Self.value(of: "shape", in: header)
        guard shapeText.first == "(", shapeText.last == ")" else { throw ReadError.malformedHeader(header) }
        var shape: [Int] = []
        for part in shapeText.dropFirst().dropLast().split(separator: ",") {
            let trimmed = part.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            guard let dimension = Int(trimmed), dimension >= 0 else { throw ReadError.malformedHeader(header) }
            shape.append(dimension)
        }

        self.shape = shape
        self.elementType = elementType
        self.bytes = data.subdata(in: base + 10 + headerLength ..< data.endIndex)
        let expected = shape.reduce(1, *) * elementType.byteCount
        guard bytes.count == expected else { throw ReadError.sizeMismatch(expectedBytes: expected, actualBytes: bytes.count) }
    }

    /// The elements of a floating-point array as `Float` (float64 is rounded to nearest).
    package func floats() throws -> [Float] {
        switch elementType {
        case .float32: return bytes.withUnsafeBytes { raw in (0 ..< count).map { Float(bitPattern: raw.loadUnaligned(fromByteOffset: 4 * $0, as: UInt32.self).littleEndian) } }
        case .float16: return bytes.withUnsafeBytes { raw in (0 ..< count).map { halfToFloat(raw.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self).littleEndian) } }
        case .float64: return bytes.withUnsafeBytes { raw in (0 ..< count).map { Float(Double(bitPattern: raw.loadUnaligned(fromByteOffset: 8 * $0, as: UInt64.self).littleEndian)) } }
        case .int32, .int64: throw ReadError.wrongElementKind(elementType)
        }
    }

    /// The elements of an integer array as `Int`.
    package func ints() throws -> [Int] {
        switch elementType {
        case .int32: return bytes.withUnsafeBytes { raw in (0 ..< count).map { Int(Int32(littleEndian: raw.loadUnaligned(fromByteOffset: 4 * $0, as: Int32.self))) } }
        case .int64: return bytes.withUnsafeBytes { raw in (0 ..< count).map { Int(Int64(littleEndian: raw.loadUnaligned(fromByteOffset: 8 * $0, as: Int64.self))) } }
        case .float16, .float32, .float64: throw ReadError.wrongElementKind(elementType)
        }
    }

    /// The text after `'key':` up to the next top-level comma of the header dictionary.
    private static func value(of key: String, in header: String) throws -> String {
        guard let keyRange = header.range(of: "'\(key)':") else { throw ReadError.malformedHeader(header) }
        var depth = 0
        var end = header.endIndex
        scan: for index in header[keyRange.upperBound...].indices {
            switch header[index] {
            case "(": depth += 1
            case ")": depth -= 1
            case ",", "}":
                if depth == 0 {
                    end = index
                    break scan
                }
            default: break
            }
        }
        return header[keyRange.upperBound ..< end].trimmingCharacters(in: .whitespaces)
    }
}

/// IEEE 754 binary16 to binary32, exact for every input (subnormals, infinities and NaN included). Written out
/// because the `Float16` type is unavailable on Intel Macs.
private func halfToFloat(_ bits: UInt16) -> Float {
    let sign = UInt32(bits & 0x8000) << 16
    let exponent = Int(bits >> 10) & 0x1F
    let mantissa = UInt32(bits & 0x3FF)
    switch exponent {
    case 0:
        // Zero or subnormal: mantissa * 2^-24, exactly representable in float32.
        let magnitude = Float(mantissa) * 0x1p-24
        return sign == 0 ? magnitude : -magnitude
    case 0x1F:
        return Float(bitPattern: sign | 0x7F80_0000 | mantissa << 13)
    default:
        return Float(bitPattern: sign | UInt32(exponent - 15 + 127) << 23 | mantissa << 13)
    }
}
