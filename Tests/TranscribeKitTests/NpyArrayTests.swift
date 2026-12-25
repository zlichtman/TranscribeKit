import Foundation
import ParityKit
import Testing

@Suite("NpyArray")
struct NpyArrayTests {
    @Test func readsFloat32() throws {
        let array = try Fixtures.npy("npy_float32.npy")
        #expect(array.shape == [2, 3])
        #expect(array.elementType == .float32)
        let values = try array.floats()
        let expected: [Float] = [0, 1.5, -2.25, .greatestFiniteMagnitude, .leastNonzeroMagnitude, -0.0]
        #expect(values.map(\.bitPattern) == expected.map(\.bitPattern))
    }

    @Test func readsFloat16() throws {
        let array = try Fixtures.npy("npy_float16.npy")
        #expect(array.shape == [6])
        #expect(array.elementType == .float16)
        let values = try array.floats()
        let expected: [Float] = [0.5, -1.25, 65504, 0x1p-24, .infinity, -0.0]
        #expect(values.map(\.bitPattern) == expected.map(\.bitPattern))
    }

    @Test func readsInt32() throws {
        let array = try Fixtures.npy("npy_int32.npy")
        #expect(array.shape == [2, 3])
        #expect(try array.ints() == [-2_147_483_648, -1, 0, 1, 2, 2_147_483_647])
    }

    @Test func readsInt64() throws {
        let array = try Fixtures.npy("npy_int64.npy")
        #expect(array.shape == [4])
        #expect(try array.ints() == [-(1 << 40), -1, 0, (1 << 40) + 1])
    }

    @Test func rejectsWrongKindAndBadData() throws {
        #expect(throws: NpyArray.ReadError.wrongElementKind(.int32)) { try Fixtures.npy("npy_int32.npy").floats() }
        #expect(throws: NpyArray.ReadError.notNpy) { try NpyArray(data: Data("not an npy file".utf8)) }
        var truncated = try Data(contentsOf: Fixtures.url("npy_int64.npy"))
        truncated.removeLast(4)
        #expect(throws: NpyArray.ReadError.sizeMismatch(expectedBytes: 32, actualBytes: 28)) { try NpyArray(data: truncated) }
    }
}

@Suite("Comparison metrics")
struct ComparisonTests {
    @Test func metrics() {
        let comparison = Comparison(actual: [1, 2, 3, 4], reference: [1, 2, 3, 5])
        #expect(comparison.maxAbsDifference == 1)
        #expect(comparison.meanAbsDifference == 0.25)
        // ||a - r|| = 1, ||r||^2 = 39, ||a||^2 = 30, <a, r> = 34.
        #expect(abs(comparison.relativeRMSError - 1 / (39 as Double).squareRoot()) < 1e-15)
        #expect(abs(comparison.cosineSimilarity - 34 / ((30 * 39) as Double).squareRoot()) < 1e-15)
        let identical = Comparison(actual: [0, 0], reference: [0, 0])
        #expect(identical.relativeRMSError == 0 && identical.cosineSimilarity == 1)
    }

    @Test func ulpDistance() {
        let one: Float = 1
        let comparison = ULPComparison(actual: [one.nextUp.nextUp, 0, -0.0, -one], reference: [one, -0.0, 0, -one.nextUp])
        #expect(comparison.differingCount == 4)
        #expect(comparison.maxULPDistance == 2)
        #expect(ULPComparison(actual: [Float.leastNonzeroMagnitude], reference: [-Float.leastNonzeroMagnitude]).maxULPDistance == 2)
    }
}
