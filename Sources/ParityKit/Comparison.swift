import Foundation

/// How far an array computed in Swift is from the reference array, element by element. All sums run in
/// float64, so the metrics themselves add no float32 rounding.
package struct Comparison: Sendable, CustomStringConvertible {
    package let count: Int
    /// Largest `|actual - reference|`.
    package let maxAbsDifference: Double
    /// Mean of `|actual - reference|`.
    package let meanAbsDifference: Double
    /// `||actual - reference|| / ||reference||` (Euclidean norms); 0 when both are all zero, infinity when only
    /// the reference is.
    package let relativeRMSError: Double
    /// `<actual, reference> / (||actual|| ||reference||)`; 1 when both are all zero, 0 when only one is.
    package let cosineSimilarity: Double

    package init<A: Collection<Float>, R: Collection<Float>>(actual: A, reference: R) {
        precondition(actual.count == reference.count, "comparing \(actual.count) elements with \(reference.count)")
        var maxAbs = 0.0, sumAbs = 0.0, sumSquaredDifference = 0.0
        var dot = 0.0, actualSquared = 0.0, referenceSquared = 0.0
        for (a, r) in zip(actual, reference) {
            let (a, r) = (Double(a), Double(r))
            let difference = abs(a - r)
            maxAbs = max(maxAbs, difference)
            sumAbs += difference
            sumSquaredDifference += difference * difference
            dot += a * r
            actualSquared += a * a
            referenceSquared += r * r
        }
        count = actual.count
        maxAbsDifference = maxAbs
        meanAbsDifference = count == 0 ? 0 : sumAbs / Double(count)
        if referenceSquared > 0 {
            relativeRMSError = (sumSquaredDifference / referenceSquared).squareRoot()
        } else {
            relativeRMSError = sumSquaredDifference == 0 ? 0 : .infinity
        }
        if actualSquared > 0, referenceSquared > 0 {
            cosineSimilarity = dot / (actualSquared.squareRoot() * referenceSquared.squareRoot())
        } else {
            cosineSimilarity = actualSquared == referenceSquared ? 1 : 0
        }
    }

    package var description: String {
        "n=\(count) maxAbs=\(format(maxAbsDifference)) meanAbs=\(format(meanAbsDifference)) "
            + "relRMS=\(format(relativeRMSError)) cosine=\(cosineSimilarity)"
    }

    private func format(_ value: Double) -> String {
        value == 0 ? "0" : String(format: "%.3e", value)
    }
}

/// Bit-level agreement of two float32 arrays: how many elements differ in their bits, and the largest distance
/// in units in the last place (adjacent floats are 1 apart; +0 and -0 are 0 apart).
package struct ULPComparison: Sendable, CustomStringConvertible {
    package let count: Int
    package let differingCount: Int
    package let maxULPDistance: Int64

    package init(actual: [Float], reference: [Float]) {
        precondition(actual.count == reference.count, "comparing \(actual.count) elements with \(reference.count)")
        var differing = 0
        var maxDistance: Int64 = 0
        for (a, r) in zip(actual, reference) where a.bitPattern != r.bitPattern {
            differing += 1
            maxDistance = max(maxDistance, abs(Self.orderedBits(a) - Self.orderedBits(r)))
        }
        count = actual.count
        differingCount = differing
        maxULPDistance = maxDistance
    }

    package var isBitExact: Bool { differingCount == 0 }

    package var description: String {
        "n=\(count) differing=\(differingCount) maxULP=\(maxULPDistance)"
    }

    /// Maps float bit patterns to integers that are ordered like the floats, so that subtracting two of them
    /// counts the representable floats between.
    private static func orderedBits(_ value: Float) -> Int64 {
        let bits = Int64(Int32(bitPattern: value.bitPattern))
        return bits < 0 ? Int64(Int32.min) - bits : bits
    }
}
