/// `torch.sum` of a contiguous float32 vector on the CPU, bit for bit: PyTorch's `cascade_sum`
/// (aten/src/ATen/native/cpu/SumKernel.cpp) with 4-lane vectors, as built for Apple silicon. The vector part is
/// summed as 4 interleaved accumulators (instruction-level parallelism) of 4-lane vectors, each through a
/// cascade of 4 levels that keeps partial sums of similar size apart; the scalar tail and the lanes are added
/// last. Verified against torch.sum in work.nosync/experiments/swift-frontend/e03_cascade_sum.py, and against
/// the feature extractor's sums over frames in e09_normalization_steps.py. Used for the chunker's window
/// energies and the feature normalization, where near-ties and near-constant bins make every rounding count.
enum TorchSum {
    private static let lanes = 4
    private static let parallelAccumulators = 4
    private static let levelCount = 4

    static func sum(_ values: [Float]) -> Float {
        let vectorCount = values.count / lanes
        let vectorSums = rowSum(values, vectorCount: vectorCount)
        var total: Float = 0
        for value in values[(vectorCount * lanes)...] {
            total += value
        }
        for lane in 0 ..< lanes {
            total += vectorSums[lane]
        }
        return total
    }

    /// The lane-wise sum of the first `vectorCount` 4-lane vectors of `values`.
    private static func rowSum(_ values: [Float], vectorCount: Int) -> [Float] {
        let groupCount = vectorCount / parallelAccumulators
        let width = parallelAccumulators * lanes
        // Each group of 4 consecutive vectors is one row of 16 columns: accumulator k owns columns 4k ..< 4k + 4.
        var partial = multiRowSum(values, rowCount: groupCount, width: width)
        for vector in groupCount * parallelAccumulators ..< vectorCount {
            for lane in 0 ..< lanes {
                partial[lane] += values[vector * lanes + lane]
            }
        }
        for accumulator in 1 ..< parallelAccumulators {
            for lane in 0 ..< lanes {
                partial[lane] += partial[accumulator * lanes + lane]
            }
        }
        return Array(partial[0 ..< lanes])
    }

    /// `multi_row_sum`: the column sums of `rowCount` rows of `width` values, through the level cascade.
    private static func multiRowSum(_ values: [Float], rowCount: Int, width: Int) -> [Float] {
        let ceilLog2 = rowCount <= 1 ? 0 : Int.bitWidth - (rowCount - 1).leadingZeroBitCount
        let levelPower = max(4, ceilLog2 / levelCount)
        let levelStep = 1 << levelPower
        let levelMask = levelStep - 1
        var accumulators = [[Float]](repeating: [Float](repeating: 0, count: width), count: levelCount)

        func addRow(_ row: Int) {
            for column in 0 ..< width {
                accumulators[0][column] += values[row * width + column]
            }
        }

        var row = 0
        while row + levelStep <= rowCount {
            for _ in 0 ..< levelStep {
                addRow(row)
                row += 1
            }
            for level in 1 ..< levelCount {
                for column in 0 ..< width {
                    accumulators[level][column] += accumulators[level - 1][column]
                    accumulators[level - 1][column] = 0
                }
                if row & (levelMask << (level * levelPower)) != 0 {
                    break
                }
            }
        }
        while row < rowCount {
            addRow(row)
            row += 1
        }
        for level in 1 ..< levelCount {
            for column in 0 ..< width {
                accumulators[0][column] += accumulators[level][column]
            }
        }
        return accumulators[0]
    }
}
