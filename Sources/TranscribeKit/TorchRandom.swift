import Darwin

/// The 32-bit Mersenne Twister of PyTorch's CPU generator (`at::mt19937`, the standard MT19937), seeded the way
/// `torch.Generator().manual_seed(seed)` seeds it.
struct MersenneTwister {
    private static let stateCount = 624
    private var state: [UInt32]
    private var next = 0

    init(seed: UInt64) {
        // PyTorch keeps the low 32 bits of the seed (`init_with_uint32`).
        var state = [UInt32](repeating: 0, count: Self.stateCount)
        state[0] = UInt32(truncatingIfNeeded: seed)
        for j in 1 ..< Self.stateCount {
            state[j] = 1_812_433_253 &* (state[j - 1] ^ (state[j - 1] >> 30)) &+ UInt32(j)
        }
        self.state = state
        // A fresh generator twists before its first output.
        next = Self.stateCount
    }

    mutating func nextUInt32() -> UInt32 {
        if next == Self.stateCount { twist() }
        var y = state[next]
        next += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C_5680
        y ^= (y << 15) & 0xEFC6_0000
        y ^= y >> 18
        return y
    }

    /// `random64()` of PyTorch's CPU generator: two outputs, the first as the high half.
    mutating func nextUInt64() -> UInt64 {
        let high = UInt64(nextUInt32())
        return high << 32 | UInt64(nextUInt32())
    }

    private mutating func twist() {
        let n = Self.stateCount
        for k in 0 ..< n {
            let y = (state[k] & 0x8000_0000) | (state[(k + 1) % n] & 0x7FFF_FFFF)
            state[k] = state[(k + 397) % n] ^ (y >> 1) ^ (y & 1 == 0 ? 0 : 0x9908_B0DF)
        }
        next = 0
    }
}

/// `torch.randn` on the CPU in float32, bit for bit, for the deterministic dither of the feature extractor.
///
/// Follows `normal_kernel` in PyTorch 2.7 (aten/src/ATen/native/cpu/DistributionTemplates.h), scalar build as
/// shipped for Apple silicon:
/// - 16 values or more: every position first gets a float uniform `(u32 & 0xFFFFFF) * 2^-24`; then each whole
///   block of 16 is turned into normals by Box-Muller (`normal_fill_16`: the first 8 entries give the cosine
///   branch, the next 8 the sine branch). When the count is not a multiple of 16, the last 16 positions get
///   fresh uniforms (overwriting normals already written there) and are transformed once more.
/// - Fewer than 16: one value at a time from `at::normal_distribution<double>`, which draws two 53-bit double
///   uniforms per pair, returns the cosine branch and caches the sine branch for the next value.
enum TorchRandom {
    /// `torch.randn(count, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)`.
    static func normal(count: Int, seed: UInt64) -> [Float] {
        var generator = MersenneTwister(seed: seed)
        return count >= 16 ? vectorPath(count: count, generator: &generator) : scalarPath(count: count, generator: &generator)
    }

    private static func floatUniform(_ generator: inout MersenneTwister) -> Float {
        Float(generator.nextUInt32() & 0xFF_FFFF) * 0x1p-24
    }

    private static func vectorPath(count: Int, generator: inout MersenneTwister) -> [Float] {
        var data = (0 ..< count).map { _ in floatUniform(&generator) }
        data.withUnsafeMutableBufferPointer { buffer in
            for start in stride(from: 0, through: count - 16, by: 16) {
                fill16(buffer, at: start)
            }
            if count % 16 != 0 {
                for i in count - 16 ..< count {
                    buffer[i] = floatUniform(&generator)
                }
                fill16(buffer, at: count - 16)
            }
        }
        return data
    }

    /// `normal_fill_16` with mean 0 and standard deviation 1.
    private static func fill16(_ data: UnsafeMutableBufferPointer<Float>, at start: Int) {
        for j in start ..< start + 8 {
            let u1: Float = 1 - data[j]
            let u2 = data[j + 8]
            let radius = (-2 * logf(u1)).squareRoot()
            // `2.0f * c10::pi<double> * u2`: evaluated in double, then stored as float.
            let theta = Float(2.0 * Double.pi * Double(u2))
            // PyTorch's compiler fuses its std::sin and std::cos calls into one sincos call, whose results
            // differ from separate sinf and cosf calls by up to 2 ulp.
            let sinCos = __sincosf_stret(theta)
            // `* std + mean` with std 1 and mean 0: the `+ 0` turns -0 into +0 as PyTorch's does.
            data[j] = radius * sinCos.__cosval + 0
            data[j + 8] = radius * sinCos.__sinval + 0
        }
    }

    private static func scalarPath(count: Int, generator: inout MersenneTwister) -> [Float] {
        var values: [Float] = []
        values.reserveCapacity(count)
        var cachedSine: Double?
        while values.count < count {
            if let sine = cachedSine {
                values.append(Float(sine + 0))
                cachedSine = nil
                continue
            }
            let u1 = doubleUniform(&generator)
            let u2 = doubleUniform(&generator)
            let radius = (-2.0 * log1p(-u2)).squareRoot()
            let theta = 2.0 * Double.pi * u1
            cachedSine = radius * sin(theta)
            values.append(Float(radius * cos(theta) + 0))
        }
        return values
    }

    private static func doubleUniform(_ generator: inout MersenneTwister) -> Double {
        Double(generator.nextUInt64() & (1 << 53 - 1)) * 0x1p-53
    }
}
