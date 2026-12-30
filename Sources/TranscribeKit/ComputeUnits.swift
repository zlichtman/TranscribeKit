/// The processors a model may run on. The library's own type, so that no Core ML type appears in the public API
/// and another inference backend can map it to its own setting.
///
/// The CPU is always allowed: a model can always fall back to it, for example for operations or precisions the
/// GPU or the Neural Engine does not support (the Neural Engine runs float16 only, so a float32 model asked to
/// run there runs on the CPU).
///
/// `recommended` is not a processor but a request: use what the model's variant folder recommends for this
/// platform (the `runtime` field of its `config.json`, docs/model-contract.md section 6), or the library's platform
/// default (`Transcriber.Configuration.platformDefault`) when it names nothing. It is resolved when a model is
/// loaded; `Transcriber.ModelInfo.configuration` holds the units actually used.
/// The optional `WordAligner` defaults to the CPU and Neural Engine on both platforms.
public struct ComputeUnits: Hashable, Sendable, CustomStringConvertible {
    package enum Kind: Hashable, Sendable {
        case cpuOnly, cpuAndGPU, cpuAndNeuralEngine, all, recommended
    }

    package let kind: Kind

    /// The CPU only.
    public static let cpuOnly = ComputeUnits(kind: .cpuOnly)
    /// The CPU and the GPU.
    public static let cpuAndGPU = ComputeUnits(kind: .cpuAndGPU)
    /// The CPU and the Neural Engine.
    public static let cpuAndNeuralEngine = ComputeUnits(kind: .cpuAndNeuralEngine)
    /// Whatever the system chooses among the CPU, the GPU and the Neural Engine.
    public static let all = ComputeUnits(kind: .all)
    /// What the model recommends for this platform, else the library's platform default (see the type's
    /// documentation).
    public static let recommended = ComputeUnits(kind: .recommended)

    public var description: String {
        switch kind {
        case .cpuOnly: "cpuOnly"
        case .cpuAndGPU: "cpuAndGPU"
        case .cpuAndNeuralEngine: "cpuAndNeuralEngine"
        case .all: "all"
        case .recommended: "recommended"
        }
    }

    /// The units a variant's `config.json` names: `cpu`, `gpu` (CPU and GPU), `ne` (CPU and Neural Engine) or
    /// `all` (docs/model-contract.md section 6).
    package init?(configName name: String) {
        switch name {
        case "cpu": self = .cpuOnly
        case "gpu": self = .cpuAndGPU
        case "ne": self = .cpuAndNeuralEngine
        case "all": self = .all
        default: return nil
        }
    }

    private init(kind: Kind) {
        self.kind = kind
    }
}
