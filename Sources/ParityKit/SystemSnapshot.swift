import Darwin
import Foundation
#if os(macOS)
import IOKit.ps
#endif

/// The machine's conditions at the start of a run, the `host` object of a result header
/// (docs/research/17-evaluation-plan.md, section 4.1). Fields that cannot be read are nil. `quiet` means only that
/// the 1-minute load average was below 1.5; whether another heavy job ran is the operator's to check.
package struct SystemSnapshot: Codable, Sendable, Equatable {
    package static let quietLoad = 1.5

    /// `hw.model`, for example `Mac17,12`.
    package var model: String?
    /// `machdep.cpu.brand_string`, for example `Apple M5 Pro`.
    package var chip: String?
    /// For example `macOS 27.2.1 (26B8132)`.
    package var os: String?
    /// `AC` or `battery` (macOS; nil on iOS).
    package var power: String?
    package var lowPowerMode: Bool?
    /// `ProcessInfo.thermalState`: `nominal`, `fair`, `serious` or `critical`.
    package var thermalState: String?
    package var loadAvg1m: Double?
    package var quiet: Bool?

    package init(model: String?, chip: String?, os: String?, power: String?, lowPowerMode: Bool?, thermalState: String?,
                 loadAvg1m: Double?, quiet: Bool?) {
        self.model = model
        self.chip = chip
        self.os = os
        self.power = power
        self.lowPowerMode = lowPowerMode
        self.thermalState = thermalState
        self.loadAvg1m = loadAvg1m
        self.quiet = quiet
    }

    enum CodingKeys: String, CodingKey {
        case model, chip, os, power, quiet
        case lowPowerMode = "low_power_mode", thermalState = "thermal_state", loadAvg1m = "load_avg_1m"
    }

    package func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(model, forKey: .model)
        try c.encode(chip, forKey: .chip)
        try c.encode(os, forKey: .os)
        try c.encode(power, forKey: .power)
        try c.encode(lowPowerMode, forKey: .lowPowerMode)
        try c.encode(thermalState, forKey: .thermalState)
        try c.encode(loadAvg1m, forKey: .loadAvg1m)
        try c.encode(quiet, forKey: .quiet)
    }

    /// The conditions now.
    package static func now() -> SystemSnapshot {
        let info = ProcessInfo.processInfo
        let version = info.operatingSystemVersion
        #if os(macOS)
        let osName = "macOS"
        let power = (IOPSGetProvidingPowerSourceType(nil)?.takeUnretainedValue() as String?).map {
            $0 == kIOPSACPowerValue ? "AC" : $0 == kIOPSBatteryPowerValue ? "battery" : $0
        }
        #else
        let osName = "iOS"
        let power: String? = nil
        #endif
        let build = sysctlString("kern.osversion").map { " (\($0))" } ?? ""
        var loads = [Double](repeating: 0, count: 3)
        let load = getloadavg(&loads, 3) >= 1 ? (loads[0] * 100).rounded() / 100 : nil
        return SystemSnapshot(
            model: sysctlString("hw.model"), chip: sysctlString("machdep.cpu.brand_string"),
            os: "\(osName) \(version.majorVersion).\(version.minorVersion).\(version.patchVersion)\(build)",
            power: power, lowPowerMode: info.isLowPowerModeEnabled, thermalState: thermalStateName(info.thermalState),
            loadAvg1m: load, quiet: load.map { $0 < quietLoad })
    }

    package static func thermalStateName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    private static func sysctlString(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else { return nil }
        return String(decoding: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
}

/// A fingerprint of a variant folder, the `model_dir_digest` of a result header: SHA-256 over every file in sorted
/// relative-path order, each contributing its path and, for files up to 1 MB (configs, tokenizer, model specs and
/// manifests), its bytes, for larger files (weights) only its size. It tells builds apart cheaply; two builds with
/// the same graph and same-sized weights that differ only in weight values get the same digest.
package enum ModelDirectoryDigest {
    package static let contentLimit = 1 << 20

    package static func compute(_ directory: URL) throws -> String {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let keys: [URLResourceKey] = [.isRegularFileKey, .fileSizeKey]
        guard let walker = FileManager.default.enumerator(at: root, includingPropertiesForKeys: keys) else {
            throw CocoaError(.fileReadNoSuchFile)
        }
        var files: [(path: String, url: URL, size: Int)] = []
        for case let url as URL in walker {
            let values = try url.resourceValues(forKeys: Set(keys))
            guard values.isRegularFile == true else { continue }
            let path = String(url.standardizedFileURL.resolvingSymlinksInPath().path.dropFirst(root.path.count + 1))
            files.append((path, url, values.fileSize ?? 0))
        }
        var manifest = Data()
        for file in files.sorted(by: { $0.path < $1.path }) {
            manifest.append(Data("\(file.path)\n\(file.size)\n".utf8))
            if file.size <= contentLimit {
                manifest.append(Data(SHA256Digest.hex(of: try Data(contentsOf: file.url)).utf8))
            }
            manifest.append(UInt8(ascii: "\n"))
        }
        return SHA256Digest.hex(of: manifest)
    }
}
