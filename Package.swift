// swift-tools-version: 6.0
// Build output must stay out of this iCloud Drive checkout: always pass
// --scratch-path "$HOME/Library/Caches/TranscribeKit/spm" (see AGENTS.md).

import PackageDescription

let package = Package(
    name: "TranscribeKit",
    platforms: [.macOS(.v15), .iOS(.v18)],
    products: [
        .library(name: "TranscribeKit", targets: ["TranscribeKit"]),
        .executable(name: "transcribekit-cli", targets: ["transcribekit-cli"]),
    ],
    dependencies: [
        // Command-line parsing for the two executables only; the library has no third-party dependency.
        .package(url: "https://github.com/apple/swift-argument-parser.git", from: "1.5.0"),
    ],
    targets: [
        .target(name: "TranscribeKit"),
        // Parity support (.npy reading, comparison metrics, the stage-by-stage checks); not a product.
        .target(name: "ParityKit", dependencies: ["TranscribeKit"]),
        .executableTarget(
            name: "transcribekit-cli",
            dependencies: ["TranscribeKit", .product(name: "ArgumentParser", package: "swift-argument-parser")]
        ),
        .executableTarget(
            name: "ctk-parity",
            dependencies: ["TranscribeKit", "ParityKit",
                           .product(name: "ArgumentParser", package: "swift-argument-parser")]
        ),
        .testTarget(
            name: "TranscribeKitTests",
            dependencies: ["TranscribeKit", "ParityKit"],
            resources: [.copy("Fixtures")]
        ),
    ],
    swiftLanguageModes: [.v6]
)
