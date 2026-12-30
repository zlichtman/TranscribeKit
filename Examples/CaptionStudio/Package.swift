// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "CaptionStudio",
    platforms: [.macOS(.v15), .iOS(.v18)],
    dependencies: [.package(name: "TranscribeKit", path: "../..")],
    targets: [
        // The app has exactly one build target, in TranscribeDemo.xcodeproj.
        // This package exercises its platform-independent editing and file handling.
        .target(name: "CaptionEditing", dependencies: [
            .product(name: "TranscribeKit", package: "TranscribeKit")
        ], path: "Sources/CaptionStudio/Editing"),
        .testTarget(name: "CaptionStudioTests", dependencies: [
            "CaptionEditing", .product(name: "TranscribeKit", package: "TranscribeKit")
        ])
    ]
)
