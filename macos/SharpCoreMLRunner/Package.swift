// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "SharpCoreMLRunner",
    platforms: [.macOS(.v15)],
    products: [
        .executable(name: "sharp-coreml-runner", targets: ["SharpCoreMLRunner"]),
    ],
    targets: [
        .executableTarget(name: "SharpCoreMLRunner"),
    ]
)
