// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "WeeToddH3Chat",
    platforms: [.macOS(.v14)],
    products: [.executable(name: "WeeToddH3Chat", targets: ["WeeToddH3Chat"])],
    dependencies: [
        .package(name: "H3ChatProtocol", path: "Protocol"),
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.32.3"),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.32.3", traits: []),
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.1.9"),
    ],
    targets: [
        .executableTarget(name: "WeeToddH3Chat", dependencies: [
            "H3ChatDirector", .product(name: "H3ChatProtocol", package: "H3ChatProtocol"),
        ]),
        .target(name: "H3ChatDirector", dependencies: [
            .product(name: "H3ChatProtocol", package: "H3ChatProtocol"),
            .product(name: "MLX", package: "mlx-swift"),
            .product(name: "MLXLLM", package: "mlx-swift-lm"),
            .product(name: "MLXVLM", package: "mlx-swift-lm"),
            .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
            .product(name: "Tokenizers", package: "swift-transformers"),
        ]),
        .testTarget(name: "WeeToddH3ChatTests", dependencies: ["H3ChatDirector", .product(name: "H3ChatProtocol", package: "H3ChatProtocol")]),
    ]
)
