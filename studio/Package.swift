// swift-tools-version: 6.0
import PackageDescription

let package = Package(
  name: "WeeToddStudio",
  platforms: [.macOS(.v14)],
  products: [
    .executable(name: "WeeToddStudio", targets: ["WeeToddStudio"]),
    .executable(name: "WeeToddImageStudio", targets: ["WeeToddImageStudio"]),
    .executable(name: "StudioMetal", targets: ["StudioMetal"]),
    .executable(name: "WeeToddCLI", targets: ["WeeToddCLI"]),
    .library(name: "StudioCore", targets: ["StudioCore"]),
  ],
  dependencies: [.package(url: "https://github.com/SDWebImage/libwebp-Xcode.git", exact: "1.6.0"),
    .package(name: "H3ChatProtocol", path: "../integrations/h3-image-chat/Protocol"),
    .package(path: "../integrations/weetodd-drama3"),
    .package(path: "../integrations/weetodd-inference"),
    .package(path: "../integrations/weetodd-image-layout")],
  targets: [
    .target(name: "StudioCore", dependencies: [.product(name: "libwebp", package: "libwebp-Xcode"),
      .product(name: "H3ChatProtocol", package: "H3ChatProtocol"),
      .product(name: "Drama3Contracts", package: "weetodd-drama3"),
      .product(name: "InferenceContracts", package: "weetodd-inference"),
      .product(name: "TensorIO", package: "weetodd-inference"),
      .product(name: "ImageLayout", package: "weetodd-image-layout")]),
    .executableTarget(name: "WeeToddImageStudio", dependencies: ["StudioCore"]),
    .testTarget(name: "WeeToddImageStudioTests", dependencies: ["WeeToddImageStudio"]),
    .executableTarget(name: "WeeToddStudio", dependencies: ["StudioCore"]),
    .executableTarget(name: "StudioMetal"),
    .executableTarget(name: "WeeToddCLI", dependencies: ["StudioCore"]),
    .testTarget(name: "StudioCoreTests", dependencies: ["StudioCore"]),
    .testTarget(name: "StudioAppTests", dependencies: ["WeeToddStudio"]),
  ],
  swiftLanguageModes: [.v5]
)
