// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "H3ChatProtocol",
    platforms: [.macOS(.v14)],
    products: [.library(name: "H3ChatProtocol", targets: ["H3ChatProtocol"])],
    targets: [.target(name: "H3ChatProtocol")]
)
