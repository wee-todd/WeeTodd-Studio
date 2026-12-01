import Foundation
import StudioCore

enum ImageAspectRatio: String, CaseIterable, Identifiable, Codable {
  case tallPanorama = "1:4", tall = "1:3", tallCinema = "9:21", tallWide = "1:2"
  case story = "9:16", tallMonitor = "10:16", portrait = "2:3", print = "3:4", social = "4:5"
  case square = "1:1"
  case landscapeSocial = "5:4", landscapePrint = "4:3", photo = "3:2", monitor = "16:10"
  case widescreen = "16:9", wide = "2:1", cinema = "21:9", panorama = "3:1", widePanorama = "4:1"

  var id: Self { self }
  var proportion: Double {
    let parts = rawValue.split(separator: ":")
    return Double(parts[0])! / Double(parts[1])!
  }
  var maximumTenths: Int {
    let shortEdge = ImageCanvas.aligned(Double(ImageCanvas.maximumEdge) / max(proportion, 1 / proportion))
    return Int((Double(ImageCanvas.maximumEdge * shortEdge) / 100_000).rounded())
  }
}

struct ImageCanvas: Codable, Equatable {
  static let maximumEdge = 16_384
  let ratio: ImageAspectRatio
  let tenths: Int
  let width: Int
  let height: Int
  var mode: H3ImageResolutionMode

  static let square = Self(ratio: .square, tenths: 6)
  static let portrait = Self(ratio: .story, tenths: 6)
  static let landscape = Self(ratio: .widescreen, tenths: 6)
  var size: (width: Int, height: Int) { (width, height) }
  var label: String { "\(width) × \(height)" }

  static func aligned(_ pixels: Double) -> Int {
    min(maximumEdge, max(32, Int((pixels / 32).rounded()) * 32))
  }
  init(ratio: ImageAspectRatio, tenths: Int, mode: H3ImageResolutionMode = .native) {
    self.ratio = ratio
    self.tenths = min(ratio.maximumTenths, max(1, tenths))
    self.mode = mode
    let aspect = ratio.proportion
    let long = self.tenths == ratio.maximumTenths ? Double(Self.maximumEdge)
      : sqrt(Double(self.tenths * 100_000) * max(aspect, 1 / aspect))
    width = Self.aligned(aspect >= 1 ? long : long * aspect)
    height = Self.aligned(aspect >= 1 ? long / aspect : long)
  }

  private init(ratio: ImageAspectRatio, tenths: Int, width: Int, height: Int, mode: H3ImageResolutionMode) {
    self.ratio = ratio; self.tenths = tenths; self.width = width; self.height = height; self.mode = mode
  }
  private enum CodingKeys: String, CodingKey { case ratio, tenths, width, height, mode }
  init(from decoder: Decoder) throws {
    if let preset = try? decoder.singleValueContainer().decode(String.self) {
      switch preset {
      case "square": self = .square
      case "portrait": self.init(ratio: .story, tenths: 6)
      case "landscape": self = .landscape
      case "largeSquare": self.init(ratio: .square, tenths: 10, width: 1024, height: 1024, mode: .native)
      default: throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "Unknown saved canvas."))
      }
      return
    }
    let values = try decoder.container(keyedBy: CodingKeys.self)
    let ratio = try values.decode(ImageAspectRatio.self, forKey: .ratio)
    let tenths = try values.decode(Int.self, forKey: .tenths)
    let width = try values.decode(Int.self, forKey: .width), height = try values.decode(Int.self, forKey: .height)
    guard (1...ratio.maximumTenths).contains(tenths),
      [width, height].allSatisfy({ (32...Self.maximumEdge).contains($0) && $0.isMultiple(of: 32) }) else {
      throw DecodingError.dataCorruptedError(forKey: .width, in: values, debugDescription: "Invalid saved H3 canvas.")
    }
    self.init(ratio: ratio, tenths: tenths, width: width, height: height, mode: try values.decode(H3ImageResolutionMode.self, forKey: .mode))
  }
}
