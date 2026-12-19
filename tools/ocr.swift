// Screen reader for the game menus (Apple Vision OCR + pixel means). Pixel coords, origin top-left.
// bb_ocr img.png                      -> lines "x y w h text"
// bb_ocr img.png --lum x,y,w,h ...    -> one line per rect: mean luminance 0-255
import Foundation
import Vision
import AppKit
let args = CommandLine.arguments
guard args.count > 1, let img = NSImage(contentsOfFile: args[1]),
      let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { exit(1) }
let W = cg.width, H = cg.height
if args.count > 2 && args[2] == "--lum" {
  let cs = CGColorSpaceCreateDeviceRGB()
  var buf = [UInt8](repeating: 0, count: W * H * 4)
  let ctx = CGContext(data: &buf, width: W, height: H, bitsPerComponent: 8, bytesPerRow: W * 4, space: cs,
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
  ctx.draw(cg, in: CGRect(x: 0, y: 0, width: W, height: H))
  for r in args[3...] {
    let p = r.split(separator: ",").compactMap { Int($0) }
    guard p.count == 4 else { print("-1"); continue }
    var s = 0.0, n = 0.0
    for y in max(0, p[1])..<min(H, p[1] + p[3]) { for x in max(0, p[0])..<min(W, p[0] + p[2]) {
      let i = (y * W + x) * 4
      s += 0.299 * Double(buf[i]) + 0.587 * Double(buf[i+1]) + 0.114 * Double(buf[i+2]); n += 1 } }
    print(String(format: "%.1f", n > 0 ? s / n : -1))
  }
  exit(0)
}
let req = VNRecognizeTextRequest()
req.recognitionLevel = .accurate
req.usesLanguageCorrection = false
try VNImageRequestHandler(cgImage: cg, options: [:]).perform([req])
for o in (req.results ?? []) {
  guard let t = o.topCandidates(1).first else { continue }
  let b = o.boundingBox
  print(Int(b.minX*Double(W)), Int((1-b.maxY)*Double(H)), Int(b.width*Double(W)), Int(b.height*Double(H)), t.string)
}
