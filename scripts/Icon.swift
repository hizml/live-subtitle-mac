// A two-line caption bubble. Render each size directly to keep the edges crisp.
import Foundation
import CoreGraphics
import ImageIO

let root = URL(fileURLWithPath: CommandLine.arguments[1])
let rgb = CGColorSpace(name: CGColorSpace.sRGB)!
let sizes = [16, 32, 64, 128, 256, 512, 1024]
let dest = CGImageDestinationCreateWithURL(root as CFURL, "com.apple.icns" as CFString, sizes.count, nil)!
for n in sizes {
    let ctx = CGContext(data: nil, width: n, height: n, bitsPerComponent: 8,
                        bytesPerRow: 0, space: rgb,
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.scaleBy(x: CGFloat(n) / 1024, y: CGFloat(n) / 1024)
    func rect(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat, _ r: CGFloat) {
        ctx.addPath(CGPath(roundedRect: CGRect(x:x, y:y, width:w, height:h),
                           cornerWidth:r, cornerHeight:r, transform:nil))
    }
    ctx.saveGState()
    rect(92, 92, 840, 840, 196)
    ctx.clip()
    let gradient = CGGradient(colorSpace: rgb,
        colorComponents: [0.09,0.68,0.92,1, 0.15,0.32,0.86,1, 0.19,0.10,0.52,1],
        locations: [0, 0.52, 1], count: 3)!
    ctx.drawLinearGradient(gradient, start: CGPoint(x:242, y:938),
                           end: CGPoint(x:796, y:92), options:[.drawsBeforeStartLocation,
                                                                .drawsAfterEndLocation])
    ctx.restoreGState()
    ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
    rect(214, 335, 596, 426, 110)
    ctx.fillPath()
    ctx.move(to: CGPoint(x:335, y:358))
    ctx.addLine(to: CGPoint(x:335, y:253))
    ctx.addQuadCurve(to: CGPoint(x:365, y:240), control: CGPoint(x:336, y:223))
    ctx.addLine(to: CGPoint(x:506, y:360))
    ctx.closePath()
    ctx.fillPath()
    ctx.setFillColor(red:0.15, green:0.32, blue:0.86, alpha:1)
    rect(305, 577, 414, 69, 34)
    rect(305, 452, 266, 69, 34)
    ctx.fillPath()
    ctx.setFillColor(red:0.04, green:0.75, blue:0.73, alpha:1)
    ctx.fillEllipse(in: CGRect(x:646, y:452, width:69, height:69))
    CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
}
precondition(CGImageDestinationFinalize(dest))
