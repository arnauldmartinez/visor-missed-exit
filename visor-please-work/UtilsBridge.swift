import UIKit
import Accelerate
import CoreML

enum UtilsBridgeError: Error { case badShape, internalError }

// Simple 2D mask
struct Mask2D { let h: Int; let w: Int; let data: [UInt8] }

// ========== Letterbox & overlay ==========
enum UtilsBridge {
    // Letterbox (auto=false, scaleFill=false)
    static func letterbox(image: UIImage,
                          targetSize: CGSize,
                          padColor: UIColor,
                          stride: Int,
                          auto: Bool,
                          scaleFill: Bool,
                          scaleUp: Bool) throws -> (image: UIImage, padTop: Int, padBottom: Int) {
        guard let cg = image.cgImage else { throw UtilsBridgeError.internalError }
        let W0 = cg.width, H0 = cg.height
        let Wt = Int(targetSize.width), Ht = Int(targetSize.height)

        var r = min(Double(Ht) / Double(H0), Double(Wt) / Double(W0))
        if !scaleUp { r = min(r, 1.0) }

        let w1 = Int(round(Double(W0) * r))
        let h1 = Int(round(Double(H0) * r))
        let dw = Wt - w1
        let dh = Ht - h1

        let left   = Int(round(Double(dw) / 2.0 - 0.1))
        let top    = Int(round(Double(dh) / 2.0 - 0.1))
        let bottom = Int(round(Double(dh) / 2.0 + 0.1))

        let format = UIGraphicsImageRendererFormat()
        format.scale = image.scale
        format.opaque = true
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: Wt, height: Ht), format: format)
        let out = renderer.image { ctx in
            padColor.setFill()
            ctx.fill(CGRect(x: 0, y: 0, width: Wt, height: Ht))
            let rect = CGRect(x: left, y: top, width: w1, height: h1)
            UIImage(cgImage: cg).draw(in: rect)
        }
        return (out, top, bottom)
    }

    // Segmentation overlay (green drivable, red lanes)
    static func showSegResult(baseBGR base: UIImage,
                              drivableMask: Mask2D,
                              laneMask: Mask2D) throws -> UIImage {
        guard let cg = base.cgImage else { throw UtilsBridgeError.internalError }
        let W = cg.width, H = cg.height
        precondition(drivableMask.w == W && drivableMask.h == H &&
                     laneMask.w == W && laneMask.h == H,
                     "Masks must match canvas size")

        var rgba = [UInt8](repeating: 0, count: W * H * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(data: &rgba, width: W, height: H,
                                  bitsPerComponent: 8, bytesPerRow: W * 4, space: cs,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
        else { throw UtilsBridgeError.internalError }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: W, height: H))

        for i in 0..<(W*H) {
            let gOn = drivableMask.data[i] != 0
            let rOn = laneMask.data[i] != 0
            if gOn || rOn {
                let idx = i * 4
                var r = Float(rgba[idx + 0])
                var g = Float(rgba[idx + 1])
                var b = Float(rgba[idx + 2])
                if gOn { r = 0.5*r + 0.0;   g = 0.5*g + 127.5; b = 0.5*b + 0.0 }
                if rOn { r = 0.5*r + 127.5; g = 0.5*g + 0.0;   b = 0.5*b + 0.0 }
                rgba[idx + 0] = UInt8(max(0, min(255, Int(r))))
                rgba[idx + 1] = UInt8(max(0, min(255, Int(g))))
                rgba[idx + 2] = UInt8(max(0, min(255, Int(b))))
            }
        }

        let outCtx = CGContext(data: &rgba, width: W, height: H,
                               bitsPerComponent: 8, bytesPerRow: W * 4, space: cs,
                               bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)!
        guard let outCG = outCtx.makeImage() else { throw UtilsBridgeError.internalError }
        return UIImage(cgImage: outCG, scale: base.scale, orientation: base.imageOrientation)
    }
}

// ===================== Parabola-based lane counting =====================
extension UtilsBridge {
    struct ParabolaOut { let totalLanes: Int; let egoLane: Int; let path: [CGPoint] }

    /// Upward-opening parabola scan (screen y grows downward)
    /// Lane count ≈ number of red-barrier crossings + 1; ego lane is the region containing the vertex x0.
    static func parabolaLaneCount(daMask: Mask2D,
                                  llMask: Mask2D,
                                  egoX: Int,
                                  buildPath: Bool = true) -> ParabolaOut {
        let W = daMask.w, H = daMask.h
        let x0 = (egoX >= 0) ? egoX : (W / 2)
        let y0 = Int(Double(H) * 0.82)             // vertex near bottom
        let xSpan = max(24, Int(Double(W) * 0.35)) // reach toward edges
        let yTop = Int(Double(H) * 0.22)

        // y = y0 - k*(x-x0)^2, choose k so curve passes ~ (x0 ± xSpan, yTop)
        let curvature: Double = 0.45            // smaller -> flatter
        let kBase = (y0 > yTop) ? (Double(y0 - yTop) / Double(xSpan * xSpan)) : 0.0
        let a = -curvature * kBase

        let stepX = 2    // sampling stride
        let radius = 2   // sampling half-window

        @inline(__always) func clamp(_ v: Int, _ lo: Int, _ hi: Int) -> Int { max(lo, min(hi, v)) }

        @inline(__always)
        func isBarrier(_ xx: Int, _ yy: Int) -> Bool {
            var sum = 0
            let cx = clamp(xx, 0, W-1), cy = clamp(yy, 0, H-1)
            let xMin = max(0, cx - radius), xMax = min(W-1, cx + radius)
            let yMin = max(0, cy - radius), yMax = min(H-1, cy + radius)
            for y in yMin...yMax {
                let row = y * W
                var x = xMin
                while x <= xMax { sum &+= Int(llMask.data[row + x]); x &+= 1 }
            }
            return sum > 0
        }
        @inline(__always)
        func isDrivable(_ xx: Int, _ yy: Int) -> Bool {
            let cx = clamp(xx, 0, W-1), cy = clamp(yy, 0, H-1)
            return daMask.data[cy * W + cx] != 0
        }

        var path: [CGPoint] = buildPath ? [] : []
        if buildPath { path.reserveCapacity(W / stepX + 8) }

        var regions: [(startX: Int, endX: Int)] = []
        var inDrivable = false
        var curStart = 0
        var crossings = 0
        var lastWasBarrier = true

        var x = 0
        while x < W {
            let dx = Double(x - x0)
            let y = Int(a * dx * dx + Double(y0))
            let yc = clamp(y, 0, H-1)
            if buildPath { path.append(CGPoint(x: CGFloat(x), y: CGFloat(yc))) }

            let barrier = isBarrier(x, yc)
            let drive = isDrivable(x, yc) && !barrier

            if barrier {
                if inDrivable { regions.append((curStart, x - 1)); inDrivable = false }
            } else if drive {
                if !inDrivable {
                    inDrivable = true
                    curStart = x
                    if lastWasBarrier { crossings &+= 1 }
                }
            }
            lastWasBarrier = barrier
            x &+= stepX
        }
        if inDrivable { regions.append((curStart, W - 1)) }

        let totalLanes = max( (crossings > 0 ? crossings : (regions.isEmpty ? 0 : 1)), 0)
        var egoLane = 1
        if !regions.isEmpty {
            var bestIdx = 0
            var bestDist = Int.max
            for (i, r) in regions.enumerated() {
                if r.startX <= x0 && x0 <= r.endX { bestIdx = i; break }
                let d = (x0 < r.startX) ? (r.startX - x0) : (x0 - r.endX)
                if d < bestDist { bestDist = d; bestIdx = i }
            }
            egoLane = bestIdx + 1
        }

        return ParabolaOut(totalLanes: totalLanes, egoLane: egoLane, path: buildPath ? path : [])
    }

    // Draw the parabola + textual summary on top of an image
    static func overlayParabola(on image: UIImage,
                                parabola: [CGPoint],
                                egoLane: Int,
                                totalLanes: Int) throws -> UIImage {
        let format = UIGraphicsImageRendererFormat()
        format.scale = image.scale; format.opaque = false
        return UIGraphicsImageRenderer(size: image.size, format: format).image { ctx in
            image.draw(in: CGRect(origin: .zero, size: image.size))

            if !parabola.isEmpty {
                let path = UIBezierPath()
                path.move(to: parabola[0])
                for p in parabola.dropFirst() { path.addLine(to: p) }
                path.lineWidth = 3
                UIColor.yellow.setStroke()
                path.stroke()
            }

            let baseAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.monospacedSystemFont(ofSize: 16, weight: .medium),
                .foregroundColor: UIColor.white
            ]
            let strokeAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.monospacedSystemFont(ofSize: 16, weight: .medium),
                .strokeColor: UIColor.black,
                .strokeWidth: -3.0
            ]
            let l1 = "Ego in lane \(max(1, egoLane))"
            let l2 = "\(max(0, totalLanes)) total lanes"
            let p1 = CGPoint(x: 8, y: 8)
            let p2 = CGPoint(x: 8, y: 30)
            (l1 as NSString).draw(at: p1, withAttributes: strokeAttrs)
            (l2 as NSString).draw(at: p2, withAttributes: strokeAttrs)
            (l1 as NSString).draw(at: p1, withAttributes: baseAttrs)
            (l2 as NSString).draw(at: p2, withAttributes: baseAttrs)
        }
    }
}

// ===================== FAST MLMultiArray → masks =====================
enum UtilsFast {
    static func makeMasksFast(drivable: MLMultiArray,
                              lane: MLMultiArray,
                              padTop: Int,
                              padBottom: Int) throws -> (Mask2D, Mask2D) {
        guard drivable.shape.count == 4, drivable.shape[0].intValue == 1,
              lane.shape.count == 4,      lane.shape[0].intValue == 1 else { throw UtilsBridgeError.badShape }
        let Cda = drivable.shape[1].intValue
        let H    = drivable.shape[2].intValue
        let W    = drivable.shape[3].intValue
        let Cll  = lane.shape[1].intValue

        guard H > (padTop + padBottom), W >= 1 else { throw UtilsBridgeError.badShape }
        let y0 = max(0, min(padTop, H))
        let y1 = max(y0, min(H - padBottom, H))
        let Hc = y1 - y0

        let daModel = try maskModelSize(from: drivable, C: Cda, H: H, W: W)
        let llModel = try maskModelSize(from: lane,      C: Cll, H: H, W: W)

        let daCrop = cropMask8(daModel, H: H, W: W, y0: y0, y1: y1)
        let llCrop = cropMask8(llModel, H: H, W: W, y0: y0, y1: y1)

        let Ho = Hc * 2, Wo = W * 2
        let daOut = try resizeMask8Nearest(daCrop, srcH: Hc, srcW: W, dstH: Ho, dstW: Wo)
        let llOut = try resizeMask8Nearest(llCrop, srcH: Hc, srcW: W, dstH: Ho, dstW: Wo)
        return (Mask2D(h: Ho, w: Wo, data: daOut), Mask2D(h: Ho, w: Wo, data: llOut))
    }

    private static func maskModelSize(from arr: MLMultiArray, C: Int, H: Int, W: Int) throws -> [UInt8] {
        var out = [UInt8](repeating: 0, count: H * W)
        let fp = UnsafeMutablePointer<Float32>(OpaquePointer(arr.dataPointer))
        if C == 1 {
            for i in 0..<(H*W) { out[i] = (fp[i].rounded() >= 1.0) ? 1 : 0 }
        } else if C == 2 {
            let base0 = 0, base1 = H * W
            for i in 0..<(H*W) { out[i] = (fp[base1 + i] > fp[base0 + i]) ? 1 : 0 }
        } else { throw UtilsBridgeError.badShape }
        return out
    }

    private static func cropMask8(_ mask: [UInt8], H: Int, W: Int, y0: Int, y1: Int) -> [UInt8] {
        let Hc = y1 - y0
        var out = [UInt8](repeating: 0, count: Hc * W)
        for yy in 0..<Hc {
            let srcRow = (y0 + yy) * W
            let dstRow = yy * W
            out[dstRow..<(dstRow + W)] = mask[srcRow..<(srcRow + W)]
        }
        return out
    }

    private static func resizeMask8Nearest(_ src: [UInt8], srcH: Int, srcW: Int, dstH: Int, dstW: Int) throws -> [UInt8] {
        var dst = [UInt8](repeating: 0, count: dstH * dstW)
        try src.withUnsafeBytes { sRaw in
            guard let sBase = sRaw.baseAddress else { throw UtilsBridgeError.internalError }
            try dst.withUnsafeMutableBytes { dRaw in
                guard let dBase = dRaw.baseAddress else { throw UtilsBridgeError.internalError }
                var s = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: sBase),
                                      height: vImagePixelCount(srcH),
                                      width:  vImagePixelCount(srcW),
                                      rowBytes: srcW * MemoryLayout<UInt8>.size)
                var d = vImage_Buffer(data: dBase,
                                      height: vImagePixelCount(dstH),
                                      width:  vImagePixelCount(dstW),
                                      rowBytes: dstW * MemoryLayout<UInt8>.size)
                let err = vImageScale_Planar8(&s, &d, nil, vImage_Flags(kvImageNoFlags))
                if err != kvImageNoError { throw UtilsBridgeError.internalError }
            }
        }
        return dst
    }
}
