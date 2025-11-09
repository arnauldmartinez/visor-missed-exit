import SwiftUI
import Combine
import MapKit
import CoreLocation
import AVFoundation
import CoreML
import Accelerate
import CoreGraphics
import CoreVideo

// ===================== Hardcoded single-street endpoints =====================
// Start  ≈ (34.152195, -118.116821)
// End    ≈ (34.148774, -118.089595)
// Trigger≈ (34.152600, -118.100316)

let HARDCODED_START = CLLocationCoordinate2D(latitude: 34.152195, longitude: -118.116821)
let HARDCODED_END   = CLLocationCoordinate2D(latitude: 34.148774, longitude: -118.089595)
let MEREDITH_COORD  = CLLocationCoordinate2D(latitude: 34.152600, longitude: -118.100316) // trigger point

@inline(__always) func makeItem(_ c: CLLocationCoordinate2D, name: String) -> MKMapItem {
    let placemark = MKPlacemark(coordinate: c)
    let item = MKMapItem(placemark: placemark)
    item.name = name
    return item
}

// ===================== Audio session =====================
enum AudioSession {
    static func configurePlaybackIfNeeded() {
        let s = AVAudioSession.sharedInstance()
        do {
            try s.setCategory(.playback, options: [.duckOthers])
            try s.setActive(true, options: [])
        } catch {
            print("⚠️ AVAudioSession setup failed: \(error)")
        }
    }
}

// ===================== Model loader =====================
final class ModelManager {
    static let shared = ModelManager()
    private(set) var model: MLModel?
    private init() {}
    func loadIfNeeded(named baseName: String = "yolopv2") throws {
        if model != nil { return }
        let bundle = Bundle.main
        let cfg = MLModelConfiguration()
        if let compiled = bundle.url(forResource: baseName, withExtension: "mlmodelc") {
            model = try MLModel(contentsOf: compiled, configuration: cfg)
        } else if let packaged = bundle.url(forResource: baseName, withExtension: "mlpackage") {
            model = try MLModel(contentsOf: packaged, configuration: cfg)
        } else if let raw = bundle.url(forResource: baseName, withExtension: "mlmodel") {
            let compiledURL = try MLModel.compileModel(at: raw)
            model = try MLModel(contentsOf: compiledURL, configuration: cfg)
        } else {
            throw NSError(domain: "ModelLoad", code: -404, userInfo: [NSLocalizedDescriptionKey: "Model not found"])
        }
    }
}

// ===================== Inference helpers (non-UI) =====================
enum InferenceUtils {
    static func requiredInputSize(from model: MLModel) -> CGSize? {
        guard let fd = model.modelDescription.inputDescriptionsByName.values.first else { return nil }
        if fd.type == .image, let c = fd.imageConstraint, c.pixelsWide > 0, c.pixelsHigh > 0 {
            return CGSize(width: c.pixelsWide, height: c.pixelsHigh)
        }
        return nil
    }
    static func pickSegHeads(from output: MLFeatureProvider) throws -> (MLMultiArray, MLMultiArray) {
        var outs: [(String, MLMultiArray)] = []
        for name in output.featureNames {
            if let arr = output.featureValue(for: name)?.multiArrayValue,
               arr.shape.count == 4, arr.shape[0].intValue == 1 {
                outs.append((name, arr))
            }
        }
        guard outs.count >= 2 else { throw NSError(domain: "segheads", code: -1) }
        if let da = outs.first(where: { $0.1.shape[1].intValue == 2 })?.1,
           let ll = outs.first(where: { $0.1.shape[1].intValue == 1 })?.1 { return (da, ll) }
        let sorted = outs.sorted { $0.1.shape[1].intValue < $1.1.shape[1].intValue }
        return (sorted[1].1, sorted[0].1)
    }
}

// ===================== Camera manager & preview (forced 0° rotation) =====================
final class CameraManager: NSObject, ObservableObject {
    let session = AVCaptureSession()
    private let output = AVCaptureVideoDataOutput()
    private let queue = DispatchQueue(label: "camera.queue")
    @Published var latestFrame: CGImage?
    var onFrame: ((CGImage)->Void)?

    private var orientationObserver: NSObjectProtocol?

    func start() {
        DispatchQueue.global(qos: .userInitiated).async {
            if self.session.inputs.isEmpty {
                self.session.beginConfiguration()
                self.session.sessionPreset = .high

                guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                      let input = try? AVCaptureDeviceInput(device: device) else { return }
                if self.session.canAddInput(input) { self.session.addInput(input) }

                self.output.alwaysDiscardsLateVideoFrames = true
                self.output.setSampleBufferDelegate(self, queue: self.queue)
                self.output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
                if self.session.canAddOutput(self.output) { self.session.addOutput(self.output) }

                self.session.commitConfiguration()
            }

            self.session.startRunning()
            self.applyForcedRotation0()

            DispatchQueue.main.async {
                self.orientationObserver = NotificationCenter.default.addObserver(
                    forName: UIDevice.orientationDidChangeNotification,
                    object: nil, queue: .main
                ) { [weak self] _ in
                    self?.applyForcedRotation0()
                }
                UIDevice.current.beginGeneratingDeviceOrientationNotifications()
            }
        }
    }

    func stop() {
        DispatchQueue.global(qos: .userInitiated).async {
            if self.session.isRunning { self.session.stopRunning() }
        }
        if let o = orientationObserver { NotificationCenter.default.removeObserver(o) }
        UIDevice.current.endGeneratingDeviceOrientationNotifications()
    }

    private func applyForcedRotation0() {
        guard let conn = output.connection(with: .video) else { return }
        let angle: CGFloat = 360
        if conn.isVideoRotationAngleSupported(angle) {
            conn.videoRotationAngle = angle
        }
    }
}

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let ci = CIImage(cvPixelBuffer: pb)
        let ctx = CIContext(options: [.cacheIntermediates: false])
        if let cg = ctx.createCGImage(ci, from: ci.extent) {
            onFrame?(cg)
            DispatchQueue.main.async { self.latestFrame = cg }
        }
    }
}

// A container that keeps CAMetalLayer/preview sized correctly + forced 0°
final class CameraContainerView: UIView {
    let layerPreview = AVCaptureVideoPreviewLayer()
    override class var layerClass: AnyClass { CAMetalLayer.self }
    override init(frame: CGRect) {
        super.init(frame: frame)
        layerPreview.videoGravity = .resizeAspectFill
        self.layer.addSublayer(layerPreview)
        if let c = layerPreview.connection, c.isVideoRotationAngleSupported(360) {
            c.videoRotationAngle = 360
        }
        if let metal = self.layer as? CAMetalLayer {
            metal.framebufferOnly = false
            metal.contentsScale = UIScreen.main.scale
        }
    }
    required init?(coder: NSCoder) { fatalError() }
    override func layoutSubviews() {
        super.layoutSubviews()
        layerPreview.frame = bounds
        if let c = layerPreview.connection, c.isVideoRotationAngleSupported(360) {
            c.videoRotationAngle = 360
        }
        if let metal = self.layer as? CAMetalLayer {
            metal.drawableSize = CGSize(width: bounds.width * contentScaleFactor,
                                        height: bounds.height * contentScaleFactor)
        }
    }
}

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    func makeUIView(context: Context) -> CameraContainerView {
        let v = CameraContainerView()
        v.layerPreview.session = session
        return v
    }
    func updateUIView(_ uiView: CameraContainerView, context: Context) {
        uiView.layerPreview.session = session
    }
}

// ===================== Navigation manager (MapKit + CoreLocation) =====================
final class NavManager: NSObject, ObservableObject, CLLocationManagerDelegate {
    @Published var route: MKRoute?
    @Published var userLocation: CLLocation?
    @Published var nextExitDistanceMeters: CLLocationDistance?   // optional overlay

    private let loc = CLLocationManager()
    private var routeSteps: [MKRoute.Step] = []
    private var currentStepIndex: Int = 0

    override init() {
        super.init()
        loc.delegate = self
        loc.desiredAccuracy = kCLLocationAccuracyBest
        loc.requestWhenInUseAuthorization()
        loc.startUpdatingLocation()
    }

    func buildRoute(from: MKMapItem, to: MKMapItem) {
        let req = MKDirections.Request()
        req.source = from
        req.destination = to
        req.transportType = .automobile
        MKDirections(request: req).calculate { [weak self] rsp, _ in
            guard let self, let r = rsp?.routes.first else { return }
            DispatchQueue.main.async {
                self.route = r
                self.routeSteps = r.steps
                self.currentStepIndex = 0
                self.updateExitDistance()
            }
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        userLocation = locations.last
        updateExitDistance()
    }

    private func isExitStep(_ s: MKRoute.Step) -> Bool {
        let t = s.instructions.lowercased()
        return t.contains("exit") || t.contains("ramp")
    }

    private func updateExitDistance() {
        guard let loc = userLocation, let r = route else { nextExitDistanceMeters = nil; return }
        while currentStepIndex < r.steps.count - 1 {
            let step = r.steps[currentStepIndex]
            let end = step.polyline.coordinate
            if loc.distance(from: CLLocation(latitude: end.latitude, longitude: end.longitude)) < 30 {
                currentStepIndex += 1
            } else { break }
        }
        let nextExit = r.steps.dropFirst(currentStepIndex).first(where: { isExitStep($0) })
        if let exitStep = nextExit {
            let start = exitStep.polyline.coordinate
            nextExitDistanceMeters = loc.distance(from: CLLocation(latitude: start.latitude, longitude: start.longitude))
        } else {
            nextExitDistanceMeters = nil
        }
    }

    func currentStepInfo() -> (index: Int, step: MKRoute.Step, distanceMeters: CLLocationDistance)? {
        guard let r = route, let here = userLocation else { return nil }
        let idx = min(currentStepIndex, r.steps.count - 1)
        let s = r.steps[idx]
        let start = s.polyline.coordinate
        let d = here.distance(from: CLLocation(latitude: start.latitude, longitude: start.longitude))
        return (idx, s, d)
    }
}

// ===================== Speech (queued) =====================
final class Speaker: NSObject, AVSpeechSynthesizerDelegate {
    private let av = AVSpeechSynthesizer()
    private var queue: [String] = []
    override init() {
        super.init()
        av.delegate = self
    }
    func sayQueued(_ s: String) {
        if av.isSpeaking || !queue.isEmpty {
            if queue.last != s { queue.append(s) }
            return
        }
        speak(s)
    }
    private func speak(_ s: String) {
        let u = AVSpeechUtterance(string: s)
        u.rate = 0.48; u.pitchMultiplier = 1.0; u.volume = 1.0
        av.speak(u)
    }
    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        if !queue.isEmpty { speak(queue.removeFirst()) }
    }
}

// ===================== App VM =====================
@MainActor
final class AppVM: ObservableObject {
    @Published var mapCamera: MapCameraPosition = .userLocation(fallback: .automatic)
    @Published var route: MKRoute?
    @Published var latestOverlayFrame: UIImage?
    @Published var laneReport: String = "—"
    @Published var timingReport: String = "—"

    // Distance/indicator to trigger point
    @Published var isNearStreet: Bool = false
    @Published var meredithDistanceFeet: Double? = nil

    let nav = NavManager()
    let cam = CameraManager()
    let speaker = Speaker()

    private var mlModel: MLModel?
    private var timer: DispatchSourceTimer?
    private var cancellables = Set<AnyCancellable>()
    private var isActive = true

    // Inference knobs
    private let targetCanvas = CGSize(width: 1280, height: 720)
    private let frameInterval: TimeInterval = 0.25 // ~4 FPS
    private var wantOverlayFrames = false

    // Hardcoded POIs
    private let startItem = makeItem(HARDCODED_START, name: "Start")
    private let endItem   = makeItem(HARDCODED_END,   name: "End")
    private let meredithCoord: CLLocationCoordinate2D = MEREDITH_COORD // trigger point
    private var didAnnounceNearMeredith = false

    init() {
        nav.$route
            .receive(on: RunLoop.main)
            .sink { [weak self] r in self?.route = r }
            .store(in: &cancellables)
    }

    func setActive(_ active: Bool) {
        isActive = active
        if active { startTimer() } else { stopTimerOnly() }
    }

    func start() {
        AudioSession.configurePlaybackIfNeeded()
        try? ModelManager.shared.loadIfNeeded()
        mlModel = ModelManager.shared.model
        cam.onFrame = { _ in /* timer pulls */ }
        cam.start()
        nav.buildRoute(from: startItem, to: endItem)
        startTimer()
    }

    func stop() {
        cam.stop()
        stopTimerOnly()
        latestOverlayFrame = nil
        didAnnounceNearMeredith = false
        isNearStreet = false
        meredithDistanceFeet = nil
    }

    private func stopTimerOnly() {
        timer?.cancel(); timer = nil
    }

    func toggleOverlay(_ on: Bool) { wantOverlayFrames = on; if !on { latestOverlayFrame = nil } }

    func rebuildRoute() {
        nav.buildRoute(from: startItem, to: endItem)
    }

    private func startTimer() {
        guard timer == nil, isActive else { return }
        let t = DispatchSource.makeTimerSource(queue: .global(qos: .userInitiated))
        t.schedule(deadline: .now() + 0.2, repeating: frameInterval)
        t.setEventHandler { [weak self] in self?.tick() }
        t.resume()
        timer = t
    }

    private func tick() {
        guard isActive else { return }
        guard let ml = mlModel, let cg = cam.latestFrame else { return }

        func now() -> CFAbsoluteTime { CFAbsoluteTimeGetCurrent() }
        func ms(_ s: CFAbsoluteTime) -> Double { s * 1000.0 }
        func fmt(_ x: Double) -> String { String(format: "%.1f", x) }

        let tTotal0 = now()
        let inputSize = InferenceUtils.requiredInputSize(from: ml) ?? CGSize(width: 640, height: 640)

        // --- preprocess on main (CG/UIGraphics) ---
        var im0: UIImage!
        var provider: MLFeatureProvider!
        var padTop = 0, padBottom = 0

        let tPre0 = now()
        DispatchQueue.main.sync {
            let ui = UIImage(cgImage: cg)
            guard let canvas = ui.resized(toFit: targetCanvas) else { return }
            im0 = canvas
            let lb = try! UtilsBridge.letterbox(image: canvas,
                                                targetSize: inputSize,
                                                padColor: UIColor(red: 114/255, green: 114/255, blue: 114/255, alpha: 1),
                                                stride: 32, auto: false, scaleFill: false, scaleUp: true)
            padTop = lb.padTop; padBottom = lb.padBottom
            provider = try! inputProvider(for: ml, image: lb.image)
        }
        let tPre = now() - tPre0

        // --- inference ---
        let tInf0 = now()
        let out: MLFeatureProvider
        do { out = try ml.prediction(from: provider) } catch { return }
        let tInf = now() - tInf0

        // --- postproc (masks + parabola) ---
        let tPost0 = now()
        guard let (daML, llML) = try? InferenceUtils.pickSegHeads(from: out),
              let (daMask, llMask) = try? UtilsFast.makeMasksFast(drivable: daML, lane: llML, padTop: padTop, padBottom: padBottom) else { return }

        let pOut = UtilsBridge.parabolaLaneCount(daMask: daMask, llMask: llMask, egoX: -1, buildPath: wantOverlayFrames)
        var vis: UIImage?
        if wantOverlayFrames {
            DispatchQueue.main.sync {
                if let base = try? UtilsBridge.showSegResult(baseBGR: im0, drivableMask: daMask, laneMask: llMask),
                   let over = try? UtilsBridge.overlayParabola(on: base, parabola: pOut.path, egoLane: pOut.egoLane, totalLanes: pOut.totalLanes) {
                    vis = over
                }
            }
        }
        let tPost = now() - tPost0
        let tTotal = now() - tTotal0

        // --- UI + proximity-based lane announcement (trigger point) ---
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            if let v = vis { self.latestOverlayFrame = v }
            self.laneReport = "Ego lane: \(pOut.egoLane)\nTotal lanes: \(pOut.totalLanes)"
            self.timingReport =
"""
Round trip: \(fmt(ms(tTotal))) ms
  • routing/preproc: \(fmt(ms(tPre))) ms
  • inference:       \(fmt(ms(tInf))) ms
  • postproc:        \(fmt(ms(tPost))) ms
"""

            if let here = self.nav.userLocation {
                let dMeters = here.distance(from: CLLocation(latitude: self.meredithCoord.latitude,
                                                             longitude: self.meredithCoord.longitude))
                let feet = dMeters * 3.28084
                self.meredithDistanceFeet = feet

                // NEW: 2500 ft trigger radius
                let within = feet <= 2500.0
                self.isNearStreet = within

                if within && !self.didAnnounceNearMeredith {
                    // NEW: updated guidance line
                    let msg = "Exit Walnut St is approaching, merge to the right to take the exit."
                    self.speaker.sayQueued(msg)
                    self.didAnnounceNearMeredith = true
                } else if dMeters > 1200.0 { // reset after moving away (~> 0.75 mi) for future passes
                    self.didAnnounceNearMeredith = false
                }
            } else {
                self.isNearStreet = false
                self.meredithDistanceFeet = nil
            }
        }
    }

    // provider must be on main (CG/UIGraphics)
    @MainActor
    private func inputProvider(for model: MLModel, image: UIImage) throws -> MLFeatureProvider {
        let fd = model.modelDescription.inputDescriptionsByName.values.first!
        if fd.type == .image {
            let pb = try image.cgImageOrDie().makeBGRA32PixelBuffer()
            return try MLDictionaryFeatureProvider(dictionary: [fd.name: pb])
        } else {
            let chw = image.toCHWFloat()
            let h = Int(image.size.height), w = Int(image.size.width)
            let arr = try MLMultiArray(shape: [1, 3, NSNumber(value: h), NSNumber(value: w)], dataType: .float32)
            chw.withUnsafeBufferPointer { src in
                let dst = UnsafeMutablePointer<Float32>(OpaquePointer(arr.dataPointer))
                dst.update(from: src.baseAddress!, count: src.count)
            }
            return try MLDictionaryFeatureProvider(dictionary: [fd.name: arr])
        }
    }
}

// ===================== Map overlay =====================
struct RouteOverlay: MapContent {
    let route: MKRoute
    var body: some MapContent {
        MapPolyline(route.polyline).stroke(.blue, lineWidth: 6)
    }
}

// ===================== Landscape UI (+ scene phase gating) =====================
struct ContentView: View {
    @StateObject private var vm = AppVM()
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        GeometryReader { geo in
            HStack(spacing: 12) {
                // ==== LEFT: Map ====
                ZStack {
                    Map(position: $vm.mapCamera, interactionModes: [.pan, .zoom, .rotate]) {
                        if let r = vm.route { RouteOverlay(route: r) }
                        UserAnnotation()
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                }
                .frame(width: geo.size.width * 0.45, height: geo.size.height)
                .padding(.leading, 8)

                // ==== RIGHT: Camera + overlay + RTT + controls ====
                VStack(spacing: 8) {
                    ZStack {
                        CameraPreview(session: vm.cam.session)
                            .overlay(
                                Group {
                                    if let img = vm.latestOverlayFrame {
                                        Image(uiImage: img)
                                            .resizable()
                                            .scaledToFill()
                                            .opacity(0.9)
                                    }
                                }
                            )
                            .clipShape(RoundedRectangle(cornerRadius: 12))

                        VStack {
                            Spacer()
                            HStack {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(vm.laneReport).font(.footnote.monospaced())
                                        .padding(6).background(.ultraThinMaterial)
                                        .clipShape(RoundedRectangle(cornerRadius: 6))
                                    Text(vm.timingReport).font(.caption2.monospaced())
                                        .foregroundStyle(.secondary)
                                        .padding(6).background(.ultraThinMaterial)
                                        .clipShape(RoundedRectangle(cornerRadius: 6))
                                }
                                Spacer()
                            }
                            .padding(.horizontal, 12)
                            .padding(.bottom, 8)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                    HStack(spacing: 10) {
                        Button("Rebuild Route") { vm.rebuildRoute() }.buttonStyle(.bordered)
                        Button(vm.latestOverlayFrame == nil ? "Overlay: Off" : "Overlay: On") {
                            vm.toggleOverlay(vm.latestOverlayFrame == nil)
                        }
                        .buttonStyle(.bordered)

                        Button("Start") { vm.start() }
                            .buttonStyle(.borderedProminent)

                        Button("Stop", role: .destructive) { vm.stop() }
                            .buttonStyle(.bordered)

                        // ===== Distance readout to trigger point =====
                        let distFeet = vm.meredithDistanceFeet
                        let label = distFeet.map { String(format: "Trigger: %.0f ft", $0) } ?? "Trigger: —"
                        let tintColor: Color = {
                            if let f = distFeet {
                                if f <= 2500 { return .green }    // NEW threshold
                                if f <= 3500 { return .yellow }   // soft caution band
                            }
                            return .gray
                        }()

                        Button(label) { }
                            .buttonStyle(.borderedProminent)
                            .tint(tintColor)
                            .disabled(true) // display-only
                            .overlay(
                                RoundedRectangle(cornerRadius: 8)
                                    .stroke(tintColor.opacity(0.85), lineWidth: 1)
                            )
                            .help("Shows raw distance to the Walnut St exit trigger; green ≤ 2500 ft.")
                    }
                }
                .frame(width: geo.size.width * 0.55, height: geo.size.height)
                .padding(.trailing, 8)
            }
            .ignoresSafeArea()
            .onAppear {
                AudioSession.configurePlaybackIfNeeded()
                vm.start()
            }
            .onChange(of: scenePhase) { _, newPhase in
                vm.setActive(newPhase == .active)
            }
        }
    }
}

// ===================== Image & pixel-buffer helpers =====================
extension UIImage {
    @MainActor
    func resized(toFit canvas: CGSize) -> UIImage? {
        let r = min(canvas.width / size.width, canvas.height / size.height)
        let new = CGSize(width: size.width * r, height: size.height * r)
        let fmt = UIGraphicsImageRendererFormat()
        fmt.scale = scale; fmt.opaque = true
        return UIGraphicsImageRenderer(size: canvas, format: fmt).image { ctx in
            UIColor.black.setFill()
            ctx.fill(CGRect(origin: .zero, size: canvas))
            let x = (canvas.width - new.width) * 0.5
            let y = (canvas.height - new.height) * 0.5
            self.draw(in: CGRect(x: x, y: y, width: new.width, height: new.height))
        }
    }

    /// RGB → NCHW Float32 [0,1]
    func toCHWFloat() -> [Float] {
        guard let cg = self.cgImage else { return [] }
        let W = cg.width, H = cg.height
        var rgba = [UInt8](repeating: 0, count: W * H * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        let ctx = CGContext(data: &rgba, width: W, height: H,
                            bitsPerComponent: 8, bytesPerRow: W * 4, space: cs,
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)!
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: W, height: H))
        var out = [Float](repeating: 0, count: 3 * W * H)
        for y in 0..<H {
            for x in 0..<W {
                let i = y * W + x
                let r = rgba[i*4 + 0], g = rgba[i*4 + 1], b = rgba[i*4 + 2]
                out[0*W*H + i] = Float(r) / 255.0
                out[1*W*H + i] = Float(g) / 255.0
                out[2*W*H + i] = Float(b) / 255.0
            }
        }
        return out
    }

    func cgImageOrDie() throws -> CGImage {
        guard let cg = self.cgImage else { throw NSError(domain: "cg", code: -1) }
        return cg
    }
}

extension CGImage {
    func makeBGRA32PixelBuffer() throws -> CVPixelBuffer {
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ]
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault,
                                         self.width, self.height,
                                         kCVPixelFormatType_32BGRA,
                                         attrs as CFDictionary, &pb)
        guard status == kCVReturnSuccess, let px = pb else { throw NSError(domain: "pb", code: -2) }
        CVPixelBufferLockBaseAddress(px, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(px, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(px) else { throw NSError(domain: "pb", code: -3) }
        let ctx = CGContext(data: base,
                            width: self.width, height: self.height,
                            bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(px),
                            space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
        ctx.draw(self, in: CGRect(x: 0, y: 0, width: self.width, height: self.height))
        return px
    }
}
