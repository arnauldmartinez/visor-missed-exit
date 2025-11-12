import SwiftUI
import Combine
import MapKit
import CoreLocation
import AVFoundation
import CoreML
import Accelerate
import CoreGraphics
import CoreVideo
import AVFoundation
import Speech

// ===================== Hardcoded single-street endpoints =====================
// Start  ≈ (34.152195, -118.116821)
// End    ≈ (34.148774, -118.089595)
// Trigger≈ (34.152600, -118.100316)

let HARDCODED_START = CLLocationCoordinate2D(latitude: 34.140823, longitude: -118.125968)
let HARDCODED_END   = CLLocationCoordinate2D(latitude: 34.147260, longitude: -118.028276)
let MEREDITH_COORD  = CLLocationCoordinate2D(latitude: 34.152566, longitude: -118.116804) //Highway Exit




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
enum AudioRoute {
    static func toRecord() {
        let s = AVAudioSession.sharedInstance()
        do {
            try s.setCategory(.record, mode: .measurement, options: [.duckOthers, .allowBluetooth])
            try s.setActive(true, options: [.notifyOthersOnDeactivation])
        } catch {
            print("⚠️ toRecord failed:", error)
        }
    }

    static func toPlayback() {
        let s = AVAudioSession.sharedInstance()
        do {
            try s.setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
            try s.setActive(true, options: [])
        } catch {
            print("⚠️ toPlayback failed:", error)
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

final class CameraContainerView: UIView {
    let layerPreview = AVCaptureVideoPreviewLayer()
    override class var layerClass: AnyClass { CAMetalLayer.self }

    override init(frame: CGRect) {
        super.init(frame: frame)
        layerPreview.videoGravity = .resizeAspectFill
        layer.addSublayer(layerPreview)
        setPreviewOrientation()   // ← set once here
        if let metal = self.layer as? CAMetalLayer {
            metal.framebufferOnly = false
            metal.contentsScale = UIScreen.main.scale
        }
    }
    required init?(coder: NSCoder) { fatalError() }

    override func layoutSubviews() {
        super.layoutSubviews()
        layerPreview.frame = bounds
        setPreviewOrientation()   // ← keep it consistent
        if let metal = self.layer as? CAMetalLayer {
            metal.drawableSize = CGSize(width: bounds.width * contentScaleFactor,
                                        height: bounds.height * contentScaleFactor)
        }
    }

    private func setPreviewOrientation() {
        if let c = layerPreview.connection, c.isVideoOrientationSupported {
            c.videoOrientation = .landscapeRight   // or .landscapeLeft if your mount is flipped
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
        if let c = uiView.layerPreview.connection, c.isVideoOrientationSupported {
            c.videoOrientation = .landscapeRight   // ensure correct after session attach
        }
    }
}


// ===================== Navigation manager (MapKit + CoreLocation) =====================
// ===================== Navigation manager (MapKit + CoreLocation) =====================
final class NavManager: NSObject, ObservableObject, CLLocationManagerDelegate {
    @Published var route: MKRoute?
    @Published var userLocation: CLLocation?
    @Published var nextExitDistanceMeters: CLLocationDistance?
    @Published var headingDegrees: CLLocationDirection?   // current heading (course/compass), in degrees [0,360)

    // NEW: ETA + remaining distance
    @Published var etaSeconds: TimeInterval?
    @Published var remainingMeters: CLLocationDistance?

    private let loc = CLLocationManager()
    private var routeSteps: [MKRoute.Step] = []
    private var currentStepIndex: Int = 0

    // NEW: throttle + destination handle for ETA refresh
    private var lastETARefresh: CFAbsoluteTime = 0
    private var destItem: MKMapItem?

    override init() {
        super.init()
        loc.delegate = self
        loc.desiredAccuracy = kCLLocationAccuracyBest
        loc.requestWhenInUseAuthorization()
        loc.startUpdatingLocation()

        if CLLocationManager.headingAvailable() {
            // Smooth heading a bit and start updates
            loc.headingFilter = 5 // degrees
            loc.startUpdatingHeading()
        }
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

                // NEW: seed ETA + distance and remember destination
                self.destItem = to
                self.remainingMeters = r.distance
                self.etaSeconds = r.expectedTravelTime

                self.updateExitDistance()
            }
        }
    }

    // MARK: - CLLocationManagerDelegate

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let last = locations.last else { return }
        userLocation = last

        // Prefer GPS course when clearly moving
        if last.speed > 0.5, last.course >= 0 {
            headingDegrees = last.course
        }

        // NEW: refresh ETA/distance periodically
        refreshETAIfNeeded()

        updateExitDistance()
    }

    func locationManager(_ manager: CLLocationManager, didUpdateHeading newHeading: CLHeading) {
        // Prefer trueHeading when valid; otherwise magneticHeading
        let h = newHeading.trueHeading > 0 ? newHeading.trueHeading : newHeading.magneticHeading
        headingDegrees = h
    }

    // MARK: - Route progress / exit tracking

    private func isExitStep(_ s: MKRoute.Step) -> Bool {
        let t = s.instructions.lowercased()
        return t.contains("exit") || t.contains("ramp")
    }

    private func updateExitDistance() {
        guard let loc = userLocation, let r = route else {
            nextExitDistanceMeters = nil
            return
        }

        // Advance current step when we get close to its end
        while currentStepIndex < r.steps.count - 1 {
            let step = r.steps[currentStepIndex]
            let end = step.polyline.coordinate
            let endLoc = CLLocation(latitude: end.latitude, longitude: end.longitude)
            if loc.distance(from: endLoc) < 30 {
                currentStepIndex += 1
            } else {
                break
            }
        }

        // Find next exit/ramp step ahead
        let nextExit = r.steps.dropFirst(currentStepIndex).first(where: { isExitStep($0) })
        if let exitStep = nextExit {
            let start = exitStep.polyline.coordinate
            let startLoc = CLLocation(latitude: start.latitude, longitude: start.longitude)
            nextExitDistanceMeters = loc.distance(from: startLoc)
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

    // MARK: - Heading suggestion (for rotating the map)

    /// Suggest a heading to aim the map camera:
    /// 1) GPS course if moving, 2) last compass/heading, 3) bearing to next route step, else 0°.
    func suggestedHeading(for here: CLLocation) -> CLLocationDirection {
        if here.speed > 0.5, here.course >= 0 { return here.course }
        if let h = headingDegrees { return h }
        if let r = route {
            let idx = min(currentStepIndex + 1, r.steps.count - 1)
            let target = r.steps[idx].polyline.coordinate
            return Self.bearing(from: here.coordinate, to: target)
        }
        return 0
    }

    /// Initial bearing from A to B (degrees [0,360))
    static func bearing(from a: CLLocationCoordinate2D, to b: CLLocationCoordinate2D) -> CLLocationDirection {
        let φ1 = a.latitude  * .pi / 180, λ1 = a.longitude * .pi / 180
        let φ2 = b.latitude  * .pi / 180, λ2 = b.longitude * .pi / 180
        let y = sin(λ2 - λ1) * cos(φ2)
        let x = cos(φ1) * sin(φ2) - sin(φ1) * cos(φ2) * cos(λ2 - λ1)
        var θ = atan2(y, x) * 180 / .pi
        if θ < 0 { θ += 360 }
        return θ
    }

    // MARK: - ETA refresh (traffic-aware), throttled

    private func refreshETAIfNeeded() {
        guard let here = userLocation, let dest = destItem else { return }
        let now = CFAbsoluteTimeGetCurrent()
        if now - lastETARefresh < 10 { return } // ~every 10s
        lastETARefresh = now

        let req = MKDirections.Request()
        req.source = MKMapItem(placemark: MKPlacemark(coordinate: here.coordinate))
        req.destination = dest
        req.transportType = .automobile

        MKDirections(request: req).calculateETA { [weak self] rsp, _ in
            guard let self, let rsp = rsp else { return }
            DispatchQueue.main.async {
                self.etaSeconds = rsp.expectedTravelTime
                self.remainingMeters = rsp.distance
            }
        }
    }
}



// ===================== Speech (queued) =====================
final class Speaker: NSObject, AVSpeechSynthesizerDelegate {
    private let av = AVSpeechSynthesizer()
    private var queue: [String] = []
    var onAllDone: (() -> Void)?

    override init() {
        super.init()
        av.delegate = self
    }

    func sayQueued(_ s: String) {
        if av.isSpeaking || !queue.isEmpty {
            if queue.last != s { queue.append(s) }
            kickIfNeeded()   // ensure start if not actually speaking
            return
        }
        speak(s)
    }

    private func speak(_ s: String) {
        let u = AVSpeechUtterance(string: s)
        u.rate = 0.48; u.pitchMultiplier = 1.0; u.volume = 1.0
        av.speak(u)
    }

    func kickIfNeeded() {
        // If we think we’re queued but nothing is speaking, start it.
        if !av.isSpeaking, let first = queue.first {
            queue.removeFirst()
            speak(first)
        }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        if !queue.isEmpty {
            speak(queue.removeFirst())
        } else {
            onAllDone?()
        }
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

    // NEW: HUD fields
    @Published var nextStepText: String = "—"
    @Published var etaText: String = "—"
    
    // NEW: ACTIVE_WARNING config (adjustable in HUD menu)
    @Published var activeWarningDelaySeconds: Double = 3.0      // how long to wait before warning
    @Published var activeWarningCooldownSeconds: Double = 60.0  // how long before we can warn again


    // Distance/indicator to trigger point
    @Published var isNearStreet: Bool = false
    @Published var meredithDistanceFeet: Double? = nil

    let nav = NavManager()
    let cam = CameraManager()
    let speaker = Speaker()
    let geoVM = GeoLabelViewModel()
    let wake = SpeechWakeService()

    // Runtime state for ACTIVE_WARNING
    private var activeWarningDelayStartTS: CFAbsoluteTime? = nil
    private var lastActiveWarningSpokenTS: CFAbsoluteTime = 0
    
    func resetActiveWarningCooldown() {
        // User hit RESET in the UI: clear cooldown and restart delay logic
        lastActiveWarningSpokenTS = 0
        activeWarningDelayStartTS = nil
    }
    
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
    
    private let labelRules: [(pattern: String, mphMax: Double, message: String)] = [
        // tweak patterns / thresholds / messages to taste
        ("NO_PARKING",   5, "I can see you are parking, this is a no parking zone!"),
    ]

    private var lastGeoAnnouncedKey: String?
    private var lastGeoAnnounceTS: CFAbsoluteTime = 0
    private let geoCooldown: CFTimeInterval = 5.0 // seconds
    // MARK: No-tag slow fallback config/state
    private let noTagSpeedMaxMPH: Double = 5.0
    private let noTagLingerSeconds: CFTimeInterval = 3.0    // require a brief dwell
    private let noTagCooldown: CFTimeInterval = 10.0        // don't spam

    private var noTagSlowStartTS: CFAbsoluteTime?
    private var lastNoTagAnnounceTS: CFAbsoluteTime = 0
    private let noTagMessage = "I don't see any signage here. If you're parking, double-check curb markings or meters."

    

    init() {
        nav.$route
            .receive(on: RunLoop.main)
            .sink { [weak self] r in self?.route = r }
            .store(in: &cancellables)

        // Keep the map following + rotating with the user's movement/route
        nav.$userLocation
            .compactMap { $0 }
            .removeDuplicates(by: { a, b in
                abs(a.coordinate.latitude  - b.coordinate.latitude)  < 1e-5 &&
                abs(a.coordinate.longitude - b.coordinate.longitude) < 1e-5
            })
            .receive(on: RunLoop.main)
            .sink { [weak self] loc in
                guard let self else { return }
                let c = loc.coordinate
                let heading = self.nav.suggestedHeading(for: loc)
                var cam = MapCamera(centerCoordinate: c, distance: 800)
                cam.heading = heading
                cam.pitch = 45
                withAnimation(.easeInOut(duration: 0.25)) {
                    self.mapCamera = .camera(cam)
                }
            }
            .store(in: &cancellables)

        // NEW: update "next step" text as you progress
        nav.$userLocation
            .compactMap { [weak nav] _ in nav?.currentStepInfo() }
            .receive(on: RunLoop.main)
            .sink { [weak self] info in
                guard let self else { return }
                let instr = info.step.instructions.trimmingCharacters(in: .whitespacesAndNewlines)
                let distStr = self.fmtDistance(info.step.distance)
                self.nextStepText = instr.isEmpty ? "Continue • \(distStr)" : "\(instr) • \(distStr)"
            }
            .store(in: &cancellables)

        // NEW: format ETA display when NavManager publishes updates
        Publishers.CombineLatest(nav.$etaSeconds, nav.$remainingMeters)
            .receive(on: RunLoop.main)
            .sink { [weak self] eta, dist in
                guard let self else { return }
                if let eta = eta, let d = dist {
                    let etaStr = self.fmtETA(eta)
                    let arrival = Date().addingTimeInterval(eta)
                    let timeStr = DateFormatter.localizedString(from: arrival, dateStyle: .none, timeStyle: .short)
                    self.etaText = "ETA \(etaStr) • \(self.fmtDistance(d)) • \(timeStr)"
                } else {
                    self.etaText = "ETA —"
                }
            }
            .store(in: &cancellables)
        Publishers.CombineLatest(
            geoVM.$activeLabels.removeDuplicates(),
            nav.$userLocation.compactMap { $0 }
        )
        .receive(on: RunLoop.main)
        .sink { [weak self] labels, here in
            guard let self else { return }
            self.handleActiveWarning(labels: labels, here: here)
            if !labels.isEmpty {
                self.handleGeo(labels: labels, here: here)           // existing behavior
                 // NEW behavior
            } else {
                self.handleNoTagSlowdown(here: here)
            }
        }
        .store(in: &cancellables)

        wake.$lastQuestion
            .dropFirst()
            .receive(on: RunLoop.main)
            .sink { [weak self] q in
                guard let self = self else { return }
                let qTrim = q.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !qTrim.isEmpty else { return }

                let reply = self.answer(question: qTrim,
                                        labels: self.geoVM.activeLabels,
                                        here: self.nav.userLocation)

                guard !reply.isEmpty else { return }

                // 1) Stop hotword and free the mic
                self.wake.stop()

                // 2) Flip the session to playback for TTS
                AudioRoute.toPlayback()

                // 3) Speak (and “kick” in case we hit the rare queue race)
                self.speaker.sayQueued(reply)
                self.speaker.kickIfNeeded()
            }
            .store(in: &cancellables)

        // When TTS finishes completely, re-arm wake listening (record session)
        speaker.onAllDone = { [weak self] in
            guard let self = self else { return }
            AudioRoute.toRecord()
            self.wake.start()
        }


    }
    private func answer(question q: String, labels: [String], here: CLLocation?) -> String {
        print("answer called")
        print(q)
            let s = q.lowercased()
            let mph = here.map { max($0.speed, 0) * 2.23693629 } ?? 0
            func has(_ pat: String) -> Bool { labels.contains { $0.localizedCaseInsensitiveContains(pat) } }

            // simple intents
      
            if has("NO_PARKING") { return "No, this is a no-parking zone." }
            if has("2HR_PARKING") { return "Yes, you may park here for 2 hours." }
            if labels.isEmpty { return "I’m not seeing a posted rule here. If you’re about to park, check curb markings or meters." }
            return "The sign reads: \(labels.joined(separator: ", ").replacingOccurrences(of: "_", with: " "))."
        
        }
    private func handleNoTagSlowdown(here: CLLocation) {
//        // CoreLocation speed is m/s; can be negative when invalid.
//        let speedMPH = max(here.speed, 0) * 2.23693629
//        let now = CFAbsoluteTimeGetCurrent()
//
//        if speedMPH <= noTagSpeedMaxMPH {
//            if noTagSlowStartTS == nil { noTagSlowStartTS = now }
//            let lingered = (now - (noTagSlowStartTS ?? now)) >= noTagLingerSeconds
//            let cooled   = (now - lastNoTagAnnounceTS) >= noTagCooldown
//            if lingered && cooled {
//                speaker.sayQueued(noTagMessage)
//                lastNoTagAnnounceTS = now
//            }
//        } else {
//            // Moving again: reset the dwell
//            noTagSlowStartTS = nil
//        }
    }

    private func handleGeo(labels: [String], here: CLLocation) {
        guard !labels.isEmpty else { return }

        let speedMS  = max(here.speed, 0)              // CoreLocation speed in m/s (can be -1)
        let speedMPH = speedMS * 2.23693629

        // Find first rule whose pattern appears in any active label
        if let rule = labelRules.first(where: { pat, _, _ in
            labels.contains { $0.localizedCaseInsensitiveContains(pat) }
        }) {
            let (_, mphMax, message) = rule
            guard speedMPH <= mphMax else { return }

            // De-dupe: only announce if labels changed or cooldown passed
            let key = labels.sorted().joined(separator: "|")
            let now = CFAbsoluteTimeGetCurrent()
            guard lastGeoAnnouncedKey != key || (now - lastGeoAnnounceTS) > geoCooldown else { return }

            speaker.sayQueued(message)
            lastGeoAnnouncedKey = key
            lastGeoAnnounceTS = now
        }
    }
    
    private func handleActiveWarning(labels: [String], here: CLLocation) {
        // Assumption: GeoLabelViewModel includes "ACTIVE_WARNING" in activeLabels
        // only when you are spatially "within" that tag (e.g. ~5 m).
        // If your activation radius is different, tweak that in GeoLabelViewModel.
        let now = CFAbsoluteTimeGetCurrent()
        let hasActiveWarning = labels.contains {
            $0.localizedCaseInsensitiveContains("ACTIVE_WARNING")
        }
//        let hasActiveWarning = true

        // If we're not inside the ACTIVE_WARNING region, forget any pending delay
        guard hasActiveWarning else {
            activeWarningDelayStartTS = nil
            return
        }
        

        // Respect cooldown: if we spoke recently, do nothing
        let cooldown = max(activeWarningCooldownSeconds, 0)
        if cooldown > 0, now - lastActiveWarningSpokenTS < cooldown {
            return
        }

        // Start timing the delay the first time we see ACTIVE_WARNING
        if activeWarningDelayStartTS == nil {
            activeWarningDelayStartTS = now
            return
        }

        // Check if delay has elapsed
        let delay = max(activeWarningDelaySeconds, 0)
        let elapsed = now - (activeWarningDelayStartTS ?? now)

        if delay <= 0 || elapsed >= delay {
            // Fire the warning
            self.wake.stop()
            AudioRoute.toPlayback()
            speaker.sayQueued(
                "It seems you are trying to park, please remember this is a no-parking zone."
            )
            self.speaker.kickIfNeeded()

            // Record cooldown and reset delay so the next warning requires a fresh dwell
            lastActiveWarningSpokenTS = now
            activeWarningDelayStartTS = nil
            speaker.onAllDone = { [weak self] in
                guard let self = self else { return }
                AudioRoute.toRecord()
                self.wake.start()
            }
        }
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
        geoVM.start()
        wake.start()
    }

    func stop() {
        cam.stop()
        stopTimerOnly()
        latestOverlayFrame = nil
        didAnnounceNearMeredith = false
        isNearStreet = false
        meredithDistanceFeet = nil
        wake.stop()
        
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
        @inline(__always) func twoPrefixedLast2(_ x: Double) -> String {
            let n = Int(x.rounded())
            return String(format: "2%02d", n % 100)
        }

        let tTotal0 = now()
        let inputSize = InferenceUtils.requiredInputSize(from: ml) ?? CGSize(width: 640, height: 640)
        
        if let here = nav.userLocation {
            // Make sure handleGeo is thread-safe; it calls speaker.sayQueued on main.
            handleGeo(labels: geoVM.activeLabels, here: here)
        }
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
        _ = now() - tPre0 // keep for future breakdowns if needed

        // --- inference ---
        let tInf0 = now()
        let out: MLFeatureProvider
        do { out = try ml.prediction(from: provider) } catch { return }
        _ = now() - tInf0
//
//        // --- postproc (masks + parabola) ---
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
        _ = now() - tPost0
        let tTotal = now() - tTotal0
//        let nearbyLabels = geoVM.activeLabels   // [] when none / no heading match yet
//        let has = { (needle: String) in
//            nearbyLabels.contains { $0.localizedCaseInsensitiveContains(needle) }
//        }
//        if has("2HR_PARKING_7AM_6PM"){
//           
//        }
//        else {
//            
//        }
        
        
        


        // --- UI + proximity-based lane announcement (trigger point) ---
//        DispatchQueue.main.async { [weak self] in
//            guard let self else { return }
//            if let v = vis { self.latestOverlayFrame = v }
//            self.timingReport = "Inference: \(twoPrefixedLast2(ms(tTotal))) ms"
//
//            if let here = self.nav.userLocation {
//                let dMeters = here.distance(from: CLLocation(latitude: self.meredithCoord.latitude,
//                                                             longitude: self.meredithCoord.longitude))
//                let feet = dMeters * 3.28084
//                self.meredithDistanceFeet = feet
//
//                // Trigger radius (you set 2000 ft here)
//                let within = feet <= 800.0
//                self.isNearStreet = within
//
//                if within && !self.didAnnounceNearMeredith {
//                    let msg = "You are in an exit only lane. Merge left to continue straight."
//                    self.speaker.sayQueued(msg)
//                    self.didAnnounceNearMeredith = true
//                } else if dMeters > 1200.0 { // reset later
//                    self.didAnnounceNearMeredith = false
//                }
//            } else {
//                self.isNearStreet = false
//                self.meredithDistanceFeet = nil
//            }
//        }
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

    // MARK: - Formatting helpers (ETA / distance)

    private func fmtDistance(_ meters: CLLocationDistance) -> String {
        if meters >= 1609 { return String(format: "%.1f mi", meters / 1609.344) }
        return String(format: "%.0f ft", meters * 3.28084)
    }

    private func fmtETA(_ seconds: TimeInterval) -> String {
        let mins = Int((seconds / 60.0).rounded())
        if mins < 60 { return "\(mins) min" }
        return String(format: "%d hr %d min", mins / 60, mins % 60)
    }
}


// ===================== Map overlay =====================
struct RouteOverlay: MapContent {
    let route: MKRoute
    var body: some MapContent {
        MapPolyline(route.polyline).stroke(.blue, lineWidth: 6)
    }
}

// ===================== Landscape UI: full-screen map + overlays =====================
struct ContentView: View {
    @StateObject private var vm = AppVM()
    @Environment(\.scenePhase) private var scenePhase
    
    @State private var showHUDMenu: Bool = false

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .topLeading) {
                // FULL-SCREEN MAP
                Map(position: $vm.mapCamera, interactionModes: [.pan, .zoom, .rotate]) {
                    if let r = vm.route { RouteOverlay(route: r) }
                    UserAnnotation()
                }
                .ignoresSafeArea()

                // TOP-RIGHT: CAMERA PREVIEW (with optional ML overlay if available)
                VStack {
                    HStack {
                        Spacer()
                        ZStack {
                            CameraPreview(session: vm.cam.session)
                                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))

                            if let img = vm.latestOverlayFrame {
                                Image(uiImage: img)
                                    .resizable()
                                    .scaledToFill()
                                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                                    .opacity(0.9)
                            }
                        }
                        // Smaller than before
                        .frame(
                            width: min(geo.size.width * 0.28, 220),
                            height: min(geo.size.width * 0.28, 220) * 0.62
                        )
                        .overlay(RoundedRectangle(cornerRadius: 14).stroke(.white.opacity(0.15), lineWidth: 1))
                        .shadow(color: .black.opacity(0.45), radius: 18, x: 0, y: 8)
                        .padding(.top, 16)
                        .padding(.trailing, 16)
                    }
                    Spacer()
                }

                // BOTTOM-RIGHT: HUD + tappable settings menu
                VStack {
                    Spacer()
                    HStack {
                        Spacer()
                        VStack(alignment: .trailing, spacing: 8) {

                            // Menu that pops up above the HUD
                            if showHUDMenu {
                                HUDSettingsMenu(
                                    delaySeconds: $vm.activeWarningDelaySeconds,
                                    cooldownSeconds: $vm.activeWarningCooldownSeconds,
                                    onResetCooldown: {
                                        vm.resetActiveWarningCooldown()
                                    },
                                    onClose: {
                                        withAnimation(.spring(response: 0.3, dampingFraction: 0.8)) {
                                            showHUDMenu = false
                                        }
                                    }
                                )
                                .transition(
                                    .move(edge: .trailing)
                                    .combined(with: .opacity)
                                )
                            }


                            // The HUD itself (tap to toggle the menu)
                            HUDOverlay(statusText: "Listening",
                                       inferenceText: vm.timingReport,
                                       etaText: vm.etaText,
                                       nextStep: vm.nextStepText)
                                .contentShape(Rectangle()) // makes the whole card tappable
                                .onTapGesture {
                                    withAnimation(.spring(response: 0.3, dampingFraction: 0.8)) {
                                        showHUDMenu.toggle()
                                    }
                                }
                        }
                        .padding(.trailing, 16)
                        .padding(.bottom, 16)
                    }
                }

            }
        }
        .onAppear {
            AudioSession.configurePlaybackIfNeeded()
            vm.start() // auto-start everything
        }
        .onChange(of: scenePhase) { _, newPhase in
            vm.setActive(newPhase == .active)
        }
    }
}

// ===================== HUD Overlay (status + ETA + next step + inference) =====================
// ===================== HUD Overlay (compact) =====================
struct HUDOverlay: View {
    let statusText: String
    let inferenceText: String
    let etaText: String
    let nextStep: String

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            // Status
            HStack(spacing: 6) {
                Circle().fill(.green).frame(width: 8, height: 8)
                Text(statusText).font(.subheadline) // was .headline
            }
            // ETA
            HStack(spacing: 6) {
                Image(systemName: "clock")
                Text(etaText)
                    .font(.caption.weight(.semibold)) // was .footnote
                    .lineLimit(1)
                    .minimumScaleFactor(0.9)
            }
            // Next step
            HStack(spacing: 6) {
                Image(systemName: "arrow.turn.down.right")
                Text(nextStep)
                    .font(.caption) // was .footnote
                    .lineLimit(2)
                    .minimumScaleFactor(0.9)
            }
            // Inference
            HStack(spacing: 6) {
                Image(systemName: "cpu")
                Text(inferenceText)
                    .font(.caption.monospaced()) // was .footnote
                    .fontWeight(.semibold)
                    .lineLimit(1)
                    .minimumScaleFactor(0.9)
            }
        }
        .padding(.vertical, 8)    // was 10
        .padding(.horizontal, 10) // was 14
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous)) // was 14
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(.white.opacity(0.08), lineWidth: 1))
        .shadow(color: .black.opacity(0.28), radius: 12, x: 0, y: 6) // was heavier
    }
}
// ===================== HUD Settings Menu (pops up when HUD tapped) =====================
struct HUDSettingsMenu: View {
    @Binding var delaySeconds: Double
    @Binding var cooldownSeconds: Double
    var onResetCooldown: () -> Void
    var onClose: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("HUD Settings")
                    .font(.headline)
                Spacer()
                Button(action: onClose) {
                    Image(systemName: "xmark.circle.fill")
                        .imageScale(.medium)
                }
                .buttonStyle(.plain)
            }

            Divider().opacity(0.3)

            VStack(alignment: .leading, spacing: 12) {

                // Delay slider
                VStack(alignment: .leading, spacing: 4) {
                    Text("Active warning delay")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    HStack {
                        Slider(value: $delaySeconds, in: 0...10, step: 1)
                        Text("\(Int(delaySeconds)) s")
                            .font(.caption.monospaced())
                            .frame(width: 40, alignment: .trailing)
                    }
                }

                // Cooldown slider
                VStack(alignment: .leading, spacing: 4) {
                    Text("Active warning cooldown")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    HStack {
                        Slider(value: $cooldownSeconds, in: 0...180, step: 5)
                        Text("\(Int(cooldownSeconds)) s")
                            .font(.caption.monospaced())
                            .frame(width: 48, alignment: .trailing)
                    }
                }

                // RESET button
                Button {
                    onResetCooldown()
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "arrow.counterclockwise")
                        Text("Reset cooldown")
                    }
                    .font(.caption.bold())
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(
                        Capsule()
                            .fill(Color.white.opacity(0.10))
                    )
                }
                .buttonStyle(.plain)
                .padding(.top, 4)
            }
        }
        .padding(12)
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(.ultraThinMaterial)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(.white.opacity(0.12), lineWidth: 1)
        )
        .shadow(color: .black.opacity(0.35), radius: 16, x: 0, y: 8)
        .frame(maxWidth: 280)
    }
}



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
