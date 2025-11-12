
import Foundation
import AVFoundation
import Speech
import Combine

/// Always-on wake-word listener that:
/// 1) Listens continuously for "visor" (case-insensitive).
/// 2) Calls `onWake()` immediately when "visor" is detected (streaming start).
/// 3) Captures the rest of the utterance until brief silence, then publishes `lastQuestion`.
/// 4) Fully releases the mic/audio session on stop(), so camera/TTS can use it.
final class SpeechWakeService: NSObject, ObservableObject {

    enum State: String { case idle, listening, recordingQuestion }

    @Published private(set) var state: State = .idle
    @Published private(set) var lastPartial: String = ""
    @Published private(set) var lastQuestion: String = ""

    /// Called immediately when the wake word is detected (streaming).
    var onWake: (() -> Void)?

    // Config
    private let wakeWord = "visor"                 // case-insensitive
    private let silenceWindow: TimeInterval = 0.25  // seconds without changes → finalize

    // Speech
    private let audioEngine = AVAudioEngine()
    private var recognizer = SFSpeechRecognizer(locale: Locale(identifier: "en_US"))
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?

    // State for slicing & silence detection
    private var silenceTimer: Timer?
    private var fullTranscriptLower: String = ""
    private var lastQuestionSlice: String = ""
    private var lastChangeAt = Date.distantPast
    private var wakeFiredForThisUtterance = false

    // MARK: Permissions

    func requestPermissions(completion: @escaping (Bool) -> Void) {
        AVAudioSession.sharedInstance().requestRecordPermission { micGranted in
            guard micGranted else {
                DispatchQueue.main.async { completion(false) }
                return
            }
            SFSpeechRecognizer.requestAuthorization { auth in
                DispatchQueue.main.async { completion(auth == .authorized) }
            }
        }
    }

    // MARK: Public control

    /// Begin listening (no-op if already active).
    func start() {
        guard state == .idle else { return }
        requestPermissions { [weak self] ok in
            guard let self = self, ok else { return }
            self.beginSession()
        }
    }

    /// Stop recognition and release the audio session (important before camera/TTS).
    func stop() {
        invalidateSilenceTimer()
        request?.endAudio()

        if audioEngine.isRunning {
            audioEngine.stop()
            audioEngine.inputNode.removeTap(onBus: 0)
        }

        task?.cancel()
        task = nil
        request = nil

        // Release mic so other components can claim the session
        do {
            try AVAudioSession.sharedInstance().setActive(false, options: [.notifyOthersOnDeactivation])
        } catch { /* non-fatal */ }

        DispatchQueue.main.async {
            self.state = .idle
            self.lastPartial = ""
        }
    }

    // MARK: Internals

    private func beginSession() {
        // Configure audio session for recognition
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.record, mode: .measurement, options: [.duckOthers, .allowBluetooth])
            try session.setActive(true, options: [.notifyOthersOnDeactivation])
        } catch {
            print("SpeechWakeService audio session error:", error)
        }

        request = SFSpeechAudioBufferRecognitionRequest()
        request?.shouldReportPartialResults = true
        if #available(iOS 16.0, *) {
            request?.requiresOnDeviceRecognition = true
        }

        // Install tap
        let input = audioEngine.inputNode
        let format = input.outputFormat(forBus: 0)
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 2048, format: format) { [weak self] buffer, _ in
            self?.request?.append(buffer)
        }

        // Start engine
        do {
            audioEngine.prepare()
            try audioEngine.start()
        } catch {
            print("SpeechWakeService engine start error:", error)
        }

        // Reset state for new listening session
        state = .listening
        fullTranscriptLower = ""
        lastQuestionSlice = ""
        lastPartial = ""
        lastQuestion = ""
        wakeFiredForThisUtterance = false

        guard let request = request else { return }
        task = recognizer?.recognitionTask(with: request) { [weak self] result, error in
            guard let self = self else { return }


            guard let result = result else { return }

            let text = result.bestTranscription.formattedString
            self.fullTranscriptLower = text.lowercased()
            DispatchQueue.main.async { self.lastPartial = text }

            switch self.state {
            case .listening:
                // Detect wake word; on first hit, fire onWake() immediately
                if let range = self.fullTranscriptLower.range(of: self.wakeWord, options: .backwards) {
                    if !self.wakeFiredForThisUtterance {
                        self.wakeFiredForThisUtterance = true
                        DispatchQueue.main.async { self.onWake?() }
                    }
                    // Start slicing after the wake word
                    let afterWake = text[range.upperBound...].trimmingCharacters(in: .whitespaces)
                    self.state = .recordingQuestion
                    self.lastQuestionSlice = afterWake
                    self.lastChangeAt = Date()
                    self.scheduleSilenceTimer()
                }

            case .recordingQuestion:
                // Keep the slice after the last wake occurrence for stability
                if let range = self.fullTranscriptLower.range(of: self.wakeWord, options: .backwards) {
                    let afterWake = text[range.upperBound...].trimmingCharacters(in: .whitespaces)
                    if afterWake != self.lastQuestionSlice {
                        self.lastQuestionSlice = afterWake
                        self.lastChangeAt = Date()
                        self.scheduleSilenceTimer()
                    }
                }

            case .idle:
                break
            }

            // Final result from recognizer: finalize if we have a captured question
            if result.isFinal {
                if self.state == .recordingQuestion && !self.lastQuestionSlice.isEmpty {
                    self.finishWithQuestion(self.lastQuestionSlice)
                } else {
                    self.stop()
                }
            }
        }
    }

    // MARK: Silence handling

    private func scheduleSilenceTimer() {
        invalidateSilenceTimer()
        silenceTimer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
            guard let self = self else { return }
            if Date().timeIntervalSince(self.lastChangeAt) >= self.silenceWindow,
               self.state == .recordingQuestion,
               !self.lastQuestionSlice.isEmpty {
                self.finishWithQuestion(self.lastQuestionSlice)
            }
        }
        RunLoop.main.add(silenceTimer!, forMode: .common)
    }

    private func invalidateSilenceTimer() {
        silenceTimer?.invalidate()
        silenceTimer = nil
    }

    private func finishWithQuestion(_ q: String) {
        DispatchQueue.main.async { self.lastQuestion = q }
        stop() // Release mic; the app will restart listening after TTS finishes.
    }
}
