import Foundation
import AVFoundation
import CoreAudio
import CoreMedia
import os

/// Captures microphone audio as the 16 kHz mono Float32 samples Whisper
/// expects. The full buffer is returned on `stop`.
///
/// Capture uses `AVCaptureSession`, not `AVAudioEngine`. An engine always opens
/// the default *output* device next to the input. With a Bluetooth headset as
/// output and the built-in mic as input, that forces a combined device. The
/// engine then reports the old input format, fails to start, and macOS stops it
/// again and again, so no audio ever arrives. A capture session only reads the
/// input device and leaves the output alone. It also converts to the format we
/// ask for, so no converter of our own is needed.
final class AudioRecorder: NSObject {
    private static let log = Logger(subsystem: "com.looped.whisper", category: "audio")

    /// Whisper's required input format.
    static let targetSampleRate: Double = 16_000

    private var session: AVCaptureSession?
    private var output: AVCaptureAudioDataOutput?
    private let queue = DispatchQueue(label: "com.looped.whisper.capture")
    private var samples: [Float] = []
    private var rawBuffers = 0
    private var badFormatLogged = false
    private let lock = NSLock()
    private(set) var isRunning = false
    private var observers: [NSObjectProtocol] = []

    enum RecorderError: Error, LocalizedError {
        case noInputDevice
        case captureFailed(String)
        var errorDescription: String? {
            switch self {
            case .noInputDevice: return "No microphone found."
            case .captureFailed(let m): return "Audio capture failed: \(m)"
            }
        }
    }

    func start() throws {
        guard !isRunning else { return }
        lock.lock(); samples.removeAll(keepingCapacity: true); rawBuffers = 0; badFormatLogged = false; lock.unlock()
        try startSession()
        isRunning = true
        observeCaptureFailures()
    }

    /// Builds a fresh capture session on the chosen device and starts it. Shared by
    /// `start` and by the rebuild after the device disappears.
    private func startSession() throws {
        guard let device = captureDevice() else {
            Self.log.error("no input device")
            throw RecorderError.noInputDevice
        }

        let session = AVCaptureSession()
        let output = AVCaptureAudioDataOutput()
        output.audioSettings = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: AudioRecorder.targetSampleRate,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsNonInterleaved: false,
            AVLinearPCMIsBigEndianKey: false
        ]

        do {
            let input = try AVCaptureDeviceInput(device: device)
            guard session.canAddInput(input), session.canAddOutput(output) else {
                throw RecorderError.captureFailed("cannot use \(device.localizedName)")
            }
            session.addInput(input)
            session.addOutput(output)
        } catch let error as RecorderError {
            Self.log.error("session setup failed: \(error.localizedDescription, privacy: .public)")
            throw error
        } catch {
            Self.log.error("session setup failed: \(error.localizedDescription, privacy: .public)")
            throw RecorderError.captureFailed(error.localizedDescription)
        }

        lock.lock(); self.output = output; lock.unlock()
        output.setSampleBufferDelegate(self, queue: queue)
        session.startRunning()
        guard session.isRunning else {
            output.setSampleBufferDelegate(nil, queue: nil)
            lock.lock(); self.output = nil; lock.unlock()
            Self.log.error("session did not start on \(device.localizedName, privacy: .public)")
            throw RecorderError.captureFailed("could not start \(device.localizedName)")
        }
        self.session = session
        Self.log.notice("capture started on \(device.localizedName, privacy: .public)")
    }

    private func stopSession() {
        lock.lock(); let output = self.output; self.output = nil; lock.unlock()
        output?.setSampleBufferDelegate(nil, queue: nil)
        session?.stopRunning()
        session = nil
    }

    /// An explicit choice is honoured. Left on "System Default", a Bluetooth
    /// headset is passed over for the built-in mic: opening its microphone
    /// drops the headset into call quality for whatever is playing.
    private func captureDevice() -> AVCaptureDevice? {
        let uid = UserDefaults.standard.string(forKey: PrefKey.inputDeviceUID) ?? ""
        if AudioInputDevices.deviceID(forUID: uid) != nil, let device = AVCaptureDevice(uniqueID: uid) {
            return device
        }
        if let builtIn = AudioInputDevices.builtInInsteadOfBluetoothDefault(),
           let builtInUID = AudioInputDevices.all().first(where: { $0.deviceID == builtIn })?.uid,
           let device = AVCaptureDevice(uniqueID: builtInUID) {
            return device
        }
        return AVCaptureDevice.default(for: .audio)
    }

    /// The device can disappear mid-recording (a USB mic is unplugged, a headset
    /// switches off). Rebuild the session on whatever device is available now and
    /// keep what was captured so far, instead of ending the dictation early.
    private func observeCaptureFailures() {
        guard observers.isEmpty else { return }
        let center = NotificationCenter.default
        let rebuild: (Notification) -> Void = { [weak self] note in
            guard let self, self.isRunning else { return }
            Self.log.notice("capture interrupted (\(note.name.rawValue, privacy: .public)): restarting")
            self.stopSession()
            do {
                try self.startSession()
            } catch {
                Self.log.error("couldn't resume capture: \(error.localizedDescription, privacy: .public)")
                NSLog("AudioRecorder: couldn't resume capture: \(error.localizedDescription)")
            }
        }
        observers = [
            center.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: nil,
                               queue: .main, using: rebuild),
            center.addObserver(forName: AVCaptureDevice.wasDisconnectedNotification, object: nil,
                               queue: .main, using: rebuild)
        ]
    }

    private func stopObservingCaptureFailures() {
        observers.forEach { NotificationCenter.default.removeObserver($0) }
        observers = []
    }

    /// Stops capture and returns the accumulated 16 kHz mono samples.
    @discardableResult
    func stop() -> [Float] {
        guard isRunning else { return [] }
        stopObservingCaptureFailures()
        stopSession()
        isRunning = false
        lock.lock(); let result = samples; let buffers = rawBuffers; samples.removeAll(); lock.unlock()
        let peak = result.reduce(Float(0)) { max($0, abs($1)) }
        Self.log.notice("stop buffers=\(buffers, privacy: .public) frames=\(result.count, privacy: .public) peak=\(peak, privacy: .public)")
        return result
    }

    /// How long capture carries on after the key lifts. People release the key
    /// as they finish the last word, not after it, and stopping on the instant
    /// cuts that word off.
    struct Tail {
        /// Always record at least this much more.
        var minimum: TimeInterval = 0.2
        /// Never more than this, however long the speaker carries on.
        var maximum: TimeInterval = 0.6
        /// Stop once the audio has been this quiet for this long.
        var quiet: TimeInterval = 0.16
    }

    /// Stops like `stop`, after the tail: a short fixed stretch, extended while
    /// speech continues. Returns nil if the recording was stopped by something
    /// else (a cancel) while it waited.
    @MainActor
    func stopAfterTail(_ tail: Tail = Tail()) async -> [Float]? {
        guard isRunning else { return nil }
        let started = Date()
        while isRunning {
            let elapsed = Date().timeIntervalSince(started)
            if elapsed >= tail.maximum { break }
            if elapsed >= tail.minimum, AudioLevel.tailIsQuiet(snapshot(), window: tail.quiet) { break }
            try? await Task.sleep(for: .milliseconds(20))
        }
        guard isRunning else { return nil }
        return stop()
    }

    /// Current accumulated samples without stopping.
    func snapshot() -> [Float] {
        lock.lock(); defer { lock.unlock() }
        return samples
    }
}

extension AudioRecorder: AVCaptureAudioDataOutputSampleBufferDelegate {
    func captureOutput(_ captureOutput: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        // Ignore late buffers from a session that was already stopped or replaced.
        lock.lock(); let current = output; lock.unlock()
        guard captureOutput === current else { return }

        guard let format = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(format)?.pointee,
              let block = CMSampleBufferGetDataBuffer(sampleBuffer) else { return }

        // The settings above ask for exactly this. Anything else would be read wrongly.
        guard asbd.mSampleRate == AudioRecorder.targetSampleRate, asbd.mChannelsPerFrame == 1,
              asbd.mBitsPerChannel == 32, asbd.mFormatFlags & kAudioFormatFlagIsFloat != 0 else {
            lock.lock(); let first = !badFormatLogged; badFormatLogged = true; lock.unlock()
            if first {
                Self.log.error("unexpected format \(asbd.mSampleRate, privacy: .public)Hz/\(asbd.mChannelsPerFrame, privacy: .public)ch/\(asbd.mBitsPerChannel, privacy: .public)bit")
            }
            return
        }

        let count = CMBlockBufferGetDataLength(block) / MemoryLayout<Float>.size
        guard count > 0 else { return }
        var chunk = [Float](repeating: 0, count: count)
        let status = chunk.withUnsafeMutableBytes {
            CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: count * MemoryLayout<Float>.size,
                                       destination: $0.baseAddress!)
        }
        guard status == kCMBlockBufferNoErr else { return }

        lock.lock()
        rawBuffers += 1
        samples.append(contentsOf: chunk)
        lock.unlock()
    }
}
