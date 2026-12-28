import UIKit
@testable import Brickgauge

/// An aircraft that writes down what it is told and answers only when the test says so.
@MainActor
final class FakeAircraft: Aircraft {
    var isPretend = false
    var state = AircraftState()
    let picture: UIView? = nil
    var onChange: (() -> Void)?
    var onVideo: ((Data, TimeInterval) -> Void)?
    var onControlLost: (() -> Void)?

    private(set) var calls: [String] = []
    private(set) var sent: [SafeVelocity] = []
    var controlRefusal: String?
    var takeoffRefusal: String?
    var landingRefusal: String?
    /// Keeps the answers back, for the test to give them late.
    var answersLater = false
    private(set) var controlAnswers: [Done] = []
    private(set) var takeoffAnswers: [Done] = []
    private(set) var landingAnswers: [Done] = []
    var settings: [FlightSetting: Int] = [.smartReturnHome: 1, .lostRemote: 2]
    var canRead = true
    var canWrite = true
    var photo: () async throws -> String? = { "DJI_0007.JPG" }
    var files: [String: Data] = [:]
    static let forFlight = CameraChoice(format: 1, ratio: 0)
    var choice = CameraChoice(format: 2, ratio: 1)
    var cameraRefusal: String?
    private(set) var restores = 0
    var restoring: () async -> Void = {}
    /// What the camera does before it can hand over a photo.
    var readingTheCard: () async -> Void = {}

    func count(_ call: String) -> Int { calls.filter { $0 == call }.count }

    func forget() {
        calls = []
        sent = []
    }

    func start() {}
    func tick(at now: TimeInterval) {}

    func setControl(_ on: Bool, done: @escaping Done) {
        calls.append(on ? "control on" : "control off")
        if answersLater { controlAnswers.append(done) } else { done(controlRefusal) }
    }

    func send(_ velocity: SafeVelocity) {
        if calls.last != "send" { calls.append("send") }
        sent.append(velocity)
    }

    func startTakeoff(done: @escaping Done) {
        calls.append("take off")
        if answersLater { takeoffAnswers.append(done) } else { done(takeoffRefusal) }
    }

    func cancelTakeoff() { calls.append("cancel take-off") }

    func startLanding(done: @escaping Done) {
        calls.append("land")
        if answersLater { landingAnswers.append(done) } else { done(landingRefusal) }
    }

    func confirmLanding() { calls.append("confirm landing") }
    /// What the aircraft says about its mode, nil for nothing.
    var mode: Bool?
    var takesVelocities = true
    /// Set when the card gives no true list.
    var cardRefusal: String?

    func readControl(done: @escaping (Bool?) -> Void) { done(mode) }
    func refuseToGoHome() { calls.append("stay") }

    func restartWasDone() {
        calls.append("restart done")
        state.problem = nil
    }
    func cancelLanding() { calls.append("cancel landing") }

    /// Keeps the answers about the settings until the test calls them.
    var settingsAnswerLater = false
    private(set) var settingAnswers: [() -> Void] = []

    private func answer(_ setting: @escaping () -> Void) {
        if settingsAnswerLater { settingAnswers.append(setting) } else { setting() }
    }

    func answerSettings() {
        let answers = settingAnswers
        settingAnswers = []
        answers.forEach { $0() }
    }

    func readSetting(_ setting: FlightSetting, done: @escaping (Int?) -> Void) {
        answer { done(self.canRead ? self.settings[setting] : nil) }
    }

    func writeSetting(_ setting: FlightSetting, _ value: Int, done: @escaping (Bool) -> Void) {
        answer {
            if self.canWrite { self.settings[setting] = value }
            done(self.canWrite)
        }
    }

    func prepareCamera(before: (CameraChoice) -> Void) async throws -> [String: Any] {
        before(canRead ? choice : CameraChoice())
        choice = FakeAircraft.forFlight
        return ["name": "Fake"]
    }

    func restoreCamera(_ choice: CameraChoice, while mayGoOn: () -> Bool) async throws {
        restores += 1
        await restoring()
        guard mayGoOn() else { throw CancellationError() }
        if let cameraRefusal { throw Refusal(cameraRefusal) }
        self.choice = choice
    }

    func takePhoto() async throws -> String? { try await photo() }

    func fetchPhotos(
        _ names: [String], each: @escaping (String, Data) async -> Bool
    ) async throws -> Fetched {
        await readingTheCard()
        var missing: [String] = []
        for name in names {
            guard let bytes = files[name], await each(name, bytes) else {
                missing.append(name)
                continue
            }
        }
        return Fetched(missing: missing, why: cardRefusal)
    }

    func setRehearsal(_ on: Bool) async throws {
        calls.append(on ? "rehearse" : "stop rehearsing")
        state.rehearsal = on
    }
}
