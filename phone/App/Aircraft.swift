import UIKit

/// What the rest of the app needs from a drone. Everything is called on the main thread and answers
/// there. A completion gives nil when it worked and the reason when it did not.
@MainActor
protocol Aircraft: AnyObject {
    typealias Done = (String?) -> Void

    var isPretend: Bool { get }
    var state: AircraftState { get }
    /// The live picture, nil when there is none.
    var picture: UIView? { get }

    /// Called when `state` has changed in a way that cannot wait for the next tick.
    var onChange: (() -> Void)? { get set }
    /// A grey JPEG and the time when the frame came out of the decoder.
    var onVideo: ((Data, TimeInterval) -> Void)? { get set }
    /// Virtual stick mode no longer accepts velocities.
    var onControlLost: (() -> Void)? { get set }

    func start()
    /// Called 25 times a second.
    func tick(at now: TimeInterval)

    func setControl(_ on: Bool, done: @escaping Done)
    /// Whether virtual stick mode is on, nil when the aircraft does not say.
    func readControl(done: @escaping (Bool?) -> Void)
    /// False while the aircraft would ignore velocities although virtual stick mode is on.
    var takesVelocities: Bool { get }
    /// Takes nothing but what `Guard` has made.
    func send(_ velocity: SafeVelocity)

    func startTakeoff(done: @escaping Done)
    func cancelTakeoff()
    func startLanding(done: @escaping Done)
    func confirmLanding()
    func cancelLanding()
    /// Says no to the countdown after which the aircraft goes home because of its battery.
    func refuseToGoHome()
    /// The person says that the aircraft was switched off and on after its simulator had run.
    func restartWasDone()

    /// Settings of the aircraft that the app changes for the flight.
    func readSetting(_ setting: FlightSetting, done: @escaping (Int?) -> Void)
    func writeSetting(_ setting: FlightSetting, _ value: Int, done: @escaping (Bool) -> Void)

    /// Returns what the camera says about its settings.
    /// Hands over what the owner had chosen before it changes anything.
    func prepareCamera(before: (CameraChoice) -> Void) async throws -> [String: Any]
    /// Asks before each step whether it may go on, and throws `CancellationError` if not.
    func restoreCamera(_ choice: CameraChoice, while mayGoOn: () -> Bool) async throws
    /// Returns once the photo is on the card, with the name if the camera said one.
    func takePhoto() async throws -> String?
    /// Hands over each photo that arrives whole.
    func fetchPhotos(_ names: [String], each: @escaping (String, Data) async -> Bool) async throws -> Fetched
    func setRehearsal(_ on: Bool) async throws
}

/// A reason that a person can read.
struct Refusal: Error {
    let why: String
    /// Photos that did not arrive because of it.
    let missing: [String]?

    init(_ why: String, missing: [String]? = nil) {
        self.why = why
        self.missing = missing
    }
}

extension Error {
    var why: String {
        (self as? Refusal)?.why ?? localizedDescription
    }
}

/// The phone's monotonic clock.
enum Clock {
    static var now: TimeInterval { ProcessInfo.processInfo.systemUptime }
}
