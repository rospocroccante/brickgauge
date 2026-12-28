import UIKit

/// A drone that exists only in the phone: for the iOS Simulator, for tests, and for trying the Mac
/// program at a desk. It has no camera: in a rehearsal the Mac draws what the camera would see, or
/// `-view` gives it pictures.
@MainActor
final class PretendAircraft: Aircraft, PhotoCard {
    private static let lag = 0.4
    private static let hoverHeight = 1.2
    private static let takeoffTime = 3.0
    private static let landingSpeed = 0.4
    private static let confirmHeight = 0.3
    /// Percent a second with the motors on, about half an hour from full to empty.
    private static let drain = 100.0 / 1800
    /// A real aircraft hovers when velocities stop coming.
    private static let velocityAge = 0.5

    private enum Doing {
        case nothing, takingOff(since: TimeInterval), landing(confirmed: Bool)
    }

    let isPretend = true
    let picture: UIView? = nil
    private(set) var state = AircraftState()
    var onChange: (() -> Void)?
    var onVideo: ((Data, TimeInterval) -> Void)?
    var onControlLost: (() -> Void)?

    private var doing = Doing.nothing
    private var control = false
    private var asked = SafeVelocity.zero
    private var askedAt: TimeInterval = 0
    /// Forward, right, up in m/s and clockwise in degrees a second, as flown.
    private var flown = [0.0, 0.0, 0.0, 0.0]
    private var place = [0.0, 0.0, 0.0]
    private var charge = 90.0
    private var now: TimeInterval = 0
    private var photos = 0
    private let folder: String?
    private var view: PretendView?
    private let greyVideo = GreyVideo()
    private var nextFrame: TimeInterval = 0
    private var card: [CardFile] = []
    private(set) var lastPhoto: TimeInterval?
    /// JPEG plus RAW and 16:9, in the SDK's numbers.
    private(set) var choice = CameraChoice(format: 2, ratio: 1)
    private var settings: [FlightSetting: Int] = [.smartReturnHome: 1, .lostRemote: 2]

    /// `view` is a folder with the pictures that the camera sees, see `PretendView`.
    init(view folder: String? = nil) {
        self.folder = folder
    }

    func start() {
        greyVideo.deliver = { [weak self] jpeg, time in self?.onVideo?(jpeg, time) }
        do {
            view = try folder.map(PretendView.init)
        } catch {
            state.problem = error.why
        }
        state.connected = true
        state.model = "pretend aircraft"
        state.photosLeft = 1200
        state.sticks = [0, 0, 0, 0]
        state.modeSwitch = 1
        state.satellites = 14
        state.gps = 4
        state.vision = true
        state.rehearsal = true
        publish()
    }

    func tick(at time: TimeInterval) {
        guard state.connected else { return }
        if now == 0 || time < now { now = time }
        while now < time {
            let step = min(time - now, 0.05)
            now += step
            advance(by: step)
        }
        film(at: time)
        state.heard = time
        state.sticksHeard = time
        state.batteryHeard = time
        publish()
    }

    /// Ten frames a second, on the way that the frames of the real camera take.
    private func film(at now: TimeInterval) {
        guard let view, now >= nextFrame, greyVideo.wants(at: now) else { return }
        nextFrame = max(nextFrame, now - 0.1) + 0.1
        greyVideo.compress(view.live, at: now)
    }

    // MARK: Flying

    private func advance(by step: TimeInterval) {
        if state.motors { charge = max(0, charge - PretendAircraft.drain * step) }

        switch doing {
        case let .takingOff(since):
            let part = min((now - since) / PretendAircraft.takeoffTime, 1)
            let height = PretendAircraft.hoverHeight * part
            flown[2] = part < 1 ? (height - place[2]) / step : 0
            place[2] = height
            state.flying = height > 0.1
            if part == 1 { doing = .nothing }
            return
        case let .landing(confirmed):
            state.asksToConfirmLanding = !confirmed && place[2] <= PretendAircraft.confirmHeight
            let speed = state.asksToConfirmLanding ? 0 : PretendAircraft.landingSpeed
            flown = [0, 0, -speed, 0]
            place[2] = max(0, place[2] - speed * step)
            if place[2] == 0 { touchDown() }
            return
        case .nothing: break
        }

        guard state.flying else { return }
        let fresh = control && now - askedAt <= PretendAircraft.velocityAge
        let goal = fresh ? [asked.forward, asked.right, asked.up, asked.turn] : [0, 0, 0, 0]
        let share = 1 - exp(-step / PretendAircraft.lag)
        for axis in 0..<4 { flown[axis] += (goal[axis] - flown[axis]) * share }

        let heading = state.heading * .pi / 180
        place[0] += (flown[0] * cos(heading) - flown[1] * sin(heading)) * step
        place[1] += (flown[0] * sin(heading) + flown[1] * cos(heading)) * step
        place[2] += flown[2] * step
        state.heading = (state.heading + flown[3] * step + 360).truncatingRemainder(dividingBy: 360)
        if place[2] <= 0 {
            place[2] = 0
            touchDown()
        }
    }

    private func touchDown() {
        flown = [0, 0, 0, 0]
        doing = .nothing
        state.flying = false
        state.motors = false
        state.asksToConfirmLanding = false
    }

    private func publish() {
        let heading = state.heading * .pi / 180
        state.height = place[2]
        state.place = place
        state.velocity = [
            flown[0] * cos(heading) - flown[1] * sin(heading),
            flown[0] * sin(heading) + flown[1] * cos(heading),
            flown[2],
        ]
        state.battery = Int(charge.rounded())
        state.batteryWarning = charge < 20
        state.takingOff = false
        state.landing = false
        switch doing {
        case .nothing: state.mode = control && state.flying ? "Joystick" : "P-GPS"
        case .takingOff:
            state.takingOff = true
            state.mode = "TakeOff"
        case .landing:
            state.landing = true
            state.mode = "Landing"
        }
    }

    func setControl(_ on: Bool, done: @escaping Done) {
        control = on
        asked = .zero
        later { done(nil) }
    }

    func send(_ velocity: SafeVelocity) {
        asked = velocity
        askedAt = now
    }

    func startTakeoff(done: @escaping Done) {
        guard !state.flying else { return later { done("Already flying") } }
        state.motors = true
        doing = .takingOff(since: now)
        later { done(nil) }
    }

    func cancelTakeoff() {
        guard case .takingOff = doing else { return }
        doing = .nothing
        if !state.flying { touchDown() }
    }

    func startLanding(done: @escaping Done) {
        guard state.flying else { return later { done("Not flying") } }
        doing = .landing(confirmed: false)
        later { done(nil) }
    }

    func confirmLanding() {
        if case .landing = doing { doing = .landing(confirmed: true) }
    }

    var takesVelocities: Bool { true }

    func readControl(done: @escaping (Bool?) -> Void) {
        let mode = control
        later { done(mode) }
    }

    func refuseToGoHome() {}
    func restartWasDone() {}

    func cancelLanding() {
        guard case .landing = doing else { return }
        doing = .nothing
        state.asksToConfirmLanding = false
    }

    // MARK: Settings and camera

    func readSetting(_ setting: FlightSetting, done: @escaping (Int?) -> Void) {
        let value = settings[setting]
        later { done(value) }
    }

    func writeSetting(_ setting: FlightSetting, _ value: Int, done: @escaping (Bool) -> Void) {
        settings[setting] = value
        later { done(true) }
    }

    func prepareCamera(before: (CameraChoice) -> Void) async throws -> [String: Any] {
        before(choice)
        choice = CameraChoice(format: 1, ratio: 0)
        try await Task.sleep(nanoseconds: 300_000_000)
        state.gimbal = 0
        return ["name": "Pretend camera", "mode": "single photo", "format": "JPEG", "ratio": "4:3", "zoom": 1.0]
    }

    func restoreCamera(_ choice: CameraChoice, while mayGoOn: () -> Bool) async throws {
        guard mayGoOn() else { throw CancellationError() }
        self.choice = choice
    }

    func takePhoto() async throws -> String? {
        guard let left = state.photosLeft, left > 0 else { throw Refusal("The card is full") }
        let moment = Date()
        state.cameraBusy = true
        defer { state.cameraBusy = false }
        try await Task.sleep(nanoseconds: 1_000_000_000)
        photos += 1
        state.photosLeft = left - 1
        let name = String(format: "DJI_%04d.JPG", photos)
        if let photo = view?.photo(takenAt: moment) {
            card.append(CardFile(name: name, size: Int64(photo.count), created: "") { photo })
            lastPhoto = Clock.now
        }
        return name
    }

    /// Without `-view` the names are made up and there are no pictures behind them.
    func fetchPhotos(
        _ names: [String], each: @escaping (String, Data) async -> Bool
    ) async throws -> Fetched {
        guard view != nil else { return Fetched(missing: names) }
        return try await CardReader(card: self).fetch(names, each: each)
    }

    func openCard() async throws {}
    func cardFiles(within limit: TimeInterval) async throws -> [CardFile] { card }
    func closeCard() async {}

    func setRehearsal(_ on: Bool) async throws {
        guard on else { throw Refusal("The pretend aircraft is always in a rehearsal") }
    }

    /// Answers on a later turn of the main queue, as the SDK does.
    private func later(_ work: @escaping @MainActor () -> Void) {
        Task { @MainActor in work() }
    }
}
