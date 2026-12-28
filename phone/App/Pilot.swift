import Combine
import Foundation

/// Joins the aircraft, the link and the guard: 25 times a second it asks `Guard` what to do and does it.
@MainActor
final class Pilot: ObservableObject {
    static let period = 0.04
    private static let reportPeriod = 0.1
    /// `PhotoWatch` gives up before.
    private static let photoLimit = 14.0
    private static let prepareLimit = 30.0
    private static let landingRetry = 5.0
    private static let callOffLimit = 3.0
    private static let callOffRetry = 0.5
    /// How long the aircraft may ignore velocities in virtual stick mode before that counts as a refusal.
    private static let ignoredLimit = 1.0

    /// Changes ten times a second at most, for the screen.
    @Published private(set) var screen = Screen()
    /// The Mac wants to start a rehearsal and the person has to say that the propellers are off.
    @Published private(set) var asksAboutPropellers = false

    let aircraft: Aircraft
    private let link: Link
    private let settings: FlightSettings
    private let control: ControlSwitch
    private let clock: () -> TimeInterval
    private var rules: Guard
    private var timer: Timer?
    private var nextReport: TimeInterval = 0
    private var nextPutBack: TimeInterval = 0
    private let camera: CameraKeeper

    /// Orders wait here with the connection they came from.
    private struct Waiting {
        let id: Int
        let session: Int
    }

    private var current: Waiting?
    private var takeoff: Waiting?
    private var landings: [Waiting] = []
    /// A fetch, until it has left the card in peace. That can be a while after it was stopped.
    private var reading: Race<Fetched>?
    private var ignoredSince: TimeInterval?
    private var nextRefusalToGoHome: TimeInterval = 0
    /// Answers of the SDK count only for the request they belong to.
    private var takeoffRequest = 0
    private var landingRequest = 0
    private var landingAsked = false
    private var landingRefusal: String?
    private var nextLanding: TimeInterval = 0
    private var nextConfirmation: TimeInterval = 0
    /// The app has let go and the aircraft has not yet confirmed that virtual stick mode is off.
    private var givesBack = false
    /// A manoeuvre that the app called off: one lost request must not leave it running.
    private var calledOff: (manoeuvre: Guard.Manoeuvre, until: TimeInterval, next: TimeInterval)?
    private var lastCount: Int?
    private var isAwake = false
    /// Called with true when the app leaves the screen with something still to give back, and with
    /// false when that is done.
    var stayAwake: (Bool) -> Void = { _ in }
    /// A short sound for each second before the motors start.
    var beep: () -> Void = {}
    private var propellerAnswer: ((Bool) -> Void)?

    init(
        aircraft: Aircraft, link: Link, armsItself: Bool = false,
        store: UserDefaults = .standard, clock: @escaping () -> TimeInterval = { Clock.now }
    ) {
        self.aircraft = aircraft
        self.link = link
        self.clock = clock
        settings = FlightSettings(aircraft: aircraft, store: store)
        camera = CameraKeeper(aircraft: aircraft, store: store)
        control = ControlSwitch(aircraft: aircraft)
        rules = Guard(pretend: aircraft.isPretend, armsItself: armsItself)

        aircraft.onChange = { [weak self] in self?.react() }
        aircraft.onVideo = { [weak self] jpeg, time in self?.link.sendVideo(.video(jpeg, at: time)) }
        aircraft.onControlLost = { [weak self] in self?.controlLost() }
        link.onMessage = { [weak self] in self?.receive($0) }
        link.onStatus = { [weak self] _ in self?.linkChanged() }
    }

    func start(macAddress: MacAddress?) {
        aircraft.start()
        link.start(address: macAddress)
        let timer = Timer(timeInterval: Pilot.period, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
        // The common modes keep the timer going while a finger is on the screen.
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }

    // MARK: The person

    func holdBegan() { rules.holdBegan(at: clock()) }
    func holdEnded() { rules.holdEnded() }
    func byHandBegan(_ what: ByHand) { rules.byHandBegan(what, at: clock()) }
    func byHandEnded() { rules.byHandEnded() }

    func stop() {
        rules.stop()
        react()
    }

    func land() {
        _ = startLanding(answering: nil)
    }

    func foreground(_ inFront: Bool) {
        rules.foreground(inFront)
        react()
        isAwake = !inFront && !hasGivenBack
        stayAwake(isAwake)
    }

    private var hasGivenBack: Bool {
        !givesBack && calledOff == nil && !settings.hasSomethingToPutBack
    }

    /// Changing the Mac is for the ground only, with the drone fully in the person's hands.
    var mayPair: Bool {
        !rules.armed && !aircraft.state.flying && (control.isOff || !aircraft.state.connected)
    }

    func useMac(at address: MacAddress?) {
        link.start(address: address)
    }

    func propellersAreOff(_ off: Bool) {
        asksAboutPropellers = false
        let answer = propellerAnswer
        propellerAnswer = nil
        answer?(off)
    }

    // MARK: Every 40 milliseconds

    func tick() {
        let now = clock()
        aircraft.tick(at: now)
        look()
        if rules.confirmByHand(at: now) == .restart { aircraft.restartWasDone() }
        act(on: rules.tick(at: now), at: now, onTime: true)

        control.set(rules.armed && rules.manoeuvre != .landing, at: now)
        // DJI's take-off is left alone. Control that was refused on the ground is taken in the hover.
        if !rules.armed || rules.manoeuvre != .takeoff { control.tick(at: now) }
        stayHere(at: now)
        if !aircraft.state.connected { reading?.stop("The aircraft was disconnected") }
        continueLanding(at: now)
        continueLettingGo(at: now)
        count(at: now)
        if !rules.armed, now >= nextPutBack, aircraft.state.connected, settings.hasSomethingToPutBack {
            nextPutBack = now + 5
            settings.putBack()
        }
        camera.tick(at: now, armed: rules.armed, letGo: rules.letGoReason != nil, busy: current != nil || reading != nil,
                    macConnected: link.isConnected)
        if isAwake, hasGivenBack {
            isAwake = false
            stayAwake(false)
        }
        report(at: now)
    }

    private func look() {
        rules.update(aircraft.state)
        rules.settings(settings.readiness, unanswered: settings.unanswered)
        ignoredSince = control.isOn && !aircraft.takesVelocities ? ignoredSince ?? clock() : nil
        rules.control(isOn: hasControl, isOff: control.isOff, refusal: refusal)
    }

    /// Virtual stick mode is on, and the aircraft does what it is told.
    private var hasControl: Bool {
        guard control.isOn else { return false }
        return ignoredSince.map { clock() - $0 <= Pilot.ignoredLimit } ?? true
    }

    private var refusal: String? {
        control.isOn && !hasControl ? "it ignores velocities" : control.refusal
    }

    /// The setting is off for the flight. Should the aircraft count down to going home all the same,
    /// the app says no: the climb is dangerous under a roof. The Mac hears of the low battery and
    /// flies back. When the person flies, it is the person's decision.
    private func stayHere(at now: TimeInterval) {
        guard rules.armed, aircraft.state.homeCountdown == .running, now >= nextRefusalToGoHome else { return }
        nextRefusalToGoHome = now + 1
        aircraft.refuseToGoHome()
    }

    private func count(at now: TimeInterval) {
        let seconds = rules.countdown(at: now)
        if seconds != nil, seconds != lastCount { beep() }
        lastCount = seconds
    }

    /// Between two ticks, for what cannot wait. Velocities still go out with the tick only.
    private func react() {
        let now = clock()
        look()
        act(on: rules.tick(at: now), at: now, onTime: false)
    }

    private func act(on action: Guard.Action, at now: TimeInterval, onTime: Bool) {
        switch action {
        case .nothing: break
        case .takeControl:
            givesBack = false
            calledOff = nil
            control.set(true, at: now)
            settings.change()
        case let .send(velocity):
            if onTime, control.isOn { aircraft.send(aircraft.takesVelocities ? velocity : .zero) }
        case .takeOff: startMotors()
        case .takenOff: answerTakeoff(nil)
        case .land: beginLanding(at: now)
        case .landed:
            control.set(false, at: now)
            settings.putBack()
            answerLandings(nil)
        case let .letGo(stopping): letGo(stopping: stopping, at: now)
        }
    }

    private func letGo(stopping manoeuvre: Guard.Manoeuvre, at now: TimeInterval) {
        aircraft.send(.zero)
        givesBack = true
        control.set(false, at: now, force: true)
        callOff(manoeuvre, at: now)
        settings.putBack()
        let why = "Let go: \(rules.letGoReason ?? "")"
        answerTakeoff(why)
        answerLandings(why + (landingRefusal.map { ". The aircraft refused to land: \($0)" } ?? ""))
    }

    private func callOff(_ manoeuvre: Guard.Manoeuvre, at now: TimeInterval) {
        switch manoeuvre {
        case .takeoff: aircraft.cancelTakeoff()
        case .landing: aircraft.cancelLanding()
        case .none, .countdown, .settling: return
        }
        calledOff = (manoeuvre, now + Pilot.callOffLimit, now + Pilot.callOffRetry)
    }

    /// One lost packet must not leave the last velocity or a called off manoeuvre running.
    private func continueLettingGo(at now: TimeInterval) {
        if control.isOff { givesBack = false }
        if givesBack, !rules.armed { aircraft.send(.zero) }

        guard let (manoeuvre, until, next) = calledOff else { return }
        guard now <= until else { return calledOff = nil }
        // The state can lag behind, so this looks for the whole time.
        let goesOn = manoeuvre == .takeoff ? aircraft.state.takingOff : aircraft.state.landing
        guard goesOn, now >= next else { return }
        if manoeuvre == .takeoff { aircraft.cancelTakeoff() } else { aircraft.cancelLanding() }
        calledOff?.next = now + Pilot.callOffRetry
    }

    /// Control that ends without the app asking is never taken back in the air.
    private func controlLost() {
        // Zeros that fail after letting go say nothing new.
        if givesBack, aircraft.state.connected { return }
        control.lost()
        rules.update(aircraft.state)
        rules.controlEnded()
        react()
    }

    private func linkChanged() {
        rules.macConnected(link.isConnected, at: clock())
        if !link.isConnected {
            propellersAreOff(false)
            reading?.stop("The connection to the Mac was lost")
        }
    }

    private var notice: String? {
        let trouble = aircraft.state.connected ? control.trouble(at: clock()) : nil
        let refusal = rules.manoeuvre == .landing ? landingRefusal : nil
        let landing = refusal.map { "The aircraft refuses to land: \($0). The app asks again" }
        let byHand = rules.settingsAreByHand ? "Signal lost confirmed by hand" : nil
        let lines = [trouble, landing, settings.notice, byHand, camera.notice, aircraft.state.cameraNotice]
            .compactMap { $0 }
        return lines.isEmpty ? nil : lines.joined(separator: ". ")
    }

    /// The app lands the drone, or the aircraft does it by itself.
    private var isLanding: Bool {
        rules.manoeuvre == .landing || aircraft.state.landing && aircraft.state.flying
    }

    private func report(at now: TimeInterval) {
        guard now >= nextReport else { return }
        nextReport = max(nextReport + Pilot.reportPeriod, now)
        link.sendState(.state(
            aircraft.state, at: now, armed: rules.armed, control: hasControl || givesBack, landing: isLanding,
            letGo: rules.letGoReason, notice: notice))
        let new = Screen(
            aircraft: aircraft.state, pretend: aircraft.isPretend, mac: link.status, armed: rules.armed,
            landing: rules.manoeuvre == .landing, missing: rules.armed ? [] : rules.missing(at: now),
            letGo: rules.letGoReason, notice: notice, countdown: rules.countdown(at: now),
            offer: rules.offer(at: now))
        if new != screen { screen = new }
    }

    // MARK: Messages from the Mac

    private func receive(_ message: MacMessage) {
        switch message {
        case let .velocity(velocity): rules.ask(velocity, at: clock())
        case let .order(order): carryOut(order)
        }
    }

    private func carryOut(_ order: Order) {
        let waiting = Waiting(id: order.id, session: link.session)
        switch order.work {
        case .release:
            rules.release()
            react()
            return answer(waiting, nil)
        case .land:
            if !aircraft.state.flying, !aircraft.state.motors, takeoff == nil, rules.armed {
                rules.release()
                react()
                return answer(waiting, nil)
            }
            if let refusal = startLanding(answering: waiting) { answer(waiting, refusal) }
            return
        default: break
        }

        guard current == nil else { return answer(waiting, "Busy with the order before this one") }
        switch order.work {
        case .takeoff: startTakeoff(waiting)
        case .prepare:
            run(waiting) { [self] in
                await cameraIsFree()
                let ready = try await within(Pilot.prepareLimit, else: "The camera did not get ready in time") {
                    try await self.aircraft.prepareCamera { self.camera.remember($0, armed: self.rules.armed) }
                }
                return ["camera": ready]
            }
        case .photo:
            run(waiting) { [aircraft] in
                let name = try await within(Pilot.photoLimit, else: "No photo on the card after 10 seconds") {
                    try await aircraft.takePhoto()
                }
                return ["name": name ?? NSNull()]
            }
        case let .fetch(names): run(waiting) { try await self.fetch(names) }
        case let .rehearse(on): run(waiting) { try await self.rehearse(on) }
        case let .unknown(name): answer(waiting, "This app does not know how to do \"\(name)\"")
        case .land, .release: break
        }
    }

    private func run(_ waiting: Waiting, _ work: @escaping @MainActor () async throws -> [String: Any]) {
        current = waiting
        Task { @MainActor in
            do {
                answer(waiting, nil, adding: try await work())
            } catch {
                let missing = (error as? Refusal)?.missing
                answer(waiting, error.why, adding: missing.map { ["missing": $0] } ?? [:])
            }
            current = nil
        }
    }

    private func answer(_ waiting: Waiting, _ why: String?, adding extra: [String: Any] = [:]) {
        guard waiting.session == link.session else { return }
        link.send(.answer(waiting.id, why: why, adding: extra))
    }

    private func checkOnTheGround() throws {
        let state = aircraft.state
        guard state.connected else { throw Refusal("The aircraft is not connected") }
        guard !state.flying, !state.motors else { throw Refusal("Only on the ground with the motors off") }
    }

    /// A fetch that was stopped and the camera's old settings come first.
    private func cameraIsFree() async {
        await reading?.ended()
        await camera.finish()
    }

    private func fetch(_ names: [String]) async throws -> [String: Any] {
        try checkOnTheGround()
        await cameraIsFree()
        try checkOnTheGround()
        var left = names
        let race = Race<Fetched>()
        reading = race
        do {
            let fetched = try await race.run { [self] in
                defer { reading = nil }
                return try await aircraft.fetchPhotos(names) { [link] name, bytes in
                    guard !Task.isCancelled, let file = Message.file(named: name, bytes),
                          await link.sendFile(file) else { return false }
                    left.removeAll { $0 == name }
                    return true
                }
            }
            camera.photosWereFetched()
            if let why = fetched.why { throw Refusal(why) }
            return ["missing": fetched.missing]
        } catch {
            throw Refusal(error.why, missing: left)
        }
    }

    private func rehearse(_ on: Bool) async throws -> [String: Any] {
        try checkOnTheGround()
        if on, !aircraft.isPretend, !aircraft.state.rehearsal {
            let off = await withCheckedContinuation { done in
                propellerAnswer = { done.resume(returning: $0) }
                asksAboutPropellers = true
            }
            guard off else { throw Refusal("Nobody confirmed that the propellers are off") }
            try checkOnTheGround()
        }
        try await aircraft.setRehearsal(on)
        return [:]
    }

    // MARK: Take-off

    private func startTakeoff(_ waiting: Waiting) {
        look()
        if let refusal = rules.takeOff(at: clock()) { return answer(waiting, refusal) }
        current = waiting
        takeoff = waiting
    }

    /// The countdown is over.
    private func startMotors() {
        takeoffRequest += 1
        let request = takeoffRequest
        aircraft.startTakeoff { [weak self] refusal in
            guard let self, let refusal, request == self.takeoffRequest,
                  self.rules.manoeuvre == .takeoff else { return }
            // An error can also mean that the answer got lost; then the guard watches what happens.
            let state = self.aircraft.state
            guard !state.motors, !state.takingOff, !state.flying else { return }
            self.rules.takeoffRefused()
            self.answerTakeoff("The aircraft refused to take off: \(refusal)")
        }
    }

    private func answerTakeoff(_ why: String?) {
        guard let waiting = takeoff else { return }
        takeoff = nil
        current = nil
        answer(waiting, why)
    }

    // MARK: Landing

    private func startLanding(answering waiting: Waiting?) -> String? {
        let now = clock()
        if rules.manoeuvre != .landing {
            let takingOff = rules.manoeuvre == .takeoff
            if let refusal = rules.land(at: now) { return refusal }
            if takingOff { callOff(.takeoff, at: now) }
            beginLanding(at: now)
        }
        if let waiting { landings.append(waiting) }
        return nil
    }

    /// Virtual stick mode ends first: DJI's own landing and our velocities would disagree.
    private func beginLanding(at now: TimeInterval) {
        answerTakeoff("Landing instead")
        if control.isOn { aircraft.send(.zero) }
        control.set(false, at: now)
        landingAsked = false
        landingRefusal = nil
        nextLanding = now + 1
        nextConfirmation = now
    }

    /// Asks again until the landing has begun. `Guard` sets the limit for all of it.
    private func continueLanding(at now: TimeInterval) {
        guard rules.manoeuvre == .landing else { return }
        if !rules.landingHasBegun, aircraft.state.flying || aircraft.state.motors {
            if !control.isOff { aircraft.send(.zero) }
            if now >= nextLanding || (control.isOff && !landingAsked) { askToLand(at: now) }
        }
        if aircraft.state.asksToConfirmLanding, now >= nextConfirmation {
            nextConfirmation = now + 1
            aircraft.confirmLanding()
        }
    }

    private func askToLand(at now: TimeInterval) {
        landingAsked = true
        nextLanding = now + Pilot.landingRetry
        landingRequest += 1
        let request = landingRequest
        aircraft.startLanding { [weak self] refusal in
            guard let self, request == self.landingRequest, self.rules.manoeuvre == .landing else { return }
            self.landingRefusal = refusal
            if refusal != nil { self.nextLanding = self.clock() + 1 }
        }
    }

    private func answerLandings(_ why: String?) {
        let waiting = landings
        landings = []
        waiting.forEach { answer($0, why) }
    }
}
