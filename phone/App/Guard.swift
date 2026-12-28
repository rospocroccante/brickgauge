import Foundation

/// A velocity that may go to the aircraft. Only this file can make one, so nothing in the app can
/// send a velocity that has not been through `Guard`.
struct SafeVelocity: Equatable {
    let forward: Double
    let right: Double
    let up: Double
    let turn: Double

    static let zero = SafeVelocity(.zero)

    fileprivate init(_ velocity: Velocity) {
        forward = velocity.forward
        right = velocity.right
        up = velocity.up
        turn = velocity.turn
    }
}

/// All the safety rules. It has no timers and no knowledge of the SDK: the time is passed in, and
/// `tick` says what has to be done now.
struct Guard {
    enum Action: Equatable {
        case nothing
        /// The person has armed: switch virtual stick mode on.
        case takeControl
        case send(SafeVelocity)
        /// The countdown is over: start the motors.
        case takeOff
        /// The take-off is over, the aircraft holds its position and follows velocities.
        case takenOff
        /// Start landing where the aircraft is.
        case land
        case landed
        /// Zero velocities and virtual stick mode off, both until the aircraft confirms, and stop the
        /// manoeuvre the app had started.
        case letGo(stopping: Manoeuvre)
    }

    /// What the person has said about the lost signal counts for one take-off.
    private enum SettingsByHand {
        case no, given, used
    }

    /// What goes on by itself. `Guard` sends no velocities meanwhile.
    enum Manoeuvre: Equatable {
        case none
        /// The seconds before the motors start.
        case countdown
        case takeoff
        /// Hovering after the take-off, until the aircraft holds its position and gives control.
        case settling
        case landing
    }

    /// Also for what the person confirms by hand.
    static let holdToArm = 1.0
    static let stickLimit = 50
    static let batteryToArm = 30
    static let batteryToLand = 15
    static let velocityAge = 0.3
    static let silenceLimit = 3.0
    static let lostMacLimit = 1.0
    static let levelLimit = 0.6
    /// Straight back, away from the wall, where the Mac may have to make up for a gust.
    static let backLimit = 1.0
    static let verticalLimit = 0.5
    static let turnLimit = 30.0
    static let ceiling = 10.0
    static let floor = 0.6
    static let stateAge = 1.0
    static let stateSilenceLimit = 3.0
    static let sticksLimit = 1.0
    static let batteryLimit = 10.0
    static let countdownTime = 3.0
    /// How long a take-off waits for the aircraft to take its settings before the countdown.
    static let settingsLimit = 7.0
    /// From the order, with the settings and the countdown in it. With `patience` after it this stays
    /// inside the 30 seconds that the Mac waits for the answer.
    static let takeoffLimit = 20.0
    /// How long a hovering aircraft may take to hold its position and to give control.
    static let patience = 5.0
    static let positionLimit = 1.0
    static let waitingLimit = 60.0
    static let landingLimit = 60.0
    static let landingEndLimit = 1.0
    /// A landing that replaces a take-off waits this long for motors that may still start.
    static let lateMotorsLimit = 3.0

    private(set) var armed = false
    /// Why the app last gave the drone back, nil since the last arming.
    private(set) var letGoReason: String?
    private(set) var manoeuvre = Manoeuvre.none

    private let pretend: Bool
    private let armsItself: Bool
    private var aircraft = AircraftState()
    private var foreground = true
    private var owesLetGo: Manoeuvre?

    private var holdSince: TimeInterval?
    private var mayArmItself = false
    private var switchWhenArmed: Int?
    private var rehearsalWhenArmed = false
    private var armedAt: TimeInterval = 0

    private var controlIsOn = false
    private var controlIsOff = false
    private var controlRefusal: String?
    private var positionLostSince: TimeInterval?

    private var macConnected = false
    private var macLostSince: TimeInterval?
    private var asked = Velocity.zero
    private var askedAt: TimeInterval?
    /// Silence of the Mac counts from here when no velocity has come later.
    private var silentSince: TimeInterval = 0

    private var settings = FlightSetting.Readiness.working("The settings are not known")
    private var settingsAreUnanswered = false
    private var settingsByHand = SettingsByHand.no
    private var held: (what: ByHand, since: TimeInterval)?
    private var takeoffSince = -TimeInterval.infinity
    private var countdownSince: TimeInterval = 0
    private var hoverSince: TimeInterval?
    private var landingSince: TimeInterval = 0
    /// The aircraft has said that it is landing since it was asked to.
    private(set) var landingHasBegun = false
    private var landingReplacesTakeoff = false
    private var lowest = 0.0
    private var lastDescent: TimeInterval = 0
    private var hasFlown = false

    /// `armsItself` is for tests without a person and works with the pretend aircraft only.
    init(pretend: Bool = false, armsItself: Bool = false) {
        self.pretend = pretend
        self.armsItself = armsItself && pretend
    }

    // MARK: What the aircraft says

    mutating func update(_ state: AircraftState) {
        aircraft = state
        if !state.connected { settingsByHand = .no }
        guard armed else { return }
        if let sticks = state.sticks, !Guard.centred(sticks) {
            letGo("You moved a stick")
        } else if state.modeSwitch != switchWhenArmed {
            letGo("You turned the flight mode switch")
        } else if state.goingHome {
            letGo("The aircraft started to go home by itself")
        } else if state.landing && manoeuvre != .landing {
            letGo("The aircraft started to land by itself")
        } else if rehearsalWhenArmed && !state.rehearsal {
            letGo("The rehearsal has ended")
        }
    }

    /// What is known of virtual stick mode. Neither on nor off means that the aircraft has not
    /// confirmed what it was asked.
    mutating func control(isOn: Bool, isOff: Bool, refusal: String?) {
        controlIsOn = isOn
        controlIsOff = isOff
        controlRefusal = refusal
    }

    /// `unanswered` is true when they fail only because the aircraft does not say what they are.
    mutating func settings(_ readiness: FlightSetting.Readiness, unanswered: Bool) {
        settings = readiness
        settingsAreUnanswered = unanswered
    }

    /// The aircraft left virtual stick mode without being asked. In the air this means that
    /// somebody or something else flies, so the app does not take control back. During a take-off
    /// nothing is sent, and `settle` decides at the end of it.
    mutating func controlEnded() {
        guard armed, aircraft.flying, manoeuvre == .none || manoeuvre == .settling else { return }
        letGo("The aircraft ended virtual stick mode")
    }

    // MARK: What the Mac does

    mutating func macConnected(_ connected: Bool, at now: TimeInterval) {
        if connected {
            // Lost for long in a take-off: the app still lets go in the hover.
            if !macIsLost(at: now) { macLostSince = nil }
            mayArmItself = armsItself
        } else if macConnected {
            macLostSince = now
            // The next Mac that connects must not find an aircraft that it can start.
            if armed, !aircraft.flying, manoeuvre == .none || manoeuvre == .countdown {
                letGo("The connection to the Mac was lost")
            }
        }
        macConnected = connected
    }

    /// Numbers that are not finite make the whole message count as zero.
    mutating func ask(_ velocity: Velocity, at now: TimeInterval) {
        asked = velocity.isFinite ? velocity : .zero
        askedAt = now
    }

    mutating func release() {
        guard armed else { return }
        letGo("The Mac let go")
    }

    // MARK: What the person does

    mutating func holdBegan(at now: TimeInterval) {
        holdSince = now
    }

    mutating func holdEnded() {
        holdSince = nil
    }

    /// Lets go even when not armed: the button always means the same thing.
    mutating func stop() {
        letGo("You pressed STOP")
    }

    mutating func foreground(_ inFront: Bool) {
        foreground = inFront
        if !inFront {
            holdSince = nil
            held = nil
            if armed { letGo("The app left the screen") }
        }
    }

    /// What the person may confirm now, nil for nothing.
    func offer(at now: TimeInterval) -> ByHand? {
        guard aircraftIsHeard(at: now), !aircraft.rehearsal, !aircraft.flying, !aircraft.motors,
              manoeuvre == .none else { return nil }
        if aircraft.problem == Restart.advice { return .restart }
        return settingsAreUnanswered && settingsByHand != .given ? .signalLost : nil
    }

    var settingsAreByHand: Bool { settingsAreUnanswered && settingsByHand != .no }

    mutating func byHandBegan(_ what: ByHand, at now: TimeInterval) {
        held = (what, now)
    }

    mutating func byHandEnded() {
        held = nil
    }

    /// To be called with every tick. Returns once what the person has held for long enough.
    mutating func confirmByHand(at now: TimeInterval) -> ByHand? {
        guard let held, offer(at: now) == held.what else {
            self.held = nil
            return nil
        }
        guard now - held.since >= Guard.holdToArm else { return nil }
        self.held = nil
        if held.what == .signalLost { settingsByHand = .given }
        return held.what
    }

    // MARK: Arming

    /// What stops the person from arming, in words for the screen. Empty when everything is there.
    func missing(at now: TimeInterval) -> [String] {
        var list: [String] = []
        if aircraftIsHeard(at: now) {
            if let problem = aircraft.problem { list.append(problem) }
            if aircraft.goingHome { list.append("The aircraft is going home") }
            if aircraft.landing { list.append("The aircraft is landing") }
            if aircraft.takingOff { list.append("The aircraft is taking off") }
            if aircraft.flying {
                if !aircraft.holdsPosition { list.append("The aircraft does not hold its position") }
                // On the ground this is a notice only: an aircraft that refuses to end there what
                // was never on could not be armed at all.
                if !controlIsOff { list.append(Guard.unconfirmed) }
            }
            switch aircraft.sticks {
            case _ where !Guard.isFresh(aircraft.sticksHeard, Guard.sticksLimit, at: now), nil:
                list.append("The remote controller has not reported its sticks")
            case let sticks? where !Guard.centred(sticks): list.append("Centre the sticks")
            default: break
            }
            switch aircraft.battery {
            case _ where !Guard.isFresh(aircraft.batteryHeard, Guard.batteryLimit, at: now), nil:
                list.append("The battery has not reported")
            case let battery? where battery < Guard.batteryToArm:
                list.append("The battery is below \(Guard.batteryToArm) %")
            default: break
            }
            switch aircraft.photosLeft {
            case nil: list.append("The camera has not reported its card")
            case let left? where left < 0: list.append("There is no card in the aircraft")
            case 0: list.append("The card is full")
            default: break
            }
        } else {
            list.append(aircraft.problem ?? "The aircraft is not connected")
        }
        if !macConnected { list.append("The Mac is not connected") }
        if !foreground { list.append("The app is not in front") }
        return list
    }

    private mutating func arm(at now: TimeInterval) {
        armed = true
        letGoReason = nil
        manoeuvre = .none
        macLostSince = nil
        asked = .zero
        askedAt = nil
        silentSince = now
        switchWhenArmed = aircraft.modeSwitch
        rehearsalWhenArmed = aircraft.rehearsal
        hasFlown = aircraft.flying
        armedAt = now
        takeoffSince = -.infinity
        hoverSince = nil
        positionLostSince = nil
    }

    // MARK: Take-off and landing

    /// Returns why not, or nil when the countdown has begun. `tick` says when to start the motors.
    mutating func takeOff(at now: TimeInterval) -> String? {
        guard armed else { return "Not armed: hold the start button on the phone" }
        guard !aircraft.flying, !aircraft.takingOff, manoeuvre == .none else {
            return "The aircraft is already flying"
        }
        if let reason = reasonToStay(at: now) { return reason }
        manoeuvre = .countdown
        takeoffSince = now
        countdownSince = now
        hoverSince = nil
        return nil
    }

    /// Seconds until the motors start, for the screen, nil when no take-off is coming.
    func countdown(at now: TimeInterval) -> Int? {
        guard manoeuvre == .countdown, waitsForSettings == nil else { return nil }
        return max(1, Int((countdownSince + Guard.countdownTime - now).rounded(.up)))
    }

    private var settingsRefusal: String? {
        guard !aircraft.rehearsal, case .failed(let why) = settings else { return nil }
        return settingsAreUnanswered && settingsByHand == .given ? nil : why
    }

    /// Why the countdown cannot begin yet. A rehearsal needs no settings: it shows whether the
    /// aircraft takes them.
    private var waitsForSettings: String? {
        guard !aircraft.rehearsal, case .working(let why) = settings else { return nil }
        return why
    }

    private func reasonToStay(at now: TimeInterval) -> String? {
        guard aircraftIsHeard(at: now) else { return "The aircraft does not answer" }
        if let problem = aircraft.problem { return problem }
        if batteryIsCritical { return "The battery is below \(Guard.batteryToLand) %" }
        return settingsRefusal
    }

    /// Returns why not, or nil when the caller has to start the landing now.
    mutating func land(at now: TimeInterval) -> String? {
        guard armed else { return "Not armed: land with the remote controller" }
        guard aircraft.flying || manoeuvre == .takeoff || manoeuvre == .countdown else {
            return "The aircraft is not flying"
        }
        beginLanding(at: now)
        return nil
    }

    /// The SDK says that the aircraft refused to take off. If it lifts off all the same, `tick`
    /// sees it and goes on watching.
    mutating func takeoffRefused() {
        if manoeuvre == .takeoff { manoeuvre = .none }
    }

    private mutating func beginLanding(at now: TimeInterval) {
        landingReplacesTakeoff = manoeuvre == .takeoff
        manoeuvre = .landing
        landingSince = now
        landingHasBegun = false
        lowest = aircraft.height
        lastDescent = now
    }

    // MARK: What to do now

    /// To be called 25 times a second, and straight after anything that can let go.
    mutating func tick(at now: TimeInterval) -> Action {
        if let stopping = owesLetGo {
            owesLetGo = nil
            return .letGo(stopping: stopping)
        }
        guard armed else { return armIfHeld(at: now) ? .takeControl : .nothing }

        // The aircraft leaves the ground, whatever the SDK has said about it.
        if manoeuvre == .none || manoeuvre == .countdown,
           aircraft.takingOff || (aircraft.flying && !hasFlown) {
            manoeuvre = .takeoff
            if now - takeoffSince > Guard.takeoffLimit { takeoffSince = now }
        }
        positionLostSince = aircraft.holdsPosition ? nil : positionLostSince ?? now
        if let reason = reasonToLetGo(at: now) {
            letGo(reason)
            return tick(at: now)
        }
        if aircraft.flying { hasFlown = true }

        switch manoeuvre {
        case .countdown: return watchCountdown(at: now)
        case .takeoff: return watchTakeoff(at: now)
        case .landing: return watchLanding(at: now)
        case .none, .settling: break
        }

        guard aircraft.flying else { return .nothing }
        if batteryIsCritical {
            beginLanding(at: now)
            return .land
        }
        if manoeuvre == .settling { return settle(at: now) }
        return .send(allowed(at: now))
    }

    private mutating func armIfHeld(at now: TimeInterval) -> Bool {
        if let since = holdSince, now - since >= Guard.holdToArm {
            holdSince = nil
            guard missing(at: now).isEmpty else { return false }
            arm(at: now)
            return true
        }
        if mayArmItself, !aircraft.flying, missing(at: now).isEmpty {
            mayArmItself = false
            arm(at: now)
            return true
        }
        return false
    }

    private func reasonToLetGo(at now: TimeInterval) -> String? {
        guard let heard = aircraft.heard else { return "The connection to the aircraft was lost" }
        if now - heard > Guard.stateSilenceLimit { return "No word from the aircraft for 3 seconds" }
        // Our landing needs neither the Mac nor the sticks, which work by themselves meanwhile.
        // Letting go would leave the aircraft in the air.
        if manoeuvre == .landing {
            return now - landingSince > Guard.landingLimit ? "The landing did not end in 60 seconds" : nil
        }
        if !Guard.isFresh(aircraft.sticksHeard, Guard.sticksLimit, at: now) {
            return "No word from the remote controller for 1 second"
        }
        if !Guard.isFresh(aircraft.batteryHeard, Guard.batteryLimit, at: now) {
            return "No word from the battery for 10 seconds"
        }
        if manoeuvre == .takeoff, now - takeoffSince > Guard.takeoffLimit {
            return "The take-off did not finish"
        }
        if manoeuvre != .takeoff, !aircraft.flying { return reasonToEndOnTheGround(at: now) }
        // A low battery lands even when the Mac is gone; hovering would only use up the rest.
        if batteryIsCritical, manoeuvre != .takeoff { return nil }
        // DJI finishes the climb: a take-off that is cancelled hovers too near the ground.
        if manoeuvre != .takeoff, macIsLost(at: now) {
            return "The connection to the Mac was lost"
        }
        if manoeuvre != .takeoff, !controlIsOn, now - max(armedAt, hoverSince ?? armedAt) > Guard.patience {
            return "The aircraft refused control" + (controlRefusal.map { ": \($0)" } ?? "")
        }
        if manoeuvre == .settling, !aircraft.holdsPosition, now - (hoverSince ?? now) > Guard.patience {
            return "The aircraft does not hold its position"
        }
        guard manoeuvre == .none else { return nil }
        if let since = positionLostSince, now - since > Guard.positionLimit {
            return "The aircraft no longer holds its position"
        }
        if now - max(askedAt ?? silentSince, silentSince) > Guard.silenceLimit {
            return "No velocities from the Mac for 3 seconds"
        }
        return nil
    }

    private func macIsLost(at now: TimeInterval) -> Bool {
        macLostSince.map { now - $0 > Guard.lostMacLimit } ?? false
    }

    private func reasonToEndOnTheGround(at now: TimeInterval) -> String? {
        if hasFlown { return aircraft.motors ? nil : "The motors stopped" }
        if batteryIsCritical { return "The battery is below \(Guard.batteryToLand) %" }
        if manoeuvre == .none, now - armedAt > Guard.waitingLimit { return "No take-off for 60 seconds" }
        return nil
    }

    private var batteryIsCritical: Bool {
        guard let battery = aircraft.battery else { return false }
        return battery < Guard.batteryToLand
    }

    private mutating func watchCountdown(at now: TimeInterval) -> Action {
        let waiting = waitsForSettings
        if waiting != nil { countdownSince = now }
        let waitedTooLong = now - takeoffSince > Guard.settingsLimit
        if let why = settingsRefusal ?? (waitedTooLong ? waiting : nil) {
            letGo(why)
            return tick(at: now)
        }
        guard now - countdownSince >= Guard.countdownTime else { return .nothing }
        if let reason = reasonToStay(at: now) {
            letGo(reason)
            return tick(at: now)
        }
        manoeuvre = .takeoff
        if settingsByHand == .given { settingsByHand = .used }
        return .takeOff
    }

    /// The aircraft hovers when it flies, no longer says it is taking off, and has stopped climbing.
    private mutating func watchTakeoff(at now: TimeInterval) -> Action {
        guard aircraft.flying, !aircraft.takingOff, abs(aircraft.velocity.last ?? 0) < 0.2 else {
            hoverSince = nil
            return .nothing
        }
        let since = hoverSince ?? now
        hoverSince = since
        guard now - since >= 0.5 else { return .nothing }
        manoeuvre = .settling
        return settle(at: now)
    }

    private mutating func settle(at now: TimeInterval) -> Action {
        guard aircraft.holdsPosition, controlIsOn else { return .nothing }
        manoeuvre = .none
        silentSince = now
        return .takenOff
    }

    /// A landing that has begun and ends in the air was ended by somebody else.
    private mutating func watchLanding(at now: TimeInterval) -> Action {
        if !aircraft.flying && !aircraft.motors {
            let motorsMayStart = landingReplacesTakeoff && now - landingSince < Guard.lateMotorsLimit
            return motorsMayStart ? .nothing : finish()
        }
        if aircraft.landing { landingHasBegun = true }
        if aircraft.landing || !aircraft.flying || aircraft.height < lowest - 0.1 {
            lowest = min(lowest, aircraft.height)
            lastDescent = now
        }
        guard landingHasBegun, now - lastDescent > Guard.landingEndLimit else { return .nothing }
        letGo("The aircraft stopped landing")
        return tick(at: now)
    }

    /// On the ground again. The next flight needs the person to arm again.
    private mutating func finish() -> Action {
        armed = false
        manoeuvre = .none
        mayArmItself = false
        settingsByHand = .no
        return .landed
    }

    private mutating func letGo(_ reason: String) {
        armed = false
        letGoReason = reason
        settingsByHand = .no
        holdSince = nil
        mayArmItself = false
        owesLetGo = manoeuvre
        manoeuvre = .none
    }

    // MARK: Velocities

    private func allowed(at now: TimeInterval) -> SafeVelocity {
        guard aircraftIsHeard(at: now), let askedAt, now - askedAt <= Guard.velocityAge else { return .zero }
        var velocity = asked

        // Dividing by the largest part first keeps huge numbers from overflowing.
        let largest = max(abs(velocity.forward), abs(velocity.right))
        if largest > 0 {
            let direction = (forward: velocity.forward / largest, right: velocity.right / largest)
            let length = hypot(direction.forward, direction.right)
            let limit = velocity.forward < 0 && velocity.right == 0 ? Guard.backLimit : Guard.levelLimit
            if largest * length > limit {
                velocity.forward = direction.forward / length * limit
                velocity.right = direction.right / length * limit
            }
        }
        velocity.up = min(max(velocity.up, -Guard.verticalLimit), Guard.verticalLimit)
        velocity.turn = min(max(velocity.turn, -Guard.turnLimit), Guard.turnLimit)

        // The aircraft needs time to stop, so it slows down over the last half metre: never faster
        // than would take it to the limit in a second. A height that is not a number allows neither.
        let height = aircraft.height
        let above = height < Guard.ceiling ? Guard.ceiling - height : 0
        let below = height > Guard.floor ? height - Guard.floor : 0
        velocity.up = min(max(velocity.up, -below), above)
        return SafeVelocity(velocity)
    }

    private func aircraftIsHeard(at now: TimeInterval) -> Bool {
        guard aircraft.connected, let heard = aircraft.heard else { return false }
        return now - heard <= Guard.stateAge
    }

    static let unconfirmed =
        "The aircraft has not confirmed that it gave control back: turn the flight mode switch"

    private static func isFresh(_ heard: TimeInterval?, _ limit: TimeInterval, at now: TimeInterval) -> Bool {
        heard.map { now - $0 <= limit } ?? false
    }

    private static func centred(_ sticks: [Int]) -> Bool {
        sticks.allSatisfy { abs($0) <= stickLimit }
    }
}
