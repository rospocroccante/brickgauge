import Foundation

/// The two settings that would make the drone climb by itself next to a wall.
enum FlightSetting: String, CaseIterable {
    /// 0 is off, 1 is on.
    case smartReturnHome
    /// DJI's own numbers: 0 hovers when the remote controller is lost.
    case lostRemote

    /// Both are 0 in flight: do not go home, hover.
    static let valueInFlight = 0

    var name: String {
        switch self {
        case .smartReturnHome: return "smart return to home"
        case .lostRemote: return "what to do when the remote controller is lost"
        }
    }

    /// Said when it stays on. DJI Fly has no switch for it on a Mini 2, so it stops no take-off.
    static let mayGoHome = "This drone may start to fly home at a low battery. While the app steers, "
        + "it calls that off and lands below \(Guard.batteryToLand) per cent"

    /// Whether the drone hovers when the remote controller is lost. Without that no real flight begins,
    /// and the words say why.
    enum Readiness: Equatable {
        case ready
        case working(String)
        case failed(String)
    }
}

/// Changes the two settings for the flight and puts them back afterwards. The old values are also
/// kept on disk: if the app is killed in flight, the next start puts them back.
@MainActor
final class FlightSettings {
    private let aircraft: Aircraft
    private let store: UserDefaults
    private var forFlight = false
    private var working: Set<FlightSetting> = []
    /// The aircraft has said that they are as the flight needs them.
    private var confirmed: Set<FlightSetting> = []
    private var notPutBack: Set<FlightSetting> = []
    private var troubles: [FlightSetting: String] = [:]
    /// The aircraft has not said what it does when the remote controller is lost, and nothing else is
    /// known to be wrong with that. The person can look it up in DJI Fly.
    private(set) var unanswered = false

    init(aircraft: Aircraft, store: UserDefaults = .standard) {
        self.aircraft = aircraft
        self.store = store
    }

    /// What went wrong, for the screen and for the Mac. What could not be changed stays there until
    /// the next flight, so that a rehearsal shows it to the end.
    var notice: String? {
        let lines = FlightSetting.allCases.compactMap { troubles[$0] }
            + FlightSetting.allCases.filter(notPutBack.contains).map { "Could not put back \($0.name)" }
        return lines.isEmpty ? nil : lines.joined(separator: ". ")
    }

    var readiness: FlightSetting.Readiness {
        guard !confirmed.contains(.lostRemote) else { return .ready }
        let trouble = troubles[.lostRemote]
        let why = (trouble ?? "No answer yet about \(FlightSetting.lostRemote.name)")
            + ". Set signal lost to hover in DJI Fly, close DJI Fly and open this app again"
        return trouble == nil ? .working(why) : .failed(why)
    }

    func change() {
        forFlight = true
        confirmed = []
        notPutBack = []
        troubles = [:]
        unanswered = false
        FlightSetting.allCases.forEach(work)
    }

    /// Safe to call at any time: it does nothing when nothing was changed.
    func putBack() {
        forFlight = false
        confirmed = []
        FlightSetting.allCases.forEach(work)
    }

    var hasSomethingToPutBack: Bool {
        !forFlight && FlightSetting.allCases.contains { old($0) != nil && !working.contains($0) }
    }

    /// One step at a time for each setting. Whatever was asked meanwhile is looked at again at the end.
    private func work(on setting: FlightSetting) {
        guard !working.contains(setting) else { return }
        if forFlight {
            if old(setting) == nil { read(setting) } else { write(setting, FlightSetting.valueInFlight) }
        } else if let value = old(setting) {
            write(setting, value)
        }
    }

    private func read(_ setting: FlightSetting) {
        working.insert(setting)
        aircraft.readSetting(setting) { [weak self] value in
            guard let self else { return }
            self.working.remove(setting)
            guard let value else {
                self.failed(setting, "Could not read \(setting.name): it stays as it was")
                if setting == .lostRemote { self.unanswered = true }
                return
            }
            guard self.forFlight else { return }
            guard value != FlightSetting.valueInFlight else {
                self.confirmed.insert(setting)
                return
            }
            self.store.set(value, forKey: self.key(setting))
            self.work(on: setting)
        }
    }

    private func write(_ setting: FlightSetting, _ value: Int) {
        working.insert(setting)
        let changing = forFlight
        aircraft.writeSetting(setting, value) { [weak self] worked in
            guard let self else { return }
            if worked { return self.wrote(setting, changing: changing) }
            // The refusal can be wrong, or the person has made the setting: what it is now decides.
            self.aircraft.readSetting(setting) { [weak self] now in
                guard let self else { return }
                if now == value { return self.wrote(setting, changing: changing) }
                if changing {
                    self.failed(setting, "Could not change \(setting.name)")
                    if now != nil, now == self.old(setting) { self.forget(setting) }
                } else {
                    self.notPutBack.insert(setting)
                }
                self.finish(setting, changing: changing)
            }
        }
    }

    private func failed(_ setting: FlightSetting, _ what: String) {
        troubles[setting] = setting == .smartReturnHome ? "\(what). \(FlightSetting.mayGoHome)" : what
    }

    private func wrote(_ setting: FlightSetting, changing: Bool) {
        if !changing {
            notPutBack.remove(setting)
            forget(setting)
        } else if forFlight {
            confirmed.insert(setting)
        }
        finish(setting, changing: changing)
    }

    private func finish(_ setting: FlightSetting, changing: Bool) {
        working.remove(setting)
        if changing != forFlight { work(on: setting) }
    }

    private func forget(_ setting: FlightSetting) {
        store.removeObject(forKey: key(setting))
    }

    private func key(_ setting: FlightSetting) -> String {
        "old value of \(setting.rawValue)"
    }

    private func old(_ setting: FlightSetting) -> Int? {
        store.object(forKey: key(setting)) as? Int
    }
}
