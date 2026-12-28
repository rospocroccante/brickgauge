import AudioToolbox
import SwiftUI

@main
struct BrickgaugeApp: App {
    @StateObject private var pilot: Pilot
    @StateObject private var pairing: Pairing
    @State private var started = false
    private let options: LaunchOptions

    /// A short sound of iOS.
    private static let tick: SystemSoundID = 1057

    init() {
        let options = LaunchOptions(ProcessInfo.processInfo.arguments)
        self.options = options
        let aircraft = BrickgaugeApp.aircraft(options)
        let store = Keychain()
        let key = Pairing.firstKey(pretend: aircraft.isPretend, options: options, store: store)
        let link = Link(hello: .hello(pretend: aircraft.isPretend), key: key)
        let pilot = Pilot(aircraft: aircraft, link: link, armsItself: options.arm)
        let awake = Awake()
        pilot.stayAwake = { awake.stay($0) }
        // As an alert it also vibrates, so a phone set to silent still warns.
        pilot.beep = { AudioServicesPlayAlertSound(BrickgaugeApp.tick) }
        _pilot = StateObject(wrappedValue: pilot)
        _pairing = StateObject(wrappedValue: Pairing(
            store: store, mayPair: { pilot.mayPair }, use: { link.pair(with: $0) }))
    }

    var body: some Scene {
        WindowGroup {
            FlightView(pilot: pilot, pairing: pairing)
                .onOpenURL(perform: pairing.open)
                .onAppear(perform: start)
                .onReceive(notification(UIApplication.willResignActiveNotification)) { _ in pilot.foreground(false) }
                .onReceive(notification(UIApplication.didBecomeActiveNotification)) { _ in pilot.foreground(true) }
        }
    }

    private func start() {
        // The unit tests run inside the app and bring their own aircraft.
        guard !started, NSClassFromString("XCTestCase") == nil else { return }
        started = true
        UIApplication.shared.isIdleTimerDisabled = true
        let typed = UserDefaults.standard.string(forKey: MacAddress.storeKey).flatMap(MacAddress.init)
        pilot.start(macAddress: options.mac ?? typed)
    }

    private func notification(_ name: Notification.Name) -> NotificationCenter.Publisher {
        NotificationCenter.default.publisher(for: name)
    }

    private static func aircraft(_ options: LaunchOptions) -> Aircraft {
        #if canImport(DJISDK)
        return options.pretend ? PretendAircraft(view: options.view) : DJIAircraft()
        #else
        return PretendAircraft(view: options.view)
        #endif
    }
}
