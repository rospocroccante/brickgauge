#if canImport(DJISDK)
import DJISDK
import DJIWidget
import ExternalAccessory
import UIKit

/// The Mini 2 through DJI's Mobile SDK. This is the only file that knows the SDK.
@MainActor
final class DJIAircraft: NSObject, Aircraft, PhotoCard {
    private nonisolated static let answerLimit = 5.0
    /// For settings that the app can do without. A model without one may never answer, and all of
    /// them together must fit into the time that the pilot gives to `prepareCamera`.
    private nonisolated static let optionalLimit = 2.0
    /// Without a sign that the camera is reading the list of the photos on the card.
    private static let listSilence = 60.0
    /// Where DJI's own sample starts its simulator; used when the aircraft has no position fix.
    private static let rehearsalPlace = CLLocationCoordinate2D(latitude: 22, longitude: 113)

    let isPretend = false
    private(set) var state = AircraftState()
    var onChange: (() -> Void)?
    var onVideo: ((Data, TimeInterval) -> Void)?
    var onControlLost: (() -> Void)?
    var picture: UIView? { videoView }

    private let videoView = VideoView()
    /// The decoder hands over its frames on a thread of its own.
    private nonisolated let greyVideo = GreyVideo()

    private var registered = false
    private var connecting = false
    private var nextLook: TimeInterval = 0
    private var isMini2 = false
    private var keyProblem: String?
    private weak var product: DJISDK.DJIAircraft?
    private weak var flight: DJIFlightController?
    private weak var camera: DJICamera?
    private weak var gimbal: DJIGimbal?

    private var position: CLLocationCoordinate2D?
    private var simulatorPlace = SimulatorPlace()
    private var restart = Restart()
    private var sendFailures = 0

    private var watch: PhotoWatch?
    private var lastName: String?
    private(set) var lastPhoto: TimeInterval?
    private var cameraIsWorking = false

    // MARK: Connection

    func start() {
        greyVideo.deliver = { [weak self] jpeg, time in self?.onVideo?(jpeg, time) }
        let key = Bundle.main.object(forInfoDictionaryKey: "DJISDKAppKey") as? String ?? ""
        guard !key.isEmpty else {
            keyProblem = "No DJI key in this build: put it in phone/Local.xcconfig and build again"
            state.problem = keyProblem
            return
        }
        // The app needs the connection a little longer, to give the drone back.
        DJISDKManager.closeConnection(whenEnteringBackground: false)
        DJISDKManager.registerApp(with: self)
    }

    func tick(at now: TimeInterval) {
        guard registered, now >= nextLook else { return }
        nextLook = now + 1
        lookForProduct()
        restart.look(aircraft: state.connected, remote: remoteIsThere, at: now)
        state.problem = problem
    }

    /// The remote controller is an accessory of the iPhone, whether or not the aircraft is on.
    private var remoteIsThere: Bool {
        !EAAccessoryManager.shared().connectedAccessories.isEmpty
    }

    /// The SDK's callbacks do not cover every order of switching things on, so this looks again
    /// every second.
    private func lookForProduct() {
        guard let found = DJISDKManager.product() as? DJISDK.DJIAircraft else {
            if product != nil || flight != nil { detach() }
            // Asking without a cable in the phone makes the SDK spin.
            if !connecting, remoteIsThere {
                connecting = DJISDKManager.startConnectionToProduct()
            }
            return
        }
        if found !== product || found.flightController !== flight { attach(found) }
        // The SDK replaces parts such as the remote controller without a word.
        listen(to: found)
        let connected = flight?.isConnected ?? false
        if state.connected, !connected {
            forgetTheAircraft()
            onControlLost?()
        }
        state.connected = connected
        identify(found.model)
    }

    /// The name may come later than the connection. Until it is known the aircraft cannot be armed.
    private func identify(_ name: String?) {
        if name != state.model {
            state.model = name
            isMini2 = name == DJIAircraftModelNameDJIMini2
            startVideo()
        }
        state.problem = problem
    }

    private var problem: String? {
        if let keyProblem { return keyProblem }
        if restart.isNeeded, !state.rehearsal { return Restart.advice }
        return state.connected ? DroneModel.refusal(of: state.model, isMini2: isMini2) : nil
    }

    func restartWasDone() {
        restart.wasDone()
        state.problem = problem
    }

    private func checkModel() throws {
        if let refusal = DroneModel.refusal(of: state.model, isMini2: isMini2) { throw Refusal(refusal) }
    }

    private func attach(_ found: DJISDK.DJIAircraft) {
        detach()
        product = found
        flight = found.flightController
        listen(to: found)
    }

    private func listen(to found: DJISDK.DJIAircraft) {
        camera = found.camera
        gimbal = found.gimbal
        flight?.delegate = self
        flight?.simulator?.delegate = self
        found.remoteController?.delegate = self
        found.battery?.delegate = self
        camera?.delegate = self
        gimbal?.delegate = self
    }

    private func detach() {
        product = nil
        flight = nil
        camera = nil
        gimbal = nil
        forgetTheAircraft()
        onControlLost?()
    }

    /// Nothing that the old connection said may count for the new one.
    private func forgetTheAircraft() {
        state = AircraftState()
        isMini2 = false
        state.problem = problem
        position = nil
        watch = nil
        cameraIsWorking = false
        sendFailures = 0
    }

    // MARK: Flying

    func setControl(_ on: Bool, done: @escaping Done) {
        guard let flight else { return done("The aircraft is not connected") }
        flight.setVirtualStickModeEnabled(on) { [weak self] error in
            onMain {
                self?.sendFailures = 0
                done(error?.localizedDescription)
            }
        }
    }

    /// False when this SDK does not know one of the modes.
    private func chooseControlModes(of flight: DJIFlightController) -> Bool {
        guard let rollPitch = DJIVirtualStickRollPitchControlMode(rawValue: VirtualStick.Modes.rollPitch),
              let vertical = DJIVirtualStickVerticalControlMode(rawValue: VirtualStick.Modes.vertical),
              let yaw = DJIVirtualStickYawControlMode(rawValue: VirtualStick.Modes.yaw),
              let frame = DJIVirtualStickFlightCoordinateSystem(rawValue: VirtualStick.Modes.frame)
        else { return false }
        flight.rollPitchControlMode = rollPitch
        flight.verticalControlMode = vertical
        flight.yawControlMode = yaw
        flight.rollPitchCoordinateSystem = frame
        flight.isVirtualStickAdvancedModeEnabled = VirtualStick.Modes.advanced
        return true
    }

    /// The SDK forgets the control modes when the flight controller reconnects, and then the same
    /// numbers are angles. So the modes go before every packet.
    func send(_ velocity: SafeVelocity) {
        guard let flight, chooseControlModes(of: flight) else { return }
        let stick = VirtualStick(velocity)
        let data = DJIVirtualStickFlightControlData(
            pitch: stick.pitch, roll: stick.roll, yaw: stick.yaw, verticalThrottle: stick.throttle)
        flight.send(data) { [weak self] error in
            onMain { self?.sent(error) }
        }
    }

    /// One lost packet means nothing. A second of them means that virtual stick mode has ended.
    private func sent(_ error: Error?) {
        sendFailures = error == nil ? 0 : sendFailures + 1
        if sendFailures == 25 {
            sendFailures = 0
            onControlLost?()
        }
    }

    func readControl(done: @escaping (Bool?) -> Void) {
        guard let flight else { return done(nil) }
        flight.getVirtualStickModeEnabled { isOn, error in
            let mode = error == nil ? isOn : nil
            onMain { done(mode) }
        }
    }

    var takesVelocities: Bool {
        flight?.isVirtualStickControlModeAvailable() ?? false
    }

    func startTakeoff(done: @escaping Done) {
        guard let flight else { return done("The aircraft is not connected") }
        flight.startTakeoff { error in onMain { done(error?.localizedDescription) } }
    }

    func cancelTakeoff() {
        flight?.cancelTakeoff { _ in }
    }

    func startLanding(done: @escaping Done) {
        guard let flight else { return done("The aircraft is not connected") }
        flight.startLanding { error in onMain { done(error?.localizedDescription) } }
    }

    func confirmLanding() {
        flight?.confirmLanding { _ in }
    }

    func cancelLanding() {
        flight?.cancelLanding { _ in }
    }

    func refuseToGoHome() {
        flight?.confirmSmartReturn(toHomeRequest: false) { _ in }
    }

    // MARK: Settings for the flight

    func readSetting(_ setting: FlightSetting, done: @escaping (Int?) -> Void) {
        guard let flight else { return done(nil) }
        let once = Once(after: DJIAircraft.answerLimit, orElse: nil, done)
        switch setting {
        case .smartReturnHome:
            flight.getSmartReturnToHomeEnabled { on, error in once.answer(error == nil ? (on ? 1 : 0) : nil) }
        case .lostRemote:
            flight.getConnectionFailSafeBehavior { behaviour, error in
                once.answer(error == nil && behaviour != .unknown ? Int(behaviour.rawValue) : nil)
            }
        }
    }

    func writeSetting(_ setting: FlightSetting, _ value: Int, done: @escaping (Bool) -> Void) {
        guard let flight else { return done(false) }
        let once = Once(after: DJIAircraft.answerLimit, orElse: false, done)
        switch setting {
        case .smartReturnHome:
            flight.setSmartReturnToHomeEnabled(value != 0) { once.answer($0 == nil) }
        case .lostRemote:
            guard let raw = UInt8(exactly: value), let behaviour = DJIConnectionFailSafeBehavior(rawValue: raw) else {
                return once.answer(false)
            }
            flight.setConnectionFailSafeBehavior(behaviour) { once.answer($0 == nil) }
        }
    }

    /// Calls the SDK and waits for its completion, but not for ever.
    private func ask(
        _ what: String, within limit: TimeInterval = DJIAircraft.answerLimit, _ call: (@escaping @Sendable (Error?) -> Void) -> Void
    ) async throws {
        let refusal: String? = await withCheckedContinuation { done in
            let once = Once(after: limit, orElse: "no answer") { done.resume(returning: $0) }
            call { once.answer($0?.localizedDescription) }
        }
        if let refusal { throw Refusal("Could not \(what): \(refusal)") }
    }

    /// Reads a value from the SDK, nil when it does not know or does not answer.
    private func read<Value>(_ call: (@escaping @Sendable (Value, Error?) -> Void) -> Void) async -> Value? {
        await withCheckedContinuation { done in
            let once = Once<Value?>(after: DJIAircraft.optionalLimit, orElse: nil) { done.resume(returning: $0) }
            call { value, error in once.answer(error == nil ? value : nil) }
        }
    }

    // MARK: Camera

    private func connectedCamera() throws -> DJICamera {
        guard let camera, state.connected else { throw Refusal("The camera is not connected") }
        try checkModel()
        return camera
    }

    func prepareCamera(before: (CameraChoice) -> Void) async throws -> [String: Any] {
        let camera = try connectedCamera()
        try await photoMode(camera)
        before(CameraChoice(format: await format(of: camera), ratio: await ratio(of: camera)))
        try await change("take JPEG photos", to: DJICameraPhotoFileFormat.JPEG,
                         set: camera.setPhotoFileFormat, get: camera.getPhotoFileFormat)
        try await change("take 4:3 photos", to: DJICameraPhotoAspectRatio.ratio4_3,
                         set: camera.setPhotoAspectRatio, get: camera.getPhotoAspectRatio)

        try await zoomOut(camera)
        // A camera with only one choice may refuse to be set to it, so what counts is what it says after.
        try? await ask("choose automatic exposure", within: DJIAircraft.optionalLimit) {
            camera.setExposureMode(.program, withCompletion: $0)
        }
        let exposure: DJICameraExposureMode? = await read(camera.getExposureMode)
        if let exposure, exposure != .program { throw Refusal("The camera does not choose the exposure itself") }

        try await levelGimbal()
        let iso: DJICameraISO? = await read(camera.getISOWithCompletion)
        return [
            "name": camera.displayName,
            "mode": "single photo",
            "format": "JPEG",
            "ratio": "4:3",
            "zoom": state.cameraNotice == nil ? 1.0 : NSNull(),
            "exposure": exposure == nil ? "unknown" : "automatic",
            "iso": iso.map { Int($0.rawValue) } ?? NSNull(),
            "gimbal": state.gimbal,
        ]
    }

    func restoreCamera(_ choice: CameraChoice, while mayGoOn: () -> Bool) async throws {
        let camera = try connectedCamera()
        func checkTheGround() throws {
            guard mayGoOn(), !state.flying, !state.motors else { throw CancellationError() }
        }
        try checkTheGround()
        try await photoMode(camera)
        if let format = choice.format.flatMap({ DJICameraPhotoFileFormat(rawValue: UInt($0)) }) {
            try checkTheGround()
            try await change("take back its file format", to: format,
                             set: camera.setPhotoFileFormat, get: camera.getPhotoFileFormat)
        }
        if let ratio = choice.ratio.flatMap({ DJICameraPhotoAspectRatio(rawValue: UInt($0)) }) {
            try checkTheGround()
            try await change("take back its aspect ratio", to: ratio,
                             set: camera.setPhotoAspectRatio, get: camera.getPhotoAspectRatio)
        }
    }

    private func format(of camera: DJICamera) async -> Int? {
        let format: DJICameraPhotoFileFormat? = await read(camera.getPhotoFileFormat)
        return format.flatMap { $0 == .unknown ? nil : Int($0.rawValue) }
    }

    private func ratio(of camera: DJICamera) async -> Int? {
        let ratio: DJICameraPhotoAspectRatio? = await read(camera.getPhotoAspectRatio)
        return ratio.flatMap { $0 == .ratioUnknown ? nil : Int($0.rawValue) }
    }

    /// What the camera says afterwards counts. Only if it says nothing, its answer to the change does.
    private func change<Value: Equatable>(
        _ what: String, to wanted: Value,
        set: (Value, (@Sendable (Error?) -> Void)?) -> Void,
        get: (@escaping @Sendable (Value, Error?) -> Void) -> Void
    ) async throws {
        var refusal: Error?
        do {
            try await ask(what, within: DJIAircraft.optionalLimit) { set(wanted, $0) }
        } catch { refusal = error }
        for _ in 0..<5 {
            guard let value = await read(get) else {
                if let refusal { throw refusal }
                return
            }
            if value == wanted { return }
            // The answer can overtake the news of the change.
            try await Task.sleep(nanoseconds: 200_000_000)
        }
        throw refusal ?? Refusal("The camera did not \(what)")
    }

    private func photoMode(_ camera: DJICamera) async throws {
        if camera.isFlatCameraModeSupported() {
            try await ask("choose single photos") { camera.setFlatMode(.photoSingle, withCompletion: $0) }
        } else {
            try await ask("choose photo mode") { camera.setMode(.shootPhoto, withCompletion: $0) }
            try await ask("choose single photos") { camera.setShootPhotoMode(.single, withCompletion: $0) }
        }
    }

    private func zoomOut(_ camera: DJICamera) async throws {
        state.cameraNotice = nil
        try? await ask("set the zoom", within: DJIAircraft.optionalLimit) {
            camera.setDigitalZoomFactor(1, withCompletion: $0)
        }
        var notice = try? Zoom.check(nil)
        for turn in 0..<5 {
            // The answer can overtake the news of the change.
            if turn > 0 { try await Task.sleep(nanoseconds: 200_000_000) }
            let factor: Float? = await read(camera.getDigitalZoomFactor)
            do {
                notice = try Zoom.check(factor.map(Double.init))
                break
            } catch where turn < 4 {}
        }
        state.cameraNotice = notice
    }

    private func levelGimbal() async throws {
        guard let gimbal else { throw Refusal("The gimbal is not connected") }
        let level = DJIGimbalRotation(
            pitchValue: 0, rollValue: nil, yawValue: nil, time: 1, mode: .absoluteAngle, ignore: true)
        try await ask("level the camera") { gimbal.rotate(with: level, completion: $0) }
        for _ in 0..<100 {
            if abs(state.gimbal) < 0.5 { return }
            try await Task.sleep(nanoseconds: 100_000_000)
        }
        throw Refusal("The camera did not get level")
    }

    func takePhoto() async throws -> String? {
        let camera = try connectedCamera()
        guard !state.cameraBusy else { throw Refusal("The camera is still busy") }
        let asked = Clock.now
        watch = PhotoWatch(asked: asked, before: lastName)
        lastPhoto = asked
        state.cameraBusy = true
        defer {
            watch = nil
            state.cameraBusy = cameraIsWorking
        }
        // Not awaited, because the answer can get lost although the photo was taken.
        func shoot() {
            camera.startShootPhoto { [weak self] error in
                let refusal = error?.localizedDescription
                onMain {
                    guard self?.watch?.asked == asked else { return }
                    self?.watch?.shutterAnswered(refusal, at: Clock.now)
                }
            }
        }
        shoot()
        while true {
            try await Task.sleep(nanoseconds: 50_000_000)
            switch watch?.verdict(at: Clock.now) {
            case nil: throw Refusal("The aircraft was disconnected")
            case .waiting: break
            case let .failed(why): throw Refusal(why)
            case let .done(name): return name
            }
        }
    }

    // MARK: Fetching photos

    func fetchPhotos(
        _ names: [String], each: @escaping (String, Data) async -> Bool
    ) async throws -> Fetched {
        try await CardReader(card: self).fetch(names, each: each)
    }

    func openCard() async throws {
        let camera = try connectedCamera()
        let flat = camera.isFlatCameraModeSupported()
        try await ask("open the card", within: 20) {
            flat ? camera.enterPlayback(completion: $0) : camera.setMode(.mediaDownload, withCompletion: $0)
        }
    }

    /// Hundreds of files take their time. While the camera says that it is reading the list, this waits.
    func cardFiles(within limit: TimeInterval) async throws -> [CardFile] {
        guard let album = try connectedCamera().mediaManager else {
            throw Refusal("The camera does not give access to its card")
        }
        var isDone = false
        var refusal: String?
        let once = Once<String?>(after: limit, orElse: "it took too long") {
            isDone = true
            refusal = $0
        }
        // Not awaited, because its answer can get lost.
        func start() {
            album.refreshFileList(of: .sdCard) { once.answer($0?.localizedDescription) }
        }
        start()
        var lastSign = Clock.now
        while !isDone {
            try await Task.sleep(nanoseconds: 100_000_000)
            guard state.connected else { throw Refusal("The aircraft was disconnected") }
            if album.sdCardFileListState == .syncing { lastSign = Clock.now }
            guard Clock.now - lastSign < DJIAircraft.listSilence else {
                throw Refusal("The camera stopped reading the list of photos")
            }
        }
        if let refusal { throw Refusal("Could not read the list of photos: \(refusal)") }
        return (album.sdCardFileListSnapshot() ?? []).map { file in
            CardFile(name: file.fileName, size: file.fileSizeInBytes, created: file.timeCreated) {
                await Download(of: file).bytes()
            }
        }
    }

    /// A camera that stays in playback says so when it is prepared or set back the next time.
    func closeCard() async {
        guard let camera, state.connected else { return }
        if camera.isFlatCameraModeSupported() {
            try? await ask("close the card") { camera.exitPlayback(completion: $0) }
        }
        try? await photoMode(camera)
        DJIVideoPreviewer.instance()?.safeResume()
    }

    // MARK: Rehearsal

    func setRehearsal(_ on: Bool) async throws {
        guard let simulator = flight?.simulator, state.connected else {
            throw Refusal("The aircraft is not connected")
        }
        try checkModel()
        guard simulator.isSimulatorActive != on else { return }
        if on {
            simulatorPlace = SimulatorPlace()
            restart.simulatorStarts()
            let place = position ?? DJIAircraft.rehearsalPlace
            try await ask("start the simulator in the aircraft") {
                simulator.start(withLocation: place, updateFrequency: 20, gpsSatellitesNumber: 14, withCompletion: $0)
            }
        } else {
            try await ask("stop the simulator in the aircraft") { simulator.stop(completion: $0) }
            state.place = nil
        }
        state.rehearsal = simulator.isSimulatorActive
        state.problem = problem
    }

    // MARK: Video

    private func startVideo() {
        guard isMini2, let previewer = DJIVideoPreviewer.instance(),
              let feed = DJISDKManager.videoFeeder()?.primaryVideoFeed else { return }
        previewer.enableHardwareDecode = true
        previewer.enableFastUpload = true
        previewer.encoderType = ._DJIMini2
        previewer.frameControlHandler = self
        previewer.setView(videoView)
        previewer.unregistFrameProcessor(self)
        previewer.registFrameProcessor(self)
        previewer.start()
        previewer.reset()
        feed.remove(self)
        feed.add(self, with: nil)
    }
}

// MARK: What the SDK reports

// The SDK calls its delegates on the main queue by default; `onMain` covers the exceptions.

extension DJIAircraft: DJISDKManagerDelegate {
    nonisolated func appRegisteredWithError(_ error: Error?) {
        let refusal = error?.localizedDescription
        onMain {
            self.registered = refusal == nil
            self.keyProblem = refusal.map { "DJI did not accept the key: \($0)" }
            self.state.problem = self.problem
        }
    }

    nonisolated func productConnected(_ product: DJIBaseProduct?) {
        onMain { self.lookForProduct() }
    }

    nonisolated func productChanged(_ product: DJIBaseProduct?) {
        onMain { self.lookForProduct() }
    }

    nonisolated func productDisconnected() {
        onMain {
            DJISDKManager.stopConnectionToProduct()
            self.connecting = false
            self.detach()
        }
    }

    nonisolated func didUpdateDatabaseDownloadProgress(_ progress: Progress) {}
}

extension DJIAircraft: DJIFlightControllerDelegate {
    nonisolated func flightController(_ controller: DJIFlightController, didUpdate new: DJIFlightControllerState) {
        let now = Clock.now
        onMain {
            guard controller === self.flight else { return }
            self.take(new, at: now)
            self.onChange?()
        }
    }

    private func take(_ new: DJIFlightControllerState, at now: TimeInterval) {
        state.heard = now
        state.connected = true
        state.motors = new.areMotorsOn
        state.flying = new.isFlying
        state.takingOff = [.autoTakeoff, .assistedTakeoff, .motorsJustStarted].contains(new.flightMode)
        state.landing = [.autoLanding, .confirmLanding].contains(new.flightMode)
        let goingHome: [DJIGoHomeExecutionState] = [
            .turnDirectionToHomePoint, .goUpToHeight, .autoFlyToHomePoint, .goDownToGround, .braking, .bypassing,
        ]
        state.goingHome = new.flightMode == .goHome || goingHome.contains(new.goHomeExecutionState)
        state.asksToConfirmLanding = new.isLandingConfirmationNeeded
        state.height = new.altitude
        state.heading = (new.attitude.yaw + 360).truncatingRemainder(dividingBy: 360)
        state.velocity = [Double(new.velocityX), Double(new.velocityY), -Double(new.velocityZ)]
        state.batteryWarning = new.isLowerThanBatteryWarningThreshold
        switch new.goHomeAssessment.smartRTHState {
        case .countingDown: state.homeCountdown = .running
        case .executed, .cancelled: state.homeCountdown = .over
        default: state.homeCountdown = .none
        }
        state.satellites = Int(new.satelliteCount)
        state.gps = new.gpsSignalLevel.rawValue <= 5 ? Int(new.gpsSignalLevel.rawValue) : 0
        state.vision = new.isVisionPositioningSensorBeingUsed
        state.attitudeOnly = [.manual, .atti, .attiCourseLock, .gpsAttiWristband].contains(new.flightMode)
        state.mode = new.flightModeString
        state.rehearsal = flight?.simulator?.isSimulatorActive ?? false
        state.problem = problem
        if !state.rehearsal { state.place = nil }
        if let place = new.aircraftLocation?.coordinate, CLLocationCoordinate2DIsValid(place),
           place.latitude != 0 || place.longitude != 0 {
            position = place
        }
    }
}

extension DJIAircraft: DJISimulatorDelegate {
    nonisolated func simulator(_ simulator: DJISimulator, didUpdate new: DJISimulatorState) {
        onMain {
            guard simulator === self.flight?.simulator, simulator.isSimulatorActive else { return }
            self.state.place = self.simulatorPlace.place(
                x: Double(new.positionX), y: Double(new.positionY), z: Double(new.positionZ),
                latitude: new.location.latitude, longitude: new.location.longitude)
        }
    }
}

extension DJIAircraft: DJIRemoteControllerDelegate {
    nonisolated func remoteController(_ remote: DJIRemoteController, didUpdate new: DJIRCHardwareState) {
        let now = Clock.now
        onMain {
            guard remote === self.product?.remoteController else { return }
            self.state.sticksHeard = now
            self.state.sticks = [
                new.leftStick.horizontalPosition, new.leftStick.verticalPosition,
                new.rightStick.horizontalPosition, new.rightStick.verticalPosition,
            ].map(Int.init)
            self.state.modeSwitch = Int(new.flightModeSwitch.rawValue)
            self.onChange?()
        }
    }
}

extension DJIAircraft: DJIBatteryDelegate {
    nonisolated func battery(_ battery: DJIBattery, didUpdate new: DJIBatteryState) {
        let now = Clock.now
        onMain {
            guard battery === self.product?.battery else { return }
            self.state.batteryHeard = now
            self.state.battery = Int(new.chargeRemainingInPercent)
        }
    }
}

extension DJIAircraft: DJIGimbalDelegate {
    nonisolated func gimbal(_ gimbal: DJIGimbal, didUpdate new: DJIGimbalState) {
        onMain {
            guard gimbal === self.gimbal else { return }
            self.state.gimbal = Double(new.attitudeInDegrees.pitch)
        }
    }
}

extension DJIAircraft: DJICameraDelegate {
    nonisolated func camera(_ camera: DJICamera, didUpdate new: DJICameraSystemState) {
        let now = Clock.now
        onMain {
            guard camera === self.camera else { return }
            self.cameraIsWorking = new.isStoringPhoto || new.isShootingSinglePhoto
            if self.cameraIsWorking { self.lastPhoto = now }
            self.watch?.cameraReported(isWorking: self.cameraIsWorking, at: now)
            self.state.cameraBusy = self.watch != nil || self.cameraIsWorking
        }
    }

    nonisolated func camera(_ camera: DJICamera, didUpdate new: DJICameraStorageState) {
        onMain {
            guard camera === self.camera, new.location == .sdCard, !new.isInitializing else { return }
            let usable = new.isInserted && !new.hasError && !new.isInvalidFormat && !new.isReadOnly
            self.state.photosLeft = usable ? (new.isFull ? 0 : Int(new.availableCaptureCount)) : -1
        }
    }

    nonisolated func camera(_ camera: DJICamera, didGenerateNewMediaFile file: DJIMediaFile) {
        let now = Clock.now
        onMain {
            guard camera === self.camera, PhotoName.isJPG(file.fileName) else { return }
            self.watch?.cameraNamed(file.fileName, at: now)
            self.lastName = file.fileName
        }
    }
}

private extension GreyPicture {
    /// The brightness is in the pixel buffer when the phone's hardware decodes, in plain memory otherwise.
    init?(_ frame: VideoFrameYUV) {
        if let pointer = frame.cv_pixelbuffer_fastupload {
            let buffer = Unmanaged<CVPixelBuffer>.fromOpaque(pointer).takeUnretainedValue()
            CVPixelBufferLockBaseAddress(buffer, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
            guard CVPixelBufferGetPlaneCount(buffer) > 0,
                  let brightness = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return nil }
            self.init(
                copying: brightness, width: CVPixelBufferGetWidthOfPlane(buffer, 0),
                height: CVPixelBufferGetHeightOfPlane(buffer, 0),
                bytesPerRow: CVPixelBufferGetBytesPerRowOfPlane(buffer, 0))
        } else if let brightness = frame.luma {
            let width = Int(frame.width)
            self.init(
                copying: brightness, width: width, height: Int(frame.height),
                bytesPerRow: frame.lumaSlice > 0 ? Int(frame.lumaSlice) : width)
        } else {
            return nil
        }
    }
}

/// DJI's previewer draws into this view and has to hear about its size.
private final class VideoView: UIView {
    override func layoutSubviews() {
        super.layoutSubviews()
        DJIVideoPreviewer.instance()?.adjustViewSize()
    }
}

/// Reads one photo from the card in pieces.
@MainActor
private final class Download {
    private static let patience = 15.0

    private let file: DJIMediaFile
    private var received = Data()
    private var lastPiece: TimeInterval = 0
    private var done: ((Data?) -> Void)?

    init(of file: DJIMediaFile) {
        self.file = file
    }

    /// Nil when it fails, nothing comes for a while, or the task is cancelled.
    func bytes() async -> Data? {
        await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                done = { continuation.resume(returning: $0) }
                lastPiece = Clock.now
                file.fetchData(withOffset: 0, update: .main) { data, isComplete, error in
                    onMain { self.take(data, isComplete: isComplete, failed: error != nil) }
                }
                watch()
            }
        } onCancel: {
            Task { @MainActor in self.giveUp() }
        }
    }

    private func giveUp() {
        guard done != nil else { return }
        file.stopFetchingFileData { _ in }
        finish(nil)
    }

    private func take(_ data: Data?, isComplete: Bool, failed: Bool) {
        guard done != nil else { return }
        lastPiece = Clock.now
        if let data { received.append(data) }
        if failed { return finish(nil) }
        if isComplete { finish(received) }
    }

    private func watch() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 1) {
            guard self.done != nil else { return }
            guard Clock.now - self.lastPiece < Download.patience else { return self.giveUp() }
            self.watch()
        }
    }

    private func finish(_ bytes: Data?) {
        let done = self.done
        self.done = nil
        done?(bytes)
    }
}

extension DJIAircraft: DJIVideoFeedListener, VideoFrameProcessor, DJIVideoPreviewerFrameControlDelegate {
    nonisolated func videoFeed(_ feed: DJIVideoFeed, didUpdateVideoData data: Data) {
        data.withUnsafeBytes { bytes in
            guard let start = bytes.bindMemory(to: UInt8.self).baseAddress else { return }
            // The previewer copies the bytes and only its signature says that it may change them.
            DJIVideoPreviewer.instance()?.push(UnsafeMutablePointer(mutating: start), length: Int32(bytes.count))
        }
    }

    nonisolated func videoProcessorEnabled() -> Bool { true }

    nonisolated func videoProcessFrame(_ frame: UnsafeMutablePointer<VideoFrameYUV>!) {
        guard let frame = frame?.pointee else { return }
        let now = Clock.now
        let grey = greyVideo
        guard grey.wants(at: now) else { return }
        guard let picture = GreyPicture(frame) else { return grey.skip() }
        grey.compress(picture, at: now)
    }

    nonisolated func parseDecodingAssistInfo(
        withBuffer buffer: UnsafeMutablePointer<UInt8>!, length: Int32,
        assistInfo: UnsafeMutablePointer<DJIDecodingAssistInfo>!
    ) -> Bool {
        guard let buffer, let assistInfo else { return false }
        return DJISDKManager.videoFeeder()?.primaryVideoFeed
            .parseDecodingAssistInfo(withBuffer: buffer, length: length, assistInfo: assistInfo) ?? false
    }

    nonisolated func isNeedFitFrameWidth() -> Bool { false }

    nonisolated func syncDecoderStatus(_ isNormal: Bool) {
        DJISDKManager.videoFeeder()?.primaryVideoFeed.syncDecoderStatus(isNormal)
    }

    nonisolated func decodingDidSucceed(withTimestamp timestamp: UInt32) {
        DJISDKManager.videoFeeder()?.primaryVideoFeed.decodingDidSucceed(withTimestamp: UInt(timestamp))
    }

    nonisolated func decodingDidFail() {
        DJISDKManager.videoFeeder()?.primaryVideoFeed.decodingDidFail()
    }
}
#endif
