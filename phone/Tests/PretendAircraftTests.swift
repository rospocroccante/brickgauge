import ImageIO
import XCTest
@testable import Brickgauge

@MainActor
final class PretendAircraftTests: XCTestCase {
    private var now = 500.0
    private var aircraft = PretendAircraft()

    override func setUp() async throws {
        now = 500
        aircraft = PretendAircraft()
        aircraft.start()
        aircraft.tick(at: now)
    }

    private func pass(_ seconds: TimeInterval, each: () -> Void = {}) {
        for _ in 0..<Int((seconds / 0.04).rounded()) {
            now += 0.04
            each()
            aircraft.tick(at: now)
        }
    }

    func testTakesOffInThreeSecondsToOneMetreTwenty() {
        aircraft.startTakeoff { _ in }
        pass(1.5)
        XCTAssertEqual(aircraft.state.height, 0.6, accuracy: 0.05)
        XCTAssertTrue(aircraft.state.takingOff)
        pass(1.6)
        XCTAssertEqual(aircraft.state.height, 1.2, accuracy: 0.001)
        XCTAssertFalse(aircraft.state.takingOff)
        XCTAssertTrue(aircraft.state.flying)
    }

    func testFollowsAVelocityWithALagOfFourTenths() throws {
        aircraft.startTakeoff { _ in }
        pass(3.2)
        aircraft.setControl(true) { _ in }
        let velocity = try XCTUnwrap(safe(Velocity(right: 0.5, turn: 0)))
        pass(0.4) { self.aircraft.send(velocity) }
        XCTAssertEqual(aircraft.state.velocity[1], 0.5 * (1 - exp(-1)), accuracy: 0.01)
        pass(4) { self.aircraft.send(velocity) }
        XCTAssertEqual(aircraft.state.velocity[1], 0.5, accuracy: 0.001)
        XCTAssertEqual(aircraft.state.place?[1] ?? 0, 0.5 * (4.4 - 0.4), accuracy: 0.03)
        pass(4)
        XCTAssertEqual(aircraft.state.velocity[1], 0, accuracy: 0.001)
    }

    func testForwardFollowsTheHeading() throws {
        aircraft.startTakeoff { _ in }
        pass(3.2)
        aircraft.setControl(true) { _ in }
        let turn = try XCTUnwrap(safe(Velocity(turn: 30)))
        // It goes on turning for half a second until the velocity is too old, then slows down.
        while aircraft.state.heading < 63 { pass(0.04) { self.aircraft.send(turn) } }
        pass(3)
        XCTAssertEqual(aircraft.state.heading, 90, accuracy: 3)
        let ahead = try XCTUnwrap(safe(Velocity(forward: 0.5)))
        pass(4) { self.aircraft.send(ahead) }
        XCTAssertGreaterThan(aircraft.state.velocity[1], 0.48)
        XCTAssertLessThan(abs(aircraft.state.velocity[0]), 0.1)
    }

    func testLandsAtFortyCentimetresASecondAfterConfirming() {
        aircraft.startTakeoff { _ in }
        pass(3.2)
        aircraft.startLanding { _ in }
        pass(1)
        XCTAssertEqual(aircraft.state.height, 0.8, accuracy: 0.02)
        XCTAssertEqual(aircraft.state.velocity[2], -0.4, accuracy: 0.001)
        pass(5)
        XCTAssertTrue(aircraft.state.asksToConfirmLanding)
        XCTAssertTrue(aircraft.state.flying)
        aircraft.confirmLanding()
        pass(1)
        XCTAssertFalse(aircraft.state.flying)
        XCTAssertFalse(aircraft.state.motors)
        XCTAssertEqual(aircraft.state.height, 0)
    }

    func testTheBatteryDrainsSlowly() {
        let full = aircraft.state.battery ?? 0
        aircraft.startTakeoff { _ in }
        pass(90)
        XCTAssertEqual(Double(full - (aircraft.state.battery ?? 0)), 5, accuracy: 1)
    }

    func testAPhotoTakesOneSecond() async throws {
        let start = Clock.now
        let name = try await aircraft.takePhoto()
        XCTAssertEqual(name, "DJI_0001.JPG")
        XCTAssertEqual(Clock.now - start, 1, accuracy: 0.3)
        XCTAssertEqual(aircraft.state.photosLeft, 1199)
    }

    // MARK: Pictures from a folder

    private func write(_ width: Int, _ height: Int, _ name: String, in folder: URL) throws {
        let context = try XCTUnwrap(CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        let file = try XCTUnwrap(CGImageDestinationCreateWithURL(
            folder.appendingPathComponent(name) as CFURL, "public.jpeg" as CFString, 1, nil))
        let exif = [kCGImagePropertyExifDictionary: [kCGImagePropertyExifFocalLenIn35mmFilm: 24]]
        CGImageDestinationAddImage(file, try XCTUnwrap(context.makeImage()), exif as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(file))
    }

    func testAFolderGivesTheVideoAndThePhotos() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try write(960, 720, "live.jpg", in: folder)
        try write(400, 300, "photo.jpg", in: folder)
        aircraft = PretendAircraft(view: folder.path)
        var frames: [Data] = []
        aircraft.onVideo = { jpeg, _ in frames.append(jpeg) }
        aircraft.start()
        XCTAssertNil(aircraft.state.problem)
        for _ in 0..<50 {
            pass(0.04)
            try await Task.sleep(nanoseconds: 20_000_000)
        }
        XCTAssertEqual(Double(frames.count), 20, accuracy: 2)
        let frame = try XCTUnwrap(frames.last.flatMap { UIImage(data: $0) })
        XCTAssertEqual(frame.size, CGSize(width: 960, height: 720))

        let before = Date()
        let name = try await aircraft.takePhoto()
        XCTAssertEqual(name, "DJI_0001.JPG")
        let files = try await aircraft.cardFiles(within: 1)
        let photo = await files.first?.contents()
        let source = try XCTUnwrap(CGImageSourceCreateWithData(XCTUnwrap(photo) as CFData, nil))
        let facts = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any])
        XCTAssertEqual(facts[kCGImagePropertyPixelWidth] as? Int, 400)
        let exif = try XCTUnwrap(facts[kCGImagePropertyExifDictionary] as? [CFString: Any])
        XCTAssertEqual(exif[kCGImagePropertyExifFocalLenIn35mmFilm] as? Int, 24)
        let format = DateFormatter()
        format.dateFormat = "yyyy:MM:dd HH:mm:ss"
        let taken = try XCTUnwrap(format.date(from: exif[kCGImagePropertyExifDateTimeOriginal] as? String ?? ""))
        XCTAssertEqual(taken.timeIntervalSince(before), 0, accuracy: 1.1)
    }

    func testAFolderWithoutPicturesIsSaidAndNoFolderMeansNoVideo() async throws {
        aircraft.onVideo = { _, _ in XCTFail("no folder, no video") }
        pass(1)
        try await Task.sleep(nanoseconds: 50_000_000)
        let fetched = try await aircraft.fetchPhotos(["DJI_0001.JPG"]) { _, _ in true }
        XCTAssertEqual(fetched, Fetched(missing: ["DJI_0001.JPG"]))

        aircraft = PretendAircraft(view: "/nowhere")
        aircraft.start()
        XCTAssertEqual(aircraft.state.problem, "Could not read photo.jpg in the folder of -view")
    }

    /// The only way to a `SafeVelocity`, also for a test, is through `Guard`.
    private func safe(_ velocity: Velocity) -> SafeVelocity? {
        var rules = Guard()
        var state = aircraft.state
        state.heard = 1
        state.sticksHeard = 1
        state.batteryHeard = 1
        state.flying = true
        state.takingOff = false
        state.height = 3
        rules.control(isOn: false, isOff: true, refusal: nil)
        rules.macConnected(true, at: 0)
        rules.update(state)
        rules.holdBegan(at: 0)
        _ = rules.tick(at: 1)
        rules.ask(velocity, at: 1)
        guard case let .send(safe) = rules.tick(at: 1) else { return nil }
        return safe
    }
}
