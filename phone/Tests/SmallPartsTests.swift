import ImageIO
import XCTest
@testable import Brickgauge

final class SmallPartsTests: XCTestCase {
    func testLaunchOptions() {
        let all = LaunchOptions(["app", "-pretend", "-arm", "-mac", "127.0.0.1:5601"])
        XCTAssertTrue(all.pretend)
        XCTAssertTrue(all.arm)
        XCTAssertEqual(all.mac, MacAddress("127.0.0.1:5601"))
        XCTAssertNil(LaunchOptions(["app", "-mac"]).mac)
        XCTAssertEqual(LaunchOptions(["app", "-view", "/a folder"]).view, "/a folder")
        XCTAssertFalse(LaunchOptions(["app"]).pretend)
    }

    // MARK: Models

    func testTheMini2IsNotRefused() {
        XCTAssertNil(DroneModel.refusal(of: "DJI Mini 2", isMini2: true))
    }

    func testAnyOtherAircraftIsRefusedByName() {
        XCTAssertEqual(
            DroneModel.refusal(of: "Mavic Air 2", isMini2: false),
            "This app does not fly the Mavic Air 2, only the Mini 2")
        XCTAssertEqual(DroneModel.refusal(of: nil, isMini2: false), "The aircraft has not said which model it is")
    }

    func testOnlyTheJPGCountsAsAPhoto() {
        XCTAssertTrue(PhotoName.isJPG("DJI_0425.JPG"))
        XCTAssertTrue(PhotoName.isJPG("dji_0425.jpg"))
        for other in ["DJI_0425.DNG", "DJI_0425.MP4", "DJI_0425", "", "JPG"] {
            XCTAssertFalse(PhotoName.isJPG(other), other)
        }
    }

    func testTheScreenShowsTheModel() {
        var state = AircraftState()
        state.connected = true
        func line() -> String {
            Screen(
                aircraft: state, pretend: false, mac: .looking, armed: false, landing: false, missing: [],
                letGo: nil, notice: nil).drone
        }
        XCTAssertEqual(line(), "Drone: unknown model, on the ground")
        state.model = "DJI Mini 2"
        XCTAssertEqual(line(), "Drone: DJI Mini 2, on the ground")
    }

    // MARK: Place of DJI's simulator

    func testThePlaceSettlesWhichAxisIsNorth() {
        for xIsNorth in [true, false] {
            var subject = SimulatorPlace()
            _ = subject.place(x: 0, y: 0, z: 0, latitude: 22, longitude: 113)
            let north = 4.0
            let east = -1.5
            let place = subject.place(
                x: xIsNorth ? north : east, y: xIsNorth ? east : north, z: -2,
                latitude: 22 + north / 111_320,
                longitude: 113 + east / (111_320 * cos(22 * Double.pi / 180)))
            XCTAssertEqual(place, [4, -1.5, 2])
        }
    }

    /// X and Y count from the start of the simulator, the app from where it first heard of it.
    func testThePlaceIsRightWhenTheAppIsOpenedAgainDuringARehearsal() {
        for xIsNorth in [true, false] {
            var subject = SimulatorPlace()
            for north in [2, 2.5, 3, 4, 5] {
                let east = 5.0
                let place = subject.place(
                    x: xIsNorth ? north : east, y: xIsNorth ? east : north, z: -2,
                    latitude: 22 + north / 111_320,
                    longitude: 113 + east / (111_320 * cos(22 * Double.pi / 180)))
                if north > 2 { XCTAssertEqual(place, [north, 5, 2], "X is north: \(xIsNorth)") }
            }
        }
    }

    // MARK: Zoom

    func testTheZoomIsRefusedOnlyWhenItReadsAsSomethingElse() throws {
        XCTAssertNil(try Zoom.check(1))
        XCTAssertThrowsError(try Zoom.check(1.5))
        for nothing in [nil, 0, Double.nan] { XCTAssertEqual(try Zoom.check(nothing), Zoom.unread) }
    }

    func testThePlaceWithoutCoordinatesTakesXAsNorth() {
        var subject = SimulatorPlace()
        XCTAssertEqual(subject.place(x: 1, y: 2, z: -3, latitude: 0, longitude: 0), [1, 2, 3])
    }

    // MARK: Video

    private func size(of jpeg: Data?) throws -> [Int] {
        let source = try XCTUnwrap(CGImageSourceCreateWithData(XCTUnwrap(jpeg) as CFData, nil))
        let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        XCTAssertEqual(image.colorSpace?.model, .monochrome)
        return [image.width, image.height]
    }

    func testAGreyPictureKeepsItsSizeUpToTwelveHundredEighty() throws {
        for (width, height, expected) in [(960, 720, [960, 720]), (1920, 1080, [1280, 720])] {
            let padded = [UInt8](repeating: 90, count: (width + 64) * height)
            let picture = padded.withUnsafeBytes { bytes in
                bytes.baseAddress.flatMap {
                    GreyPicture(copying: $0, width: width, height: height, bytesPerRow: width + 64)
                }
            }
            XCTAssertEqual(try size(of: picture?.jpeg()), expected)
        }
    }

    func testAtMostFifteenFramesASecondFromThirtyOrSixty() {
        for rate in [30.0, 60.0] {
            let video = GreyVideo()
            var taken = 0
            for frame in 0..<Int(rate * 10) where video.wants(at: 100 + Double(frame) / rate) {
                taken += 1
                video.skip()
            }
            XCTAssertLessThanOrEqual(taken, 151)
            XCTAssertGreaterThan(taken, 140)
        }
    }

    func testAFrameIsDroppedWhileAnotherIsCompressed() {
        let video = GreyVideo()
        XCTAssertTrue(video.wants(at: 1))
        XCTAssertFalse(video.wants(at: 2))
        video.skip()
        XCTAssertTrue(video.wants(at: 2))
    }

    // MARK: Waiting for the SDK

    @MainActor
    func testWithinGivesUpOnWorkThatNeverAnswers() async {
        do {
            let _: Int = try await within(0.1, else: "too long") {
                await withCheckedContinuation { (never: CheckedContinuation<Int, Never>) in
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { never.resume(returning: 1) }
                }
            }
            XCTFail("should have given up")
        } catch {
            XCTAssertEqual(error.why, "too long")
        }
    }

    @MainActor
    func testOnceAnswersOnce() async throws {
        var answers: [Int] = []
        let once = Once(after: 0.1, orElse: 0) { answers.append($0) }
        once.answer(1)
        once.answer(2)
        try await Task.sleep(nanoseconds: 300_000_000)
        XCTAssertEqual(answers, [1])
    }
}
