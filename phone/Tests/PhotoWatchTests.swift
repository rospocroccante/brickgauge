import XCTest
@testable import Brickgauge

final class PhotoWatchTests: XCTestCase {
    private var subject = PhotoWatch(asked: 100, before: "DJI_0006.JPG")

    override func setUp() {
        subject = PhotoWatch(asked: 100, before: "DJI_0006.JPG")
    }

    /// The camera reports ten times a second and works from 100.3 to 101.
    private func shoot(answers: Bool = true, until end: Int = 1020) {
        if answers { subject.shutterAnswered(nil, at: 100.2) }
        for tenth in 1000...end {
            let now = Double(tenth) / 10
            subject.cameraReported(isWorking: now >= 100.3 && now <= 101, at: now)
        }
    }

    func testTheNameCountsOnceThePhotoIsWritten() {
        subject.shutterAnswered(nil, at: 100.2)
        subject.cameraReported(isWorking: true, at: 100.3)
        subject.cameraNamed("DJI_0007.JPG", at: 100.8)
        XCTAssertEqual(subject.verdict(at: 100.9), .waiting)
        shoot()
        XCTAssertEqual(subject.verdict(at: 102), .done(name: "DJI_0007.JPG"))
    }

    func testThreeSecondsWithoutANameMeanNone() {
        shoot()
        XCTAssertEqual(subject.verdict(at: 102), .waiting)
        XCTAssertEqual(subject.verdict(at: 104.9), .waiting)
        XCTAssertEqual(subject.verdict(at: 105.1), .done(name: nil))
    }

    func testANameWithinTheThreeSecondsCounts() {
        shoot()
        XCTAssertEqual(subject.verdict(at: 102), .waiting)
        subject.cameraNamed("DJI_0007.JPG", at: 104)
        XCTAssertEqual(subject.verdict(at: 104), .done(name: "DJI_0007.JPG"))
    }

    func testTheNameOfThePhotoBeforeDoesNotCount() {
        subject.cameraNamed("DJI_0005.JPG", at: 100.05)
        shoot()
        subject.cameraNamed("DJI_0006.JPG", at: 102)
        subject.cameraNamed("DJI_0007.DNG", at: 102)
        subject.cameraNamed("", at: 102)
        XCTAssertEqual(subject.verdict(at: 102), .waiting)
        XCTAssertEqual(subject.verdict(at: 105.1), .done(name: nil))
    }

    func testALostAnswerIsNoFailureWhenTheCameraWorked() {
        shoot(answers: false)
        XCTAssertEqual(subject.verdict(at: 102), .waiting)
        XCTAssertEqual(subject.verdict(at: 105.1), .done(name: nil))
    }

    func testAPhotoThatWasNotTakenFails() {
        subject.shutterAnswered("the card is full", at: 100.2)
        XCTAssertEqual(subject.verdict(at: 100.3), .failed("Could not take a photo: the card is full"))

        setUp()
        for tenth in 1000...1101 { subject.cameraReported(isWorking: false, at: Double(tenth) / 10) }
        XCTAssertEqual(subject.verdict(at: 110), .waiting)
        XCTAssertEqual(subject.verdict(at: 110.1), .failed("No photo on the card after 10 seconds"))
    }

    func testACameraThatFallsSilentAfterTheShutterHasWrittenNothing() {
        subject.shutterAnswered(nil, at: 100.2)
        XCTAssertEqual(subject.verdict(at: 109), .waiting)
        XCTAssertEqual(subject.verdict(at: 110.1), .failed("No photo on the card after 10 seconds"))
    }
}
