import Accelerate
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Turns decoded frames into grey JPEGs for the Mac: at most 15 a second, at most 1280 wide. A frame
/// that comes while another is being compressed is dropped.
final class GreyVideo: @unchecked Sendable {
    private static let period = 1.0 / 15

    /// Called on the main thread, and to be set there before the first frame.
    var deliver: (@MainActor (Data, TimeInterval) -> Void)?

    private let queue = DispatchQueue(label: "grey video", qos: .userInitiated)
    private let lock = NSLock()
    private var busy = false
    private var next: TimeInterval = 0

    /// To be asked before copying a frame. After a yes the frame has to be compressed.
    func wants(at now: TimeInterval) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !busy, now >= next else { return false }
        next = max(next, now - GreyVideo.period) + GreyVideo.period
        busy = true
        return true
    }

    func compress(_ picture: GreyPicture, at time: TimeInterval) {
        queue.async { [self] in
            let jpeg = picture.jpeg()
            lock.lock()
            busy = false
            lock.unlock()
            guard let jpeg else { return }
            DispatchQueue.main.async { MainActor.assumeIsolated { self.deliver?(jpeg, time) } }
        }
    }

    /// For a frame that was wanted but could not be read.
    func skip() {
        lock.lock()
        busy = false
        lock.unlock()
    }
}

/// The brightness of a frame, one byte for each pixel.
struct GreyPicture {
    static let widest = 1280
    static let quality = 0.6

    let width: Int
    let height: Int
    let pixels: Data

    /// Copies the pixels out of a buffer whose rows may be longer than the picture is wide.
    init?(copying source: UnsafeRawPointer, width: Int, height: Int, bytesPerRow: Int) {
        guard width > 0, height > 0, bytesPerRow >= width else { return nil }
        var pixels = Data(capacity: width * height)
        for row in 0..<height {
            pixels.append(source.advanced(by: row * bytesPerRow).assumingMemoryBound(to: UInt8.self), count: width)
        }
        self.init(width: width, height: height, pixels: pixels)
    }

    private init(width: Int, height: Int, pixels: Data) {
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    func jpeg() -> Data? {
        let picture = narrowed()
        guard let provider = CGDataProvider(data: picture.pixels as CFData),
              let image = CGImage(
                width: picture.width, height: picture.height, bitsPerComponent: 8, bitsPerPixel: 8,
                bytesPerRow: picture.width, space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue), provider: provider,
                decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        let result = NSMutableData()
        guard let file = CGImageDestinationCreateWithData(
            result, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
        let options = [kCGImageDestinationLossyCompressionQuality: GreyPicture.quality]
        CGImageDestinationAddImage(file, image, options as CFDictionary)
        return CGImageDestinationFinalize(file) ? result as Data : nil
    }

    private func narrowed() -> GreyPicture {
        guard width > GreyPicture.widest else { return self }
        let newWidth = GreyPicture.widest
        let newHeight = max(1, height * newWidth / width)
        var small = Data(count: newWidth * newHeight)
        let error = pixels.withUnsafeBytes { from in
            small.withUnsafeMutableBytes { to in
                var source = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: from.baseAddress), height: vImagePixelCount(height),
                    width: vImagePixelCount(width), rowBytes: width)
                var target = vImage_Buffer(
                    data: to.baseAddress, height: vImagePixelCount(newHeight),
                    width: vImagePixelCount(newWidth), rowBytes: newWidth)
                return vImageScale_Planar8(&source, &target, nil, vImage_Flags(kvImageNoFlags))
            }
        }
        return error == kvImageNoError ? GreyPicture(width: newWidth, height: newHeight, pixels: small) : self
    }
}
