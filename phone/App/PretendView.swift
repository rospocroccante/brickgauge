import CoreGraphics
import Foundation
import ImageIO

/// What the pretend camera sees: `live.jpg` in its video and `photo.jpg` in every photo.
struct PretendView {
    let live: GreyPicture
    let photo: Data

    init(folder: String) throws {
        let folder = URL(fileURLWithPath: folder, isDirectory: true)
        func read(_ name: String) throws -> Data {
            guard let bytes = try? Data(contentsOf: folder.appendingPathComponent(name)) else {
                throw Refusal("Could not read \(name) in the folder of -view")
            }
            return bytes
        }
        photo = try read("photo.jpg")
        guard let live = GreyPicture(jpeg: try read("live.jpg")) else {
            throw Refusal("live.jpg in the folder of -view is not a picture")
        }
        self.live = live
        guard photo(takenAt: Date()) != nil else {
            throw Refusal("photo.jpg in the folder of -view is not a JPEG")
        }
    }

    /// A copy with the moment in EXIF, in local time as cameras write it. The picture itself is copied
    /// without encoding it again.
    func photo(takenAt moment: Date) -> Data? {
        let format = DateFormatter()
        format.locale = Locale(identifier: "en_US_POSIX")
        format.dateFormat = "yyyy:MM:dd HH:mm:ss"
        let metadata = CGImageMetadataCreateMutable()
        let copy = NSMutableData()
        guard CGImageMetadataSetValueMatchingImageProperty(
                metadata, kCGImagePropertyExifDictionary, kCGImagePropertyExifDateTimeOriginal,
                format.string(from: moment) as CFString),
              let source = CGImageSourceCreateWithData(photo as CFData, nil),
              let type = CGImageSourceGetType(source), type as String == "public.jpeg",
              let file = CGImageDestinationCreateWithData(copy, type, 1, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageDestinationMetadata: metadata, kCGImageDestinationMergeMetadata: true,
        ]
        guard CGImageDestinationCopyImageSource(file, source, options as CFDictionary, nil) else { return nil }
        return copy as Data
    }
}

private extension GreyPicture {
    init?(jpeg: Data) {
        guard let source = CGImageSourceCreateWithData(jpeg as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
              let context = CGContext(
                data: nil, width: image.width, height: image.height, bitsPerComponent: 8, bytesPerRow: 0,
                space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
        else { return nil }
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        guard let pixels = context.data else { return nil }
        self.init(copying: pixels, width: image.width, height: image.height, bytesPerRow: context.bytesPerRow)
    }
}
