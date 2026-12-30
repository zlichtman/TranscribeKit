import SwiftUI
import TranscribeKit
import UniformTypeIdentifiers

/// Use the same bytes and filename extension in the Mac save panel and the iOS exporter.
struct CaptionDocument: FileDocument {
    static var readableContentTypes: [UTType] { SubtitleFormat.allCases.map(contentType(for:)) }
    static func contentType(for format: SubtitleFormat) -> UTType {
        UTType(filenameExtension: format.rawValue) ?? .plainText
    }
    let format: SubtitleFormat
    let cues: [SubtitleCue]
    var type: UTType { Self.contentType(for: format) }
    var bytes: Data { Data(format.render(cues).utf8) }
    func filename(for title: String) -> String { title + "." + format.rawValue }

    init(format: SubtitleFormat, cues: [SubtitleCue]) {
        self.format = format
        self.cues = cues
    }

    init(configuration: ReadConfiguration) throws { throw CocoaError(.fileReadUnsupportedScheme) }

    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents: bytes)
    }
}
