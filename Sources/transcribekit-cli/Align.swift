import ArgumentParser
import Foundation
import TranscribeKit

struct CaptionFormat: ExpressibleByArgument {
    let format: SubtitleFormat

    init?(argument: String) {
        guard let format = SubtitleFormat(rawValue: argument) else { return nil }
        self.format = format
    }
}

func printJSON(_ value: some Encodable) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    print(String(decoding: try encoder.encode(value), as: UTF8.self))
}

/// This command needs only the aligner. The transcription and decoder are optional.
struct Align: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Time a known transcript of up to 35 seconds of audio. Prints JSON by default.")

    @Argument(help: "A local audio file or a movie with a readable audio track.")
    var audio: String

    @Option(help: "The Nano word aligner directory.")
    var alignerDir: String

    @Option(help: "Transcript to align. Reads UTF-8 from standard input if omitted.")
    var text: String?

    @Option(help: "Spoken language code, or auto to infer spacing from the text.")
    var language = "auto"

    @Option(help: "Print subtitles (srt or vtt) instead of JSON.")
    var subtitles: CaptionFormat?

    func run() async throws {
        try await reportingErrorsPlainly {
            let url = URL(fileURLWithPath: audio)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw TranscriptionError.audioFileNotFound(url)
            }
            let transcript: String
            if let text {
                transcript = text
            } else {
                let input = FileHandle.standardInput
                guard isatty(input.fileDescriptor) == 0 else {
                    throw ValidationError("Supply a transcript with --text or pipe UTF-8 text on standard input.")
                }
                var bytes = Data()
                while bytes.count <= 32_768 {
                    guard let next = try input.read(upToCount: 32_769 - bytes.count), !next.isEmpty else { break }
                    bytes.append(next)
                }
                guard bytes.count <= 32_768 else {
                    throw ValidationError("Too much text for one 35-second alignment window.")
                }
                guard let decoded = String(data: bytes, encoding: .utf8) else {
                    throw ValidationError("The transcript must be UTF-8 text.")
                }
                transcript = decoded
            }
            guard !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ValidationError("Supply a transcript with --text or on standard input.")
            }
            let code = language == "auto" ? nil : Language(rawValue: language)
            if let code, !Language.transcribe2.contains(code) { throw TranscriptionError.unsupportedLanguage(code) }
            let aligner = try await WordAligner(modelDirectory: URL(fileURLWithPath: alignerDir))
            let result = try await aligner.align(text: transcript, contentsOf: url, language: code)
            if let subtitles {
                print(subtitles.format.render(result.subtitles), terminator: "")
            } else {
                try printJSON(result)
            }
        }
    }
}
