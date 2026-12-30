import Foundation

/// The result of a transcription.
public struct Transcription: Sendable, Hashable, Codable {
    /// The transcript: the chunks' texts joined as the reference joins them, then post-processed if a
    /// `TranscriptPostProcessor` was given.
    public var text: String
    /// The joined chunk texts before post-processing (equal to `text` without a post-processor).
    public var unprocessedText: String
    /// One entry per chunk of audio, in order. Audio of at most 35 s is one chunk.
    public var chunks: [ChunkTranscription]
    /// The language asked for, or `nil` when the model detected it.
    public var language: Language?
    /// An on-device estimate from the unprocessed transcript, independent of the prompt.
    /// The speech model does not emit a language code. Short or uncertain text yields nil.
    /// Computed on demand using the same recognizer as TranscriptPolisher.
    public var inferredLanguage: Language? {
        PolishText.recognizedLanguage(of: unprocessedText).map(Language.init(rawValue:))
    }
    /// The transcript mode asked for.
    public var mode: TranscriptMode
    /// Where the time went.
    public var timings: TranscriptionTimings

    package init(text: String, unprocessedText: String, chunks: [ChunkTranscription], language: Language?,
                 mode: TranscriptMode, timings: TranscriptionTimings) {
        self.text = text
        self.unprocessedText = unprocessedText
        self.chunks = chunks
        self.language = language
        self.mode = mode
        self.timings = timings
    }
}

/// The transcript of one chunk of audio (at most 35 s).
public struct ChunkTranscription: Sendable, Hashable, Codable {
    /// The chunk's samples within the audio at 16 kHz (after resampling, if the input had another rate).
    public var sampleRange: Range<Int>
    /// The chunk's text, as the model wrote it.
    public var text: String
    /// The generated token ids, without the prompt and without the end-of-text token.
    public var tokenIDs: [Int]
    /// True when generation stopped at a token limit rather than at the model's end-of-text token: the text may
    /// be cut short.
    public var reachedTokenLimit: Bool
    /// True when the repetition stop (`TranscriptionOptions.stopsRepetitionLoops`) ended generation: the output
    /// fell into a loop, and the text ends in the repeats. The audio may hold more speech than the text.
    public var repetitionDetected: Bool

    package init(sampleRange: Range<Int>, text: String, tokenIDs: [Int], reachedTokenLimit: Bool,
                 repetitionDetected: Bool = false) {
        self.sampleRange = sampleRange
        self.text = text
        self.tokenIDs = tokenIDs
        self.reachedTokenLimit = reachedTokenLimit
        self.repetitionDetected = repetitionDetected
    }

    private enum CodingKeys: String, CodingKey {
        case sampleRange, text, tokenIDs, reachedTokenLimit, repetitionDetected
    }

    /// Reads results stored before `repetitionDetected` existed as `false`.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        sampleRange = try container.decode(Range<Int>.self, forKey: .sampleRange)
        text = try container.decode(String.self, forKey: .text)
        tokenIDs = try container.decode([Int].self, forKey: .tokenIDs)
        reachedTokenLimit = try container.decode(Bool.self, forKey: .reachedTokenLimit)
        repetitionDetected = try container.decodeIfPresent(Bool.self, forKey: .repetitionDetected) ?? false
    }
}

/// Wall-clock time per stage of a transcription, in seconds, summed over chunks.
public struct TranscriptionTimings: Sendable, Hashable, Codable {
    /// Seconds of audio transcribed.
    public var audioDuration: TimeInterval
    /// Decoding and resampling the audio file (0 for samples passed in at 16 kHz).
    public var audioLoading: TimeInterval
    /// Chunking, dither and log-mel features, and laying them out for the encoder.
    public var features: TimeInterval
    /// The AudioEncoder model.
    public var encoder: TimeInterval
    /// The CrossKV model.
    public var crossKV: TimeInterval
    /// The decoding loop: every TextDecoder step (prompt and generated tokens), the argmax and the cache updates.
    public var decoding: TimeInterval
    /// Turning token ids into text and joining the chunks.
    public var detokenization: TimeInterval
    /// The `TranscriptPostProcessor`, if any.
    public var postProcessing: TimeInterval
    /// The whole call for one file. For a batch, the wall-clock interval since the preceding
    /// result in input order (or the start of the call for the first result).
    public var total: TimeInterval
    /// TextDecoder calls: the prompt's six tokens and each generated token but the last, per chunk.
    public var decoderSteps: Int
    /// Tokens generated, end-of-text tokens included.
    public var generatedTokens: Int

    /// Generated tokens per second of decoding.
    public var tokensPerSecond: Double {
        decoding > 0 ? Double(generatedTokens) / decoding : 0
    }

    /// Processing time over audio duration (`total / audioDuration`): below 1 is faster than real time; its
    /// inverse is how many seconds of audio one second of processing transcribes.
    public var realTimeFactor: Double {
        audioDuration > 0 ? total / audioDuration : 0
    }

    package init(audioDuration: TimeInterval = 0, audioLoading: TimeInterval = 0, features: TimeInterval = 0,
                 encoder: TimeInterval = 0, crossKV: TimeInterval = 0, decoding: TimeInterval = 0,
                 detokenization: TimeInterval = 0, postProcessing: TimeInterval = 0, total: TimeInterval = 0,
                 decoderSteps: Int = 0, generatedTokens: Int = 0) {
        self.audioDuration = audioDuration
        self.audioLoading = audioLoading
        self.features = features
        self.encoder = encoder
        self.crossKV = crossKV
        self.decoding = decoding
        self.detokenization = detokenization
        self.postProcessing = postProcessing
        self.total = total
        self.decoderSteps = decoderSteps
        self.generatedTokens = generatedTokens
    }
}
