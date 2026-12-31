import Foundation

/// What to ask the model for, and how to follow and finish a transcription.
///
/// Not `Codable`: it carries a callback and a post-processor, and its stored properties are not an archive
/// format. The defaults reproduce the reference (`transformers` with the model's own processor settings), except
/// `language`, whose default asks the model to detect the language, and three guards against known failures of
/// the model, each on by default and each with a switch (docs/model-contract.md, section 3):
///
/// - `padsShortAudio`: a chunk shorter than 1 s is padded with silence to 1 s, because the model invents
///   sentences ("Thank you.") on audio of a fraction of a second, and padding removes that.
/// - `stopsRepetitionLoops`: generation ends when the output repeats one group of 1 to 8 tokens 8 times in a row.
/// - `limitsTokensToAudioLength`: a chunk generates at most `16 + 12 per second of its audio` tokens.
///
/// On speech of 1 s or more with no repetition loop (the 57 reference cases, for one) the guards change nothing:
/// the padding applies only under 1 s, and the two stops only end generation earlier than the reference would,
/// which happens only in a loop.
public struct TranscriptionOptions: Sendable {
    /// The reference's dither amplitude.
    public static let defaultDither = 1e-5
    /// The length, in seconds, `padsShortAudio` pads a shorter chunk to.
    public static let shortAudioPaddingDuration: TimeInterval = 1

    /// The token budget of `limitsTokensToAudioLength` for a chunk of `sampleCount` samples at 16 kHz:
    /// `16 + ceil(12 * seconds)` (the model's own limit of 506 applies on top).
    public static func tokenBudget(sampleCount: Int) -> Int {
        16 + (12 * sampleCount + 15_999) / 16_000
    }

    /// The language spoken, or `nil` to let the model detect it (the prompt then carries `<|unklang|>`). Giving
    /// the language is more accurate when it is known.
    public var language: Language?
    /// The transcript style.
    public var mode: TranscriptMode
    /// Words and phrases to expect that the model may not know, such as names, product names and technical terms,
    /// spelled as they are written ("Faifman", "EBITDA", "Core ML"). A listed word is written where the audio fits it
    /// about as well as what the model would have written. A word is recognized in either case, the
    /// list's preferred. Everyday words do not belong here: the model knows them.
    ///
    /// Empty, the default, decodes exactly as without this option. With a list, a chunk is decoded by a beam search
    /// (`BeamSearch`) in the model's lanes, which takes longer than the usual decoding, and one chunk at a time. It
    /// needs a model with lane functions (format 2, since 0.3), and has no effect where the model has none.
    /// They are loaded last: until `Transcriber.waitUntilFullyLoaded()` returns, audio may be decoded without the list.
    public var vocabulary: [String]
    /// What a letter of a listed word is worth in the search, as a natural log probability.
    package var vocabularyStrength = TranscriptionOptions.defaultVocabularyStrength
    package static let defaultVocabularyStrength = 0.5
    /// How much the chunks of audio longer than 35 s overlap, in seconds, 0 to 12; 0 cuts as the original model's processor
    /// does. Not public: over 156,000 words of long audio, 8 s took the word error rate from 4.93 to 4.89% for about 30%
    /// more time. `TranscriptionEngine.secondTry` uses the joining it needs.
    package var chunkOverlap: TimeInterval = 0
    /// Tokens the model takes as already written: the text of the audio's beginning (`PrecedingSpeech`). Only for audio of
    /// one chunk. The result holds what follows them.
    package var precedingTokens: [Int] = []
    /// Amplitude of the deterministic noise added to the waveform before feature extraction, as the reference
    /// adds it (the noise is reproduced bit for bit); 0 disables it. The model's published transcripts were made
    /// with the default.
    public var dither: Double
    /// The most tokens to generate per chunk of audio (at most 35 s), not counting the end-of-text token; `nil`
    /// for no limit beyond the model's own (512 decoder positions, prompt included, which leaves 506). A chunk
    /// that reaches a limit is marked `ChunkTranscription.reachedTokenLimit`.
    public var maximumTokensPerChunk: Int?
    /// Guard: pad a chunk shorter than `shortAudioPaddingDuration` (1 s) with zeros to that length before feature
    /// extraction. Below about 0.3 s the model invents sentences, on silence and noise as on clipped speech;
    /// padded, it returns nothing for them. Under 1 s the model is unreliable either way, so this changes the
    /// text of real short speech too, for better or worse; audio of 1 s or more is never padded. Only the last
    /// chunk of long audio can be that short. `ChunkTranscription.sampleRange` keeps the chunk's own samples.
    public var padsShortAudio: Bool
    /// Guard: end a chunk's generation when its output ends in 8 consecutive repeats of the same group of 1 to 8
    /// tokens (a loop such as "funny, funny, funny, …") or in 4 of a group of up to 60 (a sentence over and over). The
    /// chunk is then transcribed again in two halves, where the model rarely loops again. If it does, the chunk is
    /// marked `repetitionDetected`, and its text keeps what was generated up to there, the repeats included.
    public var stopsRepetitionLoops: Bool
    /// Guard: limit each chunk to `min(506, 16 + ceil(12 × seconds of the chunk's audio))` generated tokens (436
    /// for a full 35 s chunk), so that a loop the repetition stop misses ends early. The fastest speech measured
    /// produces 6.8 tokens per second. A chunk stopped by it is marked `reachedTokenLimit`. Combined with
    /// `maximumTokensPerChunk`, the smaller limit applies.
    public var limitsTokensToAudioLength: Bool
    /// Called on the transcriber's own queue as the work advances: before each chunk and after each generated
    /// token. It must return quickly; it must not call back into the transcriber synchronously.
    public var progress: (@Sendable (TranscriptionProgress) -> Void)?
    /// A pass applied to the final joined text, such as `TranscriptPolisher`, which cleans up dictation with the
    /// system's language model. Its errors reach the caller unchanged. The chunks' own texts are left as the model
    /// wrote them, and `Transcription.unprocessedText` keeps the text from before the pass.
    public var postProcessor: (any TranscriptPostProcessor)?

    public init(
        language: Language? = nil,
        mode: TranscriptMode = .verbatim,
        vocabulary: [String] = [],
        dither: Double = TranscriptionOptions.defaultDither,
        maximumTokensPerChunk: Int? = nil,
        padsShortAudio: Bool = true,
        stopsRepetitionLoops: Bool = true,
        limitsTokensToAudioLength: Bool = true,
        progress: (@Sendable (TranscriptionProgress) -> Void)? = nil,
        postProcessor: (any TranscriptPostProcessor)? = nil
    ) {
        self.language = language
        self.mode = mode
        self.vocabulary = vocabulary
        self.dither = dither
        self.maximumTokensPerChunk = maximumTokensPerChunk
        self.padsShortAudio = padsShortAudio
        self.stopsRepetitionLoops = stopsRepetitionLoops
        self.limitsTokensToAudioLength = limitsTokensToAudioLength
        self.progress = progress
        self.postProcessor = postProcessor
    }
}

/// How far a transcription has come.
public struct TranscriptionProgress: Sendable, Hashable {
    /// The chunk being transcribed, from 0.
    public let chunkIndex: Int
    /// Chunks of the audio (one for audio of at most 35 s).
    public let chunkCount: Int
    /// Tokens generated so far in this chunk.
    public let tokenCount: Int
    /// The share of the audio, by samples, in the chunks finished before this one: 0 at the start, 1 when the
    /// last chunk has finished. It does not advance within a chunk, whose token count is not known in advance.
    public let fractionCompleted: Double

    package init(chunkIndex: Int, chunkCount: Int, tokenCount: Int, fractionCompleted: Double) {
        self.chunkIndex = chunkIndex
        self.chunkCount = chunkCount
        self.tokenCount = tokenCount
        self.fractionCompleted = fractionCompleted
    }
}
