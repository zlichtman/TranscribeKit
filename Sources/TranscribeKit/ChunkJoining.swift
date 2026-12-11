/// How the texts of the chunks of long audio become one transcript (docs/model-contract.md section 4, joining).
package enum ChunkJoining {
    /// Joins chunk texts in chunk order, as `CohereAsrV2Processor.decode(..., audio_chunk_index=...)` does: chunks
    /// that are empty or only whitespace are dropped, the rest are stripped and joined with a space, or with
    /// nothing for Japanese and Chinese. For a detected language (`language` nil), with nothing when most letters
    /// are Chinese characters or kana.
    package static func join(_ transcripts: [String], language: Language?) -> String {
        let kept = transcripts.filter { !PythonText.strip($0).isEmpty }
        guard let first = kept.first else { return "" }
        let parts = [PythonText.rstrip(first)] + kept.dropFirst().map { PythonText.strip($0) }
        let withoutSpaces = language.map { !$0.separatesWordsWithSpaces }
            ?? PythonText.isMostlyChineseOrJapanese(parts.joined())
        return parts.joined(separator: withoutSpaces ? "" : " ")
    }
}
