import Foundation

/// A variant folder (docs/model-contract.md section 2): `config.json`, `tokenizer.json`, and the variant's models
/// (three in format 1; AudioEncoder and TextDecoder in format 2, which has no CrossKV), each either compiled
/// (`.mlmodelc`) or as a package (`.mlpackage`) to be compiled on first use.
///
/// Opening a folder checks everything that can be checked without loading a model: the files exist, the config
/// describes models this runtime implements, and the tokenizer's prompt tokens have the ids the config states.
package struct ModelFolder: Sendable {
    /// The models of a variant, by their file name without extension.
    package enum Model: String, CaseIterable, Sendable {
        case audioEncoder = "AudioEncoder"
        case crossKV = "CrossKV"
        case textDecoder = "TextDecoder"

        /// The models a variant of `configuration`'s format has.
        package static func models(of configuration: VariantConfiguration) -> [Model] {
            configuration.isWindowed ? [.audioEncoder, .textDecoder] : allCases
        }
    }

    package let directory: URL
    package let configuration: VariantConfiguration
    package let tokenizer: Tokenizer
    /// Where each model of the variant's format is, compiled or not.
    package let modelURLs: [Model: URL]
    /// The models the variant has, in loading order.
    package var models: [Model] { Model.models(of: configuration) }

    package init(directory: URL) throws(TranscriptionError) {
        let fileManager = FileManager.default
        var isDirectory: ObjCBool = false
        guard fileManager.fileExists(atPath: directory.path, isDirectory: &isDirectory), isDirectory.boolValue else {
            throw .modelNotFound(directory)
        }
        func requiredFile(_ name: String) throws(TranscriptionError) -> URL {
            let url = directory.appendingPathComponent(name)
            guard fileManager.fileExists(atPath: url.path) else { throw .modelNotFound(url) }
            return url
        }
        // The config decides which models the folder must hold. A folder without it is reported by its first
        // missing model, as before there were two formats.
        let configurationURL = directory.appendingPathComponent("config.json")
        guard fileManager.fileExists(atPath: configurationURL.path) else {
            for model in Model.allCases where !fileManager.fileExists(atPath: directory.appendingPathComponent(model.rawValue + ".mlmodelc").path) {
                _ = try requiredFile(model.rawValue + ".mlpackage")
            }
            throw .modelNotFound(configurationURL)
        }
        let configuration: VariantConfiguration
        do {
            configuration = try VariantConfiguration(data: Data(contentsOf: configurationURL))
        } catch {
            throw .invalidModel(directory, reason: "config.json: \(error)")
        }
        var urls: [Model: URL] = [:]
        for model in Model.models(of: configuration) {
            // A compiled model is used as it is; a package is compiled once and cached (CompiledModelCache).
            let compiled = directory.appendingPathComponent(model.rawValue + ".mlmodelc")
            if fileManager.fileExists(atPath: compiled.path) {
                urls[model] = compiled
            } else {
                urls[model] = try requiredFile(model.rawValue + ".mlpackage")
            }
        }
        let problems = configuration.incompatibilities()
        guard problems.isEmpty else {
            throw .invalidModel(directory, reason: "config.json: " + problems.joined(separator: "; "))
        }

        let tokenizer: Tokenizer
        do {
            tokenizer = try Tokenizer(contentsOf: try requiredFile("tokenizer.json"))
        } catch let error as TranscriptionError {
            throw error
        } catch {
            throw .invalidModel(directory, reason: "tokenizer.json: \(error)")
        }
        let mismatches = Self.tokenMismatches(tokenizer, configuration)
        guard mismatches.isEmpty else {
            throw .invalidModel(directory, reason: "tokenizer.json and config.json disagree: "
                + mismatches.joined(separator: "; "))
        }

        self.directory = directory
        self.configuration = configuration
        self.tokenizer = tokenizer
        self.modelURLs = urls
    }

    /// The languages the variant declares, each with a prompt token in the vocabulary, sorted by code.
    package var supportedLanguages: [Language] {
        configuration.tokens.languages.keys.sorted().map(Language.init(rawValue:))
    }

    /// The decoder prompt for `options`, after checking the options against this model.
    package func prompt(for options: TranscriptionOptions) throws(TranscriptionError) -> [Int] {
        if let language = options.language, configuration.tokens.languages[language.rawValue] == nil {
            throw .unsupportedLanguage(language)
        }
        if let limit = options.maximumTokensPerChunk, limit < 1 {
            throw .invalidOptions(reason: "maximumTokensPerChunk is \(limit); it must be at least 1")
        }
        guard options.dither.isFinite, options.dither >= 0 else {
            throw .invalidOptions(reason: "dither is \(options.dither); it must be finite and not negative")
        }
        guard let prompt = tokenizer.promptIDs(language: options.language, mode: options.mode) else {
            // The language was checked above, so the vocabulary lacks the mode's token.
            throw .unsupportedTranscriptMode(options.mode)
        }
        return prompt + options.precedingTokens
    }

    /// The tokens whose id in the tokenizer differs from the one in `config.json` (empty when all agree).
    private static func tokenMismatches(_ tokenizer: Tokenizer, _ configuration: VariantConfiguration) -> [String] {
        let tokens = configuration.tokens
        var expected: [(String, Int)] = [
            (Tokenizer.decoderStartToken, tokens.decoderStart), ("<|startofcontext|>", tokens.startOfContext),
            ("<|startoftranscript|>", tokens.startOfTranscript), ("<|pnc|>", tokens.pnc),
            (TranscriptMode.verbatim.promptToken, tokens.verbatim), (TranscriptMode.clean.promptToken, tokens.clean),
            (Tokenizer.unknownLanguageToken, tokens.unklang), (Tokenizer.endOfTextToken, tokens.eos), ("<pad>", tokens.pad),
        ]
        expected += tokens.languages.sorted { $0.key < $1.key }.map { (Language(rawValue: $0.key).promptToken, $0.value) }
        var mismatches = expected.compactMap { token, id in
            tokenizer.id(of: token) == id ? nil : "\(token) is \(tokenizer.id(of: token).map(String.init) ?? "missing"), config says \(id)"
        }
        if tokenizer.vocabularySize != configuration.decoder.vocabSize {
            mismatches.append("vocabulary of \(tokenizer.vocabularySize), config says \(configuration.decoder.vocabSize)")
        }
        return mismatches
    }
}
