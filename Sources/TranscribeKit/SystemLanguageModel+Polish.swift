import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

extension PolishEnvironment {
    /// The operating system's own language model (the FoundationModels framework of iOS 26 and macOS 26), where
    /// there is one.
    package static let system = PolishEnvironment(
        availability: {
            #if canImport(FoundationModels)
            if #available(macOS 26.0, iOS 26.0, visionOS 26.0, *) {
                switch SystemLanguageModel.default.availability {
                case .available:
                    return .available
                case .unavailable(let reason):
                    switch reason {
                    case .deviceNotEligible: return .unavailable(.deviceNotEligible)
                    case .appleIntelligenceNotEnabled: return .unavailable(.languageModelNotEnabled)
                    case .modelNotReady: return .unavailable(.languageModelNotReady)
                    @unknown default: return .unavailable(.unknown)
                    }
                }
            }
            #endif
            return .unavailable(.systemTooOld)
        },
        supportsLanguage: { code in
            #if canImport(FoundationModels)
            if #available(macOS 26.0, iOS 26.0, visionOS 26.0, *) {
                return SystemLanguageModel.default.supportedLanguages.contains { $0.languageCode?.identifier == code }
            }
            #endif
            return false
        },
        rewrite: { text, instructions in
            #if canImport(FoundationModels)
            if #available(macOS 26.0, iOS 26.0, visionOS 26.0, *) {
                // The text is the user's own and is only being rewritten, which is what the permissive guardrails
                // are for: with the default ones, ordinary dictation about health or strong language is refused.
                let model = SystemLanguageModel(useCase: .general, guardrails: .permissiveContentTransformations)
                // A session per piece: the pieces must not see each other, and a session keeps what it was told.
                let session = LanguageModelSession(model: model, instructions: instructions)
                // Greedy, so that the same text gives the same result. The reply is at most as long as the text; the
                // limit only stops a model that runs away (a token is rarely shorter than a character).
                let limit = text.unicodeScalars.count + 64
                #if compiler(>=6.4)  // Xcode 27, whose SDK renamed the parameter
                let options = GenerationOptions(samplingMode: .greedy, maximumResponseTokens: limit)
                #else
                let options = GenerationOptions(sampling: .greedy, maximumResponseTokens: limit)
                #endif
                return try await session.respond(to: text, options: options).content
            }
            #endif
            throw PolishUnavailable()
        })
}

struct PolishUnavailable: Error {}
