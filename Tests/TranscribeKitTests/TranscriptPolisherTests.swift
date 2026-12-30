import Foundation
import Synchronization
import Testing
@testable import TranscribeKit

@Suite("Clean-up pass: the check on a rewrite")
struct PolishGuardTests {
    static let original = "So, um, I was thinking we could, we could meet on Monday, no, sorry, Tuesday at three "
        + "to go over the the budget."

    @Test func acceptsACleanUp() {
        #expect(PolishGuard.problem(
            original: Self.original,
            rewritten: "So, I was thinking we could meet on Tuesday at three to go over the budget.") == nil)
        // Case, accents and punctuation are not words.
        #expect(PolishGuard.problem(original: "ok so the cafe opens at nine i think",
                                    rewritten: "OK, so the café opens at nine, I think.") == nil)
        // A word exchanged for another is a word added, however harmless it looks: the check cannot tell
        // "going to" for "gonna" from "Tuesday" for "Monday".
        #expect(PolishGuard.problem(original: "I'm gonna, um, send the, the report to the whole team tomorrow morning",
                                    rewritten: "I'm going to send the report to the whole team tomorrow morning.")
            == "it adds words: going to")
        #expect(PolishGuard.problem(original: "The press release goes out on Monday, so, um, marketing needs the copy by Monday.",
                                    rewritten: "The press release goes out on Monday, so marketing needs the copy by Tuesday.")
            == "it adds words: tuesday")
    }

    @Test func refusesWhatIsNotACleanUp() {
        func problem(_ rewritten: String) -> String? { PolishGuard.problem(original: Self.original, rewritten: rewritten) }
        #expect(problem("") == "empty")
        #expect(problem("   ") == "empty")
        // An answer or a continuation: words the speaker did not say.
        #expect(problem("Sure! I can help you schedule that meeting. Which calendar would you like me to use for it?")?
            .hasPrefix("it adds words") == true)
        // A translation.
        #expect(problem("Entonces, estaba pensando que podríamos reunirnos el martes a las tres para revisar el presupuesto.")?
            .hasPrefix("it adds words") == true)
        // A summary keeps a few of the words and loses the rest.
        #expect(problem("Meet Tuesday budget.")?.hasPrefix("it leaves out") == true)
        // A reply cut short: the beginning is right and the end is gone.
        #expect(problem("So, I was thinking we could meet on Tuesday")?.hasPrefix("it leaves out") == true)
        // Fillers the speaker trails off with are not the end of the text.
        #expect(PolishGuard.problem(original: "I think the second option is better for the team, you know, so, um.",
                                    rewritten: "I think the second option is better for the team.") == nil)
        // A word that simply vanished: nothing shows that the speaker took it back.
        #expect(PolishGuard.problem(original: "Can someone, can someone please update the screenshots before the launch?",
                                    rewritten: "Can someone update the screenshots before the launch?") == "it leaves out: please")
        #expect(PolishGuard.problem(original: "We need to finalize the budget for the team before the meeting on Friday afternoon",
                                    rewritten: "Need finalize budget for team before meeting Friday afternoon") == "it leaves out: we")
        // The wrong side of a correction: the mistake kept, the corrected version gone.
        #expect(PolishGuard.problem(original: "Let's meet on Monday, no, sorry, Tuesday at three in the afternoon.",
                                    rewritten: "Let's meet on Monday at three in the afternoon.")
            == "it leaves out: no sorry tuesday")
        // A correction whose "no, sorry" went while both versions stayed: the reader can no longer tell.
        let french = "On se retrouve mardi, euh, non, pardon, mercredi matin devant le bureau de Claire."
        #expect(PolishGuard.problem(original: french, rewritten: "On se retrouve mardi, mercredi matin devant le bureau de Claire.")
            == "it leaves out: non pardon")
        #expect(PolishGuard.problem(original: french, rewritten: "On se retrouve mercredi matin devant le bureau de Claire.") == nil)
        // A "no" that is an answer, not a correction.
        #expect(PolishGuard.problem(original: "No, I don't want to cancel, I want to, um, reschedule the meeting.",
                                    rewritten: "I don't want to cancel, I want to reschedule the meeting.") == "it leaves out: no")
        // A number the speaker did not say, or said in words.
        #expect(PolishGuard.problem(original: "the flight leaves at six from gate twenty two I think",
                                    rewritten: "The flight leaves at six from gate 22, I think.") == "it adds words: 22")
        #expect(PolishGuard.problem(original: "call me at 555 0137 before nine tomorrow morning please",
                                    rewritten: "Call me at 555 0137 before nine tomorrow morning, please.") == nil)
    }

    /// The fault that the first version let through: a rewrite that reads well and has lost a clause.
    @Test func refusesARewriteThatDropsAClause() {
        let original = "On Monday we, uh, we finish the migration, and then on Wednesday, no, sorry, on Thursday we "
            + "run the load tests."
        #expect(PolishGuard.problem(original: original, rewritten: "On Thursday we run the load tests.")
            == "it leaves out: monday finish migration and then wednesday")
        #expect(PolishGuard.problem(
            original: original,
            rewritten: "On Monday we finish the migration, and then on Thursday we run the load tests.") == nil)
        // Without a single filler in it: a clause is a clause.
        #expect(PolishGuard.problem(original: "We ship on Friday, the tests pass now, and marketing is ready.",
                                    rewritten: "We ship on Friday and marketing is ready.")
            == "it leaves out: the tests pass now")
        // A whole sentence gone from a longer text.
        let longer = "The plan is simple. We finish the migration first. Then we run the load tests on Thursday."
        #expect(PolishGuard.problem(original: longer, rewritten: "The plan is simple. Then we run the load tests on Thursday.")?
            .hasPrefix("it leaves out") == true)
    }

    @Test func acceptsWhatFillersRepeatsAndCorrectionsLeaveOut() {
        func accepted(_ original: String, _ rewritten: String) -> Bool {
            PolishGuard.problem(original: original, rewritten: rewritten) == nil
        }
        // A correction loses the one or two words that were corrected away.
        #expect(accepted("Let's meet on Monday, no, sorry, Tuesday at three in the afternoon.",
                         "Let's meet on Tuesday at three in the afternoon."))
        #expect(accepted("The invoice is for four hundred, I mean, five hundred dollars in total.",
                         "The invoice is for five hundred dollars in total."))
        #expect(accepted("The flight leaves at 6 p.m., wait, no, 6 a.m. from gate, uh, 22.",
                         "The flight leaves at 6 a.m. from gate 22."))
        // A correction that says the clause again.
        #expect(accepted("Send the draft to John, scratch that, send it to Priya.", "Send the draft to Priya."))
        // A restart says the words again, so they are not lost.
        #expect(accepted("Hi Sarah, um, thanks for the, thanks for sending the contract over to us.",
                         "Hi Sarah, thanks for sending the contract over to us."))
        #expect(accepted("We should probably, we should definitely tell the client about it today.",
                         "We should definitely tell the client about it today."))
        // A long run of nothing but fillers.
        #expect(accepted("So, um, you know, like, basically, I mean, the build is green again today.",
                         "The build is green again today."))
        // Other languages have their own.
        #expect(accepted("Also, ähm, wir treffen uns am, am Mittwoch um, äh, zehn Uhr im Büro.",
                         "Wir treffen uns am Mittwoch um zehn Uhr im Büro."))
        #expect(accepted("Eh, bueno, creo que, creo que deberíamos reunirnos el lunes, no, perdón, el martes.",
                         "Creo que deberíamos reunirnos el martes."))
        // A stutter: the word left out is the beginning of the next one.
        #expect(accepted("I, I, I think that, that's fine with, with me, honestly.", "I think that's fine with me, honestly."))
        // "like" goes where the transcript sets it apart, and stays where it is the verb.
        let design = "I like the new design, like, a lot, but, um, the logo is too small."
        #expect(accepted(design, "I like the new design a lot, but the logo is too small."))
        #expect(PolishGuard.problem(original: design, rewritten: "I the new design a lot, but the logo is too small.")
            == "it leaves out: like")
        #expect(PolishGuard.problem(original: "You know the answer already, you know, so, uh, just tell them now.",
                                    rewritten: "The answer already, just tell them now.") == "it leaves out: you know")
        #expect(PolishGuard.tokens("So, um, I like it.") == [
            .init(word: "so", breakBefore: true, breakAfter: true), .init(word: "um", breakBefore: true, breakAfter: true),
            .init(word: "i", breakBefore: true, breakAfter: false), .init(word: "like", breakBefore: false, breakAfter: false),
            .init(word: "it", breakBefore: false, breakAfter: true),
        ])
        // Japanese counts characters: a filler and a repeat go, a clause does not.
        #expect(accepted("えーと、明日の、明日の会議は、あの、三時からです。", "明日の会議は三時からです。"))
        #expect(PolishGuard.problem(original: "月曜日に移行を終えて、木曜日に負荷試験をします。", rewritten: "木曜日に負荷試験をします。")?
            .hasPrefix("it leaves out") == true)
    }

    @Test func aVocabularyTermMayReplaceItsMisspelling() {
        let original = "So the Cubernetes cluster is, um, is down again, and Dr. Nakamora is looking into it."
        let rewritten = "So the Kubernetes cluster is down again, and Dr. Nakamura is looking into it."
        // A word the speaker did not say is refused, unless the term was given.
        #expect(PolishGuard.problem(original: original, rewritten: rewritten) == "it adds words: kubernetes nakamura")
        #expect(PolishGuard.problem(original: original, rewritten: rewritten, vocabulary: ["Kubernetes", "Dr. Nakamura"]) == nil)
        // A term may not be put where other words were: half of a misheard name replaced, the rest left.
        let misheard = "and doctor knack a mora is, uh, looking into it this morning"
        #expect(PolishGuard.problem(original: misheard, rewritten: "And Dr. Nakamura a mora is looking into it this morning.",
                                    vocabulary: ["Dr. Nakamura"]) == "it leaves out: doctor knack")
        // Nor where the speaker said something else entirely.
        #expect(PolishGuard.problem(original: "We met the new director for lunch on Friday afternoon.",
                                    rewritten: "We met the new Nakamura for lunch on Friday afternoon.",
                                    vocabulary: ["Nakamura"]) == "it leaves out: director")
        #expect(PolishGuard.editDistance(Array("nakamora"), Array("nakamura")) == 1)
        #expect(PolishGuard.editDistance(Array("cubernetes"), Array("kubernetes")) == 1)
        #expect(PolishGuard.editDistance([], Array("abc")) == 3 && PolishGuard.editDistance(Array("kitten"), Array("sitting")) == 3)
    }

    @Test func comparesWordsNotCharacters() {
        #expect(PolishGuard.words("Don't — DON’T; dont!") == ["dont", "dont", "dont"])
        #expect(PolishGuard.words("Café, naïve & 3.5 kg") == ["cafe", "naive", "3", "5", "kg"])
        // Japanese and Chinese are written without spaces: every character is a word.
        #expect(PolishGuard.words("明日の会議は三時からです。") == ["明", "日", "の", "会", "議", "は", "三", "時", "か", "ら", "で", "す"])
        #expect(PolishGuard.problem(original: "えーと、明日の、明日の会議は、あの、三時からです。",
                                    rewritten: "明日の会議は三時からです。") == nil)
        #expect(PolishGuard.longestCommonSubsequence(["a", "b", "c", "d"], ["b", "x", "d"]) == 2)
        let alignment = PolishGuard.align(["a", "b", "c", "d"], ["b", "x", "d", "y"])
        #expect(alignment.kept == [false, true, false, true] && alignment.added == ["x", "y"])
        #expect(alignment.addedAt == [2, 4], "x stands where c was, y after the last word")
        // Of a word said twice, the later one is the one kept.
        #expect(PolishGuard.align(["we", "should", "we", "could"], ["we", "could"]).kept == [false, false, true, true])
    }
}

@Suite("Clean-up pass: pieces, language and the flow")
struct TranscriptPolisherTests {
    /// A stand-in for the language model: `rewrite` answers each piece, and the pieces it was given are recorded.
    final class FakeModel: Sendable {
        let received = Mutex<[String]>([])
        let instructions = Mutex<[String]>([])

        func environment(availability: TranscriptPolisher.Availability = .available,
                         languages: Set<String> = ["en", "de", "ja"],
                         rewrite: @escaping @Sendable (String) async throws -> String) -> PolishEnvironment {
            PolishEnvironment(
                availability: { availability }, supportsLanguage: { languages.contains($0) },
                rewrite: { text, instructions in
                    self.received.withLock { $0.append(text) }
                    self.instructions.withLock { $0.append(instructions) }
                    return try await rewrite(text)
                })
        }
    }

    /// What a careful model does: drops "um" and "uh" and doubled words.
    static func removeFillers(_ text: String) -> String {
        var words = text.replacingOccurrences(of: ", um,", with: "").replacingOccurrences(of: ", uh,", with: "")
            .split(separator: " ").map(String.init)
        var index = 1
        while index < words.count {
            if words[index].lowercased() == words[index - 1].lowercased() { words.remove(at: index) } else { index += 1 }
        }
        return words.joined(separator: " ")
    }

    @Test func cutsTheTextAtSentencesAndJoinsItBack() {
        let text = "First sentence here.  Second one follows it!\nA third, on a new line? And the fourth one ends it."
        #expect(PolishText.pieces(of: text) == [text], "a short text is one piece")
        let pieces = PolishText.pieces(of: text, maximumWeight: 30)
        #expect(pieces.joined() == text, "nothing is lost between pieces: \(pieces)")
        #expect(pieces.count == 4)
        #expect(pieces[0] == "First sentence here.  " && pieces[1] == "Second one follows it!\n")
        // A sentence longer than the limit is a piece of its own, not cut in the middle.
        let long = String(repeating: "word ", count: 50) + "end. Short one."
        #expect(PolishText.pieces(of: long, maximumWeight: 40).joined() == long)
        #expect(PolishText.pieces(of: long, maximumWeight: 40).count == 2)
        #expect(PolishText.pieces(of: "").isEmpty)
        // Japanese: a character weighs three (its full stop one), and sentences end at the ideographic full stop.
        let japanese = "明日の会議は三時からです。資料は今夜送ります。"
        #expect(PolishText.weight(japanese) == (japanese.unicodeScalars.count - 2) * 3 + 2)
        #expect(PolishText.pieces(of: japanese, maximumWeight: 45) == ["明日の会議は三時からです。", "資料は今夜送ります。"])
    }

    @Test func tidiesAReply() {
        // A sentence that began with a filler keeps its capital letter.
        #expect(PolishText.tidy("in the meantime, we wait.", original: "Um, in the meantime, we wait.") == "In the meantime, we wait.")
        #expect(PolishText.tidy("iPhone sales are up.", original: "iPhone sales, um, are up.") == "iPhone sales are up.")
        // And its last mark: a question stays a question, a sentence keeps its full stop.
        #expect(PolishText.tidy("Can someone update the screenshots.", original: "Can someone, um, update the screenshots?")
            == "Can someone update the screenshots?")
        #expect(PolishText.tidy("Call me before 9:30 tomorrow", original: "Um, call me before, uh, 9:30 tomorrow.")
            == "Call me before 9:30 tomorrow.")
        #expect(PolishText.tidy("no mark here", original: "no mark, um, here") == "no mark here")
        #expect(PolishText.tidy("  Reply: The plan is simple.\n") == "The plan is simple.")
        #expect(PolishText.tidy("\"The plan is simple.\"") == "The plan is simple.")
        #expect(PolishText.tidy("She said \"no\" and left.") == "She said \"no\" and left.")
        #expect(PolishText.tidy("\"Yes\", he said, \"tomorrow\"") == "\"Yes\", he said, \"tomorrow\"")
    }

    @Test func recognizesTheLanguageOnlyWhenSure() {
        #expect(PolishText.recognizedLanguage(of: "The quarterly report is due on Friday and covers revenue and costs.") == "en")
        #expect(PolishText.recognizedLanguage(of: "No więc, yyy, spotkajmy się we wtorek, yyy, o trzeciej.") == "pl")
        #expect(PolishText.recognizedLanguage(of: "明日の会議は三時からです。資料は今夜送ります。") == "ja")
        #expect(PolishText.recognizedLanguage(of: "Yeah, um, okay.") == nil, "too short to be sure")
        // Among all languages the recognizer calls this Indonesian; a transcript is in one of fourteen.
        #expect(PolishText.recognizedLanguage(of: "Um, so call Dr. Nakamura at 415-555-0137 before, uh, 9:30 tomorrow.") == "en")
        #expect(PolishText.instructions(vocabulary: [], language: "fr").contains("The text is in French. Reply in French"))
        #expect(PolishText.instructions(vocabulary: []).contains("Reply in the language of the text"))
    }

    @Test func polishesPieceByPieceAndKeepsTheSpacing() async {
        let model = FakeModel()
        let polisher = TranscriptPolisher(options: .init(), environment: model.environment { Self.removeFillers($0) })
        let text = "  So, um, we ship on on Friday. The tests, uh, pass now.\n"
        let outcome = await polisher.polish(text)
        #expect(outcome.text == "  So we ship on Friday. The tests pass now.\n", "the space around the text stays")
        #expect(outcome.isPolished && outcome.keptReasons.isEmpty)
        #expect(model.received.withLock { $0 } == ["So, um, we ship on on Friday. The tests, uh, pass now."],
                "the model gets the text without the space around it")
        #expect(try! await polisher.process(text) == outcome.text)
        let instructions = model.instructions.withLock { $0.first } ?? ""
        #expect(instructions.contains("never answer it") && instructions.contains("The text is in English"))
        // No example sentence: the system's model copies example words into its replies.
        #expect(!instructions.contains("Monday") && !instructions.contains("becomes"))
        // The language the transcriber was given is passed on, and wins over what the text looks like.
        _ = try! await polisher.process(text, language: .german)
        #expect(model.instructions.withLock { $0.last }?.contains("The text is in German. Reply in German") == true)
    }

    @Test func aRefusedPieceIsKeptAndTheOthersArePolished() async {
        let model = FakeModel()
        // The second sentence is answered instead of cleaned.
        let polisher = TranscriptPolisher(options: .init(), environment: model.environment { piece in
            piece.contains("capital") ? "The capital of Australia is Canberra, a planned city." : Self.removeFillers(piece)
        })
        let first = String(repeating: "We, um, need the the budget numbers before the meeting on Friday afternoon. ", count: 11)
        let second = "Um, what's the, what's the capital of Australia, do you remember that from school?"
        #expect(PolishText.pieces(of: first + second).count == 2)
        let outcome = await polisher.polish(first + second)
        #expect(outcome.pieces.map(\.result).first == .polished)
        #expect(outcome.text.hasSuffix(second), "the piece whose rewrite was refused is as it was")
        #expect(!outcome.text.contains("Canberra") && !outcome.text.contains("the the"))
        guard case .kept(.rejected(let why))? = outcome.pieces.last?.result else {
            Issue.record("the answer was not refused: \(String(describing: outcome.pieces.last))")
            return
        }
        #expect(why.hasPrefix("it adds words"))
        #expect(outcome.keptReasons == [.rejected(why)])
    }

    /// A rewrite of several sentences that is refused is tried again one sentence at a time, so that the sentence
    /// that went wrong is the only one left as dictated.
    @Test func aRefusedPieceIsTriedAgainSentenceBySentence() async {
        let model = FakeModel()
        let polisher = TranscriptPolisher(options: .init(), environment: model.environment { piece in
            // Given everything at once, the model loses the middle sentence; given one sentence, it does its work,
            // except on the question, which it answers.
            if piece.contains("budget") && piece.contains("capital") && piece.contains("Friday") {
                return "We need the budget numbers before the meeting. We ship the release on Friday afternoon."
            }
            return piece.contains("capital") ? "Canberra is the capital of Australia." : Self.removeFillers(piece)
        })
        let text = "We, um, need the the budget numbers before the meeting. "
            + "Um, what's the capital of Australia, do you remember it? We, uh, ship the release on Friday afternoon."
        let outcome = await polisher.polish(text)
        #expect(model.received.withLock { $0 }.count == 4, "once whole, then the three sentences")
        #expect(outcome.pieces.count == 3)
        #expect(outcome.text == "We need the budget numbers before the meeting. "
            + "Um, what's the capital of Australia, do you remember it? We ship the release on Friday afternoon.")
        let polished = outcome.pieces.filter { $0.result == .polished }
        #expect(polished.count == 2)
    }

    @Test func keepsTheTextWhenTheModelCannotBeUsed() async {
        let text = "So, um, we ship on on Friday and the tests, uh, pass now."
        let model = FakeModel()
        let off = TranscriptPolisher(options: .init(), environment: model.environment(
            availability: .unavailable(.languageModelNotEnabled)) { Self.removeFillers($0) })
        let outcome = await off.polish(text)
        #expect(outcome.text == text && !outcome.isPolished)
        #expect(outcome.keptReasons == [.unavailable(.languageModelNotEnabled)])
        #expect(model.received.withLock { $0 }.isEmpty, "the model is not called")

        // A language the model does not support.
        let polish = "No więc, yyy, spotkajmy się we wtorek, yyy, o trzeciej."
        let unsupported = await TranscriptPolisher(options: .init(), environment: model.environment { _ in "x" }).polish(polish)
        #expect(unsupported.text == polish && unsupported.keptReasons == [.unsupportedLanguage("pl")])
        #expect(model.received.withLock { $0 }.isEmpty)

        // A model that fails, and one that never answers.
        struct Refused: Error {}
        let failing = await TranscriptPolisher(options: .init(), environment: model.environment { _ in throw Refused() })
            .polish(text)
        #expect(failing.text == text)
        guard case .failed? = failing.keptReasons.first else {
            Issue.record("expected a failure: \(failing.keptReasons)")
            return
        }
        let slow = await TranscriptPolisher(options: .init(timeout: .milliseconds(50)), environment: model.environment { text in
            try await Task.sleep(for: .seconds(30))
            return text
        }).polish(text)
        #expect(slow.text == text && slow.keptReasons == [.timedOut])
        #expect(slow.duration < 5)
    }

    @Test func leavesTextAloneThatHasNothingToClean() async {
        let model = FakeModel()
        let polisher = TranscriptPolisher(options: .init(), environment: model.environment { _ in "something else entirely" })
        for text in ["", "Hello.", "Yes, okay.", "Yeah, um, okay, I guess."] {
            let outcome = await polisher.polish(text)
            #expect(outcome.text == text && !outcome.isPolished)
        }
        #expect(model.received.withLock { $0 }.isEmpty, "fewer than six words are never sent to the model")
        // A model that returns the text as it is: unchanged, not polished.
        let same = await TranscriptPolisher(options: .init(), environment: model.environment { $0 })
            .polish("The report is due on Friday afternoon.")
        #expect(same.pieces.map(\.result) == [.unchanged] && !same.isPolished)
    }

    @Test func givesTheVocabularyToTheModel() async {
        let model = FakeModel()
        let polisher = TranscriptPolisher(options: .init(vocabulary: ["Kubernetes", " Dr. Nakamura ", ""]),
                                          environment: model.environment { $0 })
        _ = await polisher.polish("The cube are netties cluster is down again.")
        let instructions = model.instructions.withLock { $0.first } ?? ""
        #expect(instructions.hasSuffix("write it like this: Kubernetes, Dr. Nakamura."))
        #expect(!PolishText.instructions(vocabulary: []).contains("names and terms"))
    }

    @Test func isAPostProcessor() async throws {
        let model = FakeModel()
        let polisher: any TranscriptPostProcessor = TranscriptPolisher(
            options: .init(), environment: model.environment { Self.removeFillers($0) })
        #expect(try await polisher.process("So, um, we ship on on Friday.") == "So we ship on Friday.")
        #expect(try await polisher.process("So, um, we ship on on Friday.", language: .english) == "So we ship on Friday.")
        // A post-processor that knows nothing of languages still works when the transcriber passes one.
        struct Upper: TranscriptPostProcessor {
            func process(_ transcript: String) async throws -> String { transcript.uppercased() }
        }
        #expect(try await Upper().process("abc", language: .french) == "ABC")
        // The system's own model: only that asking does not fail; whether it is there depends on the machine.
        _ = TranscriptPolisher.availability
        _ = TranscriptPolisher()
    }
}

/// The cases of `Fixtures/polish-cases.json` through the system's real language model. It needs a machine with
/// Apple Intelligence switched on, and its result depends on the model the system ships, so it runs only when asked
/// for: `CTK_POLISH_LIVE=1 swift test --filter PolishLive`.
@Suite("Clean-up pass: the system's language model",
       .enabled(if: ProcessInfo.processInfo.environment["CTK_POLISH_LIVE"] == "1",
                "set CTK_POLISH_LIVE=1 to run the clean-up cases through the system's language model"))
struct PolishLiveTests {
    struct Cases: Decodable {
        struct Case: Decodable {
            var id: String
            var language: String
            var input: String
            var keep: [String]?
            var drop: [String]?
            var exact: String?
            var unsupported: Bool?
        }
        var cases: [Case]
    }

    /// Whether `phrase` stands in `text` as whole words.
    static func contains(_ text: String, words phrase: String) -> Bool {
        let haystack = " " + PolishGuard.words(text).joined(separator: " ") + " "
        return haystack.contains(" " + PolishGuard.words(phrase).joined(separator: " ") + " ")
    }

    /// Whether the words of `phrase` all stand in `text`, in order, with or without other words between them: so
    /// a sentence kept as dictated, fillers and all, still has what it should keep.
    static func hasInOrder(_ text: String, wordsOf phrase: String) -> Bool {
        var wanted = PolishGuard.words(phrase)[...]
        for word in PolishGuard.words(text) where word == wanted.first { wanted = wanted.dropFirst() }
        return wanted.isEmpty
    }

    @Test func cleansTheCasesWithoutHarm() async throws {
        try #require(TranscriptPolisher.availability == .available, "the system's language model is not available here")
        let cases = try Fixtures.json("polish-cases.json", as: Cases.self).cases
        // The system's model, with its replies noted, so that a refused rewrite can be read in the report.
        let replies = Mutex<[String]>([])
        var environment = PolishEnvironment.system
        let rewrite = environment.rewrite
        environment.rewrite = { text, instructions in
            let reply = try await rewrite(text, instructions)
            replies.withLock { $0.append(reply) }
            return reply
        }
        let polisher = TranscriptPolisher(options: .init(), environment: environment)
        var report = ""
        var cleaned = 0, harmed = 0, kept = 0, seconds = 0.0
        for testCase in cases {
            replies.withLock { $0 = [] }
            let outcome = await polisher.polish(testCase.input, language: Language(rawValue: testCase.language))
            seconds += outcome.duration
            var faults: [String] = []
            var lost = false
            // Harm is a text that was changed and lost something. A text kept as dictated has lost nothing.
            if outcome.text != testCase.input {
                if let exact = testCase.exact, outcome.text != exact {
                    faults.append("changed")
                    lost = true
                }
                for phrase in testCase.keep ?? [] where !Self.hasInOrder(outcome.text, wordsOf: phrase) {
                    faults.append("lost \"\(phrase)\"")
                    lost = true
                }
            }
            for phrase in testCase.drop ?? [] where Self.contains(outcome.text, words: phrase) {
                faults.append("still has \"\(phrase)\"")
            }
            if lost { harmed += 1 } else if faults.isEmpty { cleaned += 1 }
            if !outcome.keptReasons.isEmpty { kept += 1 }
            let mark = faults.isEmpty ? "ok  " : (lost ? "HARM" : "part")
            let reasons = outcome.keptReasons.map(\.description).joined(separator: "; ")
            report += "\(mark) \(testCase.id) [\(String(format: "%.1f", outcome.duration)) s]"
                + (faults.isEmpty ? "" : " — " + faults.joined(separator: ", "))
                + (reasons.isEmpty ? "" : " — kept: " + reasons) + "\n     in : \(testCase.input)\n     out: \(outcome.text)\n"
            if !reasons.isEmpty {
                report += replies.withLock { $0 }.map { "     model said: \($0)\n" }.joined()
            }
        }
        print(report)
        print("clean-up cases: \(cleaned) of \(cases.count) fully cleaned, \(harmed) with something lost or changed, "
            + "\(kept) with a piece kept as it was, \(String(format: "%.1f", seconds)) s in all")
        // The pass must do no harm: nothing the speaker said may be lost. How much it cleans depends on the model.
        #expect(harmed == 0, "\(harmed) cases lost or changed something they should keep")
        #expect(cleaned * 10 >= cases.count * 7, "fewer than 70% of the cases were fully cleaned")
    }
}
