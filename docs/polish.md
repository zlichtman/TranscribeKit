# Cleaning up dictation (`TranscriptPolisher`)

A pass over a finished transcript that takes out what dictation leaves in: filler words,
repeated words, false starts, and the part of a sentence the speaker took back
("on Monday, no, sorry, Tuesday" becomes "on Tuesday"). It is the step dictation apps put
after speech recognition.

Written on 2026-12-11. Measured on one Mac (Apple M5 Pro, macOS 27.2) with the language
model that system ships. Not tried on an iPhone.

## What it is built on

- The rewriting is done by the operating system's own language model, through Apple's
  FoundationModels framework (iOS 26 and macOS 26 or later, on devices with Apple
  Intelligence switched on). Nothing leaves the device, and this package downloads no model
  for it.
- The speech models have a `clean` mode of their own, which removes fillers while
  transcribing. This pass goes further (restarts, corrections) and works on either mode's
  text.
- A language model can change more than it should. So every rewrite is checked against the
  original before it is used, and the check allows one thing only: **leaving words out**.

```swift
let options = TranscriptionOptions(mode: .clean, postProcessor: TranscriptPolisher())
let result = try await transcriber.transcribe(contentsOf: url, options: options)
result.text             // polished
result.unprocessedText  // as the speech model wrote it
```

`TranscriptPolisher.availability` says whether the system's model can be used
(`.unavailable` with the reason otherwise). Where it cannot, the pass returns every text
unchanged; a transcription never fails because of it. `polish(_:language:)` returns the text
with a record of what happened to each piece. From the command line:
`transcribekit-cli speech.wav ... --polish`, or `transcribekit-cli polish "text"`.

## How a text goes through

1. A text of fewer than six words is left alone.
2. The language is the one the caller gave the transcriber (the transcriber passes it on),
   or it is recognized from the text, among the speech models' fourteen languages only. A
   language the system's model does not support (Arabic, Greek and Polish on macOS 27.2) is
   left alone.
3. The text is cut at sentence ends into pieces of at most about 150 words.
4. Each piece goes to the model with instructions that describe the changes allowed and name
   the language to reply in. The instructions hold no example sentence (see "What went
   wrong first").
5. The reply is checked (next section). If it passes, it replaces the piece. If it fails and
   the piece has several sentences, each sentence is tried on its own, so that one sentence
   the model gets wrong does not cost the others their clean-up. A sentence that fails
   stays as dictated.

## The check

The reply and the original are compared as sequences of words, with case, accents and
punctuation set aside. Two rules:

1. **Nothing is added.** Every word of the reply is a word of the original, in the
   original's order. A word exchanged for another counts as added, and so does an answer, a
   translation, a summary in other words, or a continuation.
2. **What is left out is explained**, stretch by stretch. A word that went is explained when
   - it is a filler sound ("um", "uh", "euh", "ähm");
   - it is a filler word ("like", "so", "you know") that the transcript sets off with
     punctuation, as speech models write a filler: the "like" in ", like," may go, the one
     in "I like it" may not;
   - the speaker says it again right there (one of the six kept words before or after), or
     it is the beginning of the next word (a stutter).

   Other words may go only as what a correction or a restart takes back: at most two in a
   stretch (four characters in Chinese and Japanese), and only if the stretch shows that it
   is one, by a correction word after them ("no", "sorry", "I mean") or by a word the
   speaker says again. A correction word itself goes only together with what it takes back.

What this refuses, with the message the check gives:

| Reply | Refused because |
| --- | --- |
| "Tuesday" where the speaker said "Monday" | it adds words: tuesday |
| "going to" for "gonna", "22" for "twenty two" | it adds words |
| a sentence or a clause missing | it leaves out: ... |
| "please" missing, with nothing taking it back | it leaves out: please |
| "On Monday at three" for "on Monday, no, sorry, Tuesday at three" | it leaves out: no sorry tuesday |
| "mardi, mercredi matin" for "mardi, euh, non, pardon, mercredi matin" | it leaves out: non pardon |
| "I don't want to cancel" for "No, I don't want to cancel" | it leaves out: no |
| a reply cut short, a summary, an answer to a question in the text | one of the two |

What it cannot see: whether the punctuation is right. A reply that passes can still have a
comma left where a filler was.

The lists of fillers and correction words cover the speech models' languages and are in
`PolishGuard`. They only spare a reply a refusal: a filler missing from them counts as a
word that vanished, and the text then stays as dictated.

**Vocabulary.** `TranscriptPolisher.Options(vocabulary: ["Kubernetes", "Dr. Nakamura"])`
gives the model names and terms to spell as written. The check lets such a term replace
only words that nearly spell it ("Cubernetes", "Nakamora"), not stand where something else
was said.

## What was measured

47 texts written as a speech model writes dictation (`Tests/TranscribeKitTests/Fixtures/
polish-cases.json`): fillers, repeats, restarts, corrections of days, amounts and times,
questions and instructions that must stay text, texts with nothing to clean, numbers and
names, a paragraph and a long dictation, and nine texts in other languages. Each lists what
must still be there and what must be gone. Run with
`CTK_POLISH_LIVE=1 swift test --filter PolishLiveTests`.

| Result on macOS 27.2 | Texts |
| --- | ---: |
| As it should be: cleaned, or untouched where nothing was to clean | 39 of 47 |
| Something the speaker said lost or changed | 0 |
| The model's reply refused by the check, the text kept as dictated | 5 |
| Cleaned only in part or not at all by the model, nothing lost | 3 |

- Time: 0.2 to 0.6 s for one or two sentences, 1 s for a paragraph of five sentences, and
  4.9 s for a dictation of nine sentences, whose reply as a whole was refused and which was
  then done sentence by sentence.
- The five refused:
  - a question whose reply expanded "what's" to "what is" (added words);
  - an instruction to write a poem: the model began the poem (added words);
  - a request to translate a sentence: the model translated it (added words);
  - a sentence the model cut after its first clause (left out the rest);
  - a French correction where the model removed "non, pardon" and kept both days.
- The three the model did not finish: an English restart ("thanks for the, thanks for
  sending") that lost only its comma, a Korean text that kept one of its three fillers, and
  a Chinese text that came back unchanged.
- End to end on spoken audio (the system voice reading a text with fillers, 15 s, through
  `nano-fp16`): verbatim keeps everything; the speech model's `clean` mode drops the "um"s
  and two of three repeats; with this pass the third repeat and a stray comma go as well,
  in 0.9 s. A correction that the speech model wrote across a sentence end ("on Monday. No,
  sorry, Tuesday") stayed as it was.

## What went wrong first

Worth knowing for anyone who puts a small language model behind dictation:

- **The model copies the instructions' examples into its replies.** The first instructions
  showed "on Monday, no, sorry, Tuesday" becoming "on Tuesday". Given an unrelated text with
  a Monday in it, the model wrote Tuesday. Given "I think we should, uh, ship it on Friday",
  it replied "We could meet on Friday", words from another example. The instructions now
  describe the changes and contain no example sentence.
- **"Mostly the same words" is not a safe check.** The first check allowed a rewrite to
  change one or two words and to lose up to two thirds of the text. It passed the Monday
  that became a Tuesday and a paragraph that had lost a sentence. Allowing no added word at
  all, and requiring a reason for every word left out, is what holds.
- **Left alone, the model answers and translates.** A question in the text gets an answer,
  "translate this into French" gets French, French and German dictation came back in
  English. Naming the language in the instructions fixed the last; the first two are caught
  by the check, and the text stays as dictated.
- **Language recognition needs the list of possible languages.** Asked among all languages,
  the system's recognizer took a short English sentence with a Japanese name in it for
  Indonesian. It is now asked among the speech models' fourteen.

## Limits

- It needs Apple Intelligence: a recent device, iOS 26 or macOS 26, and the feature
  switched on. Elsewhere it does nothing.
- What comes out depends on the model the system ships, which changes with system
  updates. The check does not: whatever the model does, a reply is used only if it is the
  speaker's words with explained omissions.
- It is conservative. About one text in six in the test set stayed as dictated, in whole or
  in part. It does not reformat (no lists, no paragraphs), and it does not carry out spoken
  commands.
- The test set is small and was written for this purpose, mostly in English. It is not a
  measurement on recorded speech.
- Not tried on an iPhone, and not together with live dictation in the library (the demo
  app applies it once to the final text).
