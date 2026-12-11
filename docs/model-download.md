# Models downloaded on first use (`HuggingFaceModelStore`)

Assignment J, round 4 (2026-12-10). Design, usage and verification of the store that downloads a
model variant from a Hugging Face repository on first use, verifies it, and loads it from disk
with no network afterwards. Three independent reviews followed:
- `work.nosync/experiments/model-download-review/review.md`, of commit 1a65694;
- `review-2.md`, of the fixes, commit 8945e77;
- `review-3.md`, of the versioned design, commit c233f1a.

This page describes the state after the fixes for all three.

## Status

- 2026-12-10, evening: first version, committed as 1a65694.
- Late evening: fixes for the first review, committed as 8945e77.
- Night: fixes for the second review (constant-memory hashing, immutable versions), committed as
  c233f1a.
- Later that night: fixes for the third review, committed as ab49a07.
- Then: **the pinned mark needs no lock** (the gap raised in the third round's report). A pinned
  store marks the version it is given with an empty marker file created under its shared lease,
  no variant lock; the deleter checks the marker after taking the exclusive lease. See "The pinned
  marker" below.
- Then, committed as 116b06c; the fourth review's verdict was "ship after two small fixes":
  **fixes for the fourth review done** (G1 to G4, below under "Fourth review"). It also found the
  cause of the two failures this report could not explain.
- Third-review fixes, as summarized at the time:
  - The major finding (one `current` per variant, shared by every revision and moved by every
    install) is replaced by one ref per branch or tag, and pinned stores never touch refs.
  - Clean-up distinguishes superseded branch versions from pinned versions.
  - Leases are taken on the version's own `manifest.json`.
  - Versions are named by the full hash.
  - Each finding is listed with its test under "Third review". All checks below pass. Nothing
    committed.

## README section, ready to paste

> ### Download a model on first use
>
> Instead of downloading a variant folder by hand, let the library fetch it from Hugging Face
> the first time it is needed. Every file is checked against the size and SHA-256 that the
> variant's manifest lists. The copy is kept in `Application Support/TranscribeKit/Models`
> (excluded from backups) and used from there on every later launch, with no network:
>
> ```swift
> let store = HuggingFaceModelStore(repository: "Pentode/cohere-transcribe-2.0-coreml",
>                                   revision: "<commit>")   // a full commit hash pins the files
> let transcriber = try await Transcriber(model: "nano-fp16", store: store) { progress in
>     if let download = progress.download { print(Int(download.fractionCompleted * 100), "%") }
> }
> ```
>
> - To download ahead of time (for example from a "Download" button), call
>   `try await store.directory(for: "nano-fp16") { progress in ... }`. An interrupted download
>   resumes where it stopped. `fractionCompleted` covers both passes over the bytes: writing
>   them and verifying their SHA-256.
> - Each downloaded version is a folder of its own whose files never change, so a model being
>   loaded is never modified underneath.
>   - Only a full commit hash as `revision`, or a pinned manifest (`manifestSHA256`), is exact. The
>     store then gives exactly those files, and needs no network once they are on disk.
>   - A branch or a tag (treated like a branch) keeps the version it resolved to at first use
>     until the app calls `try await store.update("nano-fp16")`. That installs the newer version
>     beside the old one, downloading only the files that changed. Each branch or tag has its own
>     record, so two stores on different revisions never hand each other their files.
> - Old versions:
>   - A version that only branches used, and that none uses any more, is deleted at the next
>     install, update or `store.removeUnusedFiles()`, once no running process uses it. A process
>     keeps the versions it was handed until it exits.
>   - A version a pinned store was given is kept until the app calls
>     `try store.removeOtherVersions(of: "nano-fp16")`. Call it after a successful load, to
>     reclaim what earlier releases of the app pinned.
> - `store.downloadedModels()` lists the versions on disk with their sizes;
>   `try store.remove("nano-fp16")` deletes a variant; `store.unfinishedDownloads()` shows what
>   interrupted downloads left.
> - Download failures throw `ModelDownloadError` (no network, repository or model not found, not
>   enough space, ...), each with a message that says what to do.
> - The files are as trustworthy as the repository and the TLS connection to it. To fix the exact
>   files at build time, pin each variant's manifest SHA-256 (`manifestSHA256: ["nano-fp16": "..."]`).
>
> From the command line (`HF_TOKEN` in the environment for a private repository):
>
> ```sh
> transcribekit-cli clip.wav --model nano-fp16 --repo Pentode/cohere-transcribe-2.0-coreml --language en
> transcribekit-cli download --model nano-fp16 --repo Pentode/cohere-transcribe-2.0-coreml [--update]
> ```

(The README's "Models are not downloaded automatically yet" limitation would then go.)

## Contract changes needed

None are required: the store reads the manifest exactly as `ctk.package` writes it today. If
the manifest is to become part of `docs/model-contract.md`, this is the proposed section (new
section, after the variant folder section). It is unchanged since the second review.

> ### Published variant manifest (`manifest.json`)
>
> A published variant folder holds `manifest.json`, written by `python -m ctk.package`. It is
> the download list: a runtime that fetches the variant reads nothing else to know what to
> fetch. It is at most 1 MB. Fields a runtime relies on:
>
> - `format_version`: integer, `1`. A runtime refuses another value.
> - `variant`: the variant's name, equal to its folder name in the repository. Variant names are
>   letters, digits, `.`, `_` and `-`, not starting with `.`.
> - `total_size`: integer bytes, the exact sum of the `size` of every entry of `files`.
> - `files`: one entry per file of the folder except `manifest.json` itself, each
>   `{"path", "size", "sha256"}`:
>   - `path` is relative to the variant folder with `/` separators: no empty, `.` or `..`
>     component, no leading `/`, no backslash or NUL;
>   - paths are unique when compared ignoring case and Unicode normalization, and none is both a
>     file and the folder of another;
>   - no path is `manifest.json` or `.transcribekit-download.json`, in any case;
>   - `size` is in bytes; `sha256` is 64 lowercase hexadecimal digits.
>
> Other fields (`source_repo`, `models`, `compiler`, ...) are informational. A repository
> serves the folder at `<repo>/<variant>/` under any revision; a runtime fetches
> `<variant>/manifest.json` first, then each listed path at the commit the manifest response
> names (`X-Repo-Commit`). The manifest is authenticated only by TLS and by trust in the
> repository; an app can pin its SHA-256. The SHA-256 of the manifest identifies a version of the
> variant: two revisions with the same manifest have the same files.

## Result

```swift
import TranscribeKit

let store = HuggingFaceModelStore(repository: "OWNER/NAME", revision: "<commit>")
let transcriber = try await Transcriber(model: "nano-fp16", store: store) { progress in
    if let download = progress.download {                              // step == .downloading
        print(download.completedBytes, download.verifiedBytes, "of", download.totalBytes)
    }
}
let text = try await transcriber.transcribe(contentsOf: audioURL).text
```

The first call downloads the variant's version:
- the manifest first, then each file;
- into a staging folder, under a per-variant lock that other processes respect;
- every file's SHA-256 computed from the bytes on disk under that lock, in constant memory;
- the folder installed in one step as `<owner>--<name>/<variant>/<manifest SHA-256>/`, whose
  files never change afterwards.

Later calls find the version on disk in about a millisecond and make no request.

Measured:
- **Nano, end to end**: the real `nano-fp16` release folder over a local HTTP server (one transfer
  cut off and resumed): 888,431,683 bytes downloaded and loaded in 4.4 to 5.8 s, and the transcript
  equals the PyTorch reference.
- **2B (second review's pass)**: the real `2b-fp32` release folder (8.51 GB) downloaded by the
  release-built command-line tool from a local server in 4.2 s, with a **peak memory footprint of
  32 MB** (`/usr/bin/time -l`). The reviewer measured 16 MB for hashing the 7.9 GB encoder with the
  fixed code (7,555 MB before).

## How to use it

### In an app

- `HuggingFaceModelStore(repository:revision:directory:endpoint:token:manifestSHA256:)`:
  - `repository`: `"owner/name"`, required, no default (the name is not decided yet). Each part
    is letters, digits, `.`, `_` and `-`, not starting with `.`, without `--`. Every call checks
    it.
  - `revision`: `"main"` by default. Only a full commit hash (40 hex digits) pins the files; a
    tag is treated like a branch. For a shipped app, pin the commit it was tested with.
  - `directory`: the models folder, `HuggingFaceModelStore.defaultDirectory` by default.
  - `endpoint`: `https://huggingface.co` by default (a mirror, or a loopback server in tests).
  - `token`: for a private or gated repository only.
  - `manifestSHA256`: optional, per variant (`["nano-fp16": "<sha256>"]`). It pins the exact
    manifest and, through its hashes, the exact files.
- Download ahead of time, with progress:
  `try await store.directory(for: "nano-fp16") { p in bar.value = p.fractionCompleted }`.
  `fractionCompleted` covers both passes, the write and the verification.
- Load, downloading first if needed: `Transcriber(model: "nano-fp16", store: store, progress:)`.
  Its progress callback gets `.downloading` steps (with `download: ModelDownloadProgress`)
  before the `.loading` and `.warmingUp` steps.
- Update: `try await store.update("nano-fp16")` returns `true` if the version this store gives
  changed. Folders already handed out stay as they are.
- One call: `try await transcribe(audioURL, model: "nano-fp16", store: store)`.
- List and remove:
  - `try store.downloadedModels()` gives each complete version (name, version, folder,
    `isCurrent` = the one this store gives, `isPinned`, size, revisions, commits, date);
  - `try store.remove("nano-fp16")` deletes every version of a variant. It throws
    `downloadInProgress` while a download of it runs, and `modelInUse` while another process uses
    one of its versions;
  - `try store.removeOtherVersions(of: "nano-fp16")` deletes every version except the one this
    store gives, pinned ones included, skipping versions another process uses. Call it after a
    successful load in an app that owns its models folder (every iOS app);
  - `try store.unfinishedDownloads()` lists what interrupted downloads left;
    `try store.removeUnusedFiles()` deletes that and the superseded branch versions no process
    uses.
  - These are synchronous file operations; for multi-gigabyte folders, call them off the main
    thread.
- Errors:
  - `ModelDownloadError` (below);
  - `CancellationError` when the task is cancelled;
  - after the download, the usual `TranscriptionError` of loading.

### Command line

```sh
SPM="$HOME/Library/Caches/TranscribeKit/spm"
"$SPM/release/transcribekit-cli" clip.wav --model nano-fp16 --repo OWNER/NAME \
    [--revision <branch|tag|commit>] [--models-dir <folder>] --language en
"$SPM/release/transcribekit-cli" download --model nano-fp16 --repo OWNER/NAME [--update]
```

- `--model` with `--repo` replaces `--model-dir`. Exactly one of the two is accepted, for both
  `transcribe` and `live`.
- `download` fetches a variant without transcribing and prints its version folder. With
  `--update` it asks the server first and installs a newer version beside the old one.
- Output: progress on standard error ("X of Y on disk, Z verified (n %)"; one line rewritten in
  place on a terminal, a line per tenth otherwise); results on standard output.
- Environment:
  - `HF_TOKEN` holds a token for private repositories. It is read only from the environment (an
    argument would show in the process list and the shell history) and is never printed.
  - `HF_ENDPOINT` names a mirror, as for Hugging Face's own tools.
- Errors print one plain line and exit with status 1.

## Design

### Files

| File | What |
| --- | --- |
| `ModelStore.swift` | `ModelStore` gains `directory(for:progress:)` with a default implementation; `ModelDownloadProgress` (bytes on disk and bytes verified); the one-call `transcribe(_:model:store:options:)` |
| `HuggingFaceModelStore.swift` | the public store: configuration, layout, which version to give (`localCopy`), refs, leases handed out, recording resolutions, `update`, listing, removal and clean-up, the receipt, the injectable environment |
| `VariantDownload.swift` | one download of one variant under its lock: manifest, pin, an installed version or a new one (staging, reuse, verification, free space, files, retries, install), recording the resolution |
| `FileDownload.swift` | one file: resume with `Range`/`If-Range`, a lock on the partial file, size cap, SHA-256 from the disk, move into place |
| `DownloadFiles.swift` | the variant lock (`flock`, with a device/inode check), the version leases (on each version's `manifest.json`), constant-memory hashing, `F_BARRIERFSYNC`, atomic writes, full-disk detection |
| `HTTPClient.swift` | `URLSession` with a session delegate: streamed bodies, `Accept-Encoding: identity`, redirect rules, token scoping |
| `DownloadCoordinator.swift` | one download per variant folder at a time in a process, shared by callers of the same repository, revision, pin and mode |
| `ModelManifest.swift` | decoding and validation of `manifest.json` |
| `ModelDownloadError.swift` | the error type, with structured values |
| `ModelDiscovery.swift` | the `.downloading` loading step; `ModelDescription` names a version folder by the variant in its receipt |
| `Transcriber.swift` | `init(model:store:)` forwards download progress |

No third-party dependency: `URLSession`, `CryptoKit`, `Synchronization`, `Darwin`. Swift 6 strict
concurrency; no `@unchecked Sendable` in the library code.

### Layout on disk

One folder per repository; in it, one folder per variant; in that, one folder per installed
version, and the refs of the branches and tags:

```
<models>/<owner>--<name>/<variant>/<version>/                 a version: its files, manifest.json, the receipt
<models>/<owner>--<name>/<variant>/refs/<SHA-256 of revision>  a branch's or tag's ref: {"revision": ..., "version": ...}
<models>/<owner>--<name>/<variant>/pins/<version>               an empty marker: a pinned store was handed this version
<models>/<owner>--<name>/.downloads/locks/<variant>.lock        the variant's lock (lowercased name; never deleted by the store)
<models>/<owner>--<name>/.downloads/staging/<variant>/          the version being assembled from verified files
<models>/<owner>--<name>/.downloads/parts/<variant>/            partial files <sha256>.part and their validators <sha256>.json
```

- **Version folders.** `<version>` is the full SHA-256 (64 hex digits) of the version's
  `manifest.json`, compared in full wherever a version is looked up or reused. Two revisions with
  the same manifest share a version.
  - The contents of a version's files never change.
  - A repair may replace a damaged folder with identical bytes, and the receipt is rewritten
    (atomically) when a commit, revision or pin is recorded.
- **Refs.** A ref's file name is the SHA-256 of the revision string, in hex. That is free of
  collisions, of characters a file name cannot hold, and of case problems: `Beta` and `beta` are
  two files also on a case-insensitive volume. The file repeats the revision, and a reader checks
  it. Refs are written atomically (a temporary file renamed over the old one).
- **Leases.** They are taken on the version's own `manifest.json`, so there are no separate
  lease files, and deleting `.downloads` cannot defeat them.
- **Scope.** `remove`, `removeOtherVersions`, the listings and the clean-up act on the store's
  own repository only. Repository names cannot contain `--`, so `<owner>--<name>` maps back to
  one repository.

### The receipt

`<version>/.transcribekit-download.json`, written only after every file's SHA-256 has been
computed from the disk under the lock, made durable, then installed with the folder:

```json
{"format": 1, "repository": "...", "variant": "...", "revision": "<asked for at download>",
 "commits": ["<the most recent 32 commits known to have this manifest>"],
 "revisions": {"<branch or tag>": "<when it last resolved to this version>"},
 "manifestSHA256": "<the folder's name>", "downloadedAt": "..."}
```

- `revisions` lets a store find its version when its ref is missing (F2).
- Whether a pinned store was given the version is not in the receipt: the marker
  `<variant>/pins/<version>` is the single source of truth (see below).
- `commits` is capped at the most recent 32 (F8).
- A receipt of another format does not count.

### Which version `directory(for:)` gives

Only a full commit hash and a manifest pin are exact; a tag is treated like a branch.

| Store | Version on disk (no network) | Otherwise |
| --- | --- | --- |
| `manifestSHA256` for the variant | the version folder named by the pin | download at `revision`; refused unless the manifest has the pinned hash |
| `revision` a full commit hash | the version whose receipt lists that commit | one manifest request at that commit. If an installed version has that manifest, the commit is recorded in its receipt and it is returned, with no file downloaded. Otherwise the version is installed, reusing identical files from other versions. Without network: `offline`, never another commit's files |
| a branch or tag | the version this revision's ref names; if the ref is missing or unreadable, the complete version most recently resolved for this revision (per receipts), and the ref is rewritten | download at `revision`, install, write this revision's ref |

- A pinned store (by commit or manifest) never reads or writes a ref, and marks the version it is
  given with the pinned marker (below).
- A branch or tag store reads and writes only its own revision's ref. The version resolved at
  first use stays in use until `update(_:)` is called on a store of that revision.
- Before returning a folder, the store takes this process's lease on it and re-checks that the
  version is complete.
- After a local hit, a branch or tag store rewrites a missing or stale ref only if the variant
  lock is free at once, so that a local-first call never waits behind another download; if it is
  busy, that is left for the next call (the ref is only a cache of what the receipts say). A
  pinned store's mark needs no lock at all (below).

### The pinned marker

A pinned store marks the version it is handed by creating the empty file
`<variant>/pins/<version>` (`open` with `O_CREAT`): atomic, idempotent, and no variant lock is
needed. It does so right after it holds its shared lease on the version (and has re-checked that
the version is complete), and before it returns the folder. If the marker cannot be created, the
folder is not handed out.

A deleter (automatic clean-up) already holds the variant lock. It takes the exclusive lease, and
only then checks for the marker; if the marker exists, it keeps the version. The orderings:
- **The pinned store's shared lease comes first.** The deleter cannot take the exclusive lease
  while the pinned process runs. By the time it can, the process has exited, and the marker was
  written before the folder was returned, so the deleter finds it.
- **The deleter's exclusive lease comes first.** The pinned store's shared lease is refused, so
  it does not hand the folder out (and writes no marker). It takes the download path, which waits
  for the variant lock and finds or reinstalls the version.
- **The pinned process dies after taking the lease but before writing the marker.** It never
  returned the folder, so nothing was promised; the version may then be deleted like any other.

There is no window in which a version handed to a pinned store can be deleted automatically. The
marker goes with its version in `removeOtherVersions(of:)`, and with everything else in
`remove(_:)`; `downloadedModels()` reports `isPinned` from it.

"Pinned" means "handed to a pinned store at some time", not "wanted by a pinned store now". So a
marker left behind for a version that was removed outside the store (a user or another tool
deleting the version folder but not `pins/`) still marks that version. If the version is ever
reinstalled, the marker keeps it from automatic clean-up. That errs toward keeping, and
`removeOtherVersions(of:)` clears it.

### Updates

`update(_:)` takes the lock and fetches the manifest at the store's revision:
- if that version is installed, it records the resolution (and, for a branch or tag, rewrites
  the ref);
- otherwise it installs the version beside the others, reusing identical files (cloned and
  re-hashed), and records it.

It returns whether the version this store gives changed. It never changes a folder a caller may
be reading, so files read during an update all come from one version. A pinned store's update
installs its pinned version if it is missing, and touches no ref.

### Old versions and clean-up

- **Leases.** A process that is handed a version folder takes a shared `flock` on that version's
  `manifest.json` and keeps it until it exits. A version handed out therefore stays protected
  until then, so a long-running process keeps the old versions it used until it restarts (F5).
- **Deleting.** A version is deleted only by someone who takes an exclusive, non-blocking lock on
  that same file and deletes the folder while holding it, that is when no process (this one
  included) uses it.
- **Two classes of version:**
  - **Superseded branch versions**: installed only for branches or tags, named by no ref any
    more (an update moved the ref on), and never handed to a pinned store. These are deleted
    automatically when no process uses them, after every install and update and in
    `removeUnusedFiles()`, not at once.
  - **Pinned versions**: handed to a pinned store at least once (their marker exists). These
    are never deleted automatically, because a pinned app that is not running still wants its
    version. They go with `remove(_:)`, or with `removeOtherVersions(of:)`. That deletes every
    version except the one this store gives, skipping versions another process uses, and the
    refs that named deleted versions. An app that owns its models folder (every iOS app) calls
    it after a successful load, to reclaim what its earlier releases pinned.
- **`remove(_:)`** first gives up this process's own leases on the variant (the app asked for the
  removal; a `Transcriber` that loaded a version keeps working, though a load still in progress
  may fail). It then fails with `modelInUse` if another process holds a lease.
- **No race.** A process takes its lease before it re-checks that the version is complete, and a
  deleter deletes only while it holds the exclusive lock. A version therefore cannot be handed
  out while it is being deleted.

### What "complete" means, and what it costs

A version is complete when:
1. the receipt decodes, with format 1;
2. it names this repository and this variant (both compared ignoring case);
3. its `manifestSHA256` equals the folder's name and the SHA-256 of the `manifest.json` on disk;
4. every listed file is a regular file of its listed size.

Cost: two small reads and one `stat` per file; about a millisecond for the whole
`directory(for:)` call, no request, no progress callback.

What it detects:
- a missing or truncated file;
- an edited manifest;
- a folder under a name that is not its manifest's hash;
- a receipt of another repository, variant or format.

What it does not detect:
- damage that keeps a file's size;
- extra files;
- data never written before a power loss (narrowed by syncing before the receipt).

A damaged version is repaired to the same bytes by the next call. A file damaged without a change
of size makes Core ML fail to load; `remove(_:)` and a new download fix it. Reused files are
always re-hashed, so such a file is never carried into a new version.

### Download

Under the lock:

1. **Re-check** (`directory(for:)`): another process or job may have installed the version while
   this one waited.
2. **Manifest**: fetched at the store's revision, at most 1 MB, enforced while it streams.
   - It must match the variant's pin, if any.
   - It is validated before anything is written (see the contract text).
   - Its `variant` must equal the name asked for.
   - The commit (`X-Repo-Commit`, used only if it is 40 lowercase hex digits) fixes the
     revision for the file URLs.
3. **Installed already?** If the version (by full hash) is installed and complete, nothing is
   downloaded; the resolution is recorded (see the table above).
4. **Staging**: a staging folder holding another manifest is emptied.
   - Files that any installed version lists with the same size and SHA-256 (whatever their path)
     are cloned in.
   - Every staged file is hashed from the disk, with progress; a mismatch deletes it.
5. **Free space**: the bytes still to fetch plus a margin of max(10 % of the variant, 256 MB)
   must be available, else `insufficientSpace(required:available:)`. No file has been requested
   at that point.
6. **Each file** streams into its partial file, which is locked (`flock`) while it is written,
   never into memory and never past the manifest's size. When all its bytes are there, its
   SHA-256 is computed from the disk (after `F_BARRIERFSYNC`), with progress, and only a match is
   moved into staging.
7. **Install**:
   - The receipt is written and made durable.
   - The staging folder becomes `<variant>/<version>` with `renamex_np`: `RENAME_EXCL`, or
     `RENAME_SWAP` over a damaged copy of the same version, which is then deleted.
   - The resolution is recorded: for a branch or tag, its revision in the receipt and its ref;
     a pinned store writes its marker when the folder is handed out.
   - This process's lease is taken, and superseded branch versions no process uses are deleted.

**Memory.** Hashing reads with `read(2)` into one 8 MB buffer reused for every piece, so memory
does not grow with file size. Writes receive the pieces URLSession delivers, one delegate
callback at a time. No other loop reads or writes bytes.

### Resume

- A transfer that breaks keeps its partial file. Next to it, `<sha256>.json` records the
  validator (a strong `ETag`, else `Last-Modified`) and whether the response was content-encoded.
- The next attempt asks for `Range: bytes=<n>-` with `If-Range: <validator>`:
  - `206` whose `Content-Range` starts at `<n>`, ends inside the file and has the file's total:
    the bytes are appended. A 206 that ends early keeps its bytes, and the next request
    continues after them.
  - `200` (a server that ignores `Range`, or a failed `If-Range`): the file is written from the
    first byte.
  - A 206 that does not fit, a 416, an encoded 206, an encoded earlier response, or a body that
    cannot be decoded: the partial file is discarded and the file is fetched from byte 0 at once.
- A SHA-256 mismatch after a resume fetches the file once more from byte 0 before reporting
  `checksumMismatch`.
- Every request sends `Accept-Encoding: identity`. The redirect handler builds the redirected
  request from the original, so `Range`, `If-Range` and `Accept-Encoding` reach the content host.

### Retries, cancellation, concurrency

- **Retries**: transient failures are retried after 1, 2, 4, 8 and 16 s.
  - Transient: a dropped connection, a timeout, a bad server response, a short response, HTTP
    408, 429 and 5xx.
  - The count starts again only after an attempt that got the file further on disk than any
    attempt before, so a server that keeps sending the same short body gives up.
  - No network, and hosts that cannot be found or reached, give `offline` at once.
- **Cancellation**: cancelling the calling task returns `CancellationError` at once. That
  includes a wait for the lock (it is polled every 20 ms) and a wait between retries. The last
  waiting caller cancels the transfer; the bytes received are kept.
- **In a process**: callers of the same variant folder, repository, revision, pin and mode share
  one download; others wait for it, then do their own.
- **Across processes**: the variant lock (an exclusive `flock`) is held from before the re-check
  until the install. The system releases it if a process dies.
  - After locking, a taker checks that the path still names the file it locked (device and
    inode), and starts again if not. That closes the race with a lock file deleted between open
    and lock.
  - No file lock can stop a second process if the lock file is deleted while it is held. The
    partial file is therefore locked too while it is written, so two writers can never share one
    file.
- **Locks that look held for a moment (`LockRetry`).** On macOS a `flock` belongs to the open file,
  not to the descriptor. While any thread of the process launches a child (Foundation's
  `Process`, `posix_spawn`), the child holds copies of all the parent's descriptors for a moment,
  until it execs, so a lock this process has just closed can still be held. Every non-blocking
  lock this process may itself have just released is therefore retried a few times before it
  counts as held: up to 5 attempts, 20 ms apart, so at most 80 ms of waiting. That covers a
  lease, a deletion's exclusive lease, the variant lock in `remove`, `removeOtherVersions` and
  clean-up, and a partial file.
  - The wait stops at once if the calling task is cancelled.
  - It is too short to matter when another process really holds the lock.
  - `VariantLock.acquire`, which polls every 20 ms anyway, and the ref rewrite after a local hit,
    which must not wait, do not retry.
  - `finish()`, which hands out a version just found complete under the variant lock, tries its
    lease again up to 5 times, 50 ms apart, before failing with `storageFailed(.lock)`.
- **A lease held across a repair.** A lease already held counts only while the path still names
  the file it locked (device and inode). A repair replaces the folder, and so `manifest.json`,
  with identical bytes in a new file, and the lease is then taken on the new file too. The old
  descriptor is kept until release, which is harmless.

### Progress

`ModelDownloadProgress` carries:
- the variant name;
- `completedBytes`: bytes on disk, from files downloaded or reused;
- `verifiedBytes`: bytes whose SHA-256 has been checked from the disk;
- `totalBytes`;
- `currentFile`;
- `fractionCompleted` = (completed + verified) / (2 × total): it covers the write pass and the
  verify pass.

Every byte passes twice, written and then verified, so the bar keeps moving while gigabytes are
hashed, reused files included. It is sent at most every 0.1 s and at each file's start and end,
from the download's task, never on the main thread (tested).

For `Transcriber(model:store:)`, `ModelLoadingProgress` has a step `.downloading` with an optional
`download` field.

### Storage location

The default is `Application Support/TranscribeKit/Models` on both platforms. On macOS that is
`~/Library/Application Support/...` for a tool and the container for a sandboxed app.

- Not `Caches`: iOS deletes caches when storage runs low.
- Staging and partial folders, and therefore every installed version, are excluded from backups.
  The chosen root is never marked.
- `directory:` and `--models-dir` override the location.

### Safety

- **HTTPS only.** Plain HTTP is accepted only when the endpoint itself is a loopback HTTP
  endpoint. A redirect from HTTPS to plain HTTP is never followed, not even to `127.0.0.1`.
- **Names**: the repository and variant names are validated before any file operation.
- **Manifest paths**: validated before anything is written.
- **Size cap**: a file never grows past its declared size.
- **Token**: sent only to the endpoint's own origin (scheme, host, port); never in descriptions,
  dumps, errors or logs; on the command line read only from `HF_TOKEN`.
- **URLs in errors** carry no user, password, query or fragment.
- **What authenticates the files**:
  - The manifest is trusted because it arrives over TLS from the endpoint and the repository's
    owner is trusted.
  - The SHA-256 values protect against damage and mix-ups, not against a malicious repository,
    mirror or TLS-breaking proxy.
  - A commit pin trusts what the server serves for that commit.
  - A manifest pin (`manifestSHA256`) fixes the exact files end to end.

### Errors

A separate `ModelDownloadError`, so that switches over `TranscriptionError` keep compiling (the
demo app needed no change). Its values are structured:

| Case | When |
| --- | --- |
| `offline` | no network, host unreachable; a dropped connection that persists; a commit pin that needs the server when it cannot be reached |
| `repositoryNotFound(repository:)` | no such repository, or private or gated without a valid token (`RepoNotFound`) |
| `revisionNotFound(repository:revision:)` | `RevisionNotFound`; an empty revision |
| `modelNotFound(name:repository:revision:)` | no `<name>/manifest.json` (404, `EntryNotFound`) |
| `accessDenied(repository:)` | 401, 403, `GatedRepo` |
| `fileNotFound(path:)` | a listed file answers 404 |
| `checksumMismatch(path:)` | the SHA-256 from the disk differs, also after a fetch from byte 0 |
| `sizeMismatch(path:expected:received:)` | a declared length or a stream that does not fit |
| `invalidManifest(ManifestProblem)` | `tooLarge`, `unreadable`, `unsupportedFormat`, `otherVariant`, `noFiles`, `badPath`, `duplicatePath`, `fileAndFolder`, `negativeSize`, `badHash`, `wrongTotal`, `notThePinnedManifest` |
| `insufficientSpace(required:available:)` | before the download, with the free space; or the disk filled during it: `available` is `nil` and the message says the disk is full, how much more is needed, and that the bytes received are kept |
| `serverError(statusCode:)` | another status, or a transient one that persisted |
| `transferFailed(URLError.Code)` | a transport failure that persisted or is not transient |
| `insecureURL(URL)` | a non-HTTPS endpoint or redirect (URL without query) |
| `invalidRepositoryName(String)` | not `owner/name` with valid parts (every call, before any file operation) |
| `invalidModelName(String)` | a name outside `[A-Za-z0-9._-]`, or starting with `.` |
| `downloadInProgress(name:)` | `remove` while a download holds the variant's lock |
| `modelInUse(name:)` | `remove` while another process holds a lease on a version |
| `storageFailed(operation:path:)` | another file failure, including a partial file locked by another writer; the path is relative to the models folder |

### What is left on disk

| Situation | Left on disk | Seen by | Reclaimed by |
| --- | --- | --- | --- |
| a version a ref names, or this store gives | `<variant>/<version>/` | `downloadedModels()` (`isCurrent` for this store) | `remove(_:)` |
| a superseded branch version (after an update) | `<variant>/<version>/` while a process holds its lease (until that process exits) | `downloadedModels()` | the next install or update, or `removeUnusedFiles()`, once no process uses it; `remove(_:)` |
| a pinned version | `<variant>/<version>/` and its marker `<variant>/pins/<version>` (`isPinned`) | `downloadedModels()` | `removeOtherVersions(of:)` from a store that gives another version, or `remove(_:)` (each deletes the marker with the version); never automatically |
| a ref | `<variant>/refs/<hash>` (small) | | `remove(_:)`; `removeOtherVersions(of:)` when its version goes |
| download interrupted, cancelled, failed (not on a size or hash mismatch), or the process died | staging and partial files of that variant | `unfinishedDownloads()` | the next download of it (resumes), `removeUnusedFiles()`, `remove(_:)` |
| crash between swapping a repaired version in and deleting the damaged copy | the damaged copy in `staging/<variant>` | `unfinishedDownloads()` | the next download (emptied or reused), `removeUnusedFiles()` |
| crash between installing a version and writing its ref | the version, named by no ref | `downloadedModels()` | the next call finds it by its receipt's `revisions` and writes the ref |
| size or SHA-256 mismatch | nothing of that file | | |
| always | `.downloads/locks/<variant>.lock` (empty) | | never deleted (deleting a lock others may wait on is unsafe) |

## Fourth review (commit 116b06c): findings, one by one

The reviewer's ReviewTests4 cases that the fixes needed are in the suite, adapted, in
`Tests/TranscribeKitTests/ModelDownloadLockTests.swift`.

- **G2: spurious lock failures while the process spawns processes.** This was the cause of both
  unexplained failures. Fixed as decided:
  - `LockRetry` (up to 5 attempts, 20 ms apart, cancellable) is used in `VersionLeases.take`,
    `whileUnused`, `VariantLock.acquireNow` (`remove`, `removeOtherVersions`, clean-up) and
    `PartialFile.init`.
  - `finish()` retries a refused lease on a version just found complete (up to 5 times, 50 ms
    apart).
  - Tests:
    - `aLockHeldForAMomentIsTakenAndOneHeldThroughoutIsRefusedSoon`. The "still held" condition is
      injected with another open file that holds the lock and frees it after 5 ms (from a thread
      of its own, since a dispatch queue lagged past the window under load). The lock is taken; a
      lock held throughout is refused after 60 to 500 ms; a cancelled task returns at once.
    - `everyNonBlockingLockToleratesAMomentaryHolder`: the same for a lease, a deletion's
      exclusive lease, the variant lock and a partial file.
    - `aFreshVersionsLeaseRefusedForAMomentIsRetried`: `finish()`, with the lease refused for
      150 ms, longer than one retry window.
  - The tests that launch processes (the command-line tool, `python3`, `hdiutil`,
    `/usr/bin/time`) now run alone among the download tests. They take a test gate
    (`SpawnGate`) exclusively, and every other download test takes it shared, through
    `withTimeLimit(spawns:)`. No other test target spawns.
  - **Stress under real spawning** (opt-in with `CTK_SPAWN_STRESS=1`; a thread of the test process
    launches `/usr/bin/true` in a loop):
    - `theDeleterHookLoopUnderSpawning`, the logic of `aVersionBeingDeletedIsNotHandedOut`: 600 of
      600 OK in each of two runs, with 197,357 and 205,171 processes spawned meanwhile. Before the
      fix the reviewer measured 22 and 28 failures in 600.
    - `removeUnderSpawning`, `remove(_:)` right after a hand-out: 600 of 600 removed in each of two
      runs, with 9,940 and 9,962 processes spawned. Before: `modelInUse` once in 400.
    - Log: `work.nosync/experiments/model-download/r6-spawn-stress.log`.
- **G1: a repair lost this process's lease.** Fixed: a cached lease is checked against the path
  (device and inode), and if a repair put a new `manifest.json` there, the lease is taken on the
  new file too. Test: `aRepairDoesNotLoseTheLease` (ReviewTests4, adapted). The inode changes,
  the repaired manifest cannot be locked exclusively, and the version survives a later update in
  the same process.
- **G3: a stale marker pins a reinstalled version.** Documented under "The pinned marker":
  "pinned" means "handed to a pinned store at some time", and `removeOtherVersions(of:)` clears a
  stale marker.
- **G4: two unprotected checks.**
  - W2: `aRefUnderAnotherNameIsIgnored`. A ref copied under another revision's file name is not
    listed and resolves nothing.
  - W10: `aManifestThatCannotBeOpenedKeepsItsVersion`, the reviewer's
    `exhaustedDescriptorsKeepASupersededVersion` with its expectation reversed. Instead of
    exhausting descriptors, which would disturb the tests running in parallel, the manifest is made
    unreadable: it fails to open with `EACCES`, not `ENOENT`, and the superseded version is kept.
    Once the manifest is readable again, the version is deleted.
- **Mutations** (`mutate.py`, private copy; logs `mutations-review4*.log`), each caught:
  - G2 (one attempt only) by the two retry tests;
  - G2b (`finish()` without its retry) by `aFreshVersionsLeaseRefusedForAMomentIsRetried`. It
    survived until that test was added;
  - G1 (a cached lease trusted without the inode check) by `aRepairDoesNotLoseTheLease`;
  - W2 by `aRefUnderAnotherNameIsIgnored`;
  - W10 by `aManifestThatCannotBeOpenedKeepsItsVersion`.

Results after the last change (logs `r6-*`):
- `swift build --build-tests` with **0 warnings**; release build; iOS compile check.
- **207 tests in 26 suites pass**: 2 runs without the model variables, and 3 runs with them and
  the end-to-end test.
- End to end alone 3 of 3: 888,431,683 bytes in 4.3 to 6.3 s; resumed at the 104,857,600 bytes
  sent.
- **The download suites, 20 runs in a row: 0 failures** (91 tests each).
- The disk-image test passes.
- The demo app builds for macOS and iOS.
- No build fetched swift-argument-parser.

## Third review (commit c233f1a): findings, one by one

The reviewer's ReviewTests3 cases are in the suite, adapted, in
`Tests/TranscribeKitTests/ModelDownloadRefTests.swift`.

- **F1, major: one `current` per variant, shared by every revision and moved by every install.**
  Fixed as decided.
  - `current` is replaced by one ref per branch or tag: `<variant>/refs/<SHA-256 of the revision>`.
    The file repeats the revision, which a reader checks, and it is written atomically.
  - A branch or tag store reads and writes only its own ref; a pinned store (by commit or
    manifest) never reads or writes one. The docs say plainly that only a full commit hash and a
    manifest pin are exact, and that a tag is treated like a branch.
  - Clean-up has two classes of version:
    - superseded branch versions (named by no ref, never pinned) are deleted automatically when
      no process uses them;
    - versions handed to a pinned store are recorded as pinned (in the receipt at first; since the
      follow-up, by a marker file) and kept until
      `remove(_:)` or the new `removeOtherVersions(of:)`. That call deletes every version except
      the one this store gives, skipping those another process uses, plus the refs that named
      them. The docs say when to call it: after a successful load, in an app that owns its models
      folder.
  - Tests:
    - `twoBranchesDoNotShareAVersion` (ReviewTests3 `twoBranchesShareOneCurrent`);
    - `aPinnedInstallDoesNotMoveABranchStore` (`aPinnedInstallDoesNotMoveCurrent`), for both
      kinds of pin;
    - `refsAreKeptApartByRevision` (`Beta` and `beta`);
    - `pinnedVersionsStayUntilRemoveOtherVersions`;
    - `anUpdateBackToAnInstalledVersionMakesItCurrent` (a pinned update does not move the branch
      store);
    - `anotherCallFindsTheVariantOnDiskWithoutAnyRequest` (another branch is not handed main's
      version).
- **F2: a missing ref forced a request.** Fixed. Receipts record the revisions a version was
  resolved for, with the time. With no usable ref, the store takes the complete version most
  recently resolved for its revision and rewrites the ref. Tests:
  - `aMissingRefWithAVersionOnDiskWorksOffline`: ref deleted, or garbled; offline, no request,
    ref rewritten;
  - `aBadRefIsNeverHandedOut` (`aBadCurrentIsNeverHandedOut`): a ref naming another revision,
    another variant's version, a missing version, `../../x`, or garbage is never handed out.
- **F3: a lease file deleted while held.** Fixed as decided. The lease is a shared `flock` on the
  version's own `manifest.json`, and the deleter takes the exclusive lock on that same file before
  removing the folder. There are no separate lease files any more. Tests:
  - `aLeaseOnTheVersionSurvivesDeletionOfDownloads` (`aLeaseFileDeletedWhileHeld`): `.downloads`
    is deleted while this process holds the lease, and the version is kept;
  - the lease tests with a real second process (`oldVersionsAreDeletedOnlyWhenNoProcessUsesThem`,
    `anInstallDeletesOnlyUnusedOldVersions`, `pinnedVersionsStayUntilRemoveOtherVersions`) now
    lock the manifest.
- **F4: 80-bit version names.** Fixed: version folders are named by the full 64-digit SHA-256 of
  the manifest, and the receipt's full hash must equal the folder's name. Test:
  `aVersionFolderIsBoundToItsManifestsFullHash`. The same files under a name sharing the 20-digit
  prefix, or under another 64-digit name, are not a version.
- **F5: versions pile up in a long-running process.** Documented as decided: a version handed out
  stays protected until the process exits. That is stated in the type's documentation, in
  `VersionLeases`, under "Old versions and clean-up", and in the README section.
- **F6: "never changes".** The wording is now: a version's files never change in content; a
  repair may replace the folder with identical bytes, and the receipt is rewritten when a commit,
  revision or pin is recorded. It is used in the type's documentation, the layout section and the
  README section.
- **F7: unprotected checks.** Each now has a test:
  - V4, the completeness re-check after the lease: `aVersionDamagedJustBeforeTheLeaseIsNotHandedOut`.
    A test hook (`Environment.beforeLease`) removes a file just before the lease, so the store
    must not hand the folder out; it repairs the version.
  - V5, refusal while a version is being deleted: `aVersionBeingDeletedIsNotHandedOut`. The hook
    holds the exclusive lock on the manifest, as a deleter would, through the fast path and the
    re-check under the lock. The store goes to the server (one manifest request) and gets the
    version once the deleter gives up.
  - V8, atomic ref write: `aRefIsReplacedAtomically`. A reader that opened the old ref reads it
    whole and unchanged after the update.
  - V9, the pin in the local path: `aPinnedVersionOnDiskNeedsNoRequest`. The second call and an
    offline store make no request.
  - V13, the folder name bound to the manifest: `aVersionFolderIsBoundToItsManifestsFullHash`.
  - V3 and V15, the inode re-checks, guard race windows that no test opens on purpose (agreed in
    the review); their mutants survive.
- **F8: an unbounded commit list.** Fixed: a receipt keeps the most recent 32 commits. Test:
  `aReceiptKeepsTheMostRecentCommits` (40 recorded, the last 32 kept).
- **The reviewer's API remarks.**
  - `fractionCompleted` covering both passes is now said in the README section and under
    Progress.
  - "Old versions are deleted at the next install, update or clean-up call, not at once" is said
    in the type's documentation, the README section and "Old versions and clean-up".
  - `remove(_:)` documents that a load still in progress may fail.

## Second review (commit 8945e77): findings, one by one

(History. Since the third review, `current` is replaced by per-revision refs, leases are on each
version's `manifest.json`, and version folders carry the full hash; see above.)

The reviewer's ReviewTests2 cases are in the suite, adapted to the new API, in
`Tests/TranscribeKitTests/ModelDownloadReviewTests.swift` and `ModelDownloadLocalServerTests.swift`.

- **N1, critical: memory grew with the size of every file hashed.** Fixed.
  - `hashFileOnDisk` reads with `read(2)` into one reused 8 MB buffer, checks for cancellation
    between reads, and reports progress.
  - I looked for the same pattern elsewhere and found none. The writes receive URLSession's
    delegate pieces, drained per callback, and no other loop reads files. The test servers' loops
    are test code.
  - Tests:
    - `downloadingAGigabyteFileKeepsMemoryConstant` runs a real `transcribekit-cli download` of a
      variant with a 1 GiB file, in a process of its own, measured with `/usr/bin/time -l`.
      - The peak footprint was 28 to 50 MB across runs; the limit is 100 MB.
      - The mutation that brings back the old `FileHandle.read` loop fails it (N1 in the table).
    - An earlier in-process version of this test hashed a 4 GiB sparse file. Alone, the footprint
      went from 8 MB to 19 MB. But the measure is process-wide: in one full-suite run, with the
      model tests loading Core ML in parallel, it read 13 to 81 MB, and once it exceeded the limit.
      I replaced it with the separate-process test rather than loosen the limit.
  - 2B measurement: the full `2b-fp32` download (8.51 GB) by the release-built command-line tool
    from `local_hub.py` peaked at a **32 MB** footprint (`/usr/bin/time -l`: `peak memory
    footprint 32162464`, `maximum resident set size 45268992`; 4.17 s;
    `r3-2b-fp32-download-time.txt`). The 8.51 GB scratch copy was deleted.
- **N2 and N3, major: one mutable folder per variant.** Fixed by the design change decided:
  immutable version folders, `current`, exact commit pins, `update` beside the old version,
  leases, and deletion of unused old versions (all described above).
  - N2 test: `aCommitPinNeverReturnsAnotherCommitsFiles`. A store pinned to another commit, with
    `main`'s version on disk:
    - offline, it throws `offline`;
    - online, it makes one manifest request at that commit and downloads only the changed file;
    - then it works offline with no request;
    - a commit whose manifest equals an installed version makes one manifest request, downloads
      no file, and records the commit in that version's receipt.
  - N3 tests:
    - `filesReadDuringAnUpdateAllComeFromOneVersion`: the reviewer's mixed-read test; every file
      read from the folder handed out before the update is the old version's.
    - `updateFetchesWhatChangedAndDirectoryForDoesNot`.
    - `anUpdateCancelledOrFailingLeavesTheVersionInUse` (ReviewTests2).
    - `oldVersionsAreDeletedOnlyWhenNoProcessUsesThem` and
      `anInstallDeletesOnlyUnusedOldVersions`, the lease tests. A real second process
      (`/usr/bin/python3` holding a shared `flock` on the lease file) keeps a version from being
      deleted or removed (`modelInUse`). Once it ends, the version is deleted by the next install
      or by `removeUnusedFiles()`, and `remove` succeeds.
  - Folder names: `ModelDescription(directory:)` takes the name from the receipt in a version
    folder, otherwise the folder's name, as `LocalModelStore` needs
    (`aVersionFolderIsDescribedByItsVariantName`). The loading path uses `config.json`'s variant.
    The command line prints the folder and derives no name from it.
- **N4, minor: a lock file deleted while held.** Fixed as decided, plus one more defence.
  - After `flock`, the taker compares `fstat` with `stat` of the path (device and inode), and
    reopens and retries if they differ.
  - That closes the race with a deletion between open and lock. It cannot stop the reviewer's
    scenario: once the held file is deleted, a newcomer legitimately locks the new file.
  - Each partial file is therefore also locked (`flock`, non-blocking) while it is written. A
    second writer fails at the partial file before it sends a request, with
    `storageFailed(operation: .lock, ...)`.
  - Test: `aLockFileReplacedWhileHeldStillKeepsOneWriter` (the reviewer's scenario with the lock
    file replaced). The second store fails before requesting the file, the partial file is
    untouched, and the first installs a correct copy.
  - The inode check itself guards a race window that a test cannot open on purpose; its mutation
    survives (N4 in the table).
- **N5, minor: the manifest pin applied to every variant.** Fixed: `manifestSHA256` is a
  dictionary by variant name. Tests: `theManifestPinIsPerVariant`, `aPinnedManifestIsEnforced`.
- **N6, minor: no progress while files were verified.** Fixed with `verifiedBytes` (my choice: a
  second byte count rather than a phase, so that one bar covers both passes). Reused files report
  progress too.
  - Tests:
    - `updateFetchesWhatChangedAndDirectoryForDoesNot` checks that progress moves while the
      reused large file is verified, before the download completes;
    - `downloadsAndVerifiesAMultiFileVariant` checks that `verifiedBytes` increases and ends at
      the total.
  - The 2B run above shows it on the command line: 51 % to 90 % while the 7.9 GB file was hashed.
- **N7, minor: the full-disk message contradicted itself.** Fixed: on `ENOSPC`, `available` is
  `nil`, and the message reads "The disk is full: about X more is needed ...; what was downloaded
  so far is kept." Test: `aWriteFailingForAFullDiskKeepsTheBytesAndSaysSo`.
- **N8, minor: the repository was not validated before building paths.** Fixed.
  `validate(repository:)` (owner/name; each part letters, digits, `.`, `_`, `-`, not starting
  with `.`, no `--`) runs first in every operation. Test: `refusesInsecureEndpointsAndBadNames`
  checks 11 bad names against `directory(for:)`, `update`, `remove`, `downloadedModels`,
  `unfinishedDownloads` and `removeUnusedFiles`: each throws `invalidRepositoryName`, makes no
  request and creates no folder.
- **N9, minor: test gaps.** Fixed:
  - Every async test of the download suites runs under `withTimeLimit` (30 s by default, 10 s
    for the encoded-response tests). swift-testing's `.timeLimit` counts whole minutes, so a
    regression that hangs now fails in seconds.
  - Full-disk rules without a disk image (L7, L8): `aWriteFailingForAFullDiskKeepsTheBytesAndSaysSo`
    injects a writer that takes 120,000 bytes, then fails with `ENOSPC`.
  - L6: `anEncoded206IsRefusedAtItsHead` (the encoded body never ends, so accepting it would
    hang).
  - L6b: `anEncodedResponseIsNotResumed` (a range request would stall).
  - L24: `aVersionCopiedIntoAnotherVariantIsNotTrusted`.
  - L13 (the retry-progress rule) now fails in seconds through the time limit.
- **N10, minor: test helpers built with Swift 6 warnings.** Fixed: `LocalHub` no longer mutates a
  captured var. After touching every test file, `swift build --build-tests` prints no warning.
- **ReviewTests2 cases**, all in the suite:
  - `r1` is `twoStoresWithTheirOwnCoordinatorsTakeTurns`;
  - `lockFileRemovedWhileHeld` is `aLockFileReplacedWhileHeldStillKeepsOneWriter`;
  - `aCallerWaitingForTheLockCanBeCancelled`;
  - `r2r3` is in `refusesAManifestPathOutsideTheVariant` and `validatesTheManifest`;
  - `r4` is `aRedirectToPlainHTTPIsRefused`;
  - `r6` is `aMismatchAfterAResumeIsRetriedOnceFromTheFirstByte`;
  - `r7` is `aDiskThatFillsDuringTheDownloadKeepsTheBytes` (opt-in disk image) plus the injected
    version;
  - `r8` is `aCompressingServerDoesNotWedgeAResume`;
  - `aCommitPinIsHonouredWhenAnotherCopyIsOnDisk` is `aCommitPinNeverReturnsAnotherCommitsFiles`;
  - `anUpdateCancelledOrFailingLeavesTheOldCopy` is `anUpdateCancelledOrFailingLeavesTheVersionInUse`;
  - `filesReadDuringAnUpdateComeFromOneRevision` is `filesReadDuringAnUpdateAllComeFromOneVersion`;
  - `removeUnfinishedDownloadsSkipsARunningDownload` is `removeUnusedFilesSkipsARunningDownload`;
  - `theDownloadDoesNotRunOnTheMainActor`;
  - `hashingALargeFileDoesNotGrowMemory` is `hashingAMultiGigabyteFileUsesConstantMemory` (a
    sparse file instead of the 2B weights);
  - `aProcessKilledWhileHoldingTheLock`: a real CLI process killed with SIGKILL; the lock is
    free at once, and the download resumes from the kept bytes.
  - That test failed by its own time limit for two reasons, both in the test, now fixed:
    - It waited for 3 MiB on disk, but the server pauses after sending 3 MiB, and what reaches the
      disk before the pause can be a little less (2,881,088 bytes in one run). It now waits for
      2 MiB.
    - It then hung in 2 of 5 runs of the download suites, inside `Process.waitUntilExit()` after
      the kill: that call waits on a run loop, and it stalled when called from a concurrency
      thread. A watchdog print placed after it never ran, which located the hang.
    - The test helpers (`CLIProcess`, `LeaseHolder`) now poll `isRunning` asynchronously. The
      suites then passed in 10 of 10 and later 5 of 5 runs.

## First review (commit 1a65694): findings, one by one

Every finding of the first review is listed with its fix and the test that now covers it. The tests
called R1 to R8 are the reviewer's, brought into the suite.

- **C1, critical: two processes could install a corrupt file.** Fixed as decided:
  - An exclusive `flock` on `.downloads/locks/<variant>.lock` is held for the whole download and
    install (`VariantLock`). Completeness is re-checked once the lock is held.
  - The receipt is written only after the SHA-256 of every file to be installed has been
    computed from the disk under the lock. Downloaded files are hashed when complete; staged and
    reused files are hashed before use. "Every file verified by SHA-256" is now true.
  - Tests:
    - `twoProcessesTakeTurns` starts two real `transcribekit-cli download` processes on one
      models folder, against a server that ignores Range. The second starts 1.6 s before the
      first has finished the large file. It waits, makes no request, and prints the same folder.
      There is one transfer of the large file, and every installed file equals the source.
    - `twoStoresWithTheirOwnCoordinatorsTakeTurns` is R1, two coordinators in one process.
    - `aDamagedFileIsNotCarriedIntoANewVersion` covers reused files.
- **M1: a resume against a compressing server wedged.** Fixed:
  - `Accept-Encoding: identity` on every request, carried across redirects.
  - An encoded response is also marked not resumable, an encoded 206 restarts the file, and a
    body that cannot be decoded discards the partial file.
  - Tests:
    - `aCompressingServerDoesNotWedgeAResume` is R8, with an in-suite gzip server (`LocalHub`)
      that cuts the first transfer; it checks every request sent `identity` and the resume
      answered `[200, 206]`.
    - `theServerCompressesForAClientThatAcceptsGzip` is the control: the same server does send
      gzip to a default URLSession.
- **M2: a full disk deleted the bytes received and reported `storageFailed`.** Fixed:
  - Only a size or SHA-256 mismatch discards a partial file.
  - A write failure keeps it, and `ENOSPC` (however Foundation wraps it) becomes
    `insufficientSpace` with the bytes still needed. The message says the bytes received are
    kept.
  - Tests:
    - `aDiskThatFillsDuringTheDownloadKeepsTheBytes` is R7, on a 40 MB disk image, opt-in with
      `CTK_DISK_IMAGE_TESTS=1`. Run once: `insufficientSpace`, 39,649,280 bytes kept.
    - `recognizesAFullDisk` checks the `ENOSPC` mapping and always runs.
- **M3: the layout ignored the repository.** Fixed as decided: `<owner>--<name>/<variant>/`
  (now with one folder per version inside, see the second review),
  with locks, staging and partial files under `<owner>--<name>/.downloads/`. The receipt records
  the revision asked for, the commit, and a format version. Variant names are restricted to
  `[A-Za-z0-9._-]` without a leading dot. Names are compared ignoring case where it matters:
  - the lock file;
  - the coordination key;
  - the receipt's repository and variant.

  Tests: `aCopyFromAnotherRepositoryIsNotUsed`, `refusesInsecureEndpointsAndBadNames`,
  `removeRefusesWhileTheVariantIsBeingDownloaded` (`NANO-FP16`), `downloadsAndVerifiesAMultiFileVariant`.
- **M4: thirteen checks unprotected.** A test now protects each:
  - M2 (absolute path): `refusesAManifestPathOutsideTheVariant`.
  - M5 (port of the token's origin): `theTokenGoesToTheEndpointOnlyNeverToARedirectTarget`,
    with a redirect to the endpoint's host on port 8443.
  - M7 (size cap while streaming): `aStreamPastTheSizeIsCutOffWhileItArrives` (a stream that
    never ends) and `aSizeMismatchLeavesNothingComplete`.
  - M8 (206 range): `a206ThatDoesNotFitTheFileRestartsIt`, with three bad ranges.
  - M9 (declared length): `aDeclaredLengthThatDiffersIsRefusedBeforeTheBody` (the body stalls).
  - M11 (weak ETag): `aWeakETagIsNotUsedForIfRange`.
  - M13 (receipt binds the manifest): `anEditedManifestOnDiskIsNotTrusted`.
  - M16 (repository): `aCopyFromAnotherRepositoryIsNotUsed`.
  - M17 (last caller cancels): `cancellingStopsPromptlyAndKeepsWhatWasReceived` checks that the
    stalled transfer is stopped within 1 s.
  - M19 (stale staging): `stagingLeftByAnotherManifestIsCleared`.
  - M21 (retry count reset): `theRetryCountStartsAgainAfterProgress`.
  - M22 (`X-Repo-Commit`): `anInvalidRepoCommitIsIgnored`.
  - M25 (manifest limit while streaming): `aManifestOverOneMegabyteIsRefused` (a stream that
    never ends).
  - M28 (cancellation during a retry wait): `cancellingDuringARetryWaitStopsPromptly`.

  The mutation run below shows which mutations these tests now catch.

Minor findings:
- **m1, reserved names in another case**: fixed. Reserved names and duplicates are compared
  ignoring case and Unicode normalization. Tests: R2 is in `refusesAManifestPathOutsideTheVariant`
  (`Manifest.json`, `MANIFEST.JSON`, `.TranscribeKit-Download.json`); R3 (NFC and NFD) is in
  `validatesTheManifest`.
- **m2, an HTTPS endpoint redirected to plain HTTP on loopback**: fixed (`Origin.allowsRedirect`).
  Test: R4 is in `aRedirectToPlainHTTPIsRefused` (`http://127.0.0.1:9/...`).
- **m3, a mismatch after a resume cost a manual retry**: fixed; the file is fetched once more
  from byte 0. Test: R6 is in `aMismatchAfterAResumeIsRetriedOnceFromTheFirstByte`, which
  recovers, and then shows that a server that keeps sending bad bytes is reported after exactly
  one restart.
- **m4, salvaged and staged files were trusted by size**: fixed, under C1 (re-hashed from the
  disk). Test: `aDamagedFileIsNotCarriedIntoANewVersion`.
- **m5, manifest authenticity not stated**: documented under Safety. The optional
  `manifestSHA256:` pin is added. Test: `aPinnedManifestIsEnforced`.
- **m6, a branch never updated**: `update(_:)` added (and `download --update` on the command
  line), and the behaviour is documented. Tests: `updateFetchesWhatChangedAndDirectoryForDoesNot`,
  `updateDownloadsAVariantThatIsNotThereYet`, `anotherCallFindsTheVariantOnDiskWithoutAnyRequest`
  (another revision stays local).
- **m7, name edge cases**: fixed under M3: separate staging and parts folders, a name
  whitelist, and a lowercased lock and coordination key. `remove` now takes the lock.
  Test: `removeRefusesWhileTheVariantIsBeingDownloaded`.
- **m8, no receipt format version**: `format: 1`, checked. Test: `aReceiptOfAnotherFormatIsNotTrusted`.
- **m9, leftovers invisible**: `unfinishedDownloads()` and `removeUnfinishedDownloads()` (now `removeUnusedFiles()`, which
  skips variants whose lock is held), plus the table above. Test: `listsAndRemovesUnfinishedDownloads`,
  including an old copy left by a crash after the swap.
- **m10, no fsync before the receipt**: each file is synced with `F_BARRIERFSYNC` (falling back
  to `fsync`) when it is hashed; then the manifest, the receipt and the staging folder, all before
  the install move. Not testable without cutting power; reasoned only.
- **m11, smaller points**:
  - A short 206 keeps its bytes (`aShort206KeepsItsBytes`).
  - URLs in errors have no query (`aRedirectToPlainHTTPIsRefused` with an `X-Amz-Signature`
    query; `buildsHuggingFaceURLs`).
  - Error paths are relative to the models folder.
  - The command line reads `HF_TOKEN` (checked by hand, below).
  - Errors are `Equatable` over structured values only.
- **The end-to-end assertion**: rewritten to the invariant the reviewer gave. It checks:
  - the last progress reported for the file before the retry <= the resume offset <= the bytes
    the server sent, with the offset > 0;
  - the 206's `Content-Range` starts at the offset;
  - `If-Range` carried the file's ETag;
  - the installed file's SHA-256, computed from the disk, equals the manifest's.

Points of the review's answers that I checked and left as they are:
- Symbolic links planted inside the store's folders are followed for intermediate components.
  Only someone who can already write the folder can plant them.
- No data-protection class is set on iOS (the container default applies).
- Whether Core ML re-reads model files by path after loading (relevant to a swap under a live
  `Transcriber`) is still unknown.

## Verification

Commands from the repository root; `S="$HOME/Library/Caches/TranscribeKit/spm-download"`, `SNAP`
as in `docs/swift-runtime.md`. Logs are in `work.nosync/experiments/model-download/` (`r4-*` for
this pass). No build fetched swift-argument-parser: my scratch paths already had it, and the
mutation copy's scratch path is an APFS clone of mine.

| Check | Command | Result |
| --- | --- | --- |
| Debug build with tests, after touching every source and test file | `swift build --build-tests --scratch-path "$S"` | complete, **0 warnings** (`r4-build-tests.log`) |
| Release build | `swift build -c release --scratch-path "$S"` | complete |
| Full suite, no model variables | `swift test --scratch-path "$S"` | **198 tests in 26 suites pass**, 3 runs (the last after the final test change) |
| Full suite with model variables and the end-to-end test | `CTK_SNAPSHOT_DIR="$SNAP" CTK_MODEL_DIR="$PWD/work.nosync/coreml/nano-fp16" CTK_PARITY_DIR="$PWD/work.nosync/parity/nano" CTK_RELEASE_DIR="$PWD/work.nosync/release/huggingface" swift test --scratch-path "$S"` | **198 pass**, 3 runs in a row (19.6 to 19.8 s) |
| End-to-end test alone | `CTK_RELEASE_DIR=… CTK_PARITY_DIR=… swift test --scratch-path "$S" --filter ModelDownloadEndToEnd` | 3 of 3 pass |
| Download suites, repeated | `--filter "ModelDownloadTests\|ModelDownloadLocalServerTests"` | 5 of 5 pass after the last change (83 tests each); see the one failure below |
| 1 GiB download in a separate process (in the suite) | `downloadingAGigabyteFileKeepsMemoryConstant` | peak footprint 21 to 32 MB |
| Full-disk test on a disk image (opt-in) | `CTK_DISK_IMAGE_TESTS=1 … --filter aDiskThatFills` | passes ("The disk is full: about 293.6 MB more is needed ...") |
| iOS compile check | `swift build --scratch-path "$HOME/Library/Caches/TranscribeKit/spm-download-ios" --triple arm64-apple-ios18.0 --sdk "$(xcrun --sdk iphoneos --show-sdk-path)" --target ParityKit` | complete |
| Demo app, macOS and iOS | `xcodebuild … -scheme TranscribeDemo` (`platform=macOS,arch=arm64`, `generic/platform=iOS`), `CODE_SIGNING_ALLOWED=NO` | **BUILD SUCCEEDED** both (`r4-demo-build-*.log`) |
| Mutation run | below | every mutation caught except M28 (equivalent), N4 (a race window) |

End to end, six runs in this pass: 888,431,683 bytes downloaded and loaded in 4.4 to 5.8 s, 24
requests. The cut transfer resumed from the 104,857,600 bytes sent each time.

**One failure, stated plainly.**
- **What failed.** In one of five repeats of the download suites, `theRetryCountStartsAgainAfterProgress`
  (unchanged since the second review) failed. It asserted exact resume offsets
  `[nil, 20000, 40000, 60000, 80000]`. The download itself succeeded; only that assertion failed.
- **Why.** It is the same transport effect as in the end-to-end test: URLSession may drop the last
  bytes it buffered before reporting a dropped connection. It could not be reproduced in 8 further
  runs.
- **What changed.** The test now asserts what the store guarantees: five requests, the first whole,
  each resume further than the last by at most the 20,000 bytes sent. M21 (and L13) are still
  caught. The download suites then passed 5 of 5, and the full suite once more.

### Mutation run

`python3 -I work.nosync/experiments/model-download/mutate.py <private copy>` works on a private copy
of the package (`mutation-pkg/`, scratch path `spm-download-mutation`).
- For each of the 60 mutations it disables one check, rebuilds (the command-line tool included),
  runs the `ModelDownloadTests` and `ModelDownloadLocalServerTests` suites with a 300 s limit, and
  restores the file. The sources were checked identical afterwards.
- Each test run is in its own process group, and a timeout kills the whole group, so no test
  helper is left behind (the reviewer's round-2 lesson). No mutant needed the timeout.
- Logs: `mutations-round4.log` is the full run; F1g, M21 and L13 were rerun after their tests
  changed.

| # | Check disabled | Result |
| --- | --- | --- |
| M2, M5, M7, M8, M9, M11, M13, M16, M17, M19, M21, M22, M25 | the first review's unprotected checks | all caught |
| M28 | `try?` around the retry wait | survives: equivalent (`Task.sleep` throws at once when cancelled) |
| M28b | the retry wait cannot be cancelled | caught |
| C1, C1b, M1, M2b, m1, m1b, m2, m3, m8, m11, pin | the first review's fixes | all caught |
| N1 | hash reads through autoreleased `Data` | caught by downloadingAGigabyteFileKeepsMemoryConstant |
| N2 | a commit pin accepts any installed version | caught by aCommitPinNeverReturnsAnotherCommitsFiles and two others |
| N3a | no lease taken on a version handed out | caught by six tests |
| N3b | superseded versions deleted whatever their leases | caught by five tests |
| N3c | deleting ignores another process's lease | caught by five tests |
| N4 | variant lock kept on a file the path no longer names | survives: a race guard |
| N4b, N5, N6, N7, N8, L6, L6b, L7, L8, L13, L24 | the second review's fixes and survivors | all caught |
| upd | update returns the version on disk without asking | caught |
| **F1a** | a pinned store writes the branch's ref | caught by aPinnedInstallDoesNotMoveABranchStore, pinnedVersionsStayUntilRemoveOtherVersions |
| **F1b** | one ref for every revision (the old `current`) | caught by refsAreKeptApartByRevision |
| **F1c** | a ref's revision not checked | caught by aBadRefIsNeverHandedOut |
| **F1d** | a pinned version not marked pinned | caught by aPinnedInstallDoesNotMoveABranchStore, pinnedVersionsStayUntilRemoveOtherVersions |
| **F1e** | clean-up deletes pinned versions | caught by pinnedVersionsStayUntilRemoveOtherVersions |
| **F1f** | clean-up deletes versions that other refs name | caught by six tests |
| **F1g** | `removeOtherVersions` keeps this process's leases | caught by pinnedVersionsStayUntilRemoveOtherVersions (it survived the full run; the test now re-takes this process's lease first) |
| **F1h** | `removeOtherVersions` keeps refs to deleted versions | caught by pinnedVersionsStayUntilRemoveOtherVersions |
| **F2** | no fallback when the ref is missing | caught by aMissingRefWithAVersionOnDiskWorksOffline |
| **F2b** | the ref not rewritten after a fallback | caught by aMissingRefWithAVersionOnDiskWorksOffline |
| **F3** | a lease taken without its lock | caught by five tests |
| **F4** | a version matched by an 80-bit prefix | caught by aVersionFolderIsBoundToItsManifestsFullHash |
| **F7a** | no completeness re-check after the lease (V4) | caught by aVersionDamagedJustBeforeTheLeaseIsNotHandedOut |
| **F7b** | a ref written in place (V8) | caught by aRefIsReplacedAtomically |
| **F7c** | a pinned version on disk not found locally (V9) | caught by aPinnedVersionOnDiskNeedsNoRequest, aPinnedManifestIsEnforced |
| **F8** | the commit list grows without bound | caught by aReceiptKeepsTheMostRecentCommits |

### Command line, tried by hand

Earlier passes: token scoping (`cli-token-hub.log`), the 2B download's memory
(`r3-2b-fp32-download-time.txt`). In the suite, the two-process, killed-process and 1 GiB memory
tests run the real tool.

### Live check

Unchanged from the first pass (one GET of `config.json` of the Nano model at its pinned revision).
No network was used since.

### Against the published repository

2026-12-11, one Mac (M5 Pro, macOS 27.2.1), `transcribekit-cli` built from the current code,
no token, `--models-dir` on a scratch folder. The repository is
`Pentode/cohere-transcribe-2.0-coreml` at commit `e45ea5e8b3aaf97669617f4928399800e4c24aa3`:
75 files, 15.43 GB, each compared with the local release folder after the upload (36 large
files by the SHA-256 the Hub reports, 39 small ones by git blob hash).

| What | Result |
| --- | --- |
| `download --model nano-fp16`, first time | 26 s for 888 MB; the version folder equals the local release folder (`diff -r`) |
| The same again, with `HF_ENDPOINT` pointing at a closed port | returns the folder at once: no network needed |
| Transcribing `en_us-1671` with `--model nano-fp16 --repo ...` | the PyTorch reference's text |
| `download --model nano-fp32`, killed (`kill -9`) at 358 MB of 1.77 GB, then run again | the partial weight file (about 450 MB) was kept; the second run continued from it and finished in 34 s; equal to the local folder |
| `--revision` with the commit hash, fresh models folder | 24 s; equal to the local folder; offline it returns the folder; an unknown commit offline is refused ("No network connection") |
| `download --update` with nothing changed | "up to date", no download, still one version on disk |
| `download --model 2b-fp16` and `2b-fp32` | 105 s for 4.26 GB and 227 s for 8.51 GB; both equal to the local folders |
| `download` while the repository was still private, no token | refused: "Access to ... was denied. Check the access token ..."; exit code 1 |

So redirects, the commit header, ranges and resuming behave on Hugging Face's servers as the
local test server simulated them. Not tried: a token (private or gated repository), an iPhone,
a slow or failing connection other than the kill.

### Follow-up: the pinned marker (after ab49a07)

Changes:
- `HuggingFaceModelStore.handOut` writes `<variant>/pins/<version>` for a pinned store, under the
  shared lease and before returning the folder.
- `removeSupersededVersions` checks the marker after taking the exclusive lease.
- `removeOtherVersions(of:)` deletes markers with their versions.
- The receipt's `pinned` field is gone: an older receipt's extra key is ignored when decoding, so
  receipts stay format 1.
- `settle` now only rewrites refs.
- One safety fix found while reasoning about the deleter: `VersionLeases.whileUnused` treats only
  `ENOENT` as "no manifest, so no lease". Any other failure to open the manifest (too many open
  files, permissions) now counts as "in use", where before it would have let the deletion go
  ahead.

New and changed tests:
- `aPinnedLocalHitWhileTheLockIsHeldStaysProtected`: a real `python3` process holds the variant
  lock exclusively during the pinned store's local hit. The version is marked anyway, and a later
  clean-up in a "new process" (no leases) keeps it. A later release that pins the next version
  then removes the old one, marker included, with `removeOtherVersions(of:)`.
- `pinnedVersionsStayUntilRemoveOtherVersions` now also checks the markers after
  `removeOtherVersions(of:)`, and that `remove(_:)` leaves no variant folder (versions, refs and
  markers).
- Mutants:
  - P1 (the deleter ignores the marker), P2 (no marker written) and P3 (markers outlive their
    versions) are caught;
  - N3a, N3b, F2b and F7a, whose code changed, were re-expressed and are caught;
  - the 61-entry list in `mutate.py` applies in full to the current code.

Results after the last change:
- `swift build --build-tests` with 0 warnings; release build; iOS compile check.
- **199 tests in 26 suites pass**: 2 runs without the model variables, and 3 runs with them and
  the end-to-end test.
- End to end alone 3 of 3; the download suites 5 of 5 (84 tests); the disk-image test passes.
- The demo app builds for macOS and iOS.

Intermittent failures seen in this follow-up, stated plainly:
- **`theRetryCountStartsAgainAfterProgress`, once in 40 runs of the download suites.**
  - Its round-4 invariant asked that each resume start strictly after the last. Under load
    URLSession once dropped all the bytes of an interrupted attempt, so a resume repeated the same
    offset.
  - The download succeeded. The invariant is now "at or after, by at most the bytes sent", and M21
    is still caught.
- **`aVersionBeingDeletedIsNotHandedOut` (`storageFailed(.lock)`), once.** It occurred before the
  stress runs.
- **`aLeaseOnTheVersionSurvivesDeletionOfDownloads` (old version not deleted after the leases were
  given up), once.** It also occurred before the stress runs.
- What I did about the last two:
  - Diagnostics in both tests, then 15 full-suite runs, 40 download-suite runs and 20 more
    full-suite runs. Neither failed again, so I have no evidence of the cause.
  - I checked and ruled out locks inherited by child processes: a probe showed that `Process`
    children do not inherit `flock`s, with or without `O_CLOEXEC`. I also ruled out the file
    limit (1,048,576 open files for the test process).
  - Both tests protect safety properties, and neither failure could install or delete anything it
    should not: the first refused a folder, the second kept a version. They are flagged here for
    the reviewer rather than loosened.
- **The cause, found by the fourth review.** A Foundation `Process` launched by another thread keeps
  a just-closed lock held during the spawn itself. The local-server suite (and the `python3` lease
  holders) spawn processes while the other suites run.
  - My probe had checked the lock after `Process.run()` returned, which is after the window, and
    so wrongly ruled inheritance out.
  - Fixed in the library (`LockRetry`, see "Retries, cancellation, concurrency") and in the tests
    (spawning tests run alone, below).

## Open, not done or not verified

- **Not this round** (decided): background URLSession downloads, a cellular-data option, testing
  on an iPhone (jetsam limits, data protection while locked, suspension mid-download, the backup
  exclusion as iCloud sees it).
- **Private and gated repositories** were not tried with a token. Against the published
  repository while it was still private, a download without a token was refused with the
  access-denied message, as intended (see "Against the published repository").
- **Durability after a power loss**: reasoned (barrier syncs before the receipt and the refs), not
  tested.
- **Damage that keeps a file's size** in an installed version is not detected by the local check
  (by design). Reused files are always re-hashed.
- **The inode checks** (variant lock, leases) guard race windows that no test opens.
- **Leases last until the process exits** (F5, documented). A long-running process keeps the
  versions it used until it restarts.
- **Other programs** that delete or change files in the models folder are not ordered by the
  locks. Leases now survive the deletion of `.downloads`, and a defeated variant lock cannot let
  two writers share a partial file.
- **Whether Core ML re-reads a model's files by path after loading.** It matters only for
  `remove(_:)` and `removeOtherVersions(of:)`, since versions are otherwise never changed.

## Files changed in the third-review pass (since c233f1a)

(The pinned-marker follow-up since ab49a07 changed `HuggingFaceModelStore.swift`,
`VariantDownload.swift`, `DownloadFiles.swift`, `ModelDownloadRefTests.swift`,
`ModelDownloadTests.swift`, `mutate.py` and this report.)

- Library:
  - `HuggingFaceModelStore.swift`: refs, pinned versions, `removeOtherVersions(of:)`,
    full-hash versions, the fallback, the receipt's `revisions`, `pinned` and capped `commits`,
    `Environment.beforeLease`;
  - `VariantDownload.swift`: recording resolutions instead of `current`;
  - `DownloadFiles.swift`: leases on `manifest.json`.
- Tests:
  - new: `ModelDownloadRefTests.swift`;
  - changed: `ModelDownloadTests.swift`, `ModelDownloadReviewTests.swift`, `FakeHub.swift` (the
    lease hook).
- Docs: this report, including the README section and the contract text at the top.
- Experiments: `mutate.py` (new mutants, process-group kill on timeout).
- Not touched: the coordinator's uncommitted `README.md`, `docs/model-contract.md`,
  `docs/swift-runtime.md` and `release/model-card.md`; the command-line tool, the demo app,
  `Package.swift`.

## Files changed for the fourth review (since 116b06c)

- Library:
  - `DownloadFiles.swift`: `LockRetry`; `VersionLeases.take` with the inode check on a cached
    lease and the retry; `whileUnused` and `VariantLock.acquireNow` with the retry;
  - `FileDownload.swift`: the partial file's lock with the retry;
  - `VariantDownload.swift`: `finish()` retries;
  - `HuggingFaceModelStore.swift`: the ref rewrite takes the variant lock without retrying.
- Tests:
  - new: `ModelDownloadLockTests.swift`;
  - changed: `FakeHub.swift` (`SpawnGate`, `withTimeLimit(spawns:)`), and the spawning tests in
    `ModelDownloadTests.swift`, `ModelDownloadRefTests.swift` and
    `ModelDownloadLocalServerTests.swift`, which now run alone.
- Docs: this report. The README section and the contract text are unchanged.
- Experiments: `mutate.py`.

## Left on disk

- `~/Library/Caches/TranscribeKit/spm-download` (448 MB), `spm-download-ios` (125 MB) and
  `spm-download-mutation` (568 MB): my SwiftPM build folders.
- `work.nosync/experiments/model-download/` (6.1 MB): logs, scripts, and the `mutation-pkg/`
  source copy.
- `python -m ctk.clean` removed 16.66 GB of the test runner's Core ML cache; free space 612 GB.
- About 30 `ctk-models-*` temporary folders (a few tens of MB) from test runs, the reviewer's
  included. I left them, since I cannot tell which are mine. No test or tool process of mine is
  running.
