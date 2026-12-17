# Model download (`HuggingFaceModelStore`)

`HuggingFaceModelStore` downloads a model variant from a Hugging Face repository the first
time it is needed, checks every file, and from then on loads it from disk with no network
request. This page describes how it behaves, how it lays files out on disk, what it guarantees,
and what has and has not been tested. The README has the short usage section
([Downloading models](../README.md#downloading-models)).

The repository holds one folder per variant, as `python -m ctk.package` writes it. Each folder
has a `manifest.json` that lists every file with its size and SHA-256
([model-contract.md, section 8](model-contract.md)). The store reads nothing else to know what
to fetch.

## Using it

### In an app

```swift
import TranscribeKit

let store = HuggingFaceModelStore(repository: "OWNER/NAME", revision: "<commit>")
let transcriber = try await Transcriber(model: "nano-fp16", store: store) { progress in
    if let download = progress.download {          // step == .downloading
        print(download.completedBytes, download.verifiedBytes, "of", download.totalBytes)
    }
}
let text = try await transcriber.transcribe(contentsOf: audioURL).text
```

`HuggingFaceModelStore(repository:revision:directory:endpoint:token:manifestSHA256:)`:

| Parameter | Meaning |
| --- | --- |
| `repository` | `"owner/name"`, required. Each part is letters, digits, `.`, `_` and `-`, not starting with `.`, and without `--`. Every call checks it. |
| `revision` | `"main"` by default. Only a full commit hash (40 hex digits) pins the files. A tag is treated like a branch. For a shipped app, pin the commit it was tested with. |
| `directory` | The models folder. `HuggingFaceModelStore.defaultDirectory` by default. |
| `endpoint` | `https://huggingface.co` by default. A mirror, or a loopback server in tests. |
| `token` | An access token, for a private or gated repository only. |
| `manifestSHA256` | Optional, per variant (`["nano-fp16": "<sha256>"]`). It pins the exact manifest and, through its hashes, the exact files. |

Calls:

- **Download ahead of time, with progress:**
  `try await store.directory(for: "nano-fp16") { p in bar.value = p.fractionCompleted }`.
  `fractionCompleted` covers both passes over the bytes, writing and verifying.
- **Load, downloading first if needed:** `Transcriber(model:store:progress:)`. Its progress
  callback gets `.downloading` steps (with a `download: ModelDownloadProgress`) before the
  `.loading` and `.warmingUp` steps.
- **One call:** `try await transcribe(audioURL, model: "nano-fp16", store: store)`.
- **Update:** `try await store.update("nano-fp16")` returns `true` if the version this store
  gives changed. Folders already handed out stay as they are.
- **List and remove:**
  - `try store.downloadedModels()` lists each complete version: name, version, folder,
    `isCurrent` (the one this store gives), `isPinned`, size, revisions, commits and date.
  - `try store.remove("nano-fp16")` deletes every version of a variant. It throws
    `downloadInProgress` while a download of it runs, and `modelInUse` while another process
    uses one of its versions.
  - `try store.removeOtherVersions(of: "nano-fp16")` deletes every version except the one this
    store gives, pinned ones included, and skips versions another process uses. Call it after a
    successful load in an app that owns its models folder (every iOS app).
  - `try store.unfinishedDownloads()` lists what interrupted downloads left.
    `try store.removeUnusedFiles()` deletes that, and the superseded branch versions that no
    process uses.
  - These are synchronous file operations. For multi-gigabyte folders, call them off the main
    thread.
- **Errors:** `ModelDownloadError` (see [Errors](#errors)), `CancellationError` when the task is
  cancelled, and after the download the usual `TranscriptionError` of loading.

### Command line

```sh
transcribekit-cli clip.wav --model nano-fp16 --repo OWNER/NAME \
    [--revision <branch|tag|commit>] [--models-dir <folder>] --language en
transcribekit-cli download --model nano-fp16 --repo OWNER/NAME [--update]
```

- `--model` with `--repo` replaces `--model-dir`. Exactly one of the two is accepted, for both
  `transcribe` and `live`.
- `download` fetches a variant without transcribing and prints its version folder. Without
  `--update`, a version already on disk is used with no request. With `--update`, it asks the
  server first and installs a newer version beside the old one.
- Progress goes to standard error: "X of Y on disk, Z verified (n %)". It is one line rewritten
  in place on a terminal, and a line per tenth otherwise. Results go to standard output.
- `HF_TOKEN` holds a token for private repositories. It is read only from the environment (an
  argument would show in the process list and the shell history) and is never printed.
- `HF_ENDPOINT` names a mirror, as for Hugging Face's own tools.
- Errors print one plain line and exit with status 1.

## Versions, refs and what a store gives

### Layout on disk

One folder per repository. In it, one folder per variant. In that, one folder per installed
version, plus the refs of branches and tags and the pinned markers:

```
<models>/<owner>--<name>/<variant>/<version>/                  a version: its files, manifest.json, the receipt
<models>/<owner>--<name>/<variant>/refs/<SHA-256 of revision>   a branch's or tag's ref: {"revision": ..., "version": ...}
<models>/<owner>--<name>/<variant>/pins/<version>               an empty marker: a pinned store was handed this version
<models>/<owner>--<name>/.downloads/locks/<variant>.lock        the variant's lock (lowercased name)
<models>/<owner>--<name>/.downloads/staging/<variant>/          the version being assembled from verified files
<models>/<owner>--<name>/.downloads/parts/<variant>/            partial files <sha256>.part and their validators <sha256>.json
```

- **Versions.** `<version>` is the full SHA-256 (64 hex digits) of the version's
  `manifest.json`, compared in full wherever a version is looked up or reused. Two revisions
  with the same manifest share a version.
  - The contents of a version's files never change.
  - A repair may replace a damaged folder with identical bytes.
  - The receipt is rewritten when a commit or revision is recorded.
- **Refs.** A ref's file name is the SHA-256 of the revision string, in hex. That avoids
  collisions, characters a file name cannot hold, and case problems: `Beta` and `beta` are two
  files, also on a case-insensitive volume. The file repeats the revision, and a reader checks
  it. Refs are written atomically (a temporary file renamed over the old one).
- **Leases.** They are taken on the version's own `manifest.json`, so there are no separate
  lease files, and deleting `.downloads` cannot defeat them.
- **Scope.** `remove`, `removeOtherVersions`, the listings and the clean-up act on the store's
  own repository only. Repository names cannot contain `--`, so `<owner>--<name>` maps back to
  one repository.
- **Lock files.** The store never deletes a lock file: deleting a lock that others may wait on
  is unsafe.

### The receipt

`<version>/.transcribekit-download.json` is written only after the SHA-256 of every file has
been computed from the disk under the variant lock and made durable. It is installed with the
folder.

```json
{"format": 1, "repository": "...", "variant": "...", "revision": "<asked for at download>",
 "commits": ["<the most recent 32 commits known to have this manifest>"],
 "revisions": {"<branch or tag>": "<when it last resolved to this version>"},
 "manifestSHA256": "<the folder's name>", "downloadedAt": "..."}
```

- `revisions` lets a store find its version when its ref is missing.
- `commits` keeps the most recent 32.
- Whether a pinned store was given the version is not in the receipt. The marker
  `<variant>/pins/<version>` is the single source of truth.
- A receipt of another format does not count. A receipt's extra keys are ignored.

### Which version `directory(for:)` gives

Only a full commit hash and a manifest pin are exact. A tag is treated like a branch.

| Store | Version on disk (no network) | Otherwise |
| --- | --- | --- |
| `manifestSHA256` for the variant | the version folder named by the pin | download at `revision`; refused unless the manifest has the pinned hash |
| `revision` is a full commit hash | the version whose receipt lists that commit | one manifest request at that commit. If an installed version has that manifest, the commit is recorded in its receipt and that version is returned, with no file downloaded. Otherwise the version is installed, reusing identical files from other versions. Without network: `offline`, never another commit's files |
| a branch or tag | the version this revision's ref names; if the ref is missing or unreadable, the complete version most recently resolved for this revision (per receipts), and the ref is rewritten | download at `revision`, install, write this revision's ref |

- A pinned store (by commit or manifest) never reads or writes a ref. It marks the version it is
  given with the pinned marker.
- A branch or tag store reads and writes only its own revision's ref. The version resolved at
  first use stays in use until `update(_:)` is called on a store of that revision.
- Before returning a folder, the store takes this process's lease on it and re-checks that the
  version is complete.
- After a local hit, a branch or tag store rewrites a missing or stale ref only if the variant
  lock is free at once, so a local-first call never waits behind another download. If the lock
  is busy, the rewrite is left for the next call: the ref is only a cache of what the receipts
  say.

### Updates

`update(_:)` takes the variant lock and fetches the manifest at the store's revision:

- If that version is installed, it records the resolution (and, for a branch or tag, rewrites
  the ref).
- Otherwise it installs the version beside the others, reusing identical files (cloned and
  re-hashed), and records it.

It returns whether the version this store gives changed. It never changes a folder a caller may
be reading, so the files read during an update all come from one version. A pinned store's
update installs its pinned version if it is missing and touches no ref.

### The pinned marker

A pinned store marks the version it is handed by creating the empty file
`<variant>/pins/<version>` (`open` with `O_CREAT`). That is atomic and idempotent, and needs no
variant lock. The store does it right after it holds its shared lease on the version and has
re-checked that the version is complete, and before it returns the folder. If the marker cannot
be created, the folder is not handed out.

A deleter (automatic clean-up) already holds the variant lock. It takes the exclusive lease and
only then checks for the marker. If the marker exists, it keeps the version. The possible
orderings:

- **The pinned store's shared lease comes first.** The deleter cannot take the exclusive lease
  while that process runs. By the time it can, the process has exited, and the marker was
  written before the folder was returned, so the deleter finds it.
- **The deleter's exclusive lease comes first.** The pinned store's shared lease is refused, so
  it does not hand the folder out and writes no marker. It takes the download path, which waits
  for the variant lock and finds or reinstalls the version.
- **The pinned process dies after taking the lease but before writing the marker.** It never
  returned the folder, so nothing was promised. The version may be deleted like any other.

The marker goes with its version in `removeOtherVersions(of:)`, and with everything else in
`remove(_:)`. `downloadedModels()` reports `isPinned` from it.

"Pinned" means "handed to a pinned store at some time", not "wanted by a pinned store now". A
marker left behind for a version that was removed outside the store (someone deleting the
version folder but not `pins/`) still marks that version if it is ever reinstalled, and keeps
it from automatic clean-up. That errs toward keeping. `removeOtherVersions(of:)` clears it.

### Old versions and clean-up

- **Leases.** A process that is handed a version folder takes a shared `flock` on that
  version's `manifest.json` and keeps it until it exits. A version handed out is protected
  until then, so a long-running process keeps the old versions it used until it restarts.
- **Deleting.** A version is deleted only by someone who takes an exclusive, non-blocking lock
  on that same file and deletes the folder while holding it. That is possible only when no
  process, this one included, uses the version.
- **Two classes of version:**
  - **Superseded branch versions** were installed only for branches or tags, are named by no
    ref any more (an update moved the ref on), and were never handed to a pinned store. They are
    deleted automatically when no process uses them, after every install and update and in
    `removeUnusedFiles()`, not at once.
  - **Pinned versions** were handed to a pinned store at least once (their marker exists). They
    are never deleted automatically, because a pinned app that is not running still wants its
    version. They go with `remove(_:)` or `removeOtherVersions(of:)`. The latter deletes every
    version except the one this store gives, skips versions another process uses, and deletes
    the refs that named deleted versions.
- **`remove(_:)`** first gives up this process's own leases on the variant. The app asked for
  the removal, so a `Transcriber` that loaded a version keeps working, though a load still in
  progress may fail. It then fails with `modelInUse` if another process holds a lease.
- **No race.** A process takes its lease before it re-checks that the version is complete, and
  a deleter deletes only while it holds the exclusive lock. A version therefore cannot be handed
  out while it is being deleted.

### What "complete" means, and what it costs

A version is complete when:

1. the receipt decodes, with format 1;
2. it names this repository and this variant (both compared ignoring case);
3. its `manifestSHA256` equals the folder's name and the SHA-256 of the `manifest.json` on disk;
4. every listed file is a regular file of its listed size.

The check reads two small files and takes one `stat` per file. It makes no request and sends no
progress callback.

It detects a missing or truncated file, an edited manifest, a folder under a name that is not
its manifest's hash, and a receipt of another repository, variant or format.

It does not detect damage that keeps a file's size, extra files, or data that never reached the
disk before a power loss (narrowed by syncing before the receipt is written).

A version found damaged by this check is repaired to the same bytes by the next call. A file
damaged without a change of size makes Core ML fail to load it. `remove(_:)` and a new download
fix that. Reused files are always re-hashed, so such a file is never carried into a new version.

## The download

Under the variant lock:

1. **Re-check** (`directory(for:)`): another process or job may have installed the version while
   this one waited for the lock.
2. **Manifest**: fetched at the store's revision, at most 1 MB, enforced while it streams.
   - It must match the variant's pin, if any.
   - It is validated before anything is written.
   - Its `variant` must equal the name asked for.
   - The commit from `X-Repo-Commit` (used only if it is 40 lowercase hex digits) fixes the
     revision for the file URLs. A branch that moves during the download therefore cannot mix
     two versions.
3. **Installed already?** If the version (by full hash) is installed and complete, no file is
   downloaded. The resolution is recorded as in the table above.
4. **Staging**: a staging folder that holds another manifest is emptied.
   - Files that any installed version lists with the same size and SHA-256 (whatever their
     path) are copied in. They are clones on APFS.
   - Every staged file is hashed from the disk, with progress. A mismatch deletes it.
5. **Free space**: the bytes still to fetch plus a margin of max(10 % of the variant, 256 MB)
   must be available, else `insufficientSpace(required:available:)`. No file has been requested
   at that point.
6. **Each file** streams into its partial file, which is locked (`flock`) while it is written.
   It never goes into memory and never past the manifest's size. When all its bytes are there,
   its SHA-256 is computed from the disk (after `F_BARRIERFSYNC`), with progress, and only a
   match is moved into staging.
7. **Install**:
   - The receipt is written and made durable.
   - The staging folder becomes `<variant>/<version>` with `renamex_np`: `RENAME_EXCL`, or
     `RENAME_SWAP` over a damaged copy of the same version, which is then deleted.
   - The resolution is recorded. For a branch or tag, that is its revision in the receipt and
     its ref. A pinned store writes its marker when the folder is handed out.
   - This process's lease is taken, and superseded branch versions that no process uses are
     deleted.

**Memory.** Hashing reads with `read(2)` into one 8 MB buffer that is reused for every piece, so
memory does not grow with file size. Writes receive the pieces `URLSession` delivers, one
delegate callback at a time. No other loop reads or writes bytes.

### Resume

- A transfer that breaks keeps its partial file. Next to it, `<sha256>.json` records the
  validator (a strong `ETag`, else `Last-Modified`) and whether the response was
  content-encoded. A weak `ETag` is not used.
- The next attempt asks for `Range: bytes=<n>-` with `If-Range: <validator>`:
  - `206` whose `Content-Range` starts at `<n>`, ends inside the file and has the file's total:
    the bytes are appended. A 206 that ends early keeps its bytes, and the next request
    continues after them.
  - `200` (a server that ignores `Range`, or a failed `If-Range`): the file is written from the
    first byte.
  - A 206 that does not fit, a 416, an encoded 206, an encoded earlier response, or a body that
    cannot be decoded: the partial file is discarded and the file is fetched from byte 0 at
    once.
- A SHA-256 mismatch after a resume fetches the file once more from byte 0 before reporting
  `checksumMismatch`.
- Every request sends `Accept-Encoding: identity`, so sizes, ranges and hashes refer to the
  file and not to a compressed form of it. The redirect handler builds the redirected request
  from the original, so `Range`, `If-Range` and `Accept-Encoding` reach the content host.

### Retries, cancellation, concurrency

- **Retries.** Transient failures are retried after 1, 2, 4, 8 and 16 s. A request times out
  after 60 s without data.
  - Transient: a dropped connection, a timeout, a bad server response, a short response, and
    HTTP 408, 429 and 5xx.
  - The count starts again only after an attempt that got the file further on disk than any
    attempt before, so a server that keeps sending the same short body gives up.
  - A host that cannot be found or reached, and no network at all, give `offline` at once,
    without retries.
- **Cancellation.** Cancelling the calling task throws `CancellationError` at once. That
  includes a wait for the lock (polled every 20 ms) and a wait between retries. The last waiting
  caller cancels the transfer. The bytes received are kept.
- **In a process.** Callers of the same variant folder, repository, revision, pin and mode share
  one download. Others wait for it, then do their own.
- **Across processes.** The variant lock (an exclusive `flock`) is held from before the re-check
  until the install. The system releases it if a process dies.
  - After locking, a taker checks that the path still names the file it locked (device and
    inode), and starts again if not. That closes the race with a lock file deleted between open
    and lock.
  - No file lock can stop a second process if the lock file is deleted while it is held. The
    partial file is therefore locked too while it is written, so two writers never share one
    file. The second one fails with `storageFailed(operation: .lock, ...)` before it sends a
    request.

### Locks that look held for a moment

On macOS a `flock` belongs to the open file, not to the descriptor. While any thread of the
process launches a child (Foundation's `Process`, `posix_spawn`), the child holds copies of all
the parent's descriptors for a moment, until it execs. A lock this process has just closed can
still be held during that window.

Every non-blocking lock that this process may itself have just released is therefore retried
before it counts as held: up to 5 attempts, 20 ms apart, so at most 80 ms of waiting. That
covers a lease, a deletion's exclusive lease, the variant lock in `remove`,
`removeOtherVersions` and clean-up, and a partial file.

- The wait stops at once if the calling task is cancelled.
- It is too short to matter when another process really holds the lock.
- `VariantLock.acquire` (which polls every 20 ms anyway) and the ref rewrite after a local hit
  (which must not wait) do not retry.
- When the store hands out a version it has just found complete under the variant lock, it
  retries a refused lease up to 5 times, 50 ms apart, before failing with
  `storageFailed(.lock)`.

A lease that is already held counts only while the path still names the file it locked (device
and inode). A repair replaces the folder, and so `manifest.json`, with identical bytes in a new
file. The lease is then taken on the new file too. The old descriptor is kept until release,
which is harmless.

### Progress

`ModelDownloadProgress` carries:

- the variant name;
- `completedBytes`: bytes on disk, from files downloaded or reused;
- `verifiedBytes`: bytes whose SHA-256 has been checked from the disk;
- `totalBytes`;
- `currentFile`;
- `fractionCompleted` = (completed + verified) / (2 × total). It covers the write pass and the
  verify pass.

Every byte passes twice, written and then verified, so the bar keeps moving while gigabytes are
hashed, reused files included. Progress is sent at most every 0.1 s and at each file's start and
end, from the download's task and never from the main thread. `completedBytes` can go back once,
to the start of a file, when a server ignores a request to resume it.

For `Transcriber(model:store:)`, `ModelLoadingProgress` has a step `.downloading` with an
optional `download` field.

### Storage location

The default is `Application Support/TranscribeKit/Models` on both platforms. On macOS that is
`~/Library/Application Support/...` for a tool, and the container for a sandboxed app.

- It is not `Caches`: iOS deletes caches when storage runs low.
- The staging and partial folders, and therefore every installed version, are excluded from
  backups. The models root itself is not marked.
- `directory:` and `--models-dir` override the location.

## Safety

- **HTTPS only.** Plain HTTP is accepted only when the endpoint itself is a loopback HTTP
  endpoint. A redirect from HTTPS to plain HTTP is never followed, not even to `127.0.0.1`.
- **Names.** The repository and variant names are validated before any file operation.
- **Manifest paths** are validated before anything is written.
- **Size cap.** A file never grows past its declared size.
- **Token.** It is sent only to the endpoint's own origin (scheme, host, port). It never
  appears in descriptions, dumps, errors or logs. On the command line it is read only from
  `HF_TOKEN`.
- **URLs in errors** carry no user, password, query or fragment.
- **What authenticates the files:**
  - The manifest is trusted because it arrives over TLS from the endpoint and the repository's
    owner is trusted.
  - The SHA-256 values protect against damage and mix-ups, not against a malicious repository,
    mirror or TLS-breaking proxy.
  - A commit pin trusts what the server serves for that commit.
  - A manifest pin (`manifestSHA256`) fixes the exact files end to end.
- Symbolic links planted inside the store's folders are followed for intermediate path
  components. Only someone who can already write the folder can plant them.

## Errors

`ModelDownloadError` is a type of its own, so that switches over `TranscriptionError` keep
compiling. Its values are structured (codes, paths, byte counts), and each has a message that
says what to do.

| Case | When |
| --- | --- |
| `offline` | no network, or the host cannot be reached; a dropped connection that persists; a commit pin that needs the server when it cannot be reached |
| `repositoryNotFound(repository:)` | no such repository, or private or gated without a valid token (`RepoNotFound`) |
| `revisionNotFound(repository:revision:)` | `RevisionNotFound`, or an empty revision |
| `modelNotFound(name:repository:revision:)` | no `<name>/manifest.json` (404, `EntryNotFound`) |
| `accessDenied(repository:)` | 401, 403, `GatedRepo` |
| `fileNotFound(path:)` | a listed file answers 404 |
| `checksumMismatch(path:)` | the SHA-256 from the disk differs, also after a fetch from byte 0 |
| `sizeMismatch(path:expected:received:)` | a declared length or a stream that does not fit |
| `invalidManifest(ManifestProblem)` | `tooLarge`, `unreadable`, `unsupportedFormat`, `otherVariant`, `noFiles`, `badPath`, `duplicatePath`, `fileAndFolder`, `negativeSize`, `badHash`, `wrongTotal`, `notThePinnedManifest` |
| `insufficientSpace(required:available:)` | before the download, with the free space; or the disk filled during it, when `available` is `nil` and the message says the disk is full, how much more is needed, and that the bytes received are kept |
| `serverError(statusCode:)` | another status, or a transient one that persisted |
| `transferFailed(URLError.Code)` | a transport failure that persisted or is not transient |
| `insecureURL(URL)` | a non-HTTPS endpoint or redirect (URL without query) |
| `invalidRepositoryName(String)` | not `owner/name` with valid parts (checked on every call, before any file operation) |
| `invalidModelName(String)` | a name outside `[A-Za-z0-9._-]`, or starting with `.` |
| `downloadInProgress(name:)` | `remove` or `removeOtherVersions` while a download holds the variant's lock |
| `modelInUse(name:)` | `remove` while another process holds a lease on a version |
| `storageFailed(operation:path:)` | another file failure, including a partial file locked by another writer; the path is relative to the models folder |

## What is left on disk

| Situation | Left on disk | Seen by | Reclaimed by |
| --- | --- | --- | --- |
| a version a ref names, or this store gives | `<variant>/<version>/` | `downloadedModels()` (`isCurrent` for this store) | `remove(_:)` |
| a superseded branch version (after an update) | `<variant>/<version>/`, while a process holds its lease (until that process exits) | `downloadedModels()` | the next install or update, or `removeUnusedFiles()`, once no process uses it; `remove(_:)` |
| a pinned version | `<variant>/<version>/` and its marker `<variant>/pins/<version>` (`isPinned`) | `downloadedModels()` | `removeOtherVersions(of:)` from a store that gives another version, or `remove(_:)` (each deletes the marker with the version); never automatically |
| a ref | `<variant>/refs/<hash>` (small) | | `remove(_:)`; `removeOtherVersions(of:)` when its version goes |
| a download that was interrupted, cancelled or failed (not on a size or hash mismatch), or whose process died | staging and partial files of that variant | `unfinishedDownloads()` | the next download of it (resumes), `removeUnusedFiles()`, `remove(_:)` |
| a crash between swapping a repaired version in and deleting the damaged copy | the damaged copy in `staging/<variant>` | `unfinishedDownloads()` | the next download (emptied or reused), `removeUnusedFiles()` |
| a crash between installing a version and writing its ref | the version, named by no ref | `downloadedModels()` | the next call finds it by its receipt's `revisions` and writes the ref |
| a size or SHA-256 mismatch | nothing of that file | | |
| always | `.downloads/locks/<variant>.lock` (empty) | | never deleted |

## Source files

| File | What |
| --- | --- |
| `ModelStore.swift` | `ModelStore` gains `directory(for:progress:)` with a default implementation; `ModelDownloadProgress`; the one-call `transcribe(_:model:store:options:)` |
| `HuggingFaceModelStore.swift` | the public store: configuration, layout, which version to give, refs, leases handed out, recording resolutions, `update`, listing, removal and clean-up, the receipt, the injectable environment |
| `VariantDownload.swift` | one download of one variant under its lock: manifest, pin, an installed version or a new one (staging, reuse, verification, free space, files, retries, install), recording the resolution |
| `FileDownload.swift` | one file: resume with `Range` and `If-Range`, a lock on the partial file, the size cap, SHA-256 from the disk, move into place |
| `DownloadFiles.swift` | the variant lock (`flock`, with a device and inode check), the version leases, constant-memory hashing, `F_BARRIERFSYNC`, atomic writes, full-disk detection |
| `HTTPClient.swift` | `URLSession` with a session delegate: streamed bodies, `Accept-Encoding: identity`, redirect rules, token scoping |
| `DownloadCoordinator.swift` | one download per variant folder at a time in a process, shared by callers of the same repository, revision, pin and mode |
| `ModelManifest.swift` | decoding and validation of `manifest.json` |
| `ModelDownloadError.swift` | the error type |
| `ModelDiscovery.swift` | the `.downloading` loading step; `ModelDescription` names a version folder by the variant in its receipt |
| `Transcriber.swift` | `init(model:store:)` forwards download progress |

There is no third-party dependency: only `URLSession`, `CryptoKit`, `Synchronization` and
`Darwin`. The code builds under Swift 6 strict concurrency, with no `@unchecked Sendable` in the
library.

## What is tested

The tests are in `Tests/TranscribeKitTests/`:
`ModelDownloadTests.swift`, `ModelDownloadLocalServerTests.swift`,
`ModelDownloadRefTests.swift`, `ModelDownloadReviewTests.swift`,
`ModelDownloadLockTests.swift` and `ModelDownloadEndToEndTests.swift`. Most run against an
in-process fake hub (`FakeHub.swift`) or a local HTTP server (`LocalHub.swift`) that can cut a
transfer, ignore `Range`, redirect to another host, compress, and send bad ranges. No test needs
the network unless it is switched on.

What the tests cover:

- **Download and verification:** a multi-file variant with progress for both passes; reuse of
  files from another version (re-hashed); a damaged or truncated file downloaded again alone;
  staging left by another manifest cleared; a size or hash mismatch leaving nothing complete; a
  stream cut off at the declared size; a declared length that differs, refused before the body.
- **Manifest:** paths outside the variant, reserved names in another case, names that differ
  only in Unicode normalization, a manifest over 1 MB, a manifest for another variant, an edited
  manifest on disk, a receipt of another format, a copy from another repository or variant, and
  the per-variant manifest pin.
- **Resume and HTTP:** resume with `Range` and `If-Range`, from a partial file left by an
  earlier run, against a server that ignores `Range`, against a compressing server, and with
  bad `Content-Range` values; a short 206 keeping its bytes; a weak `ETag` not used; a mismatch
  after a resume fetched once more from byte 0.
- **Retries and cancellation:** transient errors retried; the retry count starting again only
  after progress; a server that keeps sending a short body giving up; cancellation during a
  transfer, during a retry wait, and while waiting for the lock; one caller cancelling without
  stopping the others.
- **Security:** the token reaching only the endpoint's origin; a redirect to plain HTTP refused;
  query strings left out of error URLs; repository and variant names validated on every call;
  an invalid `X-Repo-Commit` ignored.
- **Space:** too little free space refused before any file is requested; a disk that fills during
  the download keeping the bytes and saying so (simulated by a failing writer, and on a real
  40 MB disk image when `CTK_DISK_IMAGE_TESTS=1`).
- **Versions, refs and pins:** two branches not sharing a version; a pinned install not moving a
  branch store; refs kept apart by revision (`Beta` and `beta`); a missing or bad ref never
  handed out; a commit pin never returning another commit's files; updates installing beside
  the old version with files read during an update all from one version; a version folder bound
  to its manifest's full hash; a receipt keeping the most recent commits; ref files replaced
  atomically.
- **Leases and removal:** old versions deleted only when no process uses them (a real second
  process holds the lease); a lease surviving the deletion of `.downloads`; a version damaged or
  being deleted just before its lease not handed out; a repair keeping the lease; pinned
  versions kept until `removeOtherVersions(of:)`; a manifest that cannot be opened keeping its
  version; removal refused while a download runs.
- **Locks:** two real `transcribekit-cli download` processes on one models folder taking turns
  (one transfer of the large file, same folder printed); a process killed with SIGKILL while
  holding the lock, after which the lock is free at once and the download resumes from the kept
  bytes; a lock file replaced while held still keeping one writer; every non-blocking lock
  tolerating a momentary holder.
- **Memory:** a real `transcribekit-cli download` of a variant with a 1 GiB file, in a process
  of its own, measured with `/usr/bin/time -l`. The peak footprint must stay under 100 MB; it
  measured 21 to 50 MB across runs.
- **Threading:** the download does not run on the main actor.

Details of how the tests are run:

- Every async download test runs under a time limit (30 s by default), so a regression that
  hangs fails in seconds.
- Tests that launch processes (the command-line tool, `python3`, `hdiutil`, `/usr/bin/time`)
  take a gate exclusively. Every other download test takes it shared. This matters because a
  process spawned during another test can make a just-released lock look held (see
  [Locks that look held for a moment](#locks-that-look-held-for-a-moment)).
- Opt-in tests, set by environment variable:
  - `CTK_RELEASE_DIR` (a release folder) with `CTK_PARITY_DIR` (the Nano parity dumps) enables
    the end-to-end test. It serves the release folder over a local HTTP server, with large
    files redirected to another host and one transfer cut off, downloads `nano-fp16`, loads it,
    transcribes an English clip, and compares the text with the PyTorch reference.
  - `CTK_DISK_IMAGE_TESTS=1` runs the full-disk test on a disk image.
  - `CTK_LIVE_HF_CHECK=1` makes one GET of a small public file from huggingface.co, through
    the store's HTTP client, to check the real redirects and headers. It sends no token.
  - `CTK_SPAWN_STRESS=1` runs two loops that launch `/usr/bin/true` from a thread of the test
    process while a version is handed out and deleted, and while `remove(_:)` follows a
    hand-out. This is the case behind the lock retry.
- Tests that need the built command-line tool are skipped if it is not next to the test bundle.

Individual checks were also validated by disabling them one at a time in a private copy of the
package and confirming that a test fails. That tooling is not part of the repository. Two
checks survive such a mutation because they guard race windows that no test opens on purpose:
the device and inode checks of the variant lock and of the leases.

## Measurements

All on one Mac (M5 Pro, macOS 27.2.1), December 2026.

**Local server.**

- `nano-fp16`, the real release folder served over a local HTTP server, one transfer cut off
  and resumed: 888,431,683 bytes downloaded and loaded in 4.4 to 5.8 s. The transcript equals
  the PyTorch reference.
- `2b-fp32`, the real release folder (8.51 GB), downloaded by the release-built command-line
  tool from a local server in 4.2 s, with a peak memory footprint of 32 MB (`/usr/bin/time -l`).
  Progress passed from 51 % to 90 % while the 7.9 GB encoder weights were hashed.

**Against the published repository.** 2026-12-11, `transcribekit-cli` built from the code of
that day, no token, `--models-dir` on a scratch folder. The repository is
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

So redirects, the commit header, ranges and resuming behave on Hugging Face's servers as the
local test server simulates them.

## Not verified

- **Private and gated repositories** have not been tried with a token. A download with no token
  from a repository that was not yet public was refused with the access-denied message, as
  intended.
- **iPhone.** The store has not been run on a device: jetsam limits, data protection while the
  device is locked, suspension in the middle of a download, and the backup exclusion as iCloud
  sees it are untested.
- **Background and cellular downloads** are not supported: there is no background `URLSession`
  and no cellular-data option.
- **Slow or failing connections** other than a killed process and a cut transfer have not been
  tried against the real server.
- **Durability after a power loss** is reasoned (barrier syncs before the receipt and the refs),
  not tested.
- **Damage that keeps a file's size** in an installed version is not detected by the local
  completeness check, by design. Reused files are always re-hashed.
- **The inode checks** of the variant lock and the leases guard race windows that no test opens.
- **Leases last until the process exits.** A long-running process keeps the versions it used
  until it restarts.
- **Other programs** that delete or change files in the models folder are not ordered by the
  locks. Leases survive the deletion of `.downloads`, and a defeated variant lock cannot let two
  writers share a partial file.
- **Whether Core ML re-reads a model's files by path after loading** is unknown. It matters only
  for `remove(_:)` and `removeOtherVersions(of:)`, since versions are otherwise never changed.
- **Timing-dependent assertions.** `URLSession` may drop the last bytes it buffered before it
  reports a dropped connection, so a resume can start earlier than the bytes the server sent.
  The retry tests assert what the store guarantees (each resume starts at or after the last by
  at most the bytes sent) and not exact offsets.
