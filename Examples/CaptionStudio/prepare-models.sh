#!/bin/bash
# Assemble the local model folder shared by Xcode's iOS and macOS destinations.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: prepare-models.sh NANO_VARIANT_DIR ALIGNER_DIR" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
nano=$1
aligner=$2
output="$here/StudioResources/Local.nosync"
if [[ -e "$output" || -L "$output" ]]; then
    echo "Models are already present at $output. Move them aside before changing variants." >&2
    exit 2
fi
res=$(mktemp -d -t StudioResources)
mkdir -p "$res/Nano" "$res/Aligner"
# Copy only published model files, never the downloader's local receipts or locks.
cp -R "$nano/AudioEncoder.mlmodelc" "$nano/TextDecoder.mlmodelc" "$nano/config.json" \
    "$nano/tokenizer.json" "$nano/manifest.json" "$res/Nano/"
python3 - "$res/Nano" <<'PY'
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_bytes())
config = json.loads((root / "config.json").read_bytes())
if (config.get("format_version") != 2 or config.get("variant") not in ("nano-8bit", "nano-fp16")
        or config["variant"] != manifest.get("variant")):
    raise SystemExit("Use a published format-2 Nano 8-bit or FP16 folder with its matching manifest.")
files = {entry["path"]: entry for entry in manifest["files"]}
paths = list(root.rglob("*"))
if any(file.is_symlink() for file in paths):
    raise SystemExit("The speech model must contain regular files.")
copied = {file.relative_to(root).as_posix() for file in paths if file.is_file()} - {"manifest.json"}
if set(files) != copied or len(files) != len(manifest["files"]):
    raise SystemExit("The contents of the speech model differ from the manifest.")
for name, entry in files.items():
    file = root / name
    digest = hashlib.sha256()
    with file.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if file.stat().st_size != entry["size"] or digest.hexdigest() != entry["sha256"]:
        raise SystemExit(f"Missing or damaged speech model file: {name}")
PY
cp "$root/release/LICENSE-2.0.txt" "$res/Nano/LICENSE"
sed -e 's/{{TITLE}}/TranscribeKit Nano/' -e 's/{{COPYRIGHT}}/2026 Zach Lichtman/' \
    "$root/release/NOTICE-models.txt" > "$res/Nano/NOTICE"
cp "$aligner/tokenizer.json" "$aligner/alignment_tokenizer.json" "$aligner/LICENSE" "$aligner/NOTICE" "$res/Aligner/"
if [[ -d "$aligner/WordAligner.mlmodelc" ]]; then
    cp -R "$aligner/WordAligner.mlmodelc" "$res/Aligner/"
else
    xcrun coremlcompiler compile "$aligner/WordAligner.mlpackage" "$res/Aligner"
fi
cp "$root/LICENSE" "$root/NOTICE" "$res/"

if [[ -n "${CTK_SNAPSHOT_DIR:-}" ]]; then
    # First two sentences only. Do not bundle arbitrary local recordings.
    python3 - "$CTK_SNAPSHOT_DIR/tests/audio/en_us-1852__row_000300.wav" "$res/Example.wav" <<'PY'
import hashlib, sys, wave
from pathlib import Path
source, destination = sys.argv[1:]
if hashlib.sha256(Path(source).read_bytes()).hexdigest() != "f9dbd1282c3e26246abb4b1e90c617fbfb2505561081b5acc872a2d698aa2039":
    raise SystemExit("Expected the original FLEURS en_us-1852__row_000300.wav")
with wave.open(source) as src, wave.open(destination, "wb") as dst:
    dst.setparams(src.getparams())
    dst.writeframes(src.readframes(round(src.getframerate() * 14.1)))
PY
    cat >> "$res/NOTICE" <<'NOTICE'

This app includes Example.wav, the first 14.1 seconds of en_us-1852__row_000300.wav,
a FLEURS recording (Conneau et al., 2022, CC BY 4.0, https://creativecommons.org/licenses/by/4.0/)
of FLoRes-101 text (Goyal et al., 2021, CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/).
The excerpt is shared under CC BY-SA 4.0. No other changes were made to this audio.
https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/bb5db01cc62986c11ea68c7e141ca95a262cc35b/tests/audio
NOTICE
fi
mv "$res" "$output"
echo "$output"
