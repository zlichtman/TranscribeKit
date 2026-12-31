#!/bin/bash
# Exercise the shared SwiftUI editor and render both layout presets with local models.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo 'Usage: check-sample.sh XCODE_DERIVED_DATA NEW_OUTPUT_DIRECTORY' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
products=$(cd "$1/Build/Products/Release" && pwd)
resources="$products/Caption Studio.app/Contents/Resources"
if [[ ! -f "$products/TranscribeKit.o" || ! -f "$resources/StudioResources/Local.nosync/Example.wav" ]]; then
    echo 'Build the Mac app in Release with the bundled sample and both models first.' >&2
    exit 2
fi
if [[ -e "$2" || -L "$2" ]]; then
    echo 'Choose a new output directory for the preview.' >&2
    exit 2
fi
scratch=$(mktemp -d -t CaptionStudioCheck)
ln -s "$resources/StudioResources" "$scratch/StudioResources"
ln -s "$resources/StudioMark.png" "$scratch/StudioMark.png"
src="$here/Sources/CaptionStudio"
xcrun swiftc -parse-as-library -swift-version 6 -module-name CheckCaptionStudio \
    -target arm64-apple-macosx15.0 -I "$products" "$products/TranscribeKit.o" \
    "$here"/../TranscribeDemo/TranscribeDemo/*.swift "$src"/Editing/*.swift \
    "$src/Editor.swift" "$src/Studio.swift" "$src/StudioView.swift" \
    "$here/Checks/CheckSample.swift" -o "$scratch/CheckSample"
mkdir -p "$(dirname "$2")"
mkdir "$2"
cd "$2"
"$scratch/CheckSample"
cp "$here/Checks/Preview.html" index.html
cp "$resources/StudioMark.png" StudioMark.png
cp "$resources/StudioResources/Local.nosync/NOTICE" NOTICE.txt
printf '\nExample.srt and Example.vtt contain machine-generated captions for the excerpt described above.\n' >> NOTICE.txt
echo "Preview ready at $PWD/index.html"
