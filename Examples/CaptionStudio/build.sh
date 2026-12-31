#!/bin/bash
# Package the same Xcode target that runs on iPhone and iPad.
set -euo pipefail
if [[ $# != 1 || ( "$1" != *.app && "$1" != *.zip ) ]]; then
    echo 'Usage: build.sh "Caption Studio.app" or build.sh "Caption Studio.zip"' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
app=$1
if [[ -e "$app" || -L "$app" ]]; then
    echo "Choose a new destination. $app already exists." >&2
    exit 2
fi
if [[ ! -d "$here/StudioResources/Local.nosync/Aligner/WordAligner.mlmodelc" ]]; then
    echo 'Run prepare-models.sh with the speech and alignment models first.' >&2
    exit 2
fi
derived="${CAPTION_BUILD_DIR:-$(mktemp -d -t CaptionStudio)}"
xcodebuild -project "$here/../TranscribeDemo/TranscribeDemo.xcodeproj" -scheme TranscribeDemo \
    -configuration Release -destination 'platform=macOS,arch=arm64' -derivedDataPath "$derived" build
built="$derived/Build/Products/Release/Caption Studio.app"
codesign --verify --deep --strict "$built"
mkdir -p "$(dirname "$app")"
if [[ "$app" == *.zip ]]; then
    ditto -c -k --keepParent --norsrc "$built" "$app"
    checked=$(mktemp -d -t CaptionStudioArchive)
    ditto -x -k "$app" "$checked"
    codesign --verify --deep --strict "$checked/Caption Studio.app"
    diff -qr "$built" "$checked/Caption Studio.app"
else
    # File Provider can attach FinderInfo to every bundle in a Documents
    # folder. Verify the signed source strictly above, compare every byte
    # after copying and check the installed signature independently.
    ditto --norsrc "$built" "$app"
    diff -qr "$built" "$app"
    codesign --verify --deep "$app"
fi
echo "$app"
