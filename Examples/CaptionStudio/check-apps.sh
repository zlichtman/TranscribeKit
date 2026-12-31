#!/bin/bash
# Check the finished bundles. Xcode supplies a platform-specific icon file and mask.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo 'Usage: check-apps.sh MAC_APP IOS_APP' >&2
    exit 2
fi
mac="$1/Contents"
mobile="$2"
check() {
    local actual
    actual=$(plutil -extract "$2" raw -o - "$1/Info.plist")
    if [[ "$actual" != "$3" ]]; then
        echo "$1 has $2 = $actual, expected $3" >&2
        exit 1
    fi
}
for app in "$mac" "$mobile"; do
    check "$app" CFBundleDisplayName 'Caption Studio'
    check "$app" CFBundleExecutable 'Caption Studio'
done
for key in CFBundleIdentifier CFBundleShortVersionString CFBundleVersion NSMicrophoneUsageDescription; do
    expected=$(plutil -extract "$key" raw -o - "$mac/Info.plist")
    test -n "$expected"
    check "$mobile" "$key" "$expected"
done
check "$mac" CFBundleIconName StudioIcon
check "$mobile" CFBundleIcons.CFBundlePrimaryIcon.CFBundleIconName StudioIcon
check "$mobile" 'CFBundleIcons~ipad.CFBundlePrimaryIcon.CFBundleIconName' StudioIcon
check "$mobile" UIDeviceFamily.0 1
check "$mobile" UIDeviceFamily.1 2
for resources in "$mac/Resources" "$mobile"; do
    test -s "$resources/StudioMark.png"
    test -s "$resources/Assets.car"
    test -s "$resources/StudioResources/README.txt"
done
# Xcode optimizes the iOS PNG into CgBI. Compare the decoded pixels instead
# of the platform-specific compression or the icon's system-applied mask.
marks=$(mktemp -d -t CaptionStudioMarks)
trap 'rm -f "$marks/mac.bmp" "$marks/mobile.bmp"; rmdir "$marks"' EXIT
sips -s format bmp "$mac/Resources/StudioMark.png" --out "$marks/mac.bmp" >/dev/null
sips -s format bmp "$mobile/StudioMark.png" --out "$marks/mobile.bmp" >/dev/null
cmp "$marks/mac.bmp" "$marks/mobile.bmp"
diff -qr "$mac/Resources/StudioResources" "$mobile/StudioResources"
echo 'Caption Studio has the same identity, icon source, in-app logo and resources on Mac, iPhone and iPad.'
