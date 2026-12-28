#!/bin/bash
# Downloads DJI's Mobile SDK and DJI's video decoder into phone/DJI, which git ignores.
# Run it once before building for a real iPhone. The iOS Simulator does not need it.
set -euo pipefail

sdk_url="https://terra-1-g.djicdn.com/71a7d383e71a4fb8887a310eb746b47f/msdk/iOS_Mobile_SDK_4.16.2_20221025.zip"
sdk_sha256="76ec3dc888c38897bfa61689e3623a9def674f999782e2d85c67fa8e0ee58b52"
widget_url="https://github.com/dji-sdk/DJIWidget.git"
widget_tag="1.6.8"
widget_commit="edcf1d0e0325dc69cc4d4de05f4595ef97a9051c"

cd "$(dirname "$0")"
mkdir -p DJI
cd DJI

fail() {
    echo "get-dji: $1" >&2
    exit 1
}

require_arm64() {
    [ -f "$1" ] || fail "$1 is missing"
    lipo -archs "$1" | grep -qw arm64 || fail "$1 has no arm64 slice"
}

if [ ! -d iOS_Mobile_SDK/DJISDK.framework ]; then
    archive="$(mktemp -d)/sdk.zip"
    trap 'rm -rf "$(dirname "$archive")"' EXIT
    echo "Downloading DJI Mobile SDK 4.16.2 (45 MB)"
    curl --fail --location --silent --show-error --output "$archive" "$sdk_url"
    found="$(shasum -a 256 "$archive" | cut -d ' ' -f 1)"
    [ "$found" = "$sdk_sha256" ] || fail "the SDK archive has checksum $found, expected $sdk_sha256"
    unzip -tq "$archive" >/dev/null || fail "the SDK archive does not open"
    rm -rf unpacked
    unzip -q "$archive" -d unpacked
    framework="$(find unpacked -type d -name DJISDK.framework -not -path '*__MACOSX*' | head -1)"
    [ -n "$framework" ] || fail "the SDK archive has no DJISDK.framework"
    rm -rf iOS_Mobile_SDK
    mv "$(dirname "$framework")" iOS_Mobile_SDK
    rm -rf unpacked
fi

if [ ! -d DJIWidget/FFmpeg ]; then
    echo "Downloading DJIWidget $widget_tag"
    rm -rf DJIWidget
    git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$widget_tag" "$widget_url" DJIWidget
fi
commit="$(git -C DJIWidget rev-parse HEAD)"
[ "$commit" = "$widget_commit" ] || fail "DJIWidget is at $commit, expected $widget_commit"

# DJIWidget's sources include each other as <DJIWidget/Name.h>, but the files sit in nested folders.
# One flat folder of links, and a module map for Swift, do what CocoaPods would do.
rm -rf Headers Modules
mkdir -p Headers/DJIWidget Modules
find DJIWidget/DJIWidget -name '*.h' | while read -r header; do
    ln -s "../../$header" "Headers/DJIWidget/"
done
printf 'module DJIWidget {\n    umbrella header "../Headers/DJIWidget/DJIWidget.h"\n    export *\n}\n' > Modules/module.modulemap

require_arm64 iOS_Mobile_SDK/DJISDK.framework/DJISDK
require_arm64 DJIWidget/FFmpeg/FFmpeg.framework/FFmpeg
echo "DJI packages are ready in phone/DJI"
