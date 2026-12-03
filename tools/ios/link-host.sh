#!/bin/sh
# Link the production UIKit executable with the native dependencies printed by cargo rustc.
set -eu
if [ "$#" -lt 2 ]; then
    echo "usage: $0 libnxkit_host.a output [native link flags...]" >&2
    exit 2
fi
host=$1
out=$2
shift 2
[ -f "$host" ] || { echo "missing iOS device host archive: $host" >&2; exit 1; }
[ ! -e "$out" ] && [ ! -L "$out" ] || { echo "output already exists: $out" >&2; exit 1; }
src=$(cd "$(dirname "$0")" && pwd -P)
sh "$src/check-sdk.sh"
sdk=$(xcrun --sdk iphoneos --show-sdk-path)
work=$(mktemp -d "$(dirname "$out")/.nxkit-link.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM
xcrun --sdk iphoneos clang -target arm64-apple-ios26.2 -isysroot "$sdk" -fobjc-arc -O2 \
    "$src/Game.m" "$host" "$@" -framework UIKit -framework CoreGraphics -framework QuartzCore -framework Foundation -framework AVFAudio \
    -Wl,-no_adhoc_codesign -o "$work/nxkit-host"
ln "$work/nxkit-host" "$out"
