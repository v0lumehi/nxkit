#!/bin/sh
# Prepare the input once with NXB_KEEP_MSL=1 nxb build (add --auto-analyze for a title without a module).
set -eu
fail() { echo "ios-assets: $*" >&2; exit 1; }
[ "$#" -eq 2 ] || fail "usage: $0 Game.app new-device-directory"
mac=$(cd "$1" && pwd -P)
case "$mac" in *.app) ;; *) fail "expected the prepared nxb app";; esac
run=$mac/Contents/Resources/nxkit
src=$(cd "$(dirname "$0")" && pwd -P)
parent=$(cd "$(dirname "$2")" && pwd -P)
out=$parent/$(basename "$2")
case "$out/" in "$mac/"*) fail "place the output outside the nxb app";; esac
[ ! -e "$out" ] && [ ! -L "$out" ] || fail "output already exists: $out"
[ -f "$run/game.json" ] && [ -f "$run/nxgame.dylib" ] && [ -d "$run/modules" ] && [ -d "$run/shaders" ] ||
    fail "expected a prepared single NVN game with modules and shaders"
sh "$src/check-sdk.sh"
for tool in clang metal metallib vtool otool lipo; do xcrun --sdk iphoneos -f "$tool" >/dev/null; done
[ "$(plutil -extract CFBundleExecutable raw -o - "$mac/Contents/Info.plist")" = nxkit-host ] || fail "expected nxkit-host"
bundle_id=$(plutil -extract CFBundleIdentifier raw -o - "$mac/Contents/Info.plist")
work=$(mktemp -d "$parent/.nxkit-assets.XXXXXX")
owned=
trap 'if [ -n "$owned" ]; then rm -rf "$out"; fi; rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM
snap=$work/input
product=$work/device
mkdir -p "$snap" "$product/NxGame.framework" "$work/compiler"
for name in game.json nxgame.dylib modules shaders shader-src; do
    [ -e "$run/$name" ] || continue
    bad=$(find "$run/$name" ! -type f ! -type d -print)
    [ -z "$bad" ] || fail "expected regular input files: $bad"
    mkdir -p "$snap/$(dirname "$name")"
    cp -R "$run/$name" "$snap/$name"
done
sh "$src/receipt.sh" source "$snap" > "$work/original"
LC_ALL=C sort -o "$work/original" "$work/original"
cargo run --quiet --locked --release --manifest-path "$src/assets/Cargo.toml" -- "$snap" "$work/compiler" "$product"
plist=$product/NxGame.framework/Info.plist
plutil -create xml1 "$plist"
for pair in "CFBundleIdentifier=$bundle_id.NxGame" CFBundleExecutable=NxGame CFBundleName=NxGame \
    CFBundlePackageType=FMWK CFBundleInfoDictionaryVersion=6.0 CFBundleVersion=1 CFBundleShortVersionString=1.0.0 \
    MinimumOSVersion=26.2; do
    plutil -insert "${pair%%=*}" -string "${pair#*=}" "$plist"
done
plutil -insert CFBundleSupportedPlatforms -array "$plist"
plutil -insert CFBundleSupportedPlatforms.0 -string iPhoneOS "$plist"
sh "$src/check-device.sh" guest "$product/NxGame.framework/NxGame"
sh "$src/receipt.sh" source "$run" > "$work/live"
LC_ALL=C sort -o "$work/live" "$work/live"
cmp "$work/original" "$work/live" || fail "nxb input changed during conversion"
cp "$work/original" "$work/receipt"
sh "$src/receipt.sh" shared "$run" >> "$work/receipt"
sh "$src/receipt.sh" framework "$product" >> "$work/receipt"
sh "$src/receipt.sh" device "$product" >> "$work/receipt"
LC_ALL=C sort "$work/receipt" > "$product/inputs.sha256"
mkdir "$out"
owned=yes
mv "$product/NxGame.framework" "$product/game.json" "$product/shaders" "$product/inputs.sha256" "$out/"
owned=
