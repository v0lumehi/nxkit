#!/bin/sh
# Use the .app produced by nxb build (with --auto-analyze for a title without a
# module). Supply the matching iOS device nxkit runtime archive, NxGame.framework and
# Metal files made together by tools/ios/build-assets.sh.
# Build the archive with IPHONEOS_DEPLOYMENT_TARGET=26.2 cargo rustc --release --locked
# --target aarch64-apple-ios -p nxkit-host --lib --crate-type staticlib -- --print native-static-libs.
# Optional trailing arguments are the archive's native clang link dependencies.
set -eu
fail() { echo "ios-package: $*" >&2; exit 1; }
if [ "$#" -lt 4 ]; then
    echo "usage: $0 Game.app libnxkit_host.a ios-game-files output.ipa [native link flags...]" >&2
    exit 2
fi
mac=$(cd "$1" && pwd -P)
case "$mac" in *.app) ;; *) fail "expected the .app from nxb build";; esac
run=$mac/Contents/Resources/nxkit
host=$(cd "$(dirname "$2")" && pwd -P)/$(basename "$2")
device=$(cd "$3" && pwd -P)
outdir=$(cd "$(dirname "$4")" && pwd -P)
out=$outdir/$(basename "$4")
shift 4
case "$out" in *.ipa) ;; *) fail "output must end in .ipa";; esac
case "$outdir/" in "$mac/"*|"$device/"*) fail "place the output outside the inputs";; esac
[ ! -e "$out" ] && [ ! -L "$out" ] || fail "output already exists: $out"
[ -f "$mac/Contents/Info.plist" ] && [ -f "$run/game.json" ] || fail "expected an nxb app with one game"
[ -f "$host" ] || fail "missing iOS device host archive: $host"
framework=$device/NxGame.framework
guest=$framework/NxGame
[ -f "$guest" ] || fail "missing iOS device guest library: $guest"
bad=$(find "$run" "$device" ! -type f ! -type d -print)
[ -z "$bad" ] || fail "expected regular files and directories: $bad"
src=$(cd "$(dirname "$0")" && pwd -P)
sh "$src/check-sdk.sh"
[ "$(plutil -extract CFBundleExecutable raw -o - "$mac/Contents/Info.plist")" = nxkit-host ] || fail "expected nxkit-host"

sh "$src/check-device.sh" guest "$guest"

work=$(mktemp -d "$outdir/.nxkit-ipa.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM
app=$work/Payload/$(basename "$mac")
mkdir -p "$app"
cp "$src/Info.plist" "$app/Info.plist"
for key in CFBundleExecutable CFBundleIdentifier CFBundleName CFBundleDisplayName CFBundlePackageType \
           CFBundleInfoDictionaryVersion; do
    value=$(plutil -extract "$key" raw -expect string -o - "$mac/Contents/Info.plist")
    plutil -insert "$key" -string "$value" "$app/Info.plist"
done
sh "$src/link-host.sh" "$host" "$app/nxkit-host" "$@"
sh "$src/check-device.sh" host "$app/nxkit-host"
sh "$src/stage-game.sh" "$run" "$device" "$app"
sh "$src/stage-icon.sh" "$mac/Contents/Resources" "$app" "$work"
(cd "$work" && zip -q -X -r archive.ipa Payload)
unzip -tq "$work/archive.ipa"
ln "$work/archive.ipa" "$out"
shasum -a 256 "$out"
