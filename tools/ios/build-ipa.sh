#!/bin/sh
# Build one unsigned device IPA from a prepared nxb game with retained MSL.
set -eu
fail() { echo "ios-build: $*" >&2; exit 1; }
[ "$#" -eq 2 ] || fail "usage: $0 Game.app output.ipa"
mac=$(cd "$1" && pwd -P)
parent=$(cd "$(dirname "$2")" && pwd -P)
out=$parent/$(basename "$2")
case "$out" in *.ipa) ;; *) fail "expected an .ipa output";; esac
case "$out/" in "$mac/"*) fail "place the output outside the nxb app";; esac
[ ! -e "$out" ] && [ ! -L "$out" ] || fail "output already exists: $out"
src=$(cd "$(dirname "$0")" && pwd -P)
work=$(mktemp -d "$parent/.nxkit-build.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM
sh "$src/build-assets.sh" "$mac" "$work/device"
# Reuse compiled intermediates while keeping this package's archive in its private target directory.
host_cache=${CARGO_BUILD_BUILD_DIR:-${CARGO_TARGET_DIR:-"$src/../../target"}/ios-host}
if ! CARGO_BUILD_BUILD_DIR="$host_cache" IPHONEOS_DEPLOYMENT_TARGET=26.2 cargo rustc --color=never --locked --release --manifest-path "$src/../../Cargo.toml" \
    --target-dir "$work/host" --target aarch64-apple-ios -p nxkit-host --lib --crate-type staticlib \
    -- --print native-static-libs > "$work/rustc.log" 2>&1; then
    cat "$work/rustc.log" >&2
    exit 1
fi
libs=$(sed -n 's/^.*note: native-static-libs: //p' "$work/rustc.log" | tail -1)
[ -n "$libs" ] || fail "rustc did not report native static link libraries"
# rustc emits a space-separated list of linker arguments. Keep its order and repeats.
set -f
set -- $libs
sh "$src/package.sh" "$mac" "$work/host/aarch64-apple-ios/release/libnxkit_host.a" \
    "$work/device" "$out" "$@"
