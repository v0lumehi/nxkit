#!/bin/sh
# Validate the linked device image before recording or consuming its build receipt.
set -eu
fail() { echo "ios-package: $*" >&2; exit 1; }
kind=$1
case "$kind" in guest|host) ;; *) fail "expected guest or host";; esac
guest=$2
framework=$(dirname "$guest")
check_device() {
    [ "$(xcrun lipo -archs "$1")" = arm64 ] || fail "expected one arm64 slice: $1"
    build=$(xcrun vtool -arch arm64 -show-build "$1")
    printf '%s\n' "$build" | grep -Eq '^[[:space:]]*platform[[:space:]]+IOS[[:space:]]*$' || fail "expected an iOS device image: $1"
    printf '%s\n' "$build" | grep -Eq '^[[:space:]]*minos[[:space:]]+26[.]2([.]0)?[[:space:]]*$' || fail "expected iOS 26.2 deployment target: $1"
    commands=$(xcrun otool -arch arm64 -l "$1")
    if printf '%s\n' "$commands" | grep -qw LC_CODE_SIGNATURE; then fail "expected an unsigned binary: $1"; fi
}
check_device "$guest"
[ "$kind" = guest ] || exit 0
[ "$(plutil -extract CFBundleExecutable raw -o - "$framework/Info.plist")" = NxGame ] &&
[ "$(plutil -extract MinimumOSVersion raw -o - "$framework/Info.plist")" = 26.2 ] &&
[ "$(plutil -extract CFBundlePackageType raw -o - "$framework/Info.plist")" = FMWK ] ||
    fail "invalid NxGame.framework metadata"
install_name=$(xcrun otool -D "$guest" | tail -n 1)
[ "$install_name" = '@rpath/NxGame.framework/NxGame' ] || fail "unexpected guest framework install name"
header=$(xcrun otool -arch arm64 -hv "$guest")
printf '%s\n' "$header" | grep -qw DYLIB || fail "expected a guest dylib"
printf '%s\n' "$commands" | grep -Eq '^[[:space:]]*segname __NX_HEAP$' || fail "guest has no __NX_HEAP reservation"
