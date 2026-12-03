#!/bin/sh
# Check the selected device SDK before preparing a game or linking its host.
set -eu
sdk=$(xcrun --sdk iphoneos --show-sdk-version 2>/dev/null) || sdk=
if ! printf '%s\n' "$sdk" | awk -F. '
    /^[0-9]+([.][0-9]+)*$/ { ok = $1 + 0 > 26 || ($1 + 0 == 26 && $2 + 0 >= 2) }
    END { exit !ok }
'; then
    echo "Xcode with the iPhoneOS SDK 26.2 or later is required" >&2
    exit 1
fi
