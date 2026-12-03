#!/bin/sh
# Prepare one temporary nxb app and package it as an unsigned device IPA.
set -eu
fail() { echo "ios-build: $*" >&2; exit 1; }
[ "$#" -ge 2 ] || fail "usage: $0 output.ipa <nxb build inputs and options>"
out=$1
shift
case "$out" in *.ipa) ;; *) fail "expected an .ipa output";; esac
[ ! -e "$out" ] && [ ! -L "$out" ] || fail "output already exists: $out"
for arg do
    case "$arg" in -o|--out|--out=*) fail "the wrapper sets the nxb app output";; esac
done

src=$(CDPATH= cd "$(dirname "$0")" && pwd -P)
sh "$src/check-sdk.sh"
parent=$(CDPATH= cd "$(dirname "$out")" && pwd -P)
work=$(mktemp -d "$parent/.nxkit-game.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM
name=${out##*/}
app=$work/${name%.ipa}.app
NXB_KEEP_MSL=1 nxb build -o "$app" --gpu none "$@"
sh "$src/build-ipa.sh" "$app" "$parent/$name"
