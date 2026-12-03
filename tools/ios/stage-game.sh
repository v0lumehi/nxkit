#!/bin/sh
# Stage nxb's run folder in the new, private app directory of package.sh.
set -eu
run=$1
device=$2
app=$3
dest=$app/nxkit
mkdir -p "$dest"
mkdir -p "$app/Frameworks/NxGame.framework"
cp "$device/NxGame.framework/NxGame" "$device/NxGame.framework/Info.plist" "$app/Frameworks/NxGame.framework/"
for item in "$run"/*; do
    case ${item##*/} in
        game.json|nxgame.dylib|shader-src|shaders|pipecache|pipelines|pipelines.mtl4archive|save) continue ;;
    esac
    cp -R "$item" "$dest/"
done
cp "$device/game.json" "$dest/game.json"
cp -R "$device/shaders" "$dest/shaders"
for item in "$dest/shaders"/*.metallib; do
    header=$(od -An -N16 -tx1 "$item" | tr -d '[:space:]')
    case "$header" in 4d544c420100??????????821a000200) ;;
        *) echo "expected iOS 26.2 Metal library: $item" >&2; exit 1 ;;
    esac
done
# This title-resolved pipeline list comes from nxb's manifest and shaders on both platforms.
if [ -f "$run/pipelines/shipped.list" ]; then
    mkdir -p "$dest/pipelines"
    cp "$run/pipelines/shipped.list" "$dest/pipelines/shipped.list"
fi

# Verify the prepared inputs and the files actually staged, including both versions of game.json.
inventory=$(mktemp)
trap 'rm -f "$inventory"' EXIT
src=$(cd "$(dirname "$0")" && pwd -P)
sh "$src/receipt.sh" source "$run" > "$inventory"
sh "$src/receipt.sh" staged "$app" >> "$inventory"
LC_ALL=C sort -o "$inventory" "$inventory"
cmp -s "$device/inputs.sha256" "$inventory" || {
    echo "ios-package: staged game differs from the device build's inputs.sha256" >&2
    exit 1
}
