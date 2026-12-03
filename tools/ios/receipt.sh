#!/bin/sh
# Paths in the sorted receipt identify the prepared build and the final device files.
set -eu
kind=$1
root=$2
cd "$root"
case "$kind" in
    source)
        set -- game.json modules nxgame.dylib shaders
        if [ -d shader-src ]; then set -- "$@" shader-src; fi
        prefix=source/ ;;
    shared)
        set --
        for file in *; do
            case "$file" in game.json|nxgame.dylib|shader-src|shaders|pipecache|pipelines|pipelines.mtl4archive|save) continue;; esac
            set -- "$@" "$file"
        done
        if [ -f pipelines/shipped.list ]; then set -- "$@" pipelines/shipped.list; fi
        prefix=nxkit/ ;;
    framework)
        set -- NxGame.framework
        prefix=Frameworks/ ;;
    device)
        set -- game.json shaders
        prefix=nxkit/ ;;
    staged)
        set -- Frameworks/NxGame.framework nxkit
        prefix= ;;
    *) exit 2 ;;
esac
# Keep the hash command's status even when a formatter succeeds.
rows=$(mktemp)
trap 'rm -f "$rows"' EXIT
find "$@" -type f -exec shasum -a 256 -- {} + > "$rows"
sed "s|^\([0-9a-f]\{64\}  \)|\1$prefix|" "$rows"
