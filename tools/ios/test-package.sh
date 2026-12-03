#!/bin/sh
# Check the game files the UIKit entry point consumes. The fixture has no game code.
set -eu
src=$(cd "$(dirname "$0")" && pwd -P)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
mac='Sample Game.app'
run=$mac/Contents/Resources/nxkit
mkdir -p "$run/modules" "$run/romfs" "$run/shaders" "$run/pipelines" "$run/pipecache" "$run/save" device/shaders device/NxGame.framework
printf '{"version":"1.8d.310c","engine":{"family":null},"dylib":"nxgame.dylib"}' > "$run/game.json"
printf '{"version":"1.8d.310c","engine":{"family":null},"dylib":"../Frameworks/NxGame.framework/NxGame"}' > device/game.json
printf shared > "$run/modules/main.bin"
printf data > "$run/romfs/file"
printf mac > "$run/nxgame.dylib"
printf mac > "$run/shaders/entry.metallib"
printf mac-reflection > "$run/shaders/entry.json"
printf ios-reflection > device/shaders/entry.json
printf mac > "$run/pipelines/mac.mtl4archive"
printf mac > "$run/pipecache/runtime.mtl4archive"
printf shared > "$run/pipelines/shipped.list"
printf ios > device/NxGame.framework/NxGame
printf metadata > device/NxGame.framework/Info.plist
printf 'MTLB\001\000\002\000\010\000\000\202\032\000\002\000' > device/shaders/entry.metallib
printf ios > device/pipelines.mtl4archive
# Fixture producer records the inputs and device outputs together, before staging.
(
    cd "$run"
    shasum -a 256 modules/main.bin romfs/file pipelines/shipped.list
) | sed 's/  /  nxkit\//' > input-hashes
(
    cd device
    shasum -a 256 game.json shaders/entry.metallib shaders/entry.json
) | sed 's/  /  nxkit\//' >> input-hashes
(
    cd device
    shasum -a 256 NxGame.framework/NxGame NxGame.framework/Info.plist
) | sed 's/  /  Frameworks\//' >> input-hashes
(
    cd "$run"
    shasum -a 256 game.json modules/main.bin nxgame.dylib shaders/entry.metallib shaders/entry.json
) | sed 's/  /  source\//' >> input-hashes
LC_ALL=C sort input-hashes > device/inputs.sha256
# Check the producer's inventory independently of the staging check.
(
    sh "$src/receipt.sh" source "$run"
    sh "$src/receipt.sh" shared "$run"
    sh "$src/receipt.sh" device device
    sh "$src/receipt.sh" framework device
) > produced-hashes
LC_ALL=C sort -o produced-hashes produced-hashes
cmp device/inputs.sha256 produced-hashes
sh "$src/stage-game.sh" "$run" device staged
for file in modules/main.bin romfs/file pipelines/shipped.list; do cmp "$run/$file" "staged/nxkit/$file"; done
for file in NxGame Info.plist; do cmp "device/NxGame.framework/$file" "staged/Frameworks/NxGame.framework/$file"; done
test ! -e staged/nxkit/nxgame.dylib
for file in game.json shaders/entry.metallib shaders/entry.json; do cmp "device/$file" "staged/nxkit/$file"; done
test ! -e staged/nxkit/pipelines/mac.mtl4archive
test ! -e staged/nxkit/pipelines.mtl4archive
test ! -e staged/nxkit/pipecache
test ! -e staged/nxkit/save

# No artwork leaves the base plist intact. With a device SDK, also exercise
# both prepared-app layouts against the native asset catalog compiler.
resources=$PWD/$mac/Contents/Resources
icon_app=$PWD/staged
mkdir icon-work
cp "$src/Info.plist" "$icon_app/Info.plist"
sh "$src/stage-icon.sh" "$resources" "$icon_app" "$PWD/icon-work"
cmp "$src/Info.plist" "$icon_app/Info.plist"
test ! -e "$icon_app/Assets.car"
if sh "$src/check-sdk.sh" >/dev/null 2>&1; then
    # A synthetic 2x2 orange RGB PNG.
    printf %s 'iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP8X8PAwMDAxMDAwMDAAAAS7QF/XZ1z+gAAAABJRU5ErkJggg==' |
        openssl base64 -d -A > swatch.png
    for kind in jpeg icns; do
        fixture=$PWD/icon-$kind
        mkdir -p "$fixture/app/nxkit" "$fixture/work"
        cp "$src/Info.plist" "$fixture/app/Info.plist"
        if [ "$kind" = jpeg ]; then
            sips -s format jpeg swatch.png --out "$fixture/app/nxkit/icon.jpg"
        else
            mkdir Fixture.iconset
            sips -z 1024 1024 swatch.png --out Fixture.iconset/icon_512x512@2x.png
            iconutil -c icns -o "$resources/AppIcon.icns" Fixture.iconset
        fi
        sh "$src/stage-icon.sh" "$resources" "$fixture/app" "$fixture/work"
        test -s "$fixture/app/Assets.car"
        for family in CFBundleIcons CFBundleIcons~ipad; do
            key=$family.CFBundlePrimaryIcon.CFBundleIconName
            test "$(plutil -extract "$key" raw -o - "$fixture/app/Info.plist")" = AppIcon
        done
    done
fi

for manifest in "$run/game.json" device/game.json; do
    cp "$manifest" saved.json
    printf '\n' >> "$manifest"
    if sh "$src/stage-game.sh" "$run" device "changed-${manifest%%/*}" >log 2>&1; then exit 1; fi
    grep -q 'inputs.sha256' log
    mv saved.json "$manifest"
done
printf changed >> "$run/shaders/entry.json"
if sh "$src/stage-game.sh" "$run" device changed-source >log 2>&1; then exit 1; fi
grep -q 'inputs.sha256' log
printf mac-reflection > "$run/shaders/entry.json"
printf other > "$run/romfs/file"
if sh "$src/stage-game.sh" "$run" device changed-romfs >log 2>&1; then exit 1; fi
grep -q 'inputs.sha256' log
printf data > "$run/romfs/file"
printf different >> device/shaders/entry.metallib
if sh "$src/stage-game.sh" "$run" device mixed >log 2>&1; then exit 1; fi
grep -q 'inputs.sha256' log
printf 'MTLB\001\000\002\000\010\000\000\202\032\000\001\000' > device/shaders/entry.metallib
if sh "$src/stage-game.sh" "$run" device old-shader >log 2>&1; then exit 1; fi
grep -q 'expected iOS 26.2 Metal library' log
cp "$run/shaders/entry.metallib" device/shaders/entry.metallib
if sh "$src/stage-game.sh" "$run" device wrong-platform 2>/dev/null; then exit 1; fi
rm device/shaders/entry.metallib
if sh "$src/stage-game.sh" "$run" device incomplete 2>/dev/null; then exit 1; fi
touch "$mac/Contents/Info.plist"
if "$src/package.sh" "$mac" missing.a device missing.ipa > log 2>&1; then exit 1; fi
grep -q 'missing iOS device host archive' log
test ! -e missing.ipa
if ! command -v xcrun >/dev/null; then
    if sh "$src/build-assets.sh" "$mac" produced >log 2>&1; then exit 1; fi
    grep -q 'iPhoneOS SDK' log
    test ! -e produced
    if sh "$src/build-ipa.sh" "$mac" complete.ipa >log 2>&1; then exit 1; fi
    grep -q 'iPhoneOS SDK' log
    test ! -e complete.ipa
    touch fixture.a
    if "$src/package.sh" "$mac" fixture.a device missing.ipa > log 2>&1; then exit 1; fi
    grep -q 'iPhoneOS SDK 26.2 or later' log
    if sh "$src/link-host.sh" fixture.a standalone-host > log 2>&1; then exit 1; fi
    grep -q 'iPhoneOS SDK 26.2 or later' log
    test ! -e standalone-host
    test ! -e missing.ipa
fi

# Record the production clang arguments without building an executable.
mkdir link-tools
cat > link-tools/xcrun <<'SH'
#!/bin/sh
set -eu
case "$1" in
    lipo) echo arm64; exit 0 ;;
    vtool) printf 'platform IOS\nminos %s\n' "$minos"; exit 0 ;;
    otool) exit 0 ;;
esac
test "$1" = --sdk && test "$2" = iphoneos || exit 1
case "$3" in
    --show-sdk-version) echo "${sdk_version:-26.2}" ;;
    --show-sdk-path) printf '%s\n' "$PWD/sdk" ;;
    clang) shift 3; printf '%s\n' "$@" > link-args; exit 23 ;;
    *) exit 1 ;;
esac
SH
chmod +x link-tools/xcrun
touch link-input.a
for sdk_version in 26.0 26.1 26.1.9; do
    if PATH="$PWD/link-tools:$PATH" sdk_version="$sdk_version" sh "$src/link-host.sh" link-input.a link-output >log 2>&1; then exit 1; fi
    grep -q 'iPhoneOS SDK 26.2 or later' log
    test ! -e link-args
done
for sdk_version in 26.2 26.2.1 26.10 27.0; do
    PATH="$PWD/link-tools:$PATH" sdk_version="$sdk_version" sh "$src/check-sdk.sh"
done
for minos in 26.0 26.1 26.3; do
    if PATH="$PWD/link-tools:$PATH" minos="$minos" sh "$src/check-device.sh" host link-input.a >log 2>&1; then exit 1; fi
    grep -q 'expected iOS 26.2 deployment target' log
done
PATH="$PWD/link-tools:$PATH" minos=26.2 sh "$src/check-device.sh" host link-input.a
status=0
PATH="$PWD/link-tools:$PATH" sh "$src/link-host.sh" link-input.a link-output || status=$?
test "$status" = 23
grep -qx 'arm64-apple-ios26.2' link-args
awk 'prev == "-framework" && $0 == "CoreGraphics" { found = 1 } { prev = $0 } END { exit !found }' link-args
test ! -e link-output

# Run the wrapper beside a fixture packager, with a fixture nxb on PATH.
mkdir wrapper
cp "$src/build-game-ipa.sh" "$src/check-sdk.sh" wrapper/
cat > wrapper/nxb <<'SH'
#!/bin/sh
set -eu
test "$NXB_KEEP_MSL" = 1
test "$#" -eq 9
test "$1" = build
test "$2" = -o
test "$4" = --gpu
test "$5" = none
test "$6" = 'game folder'
test "$7" = -k
test "$8" = 'key file'
test "$9" = --auto-analyze
test "${3##*/}" = 'Output Game.app'
printf '%s\n' "$3" > app-path
mkdir "$3"
touch "$3/prepared"
[ "$stage" != prepare ] || exit 21
SH
chmod +x wrapper/nxb
cat > wrapper/build-ipa.sh <<'SH'
#!/bin/sh
set -eu
touch packager-called
test "$NXB_KEEP_MSL" = 0
test "$#" -eq 2
test "$1" = "$(cat app-path)"
test -f "$1/prepared"
test "$2" = "$(pwd -P)/Output Game.ipa"
[ "$stage" != package ] || exit 22
printf 'packaged\n' > "$2"
SH
for stage in prepare package success; do
    status=0
    PATH="$PWD/wrapper:$PWD/link-tools:$PATH" NXB_KEEP_MSL=0 stage="$stage" \
        sh wrapper/build-game-ipa.sh 'Output Game.ipa' 'game folder' -k 'key file' --auto-analyze || status=$?
    test ! -e "$(dirname "$(cat app-path)")"
    case "$stage" in
        prepare) test "$status" = 21; test ! -e packager-called ;;
        package) test "$status" = 22; test -f packager-called ;;
        success) test "$status" = 0; test "$(cat 'Output Game.ipa')" = packaged ;;
    esac
done
