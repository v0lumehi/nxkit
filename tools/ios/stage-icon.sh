#!/bin/sh
# Compile the prepared game's cover into the unsigned device app.
set -eu
resources=$1
app=$2
cd "$3" # package.sh's private work directory, outside Payload
cover=$app/nxkit/icon.jpg
if [ ! -f "$cover" ]; then
    mac_icon=$resources/AppIcon.icns
    [ -f "$mac_icon" ] || exit 0
    [ ! -L "$mac_icon" ] || { echo "ios-package: expected a regular file: $mac_icon" >&2; exit 1; }
    # Title-module builds retain only the Mac icon. nxb centers the 824px
    # cover on a 1024px transparent canvas. Remove that margin and alpha.
    iconutil -c iconset -o Mac.iconset "$mac_icon"
    cover=$PWD/cover.jpg
    sips -c 824 824 -s format jpeg -s formatOptions best Mac.iconset/icon_512x512@2x.png --out "$cover"
fi

set_dir=Assets.xcassets/AppIcon.appiconset
mkdir -p "$set_dir"
sips -s format png -z 1024 1024 "$cover" --out "$set_dir/Cover.png"
printf '%s\n' '{"info":{"author":"xcode","version":1}}' > Assets.xcassets/Contents.json
cat > "$set_dir/Contents.json" <<'JSON'
{
  "images": [
    {"filename":"Cover.png","idiom":"universal","platform":"ios","size":"1024x1024"}
  ],
  "info": {"author":"xcode","version":1}
}
JSON
xcrun --sdk iphoneos actool --platform iphoneos --minimum-deployment-target 26.2 \
    --target-device iphone --target-device ipad --app-icon AppIcon \
    --output-partial-info-plist "$PWD/icons.plist" --compile "$app" "$PWD/Assets.xcassets"
PATH="/usr/libexec:$PATH" PlistBuddy -c 'Merge icons.plist' "$app/Info.plist"
icon_key=CFBundleIcons.CFBundlePrimaryIcon.CFBundleIconName
[ -s "$app/Assets.car" ] && [ "$(plutil -extract "$icon_key" raw -o - "$app/Info.plist")" = AppIcon ] || {
    echo "ios-package: compiled AppIcon is missing from the staged app" >&2
    exit 1
}
