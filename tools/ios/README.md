# Build an unsigned iOS IPA

The IPA contains one NVN game for arm64 iPhones and iPads with Metal 4 support running iOS or iPadOS 26.2 or later. A hardware keyboard or game controller supplies gameplay input. Guest software-keyboard prompts return a cancellation. Game audio honors Silent Mode and mixes with other audio.

Games that use BC1–BC7 textures also require GPU support for BC texture compression. Apple lists support on all Apple9 and later GPUs and on some Apple7 and Apple8 iPad GPUs. See the [Metal feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf).

On a Mac, select Xcode with the iPhoneOS 26.2 SDK or later and the Metal toolchain. Install the Rust device target.

```sh
rustup target add aarch64-apple-ios
```

From the repository root, give the wrapper a new IPA path followed by the usual `nxb build` inputs and options. The wrapper runs `nxb` from `PATH`, skips the Mac pipeline archive by default (`--gpu none`), sets the temporary app output (`-o`), and removes the app after packaging. Add `--auto-analyze` for a game without a title module.

```sh
sh tools/ios/build-game-ipa.sh "$PWD/Game.ipa" "<game folder>" -k "<prod.keys>"
```

To keep a Mac app for reuse, retain the Metal shader source when building it. The second command accepts an existing app with retained MSL for every emitted library. A full title-module build may report unmatched profile keys or unsupported translations with no emitted library. Partial shader builds cannot be packaged.

```sh
NXB_KEEP_MSL=1 nxb build "<game folder>" -k "<prod.keys>" --platform mac -o "$PWD/Game.app"
sh tools/ios/build-ipa.sh "$PWD/Game.app" "$PWD/Game.ipa"
```

Choose a new IPA path outside the input app. The script links the rewritten modules into a device framework, compiles the device Metal libraries, and builds the UIKit host. When the prepared app has game artwork, the packager compiles its cover into the iPhone and iPad app icon. It checks the staged files against the SHA-256 receipt for that build, verifies the ZIP, and prints the unsigned IPA's SHA-256.

For device validation, sign the app and its embedded framework with Xcode and test the chosen game's launch on the target device. The guest reserves virtual address space. If the device cannot map the layout, check [Extended Virtual Addressing](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.extended-virtual-addressing). [Increased Memory Limit](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit) applies to the app's memory budget on supported devices.

To check staging and input validation with synthetic files, run `sh tools/ios/test-package.sh`. The same fixture runs in `tools/check.sh test`.
