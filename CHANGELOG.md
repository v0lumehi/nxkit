# Changelog

All notable changes are in this file. The format follows Keep a Changelog. Versions follow Semantic Versioning.

## Unreleased

## 0.18.4 - 2026-12-15

### Fixed

- `nxb-split`, `nxb-build`: read Unreal Engine 5.6 IoStore shader libraries (`uelib`) in the split and defer to `nxkit-host oodle-serve` when Oodle decoding is needed, for both title-module and generic Switch 2 builds (FINAL FANTASY RESONANCE: now 73,496 shaders discovered and 73,392 translated).
- `nxkit-host`: prefer `string-body` over `string-callsite` when locating `OodleLZ_Decompress`, and raise the minimum body scan span to 192 words, so a multi-argument callee inside the decoder (`OodleLZDecoder_DecodeSome`) is not chosen instead of the decoder itself.
- `nxb-extract`: accept trailing zero-padded IVFC hash blocks whose parent hash is all zeros.
- `nxb-xlate`: vertex shaders that write `ViewportIndex` now declare `ShaderViewportIndex` in Vulkan 1.2 shader packs. `MultiViewport` alone failed validation (VUID-ViewportIndex-ViewportIndex-04405). Rebuild affected packs to regenerate the SPIR-V.

### Added

- `nxb-build`, `nxkit-host`: capture an NRO that the game decodes at run time (R77, Mario Tennis Fever #159). When an NRR of the RomFS registers an NRO that no file holds, `nxb build` boots the app once in the new mode `nxkit-host nro-capture <run folder> <folder>`. At the first `nn::ro::LoadModule` of an image that the build did not ship, the host writes the image as `<SHA-256>.nro` and ends. The build checks the hash against the NRR, rewrites the modules with the NRO and links again. The captured NROs stay in `nro_capture/` of the work folder for the next build. Only on macOS.
- `nxb-split`: read NRR files (version 0 and the Switch 2's version 1) in `nxb_split::nrr`.

### Changed

- `nxb-split`, `nxb-extract`: a CRA archive whose table is in an NRO that only the running game has (its NRR registers an NRO that no file holds) defers the shader split. The split after the link takes the captured NROs, each for the versions whose NRR registers it.

## 0.18.3 - 2026-12-10

### Fixed

- `nxb-split`, `nxb-extract`: read the shader code archives (`ShaderArchive-*.ushaderbytecode`) of Unreal paks whose shaders are not inline. Unreal Engine 4.26 and 4.27 games with IoStore containers keep their shaders there. Since nxb builds only nxkit apps, the split planned no job for these paks and found 0 shaders, and a Switch 2 build stopped with "found no NVN shaders" (Pikmin 4: now 15,727 shaders). LZ4 shaders decode in nxb. Oodle shaders decode with the game's own decoder in the Mac host. The key of an encrypted pak comes from the game's main.

- `air-emit`: compile `clamp`, `fma`, `min`, `max`, `abs`, `saturate`, `sqrt`, `rsqrt`, `exp2`, `log2`, `floor`, `ceil`, `trunc`, `rint`, `sin` and `cos` on `half` scalars and vectors to the `air.<op>.f16` intrinsics that Apple's Metal compiler emits, instead of refusing them (Professor Layton and the New World of Steam #157, Tears of the Kingdom Switch 2 Edition #155).
- `nxkit-host`: when the guest range does not fit near `0x70_0000_0000`, read the VM map of the process and reserve the range in a free hole below the guest address space limit. On macOS 27 the malloc regions of the host fill that window, so large guest ranges stopped with `mach_vm_allocate failed, kern_return 3` (#161, Splatoon Raiders #149).
- `nxb-split`: read the Switch 2 layout of Capcom `SDF` stage entries (an 8-byte key, the control and code lengths, then an NVN2 control section) next to the Switch 1 layout. The NVN2 control magic selects the layout (Kunitsu-Gami #144).
- `nxb-split`, `nxb-extract`: the CRA archive planner also takes RomFS files with the `NRO0` magic under any name. The error for a CRA archive without a table names the NROs that were searched and the ones of other versions, and says that a game that decodes its NRO at run time (Mario Tennis Fever #159) has no file that holds the table.

## 0.18.2 - 2026-12-10

### Added

- `nxb-xlate`, `nxb-build`: translate geometry shaders to native SPIR-V geometry stages (per-vertex inputs, `EmitVertex`/`EndPrimitive`, stage code 3 in the Switch 2 pack) instead of refusing them (Octopath Traveler II).
- `nxb-xlate`, `nxb-build`: record the separate sampler slot (`nvnCommandBufferBindSeparateSampler`) of a texture binding in the Switch 2 pack (binding bytes 10-11, slot plus one).
- `nxb-build`: write `skipped.json` next to the Switch 2 pack with every shader that was refused or failed in translation.
- `nxb-sys`, release workflow: implement native Windows file locking in `FileLock` and publish prebuilt `nxb` CLI release archives for `linux-x86_64` and `windows-x86_64` alongside `macos-arm64`.

### Fixed

- `nxb-xlate`: name the real NVN slot of a storage buffer in the Switch 2 pack (the row of the stage's c0 storage buffer table that holds its address, as the Metal backend does) instead of the order the shader first uses its buffers in, so Unity's GPU skinning no longer writes its vertices into the bone matrices (Pokémon Brilliant Diamond).

## 0.18.1 - 2026-12-07

### Fixed

- `nxkit-gpu`, `nxkit-host`: allow NVN memory pools inside writable module `.data`/`.bss` in the default `pools` mode while keeping 2 MiB slab promotion and compaction at `>= tls.start` and rejecting overlaps with executable module segments (fixes Kirby and the Forgotten Land #126, #148 and Kirby Star Allies #140).
- `nxkit-svc-video`: export `movie::SetAllocator` (`_ZN5movie12SetAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_`) (fixes Hogwarts Legacy Switch 2 #141).
- `nxb-split`, `nxb-build`, `nxb-rewrite`: guard near-EOF `BNSH`/`CTL` scans and `.bss` relocation target reads in raw shader extraction, bounds-check `BHD5` bucket tables with path/version context, prefix module shader scan errors with the module name (#143), include header/magic bytes on out-of-bounds Capcom `SDF` stage entries (#144), and include preceding A64 instructions on unrecognized jump-table dispatch errors (#147).

## 0.18.0 - 2026-12-07

### Added

- `nxkit-gpu`, `nxkit-host`, `nxkit-metal`: enable dedicated encoder-thread execution (`enc_thread`) and MetalFX present upscaling (`upscale`) globally by default, with `NXKIT_ENC_THREAD=0` and `NXKIT_PRESENT_UPSCALE=off` available as opt-out controls.

### Changed

- `nxb-xlate`, `nxb-shader`: lower compute float-add CAS loops to Metal 3.0 `atomic_float` with `simd_sum`, narrow eligible fragment shaders and `_bf` fetch variants via `half_tex` and bounded `frag_fp16`, parallelize `comp_fill` zero-fill dispatches, and enable stage-aware `no-invariance` options for task and compute shaders.
- `nxkit-gpu`, `nxkit-nvn`, `nxkit-rt`: reduce CPU frame preparation and submission latency across prewalk/predecode, `Box<State>` `O(1)` prewalk application, `fragmem` fast-path scanning, `format_views` caching, `clearfold`/`passmerge` caching, single-lock `copyback`, 1-wave chunking, `Pool::aux` 2-way prefix overlap, and compact `SetRenderTargets` command encoding.
- `nxkit-gpu`, `nxkit-host`, `nxkit-nvn`, `nxtitle`: remove obsolete `NXKIT_WALK_CACHE`, `NXKIT_PIPELINE_BASES`, `NXKIT_GUEST_WIRE`, `NXKIT_PULL`, `NXKIT_RENDERCOND=3d`, `NXKIT_VERIFY_CACHE`, `NXKIT_ARCHIVE_SHARDS`, `NXKIT_STREAM_COMMIT`, `NXKIT_GUEST_KEEP`, and `NXKIT_PIPELINE_ASYNC` switches along with 9 dead `Settings` fields (`present_snap`, `pso_mtl4`, `tex_flush_upload`, `tex_dirty_upload`, `tex_dyn_slots`, `render_cond`, `vconv_range`, `draw_barriers_game`, `upscaler_keys`), while keeping backwards-compatible parsing for older `game.json` manifests.

### Fixed

- `nxkit-gpu`, `nxkit-rt`: preserve rendered pixels across lossless view-flag texture upgrades and hold the `nvnTextureReadTexels` lock across `settle` to fix sky rendering in Pokémon Pokopia.
- `nxkit-gpu`: use pass-valid dependency stages in split and transform-feedback barriers to eliminate vertex/geometry corruption in Xenoblade Chronicles 3.
- `msl-parse`, `msl-sema`, `nxb-xlate`: keep `air-front` compatible with `dm_no_border` in `dm_bs`, `gmem_cache` lookup pointer arguments, and two-step `device atomic_uint*` casts.

## 0.17.1 - 2026-12-05

### Fixed

- `nxb-split`: decompress LZO1X and LZ4 blocks in Unreal Engine 3 packages (`.xxx`) alongside Zlib and Oodle (#129).
- `nxkit-rt`, `nxkit-host`: write runtime NVN, Vulkan and graphics fatal lines and fatal signal crash reports (`SIGSEGV`, `SIGABRT` and other signals) to `~/Library/Logs/nxkit/last-error.log`, so launches from Finder keep the reason and the guest module frames (#126, #137, #139, #95).
- `nxb-split`, `nxb-build`: include the Unity version, class ID and type hash in the error when a Unity file has no shader type tree (#102).

## 0.17.0 - 2026-12-03

### Added

- Games that load NRO modules with `nn::ro::LoadModule` run them instead of stopping with "system seam nro_load is not wired" (R76, #136, #107). `nxb build` finds every RomFS file with the `NRO0` magic, rewrites it like the ExeFS modules as `nro<n>` and places it in `nxgame.dylib`. `game.json` gives its SHA-256 (`nro`) and its RomFS path (`nro_path`). At run time `nxkit-host` finds the module by the SHA-256 of the image, copies its data again, applies its relocations and imports, fills the pending import slots of the loaded modules, publishes its exports to the symbol lookup, and runs `DT_INIT`. `UnloadModule` runs `DT_FINI` and unbinds the module. An ExeFS import that only an NRO exports is 0 until that NRO loads, so Village in the Shade's `main` starts. An NRO that is only inside an archive of the game is not found, and its load fails with the hash in the log. Checked with a synthetic NRO in tests, not in a game.

### Changed

- `nxkit-svc-system`: the seam `nro_load` returns `NroLoaded` (the token and the `DT_INIT` address), and the new seam `nro_fini` gives the `DT_FINI` address. `nn::ro::LoadModule` and `UnloadModule` run them on the calling thread.
- `nxkit-host`: the binding of one module (relocations, imports, services) is in `bind.rs`, shared by the loader and the NRO loader.

### Fixed

- `nxb-extract`: give the CRA archive planner the `*.nro` files of the RomFS again. Since nxb builds only nxkit apps it got no NROs, so every CRA archive (Camelot's games) stopped the build with "a CRA archive, and no NRO holds its file table". An archive takes its table only from an NRO of its own version (#120).

## 0.16.12 - 2026-12-03

### Added

- `titles`, `nxtitles`: 188 title modules of nxnative at `442acc37` (`seedds/nxnative`): every game folder there that had no module, except six applications of several programs, Nintendo 64 – Nintendo Classics (`nn::jit`) and Hitman: Absolution (no `game.tsv`). 41 new engine families. 104 of the titles get the pipeline seeds of their recorded `pso_manifest.tsv.gz`. The family `unity` gets the fifth fingerprint that the engine added to its Unity 2018 rule. `docs/titles.md` lists each title, what the import left out and why.
- `tools/gen_title_registry.py` writes the title list of `nxtitles` in parts of at most 250 titles (`src/titles/list<n>.rs`), so that each file stays under the line limit of `xtask`.

### Changed

- The documentation names nxnative instead of "nxnative" (title modules, rules, comments and docs), and the glossary and `THIRD_PARTY.md` say what its commit ids mean.
- `docs/plans/` is now `docs/design/`. The unbuilt plan `build-once.md` is gone.
- The header of the rewrite rules says what they hold: short instruction words that locate and patch sites, not the game.
- `tools/no-game-data.sh` also finds the scratch paths of coding agents, which name the user in a different form.
- `CONTRIBUTING.md`: code may be ported from MIT-compatible projects and is recorded in `THIRD_PARTY.md`. Contributors without the game files describe an output change and a maintainer compares the bytes.

### Fixed

- `nxkit-host` counts the BSS of far-layout startup modules toward the guest's used memory.
- `nxb-extract`: read `.xcz` cards whose last root partition declares nsz's size rounded up to the next 0x200 bytes, past the end of the file (#110).
- `nxb-build`: keep the base RomFS for code-only Program updates and write an empty RomFS when neither the base nor its update has a data section.
- `nxb-extract`: read NCA sections that have a compression layer (FS header 0x178) through its table, so the extract no longer stops with `read of N bytes at X past the end` for such games (#100, #113, #115, #124).
- `nxb-build`: read a module whose dynamic section has no `DT_SYMTAB` as one without imports and exports, as Horizon's loader does, and refuse it only when a relocation names a symbol (#127).
- `nxkit-host oodle-serve` no longer writes its exit (for example "no streaming decoder to find") to the `last-error.log` of a game launch, and `nxb-split` reports a stream that needs Oodle in a game without a decoder as not supported, with the first bytes of the stream, not as a damaged stream (#129, #130).

## 0.16.11 - 2026-11-30

### Added

- `msl-parse`, `msl-sema`, `air-emit`, `air-front`: extend AIR 2.8 coverage for NVN shaders, adding `viewport_array_index`, `simdgroup_barrier`, `simd_is_helper_thread`, `gradient2d`/`gradient3d`/`gradientcube` sampling options, `gather_compare`, `texture_buffer` (`read`, `write`, `get_width`), `texture3d.read`, `texture2d_array<float, access::write>.write`, `texture2d` integer `atomic_fetch_{or,add,max,min}`, volume/cube `calculate_{clamped,unclamped}_lod`, and implicit-mip storage read selectors (#63).

### Changed

- `air-front`: bump the compiler cache IR format version (`FORMAT = 24`) (#63).

## 0.16.10 - 2026-11-30

### Added

- `msl-parse`, `msl-sema`, `air-emit`: support `texture2d_ms_array` texture types, reads, and dimension/sample queries (#91).

### Changed

- `nxkit-gpu`, `nxgame-xc3`: track subresource (`(TexId, level, layer)`) and sampled hazards for `kpass` compute waves, raise the `kpass` area ceiling to `256x256`, scale frame chunk counts with draw count, and enable `enc_thread` for Xenoblade Chronicles 3.

### Fixed

- `nxb-build`: skip unsupported optional shader variant libraries (`_bf`/`_bp`/`_bv`/`_bk`) in standalone builds and strip dropped variant keys from `_b.json`.
- `nxb-split`: support big-endian SARC headers (`BOM = 0xfeff`) in shader discovery (#108).
- `nxb-extract`, `nxb-build`: match Switch 1 (`01...`) DLC entries for Switch 2 Edition (`04...`) packages (#111, #112).
- `nxkit-host`: allow unaligned writable relocations and probe fixed guest memory ranges below `SPACE_END` (#107).

## 0.16.9 - 2026-11-30

### Added

- `nxkit-gpu`, `nxkit-host`: add decoupled `kpass` compute rasterization (`_bk` shader variants, including blended `Rg11B10Float` targets), deterministic offline frame capture/replay (`nxkit-host replay`), and live multi-frame flicker analysis (`inspect::flicker`).
- `msl-parse`, `air-emit`, `air-front`: lower relaxed `device atomic_uint*` `atomic_fetch_{add,min,max}_explicit` builtins directly to `air.atomic.global.{add,min,max}.u.i32` in the `OWN_RAW` compiler tier.

### Changed

- `nxkit-gpu`, `nxkit-metal`, `nxkit-nvn`: add `passmerge` (`compute_merge_window`), `clearfold`, parallel `preprep` mega-pass preparation, parallel end-of-frame copy-back on a tail command buffer, cached `StageCache::depth_stencil` and `TextureStore::raw_view` views, zero-copy `GuestSpace::with_bytes` native blob hashing, and tighter `fit`/`reads`/`format_views` handle scans.
- `nxb-xlate`: extend native `half2` SIMD lowering, add AST optimizations and `gts`/`gmem_raw` raw group optimizations, and add `NXB_NO_BORDER=1` to elide unused `dm_border` checks.

### Fixed

- `nxgame-oot`: leave `overlap` disabled (`false`) by default in title settings to avoid frame-ahead storage buffer races on foliage culling.

## 0.16.8 - 2026-11-27

### Changed

- `nxkit-gpu`, `nxkit-metal`: enable `NXKIT_PRIVATE=1` mirrored mode by default and remove legacy `rename`/`overlap` page tracking paths.
- `nxkit-nvn`, `nxkit-gpu`: skip untouched render-pass attachments during liveness, barrier planning, render-pass setup, and copy-back dirty tracking; omit `Stages::VERTEX` from read barriers when a pass does not sample in vertex shaders.
- `nxkit-gpu`: pointer-deduplicate uniform snapshot preloading, `note_rw` shader/slot checks, and bindless/fit handle scans; balance pass chunk splitting and schedule heavier chunks first.
- `nxkit-metal`: extend `EPOCH_FRAMES` to `2048` to eliminate idle snapshot evictions across long pauses.

### Fixed

- `nxkit-metal`: restore carried CPU bytes byte-wise in `stage_carry`, tighten `LastGpu::changed` tracking across overlapping frames, and re-verify `SYNC` page state before instruction emulation to fix standing and camera-pan flicker under `NXKIT_PRIVATE=1`.

## 0.16.7 - 2026-11-26

### Added

- `msl-parse`, `msl-sema`, `air-emit`, `air-front`: support `texture2d_ms` reads and queries.
- `nxb-split`: scan Blizzard CASC `.data`/BLTE archives and expand raw shader code-area matching.
- `nxb-split`, `nxb-extract`, `nxb-build`, `nxkit-host`: filter Unreal Engine `.pak` archives and decode Oodle streams on standalone Mac builds via `nxkit-host oodle-serve`.
- `nxb-rewrite`, `nxb-build`: support two-area `BACK_OFF`/`BACK_LEN` layouts and multi-hop ARM64 `b` relays for modules exceeding 128 MiB reach.

### Fixed

- `nxkit-host`: raise the `RLIMIT_NOFILE` soft limit at startup so `.app` bundles launched from Finder or a launcher do not exhaust the 256-descriptor default during parallel pipeline prewarm.
- `nxb-extract`: support non-contiguous `NCZSECTN` layouts in NSZ/NCZ packages.
- `nxb-build`: preserve `unsupported:` prefixes on shader translation/compilation errors (exit code 4) and exit with code 2 when the base game package is missing.

## 0.16.6 - 2026-11-26

### Fixed

- `nxb-extract` unpacks zstd streams directly from NUP files over 8 GiB, detects Switch 2 multi-`BASE` titles, and parses short BKTR tables.
- `nxb-build` streams `.nro` discovery from disk, accepts Switch 2 program IDs and multi-program NSP layouts, and signs standalone bundles.
- `nxb-build` keeps user game data across bundle updates and clarifies diagnostic exit codes.
- `nxkit-host` ignores macOS LaunchServices flags, honors `--fullscreen` in bundles, and logs launch errors to `last-error.log`.
- Graphics and Ocarina of Time: capture indirect draw arguments, keep conditional draw state across submits, reduce foliage artifacts and stop Snapshot oscillation, and turn on `enc_thread`.

## 0.16.5 - 2026-11-24

### Fixed

- Ocarina of Time no longer falls to 14 fps after half a minute in the Kokiri Forest. The renamer gave up merge ranges
  whose words that both the CPU and the GPU write kept growing (`Conflict`), and every frame that bound one waited for
  the GPU in full. The game resets words that its GPU culling wrote, in ranges a ring hands out again and again, so
  after about 35 s most frames waited: the GPU idled a third of the time, and macOS lowered its clock to the lowest
  step (444 instead of 1398 MHz), which made every pass three times slower. The merge kernels at the end of a frame
  now leave alone every word that the CPU wrote while the frame ran (the CPU's value wins, as on the console, where the
  game writes after it waited), so growing masks need no full wait. The knob `growconflict` brings the old rule back.

### Changed

- One Metal buffer per NVN memory pool is the default (`NXKIT_GPU_BUFFER=whole` gives the single buffer). On a Mac with
  32 GiB the whole buffer wired 12.6 GiB for Ocarina of Time, left about 1 GiB free, and the frames went between 12 and
  47 fps while macOS compressed GPU memory.

## 0.16.4 - 2026-11-23

### Fixed

- Xenoblade Chronicles 3 no longer draws its characters, enemies and statues as long stretched polygons. The game
  blends bone matrices with vertex-only draws into slots that the next object's blend overwrites later in the same
  render pass. Metal overlaps the vertex stages of the draws of one pass, so the draws of one object read the matrices
  of the next. A run of such draws now leaves the render pass: the pass ends before it, the run draws in a pass of its
  own, and the pass goes on after it (`encode/split.rs`).
- Ocarina of Time's foliage no longer flickers on and off from frame to frame. A range that the CPU and the GPU both
  write while a frame runs (the renamer's merge class) wrote back only the GPU words its learning had seen; a culling
  list whose length follows what is visible writes past them. Now every word the frame changed that is not the CPU's
  goes back.
- The first minute after a load is no longer white. A draw whose depth test is `equal` waits for its pipeline instead
  of being left out while it compiles, so the depth prepass never stays without the colour drawn over it.
- Ocarina of Time renders at a fixed 1536x864 by default (its resource patch `resolution-scale` at 0.75, the game's own
  top level). Its dynamic resolution moved the render targets every few frames. `--resource-patch resolution-scale=stock`
  keeps the game's dynamic resolution.

- A draw with rasterizer discard on no longer rasterizes. It runs the stores of its vertex stage only, with
  rasterization off, as on the console. Xenoblade Chronicles 3 blends its characters' bone matrices with such point
  draws, which drew depth, stencil and occlusion samples of their own.

### Added

- Transform feedback runs, with and without a geometry shader (`crates/nxkit-gpu/src/feedback`): the vertex capture,
  the geometry kernel, the compaction of what it emitted, the capture entry and NVN's control blocks, all on the GPU.
  `DrawTransformFeedback` draws from the control block that a capture saved. The knob `nofeedback` turns it off.
- `NXKIT_GPU_BUFFER=pools`: one Metal buffer per NVN memory pool instead of one over the whole guest range, so only
  the pool pages are wired (Ocarina of Time: 5.3 instead of 12.6 GiB). The default stays `whole`.

## 0.16.3 - 2026-11-23

### Fixed

- Ocarina of Time is no longer overexposed. Its opaque pass draws under render conditions on the occlusion counters of
  the depth prepass. A condition whose counter had not landed read an old counter of another query (the game writes its
  reports into a ring of addresses), mostly 0, so about 300 visible draws a frame were left out. Their prepass depth
  stayed, and the sky (values 9 to 19) showed through. The new `game.json` key `rendercond_stale` (`place`, `addr`,
  `off`) sets how a title reads such counters; Ocarina of Time sets `off`. The default `place` now takes the newer of
  the counters at the same address and at the same place of an earlier frame.
- Xenoblade Chronicles 3: a stencil view of a depth-stencil texture reads the stencil. Lit surfaces showed stripes
  along the depth.
- Ocarina of Time runs at about 48 fps in a window in the Kokiri Forest (was 17): the title sets `fps_target 60`, the
  overlap, `rec_lock` off (new `game.json` key, `NXKIT_REC_LOCK` wins) and `pace_profile` `steady`.
- An adaptive (ProMotion) screen whose rate is a whole multiple of the target keeps its rate, so a 60 fps target shows
  each frame for two 120 Hz refreshes.
- A movie picture whose Neural Engine result is late is waited for up to 50 ms instead of being made by the slow Metal
  plan, and the pipeline loading screen comes to the front.

### Added

- `NXKIT_QUEUE_SPLIT=1` (off by default) splits a submit at the waits of its recordings, so work of one queue never
  runs before the signal of another.

## 0.16.2 - 2026-11-22

### Fixed

- At `NXKIT_SCALE=2` Pokémon Pokopia fills the window. The game gives `nvnWindowSetCrop` in its own pixels, and the
  present took that crop from the scaled window texture, so only the top left quarter showed. The present scales the
  crop with the window texture now.
- At a render scale, render targets with a side under 32 pixels keep their size, and a scaled texture that a CPU read
  pins keeps its contents. Pokopia renders its exposure into 2x1 targets and its fog colour curves into 256x3 ones.
  At scale 2 its title screen was overexposed and its sky was black.

## 0.16.1 - 2026-11-22

### Fixed

- The sky of Pokémon Pokopia is no longer black. A texture that a frame uploads and then writes on the GPU stays newer
  on the GPU, so `nvnTextureReadTexels` copies it back. The frame marked every upload as in sync after the GPU writes,
  and the game read old fog colours.

## 0.16.0 - 2026-11-22

### Changed

- The title layer has engine families and graphics families (R75). Every title module names its engine family
  (`Title::engine`, was the optional `Title::family`) and its graphics API (`Title::graphics`, was the optional
  `BuildHooks::graphics_api`). The graphics family is the one of the API. 77 engine families in `titles/engines/`
  (`nxengine-<id>`, `agl` and `unreal` moved there from `titles/families/`) and 3 graphics families in
  `titles/graphics/` (`nxgraphics-nvn`, `nxgraphics-vulkan`, `nxgraphics-opengl`). The features of `nxtitles` are
  `engine-<id>` and `graphics-<id>`. `tools/gen_title_registry.py` writes the registry from the folders.
- The engine family `unity` holds the Unity 2018 `ThreadedStreamBuffer` rule, which four title rule files held each.
  `nxb build` gives the rewriter the families' rule files, and the rewriter searches their scopes after the title's
  (`Options::layers`).
- Every Unreal Engine 4 and 5 title names the family `unreal`, so it gets the family's frame limit and render size
  arguments.

### Added

- 56 title modules of nxnative at `131bd013`. They are the 51 new game folders with a `game.tsv`, and Digimon
  Story Cyber Sleuth, Well Dweller, Balatro, Super Mario Galaxy and Galaxy 2. The OpenGL games build no app yet:
  `nxb build` stops with a note that nxkit has no OpenGL layer (`GraphicsApi::OpenGl`).
- The pipeline seeds of 19 of the new titles, imported from their recorded `pso_manifest.tsv`.
- `nxb build` builds a game without a title module on the generic path of `--auto-analyze` on its own, with a warning in
  the log (#54). It was an error with exit code 4. The path reads the modules, build IDs, NPDM and NVN names from the
  game and applies the SDK-wide rules (`sdk_rules.toml`, matched by function fingerprint) to the `sdk` module. The game
  has no title patches and can fail to run. The path finds the graphics API in the modules (`nvnBootstrapLoader`,
  `vkCreateInstance`, the OpenGL entry points) and writes it into `game.json`. A game on OpenGL builds with no shader
  step, and the host has no OpenGL layer to run it yet. A game on Vulkan leaves out the modules besides `main` and
  `sdk` that export `vk*` functions (the loader and the driver, which the host's Vulkan layer replaces) and translates
  its SPIR-V shaders. This is not checked on a Vulkan game.
  The path also finds the engine family of the game. The family `unreal` detects it from the library `UnrealEngine`,
  which the path names when the rewriter registered an engine console variable in `main`. The manifest then has the
  family's frame limit and render size arguments, and the build logs the family.
  The engine is found from markers that a family names (`Family::markers`, W40): byte strings in the modules and file
  names in the RomFS, found in one pass. `Catalog::detect_engine` takes the one family that matches, or the one that
  refines the others. Only `unreal` and `unity` have markers. `game.json` of such a build has `generic` and `engine`
  (family, markers, candidates), and the host prints a line at its start.
  `launcher.json` has the optional object `build` (`profile` title or generic, `engine`, `graphics`, `nxkit_version`, `evidence`) for a
  launcher, and the generic path writes the file too.
- Live diagnostics (W35 to W38). Each running game listens on the control socket `$TMPDIR/nxkit/<pid>.sock`, and
  `tools/nxkit-ctl` is the client. `NXKIT_CONTROL=0` turns the socket off. The verbs `keys`, `set` and `unset` change
  the diagnostic keys (`NXKIT_DIAG`, the watches, the traces, `NXKIT_KNOB`) while the game runs, and `log` reads their
  output. The diagnostics read their keys live, from the next frame on.
- The verbs `capture`, `texture`, `passes`, `stats`, `sample` and `gputrace` (W36). `capture passes` writes the final
  picture and every render pass attachment after its pass, with a manifest. `gputrace` captures the next frames of the
  Metal 4 queue into a GPU trace document for Xcode. It needs a start with `NXKIT_GPU_CAPTURE=1`.
- The verbs `press`, `hold`, `release`, `stick`, `input`, `record` and `replay` (W36). An input script is a timeline that
  the input service joins with the controllers, so a recording leads back to a scene after a new build.
- The verb `shader` (`list`, `dump`, `load`, `reset`, `status`) swaps the MSL of a program while the game runs.
  `NXB_KEEP_MSL=1` keeps the MSL sources of the shader step for it.
- Patch modules (W38). The verb `patch` (`load`, `unload`, `list`, `reload`) loads a library that hooks the frame, the
  render passes and the draws of the encoder. `crates/nxkit-patch-abi` holds the contract, `tools/patch-example` an
  example.
- `docs/live-debugging.md`, the guide of live debugging, and the agent skill `nxkit-live-debug`.

### Known issues

- `gputrace` fails in the host of Pokémon Pokopia on macOS 26 with "Capturing Metal 4 Device is not supported". A test
  process captures the same queue. The cause is open.

## 0.15.2 - 2026-11-22

### Fixed

- A samples report whose draws were not all encoded lands as visible, at least one sample (#51). It did not land,
  and Unreal Engine's `RHIGetRenderQueryResult` polls each report up to 2 s. On the first load of a scene, whose
  draws wait for their pipelines, OCTOPATH TRAVELER II showed a black picture for minutes.
- OCTOPATH TRAVELER II gets an alias region of 4608 MiB, a reserve of 6 GiB and the argument `-nothreadtimeout`
  (#51). With 3200 MiB the Unreal heap ran out at the character selection. Unreal's hang detector ended the game
  while the first load compiled pipelines for more than 5 s without a present.
- The RGBX texture formats (0x6D to 0x78) are made as the RGBA format of the same size, and a sampling view reads
  their alpha as one (#42). The draws that sampled one were left out. Xenoblade Chronicles 3 samples an RGBX8
  colour grading table, and its tone mapping pass did not run.
- The guest threads that the services start get the priority of `nn::os`, 16 (#42). They got 44, the kernel's
  default, which the kernel refused as 72. The SDK of Xenoblade Chronicles 3 aborted when the opening movie started.
- A decoder event that a host thread asks for runs on one guest thread of the video service (#42). Each event
  started a guest thread of its own, which a host thread cannot do, and the game stopped with
  `video seam run_on_guest_thread could not start a guest thread`.
- The sampler pools of a game share an id space of 65536 sampler ids (#42). It had 4096, the ids of one console
  pool, and Xenoblade Chronicles 3 stopped at its second sampler pool (4096 and 2048 samplers) in
  `nvnSamplerPoolInitialize` with `ids above the handle limit`. It now reaches the title menu.
- A texture buffer in a texture slot (`tbuf` of the shader reflection) is bound as a sampled texture buffer. The
  programs that read one were left out. OCTOPATH TRAVELER II showed no map on the character selection.
- The crash report covers `SIGABRT`. When the runtime ended the game with `abort`, the log line that said why stayed in
  the log pipe. The process ended without a word.
- A stage has 128 separate textures and 128 separate samplers, as the shaders' tables hold (#51). The runtime took
  32 of each and ended the game at `nvnCommandBufferBindSeparateTexture` with index 32. OCTOPATH TRAVELER II
  stopped there about a minute after the start.
- `nxb build` replaces an app of the old engine that has only its host `Contents/MacOS/dmhost` and no launcher
  `nxnative` (#48). Such an app at `-o` stopped the build with exit code 2.
- `nxb build` of a title module made for v0 can get an input that holds only updates. Then it stops with exit code 4 and
  names the versions the input has (#47). It stopped in the extract stage with exit code 1 and asked for a standalone
  update version that the title module does not support.

## 0.15.1 - 2026-11-22

### Fixed

- OCTOPATH TRAVELER at its default render size of 3840x2160 (and at 1080p and 1440p) shows its whole UI, placed as at
  1280x720. The game scales its UI by `UIScaleCurve` over the shortest side (3.73 at 2160, 1.68 at 1080). Its UI, laid
  out for 1280x720, was then wider than the screen, too far right and cut off. A title or family can now set keys of the
  engine configuration (`BuildHooks::config_keys`). The family `unreal` writes them into a copy of the project's
  `Config/DefaultEngine.ini` in the pak of the console variables. OCTOPATH TRAVELER sets the curve to the shortest side
  over 720.

## 0.15.0 - 2026-11-22

### Added

- A title module can turn spatial audio on by default (`spatial_audio` of its run settings, written to `game.json`
  and as the default of the `NXKIT_SPATIAL_AUDIO` row of `launcher.json`). The launch option still wins:
  `NXKIT_SPATIAL_AUDIO=0` gives stereo, `1` spatial audio. Octopath Traveler has it on: CRIWARE ADX2 mixes 5.1 into its
  six-channel AudioOut in the SDK's channel order.
- A title or its family can set console variables of the game (`BuildHooks::console_vars`, R73). The family writes
  them into files of the game's own format and `nxb build` adds the files to the app's RomFS. The family `unreal`
  writes an extra pak, `<Project>-<Platform>_<n+1>_P.pak`, with a copy of the project's `DefaultDeviceProfiles.ini`
  whose base device profile sets the variables. A Shipping build ignores `-ExecCmds`, but it mounts the pak.
  OCTOPATH TRAVELER sets `r.ScreenPercentage=50`, `r.DefaultFeature.AntiAliasing=2` and `r.TemporalAASamples=8` for
  the temporal upscaler.
- A title can replace a game's own temporal anti-aliasing and upscale pass by MetalFX temporal upscaling (R72).
  `temporal_upscale` of `game.json` names the draws. `nxb build` writes it from the title's `temporal_view` (the
  engine's view uniform buffer layout and velocity encoding) and `temporal_draws` (the shader keys and slots). The
  encoder leaves out the anti-aliasing draws and copies the jittered scene into their target. It writes a motion
  texture, runs MetalFX's temporal scaler and draws its output into the back buffer before the game's UI. When an input
  is missing or does not fit, the game's draws run and the log says why (`nxkit-gpu: temporal upscale: ...`).
  `NXKIT_TEMPORAL_UPSCALE=0` turns it off, and `NXKIT_DIAG=tupscale` prints the textures and the view values. The knobs
  `tupjx`, `tupjy`, `tupmx` and `tupmy` flip the signs of the jitter and the motion.
- The engine family `unreal` (`nxfamily-unreal`) holds a fact of every Unreal Engine 4 and 5 game: the frame limit is
  the console variable `t.MaxFPS`. OCTOPATH TRAVELER names the family and runs at its `fps_target` of 60 again
  (the game's config sets 30). Its `NXKIT_FPS_TARGET` row offers 30 and 60.
- The frame limit rules of a title (`RuntimeHooks::limits`) reach the game. `nxb build` writes them as the `limits` list
  of `game.json`. The host passes them with the offsets from the fixups of `main` to the pacing service. Before, the
  host passed no rule at all.
- The launch option `NXKIT_RENDER_SIZE` sets the size the game renders at, its menus included: the game's own,
  1280x720, 1920x1080, 2560x1440 or 3840x2160. The family or the title module names the program arguments of the size
  (`RuntimeHooks::render_args`), and only such a title gets the row. The family `unreal` names
  `-ResX={w} -ResY={h}`. OCTOPATH TRAVELER renders at the chosen size, from the swap chain to every scene pass.
- A title module can set the default of `NXKIT_RENDER_SIZE` (`render_size` of its run settings, written to `game.json`
  and as the default of the row in `launcher.json`). The launch option still wins. OCTOPATH TRAVELER renders at
  3840x2160 by default: its scene is half that size (`r.ScreenPercentage=50` of its console variables), 1920x1080, and
  MetalFX scales it to 4K. At the game's own 1280x720 the scene was 640x360.
- A game with an engine frame limit can run at 120 fps when its title module sets `fps_max` to 120. The link and the
  vsync of the step run at 120 Hz, and the limit gets 120. The load-driven step holds a frame for two ticks when it does
  not fit 1/120 s (R30b).
- OCTOPATH TRAVELER offers 120 fps (`fps_max` 120). A run at 120 kept the speed of a run at 60. In Atlasdam it runs at
  about 80 fps: frames that take more than 8.3 ms of CPU time show for two ticks.
- The host logs what it writes into a frame limit (`nxkit-pacing: Unreal t.MaxFPS (game thread) 30 -> 60 fps`) and
  the notices of the pacing service at the start.

- Diagnostics: with `NXKIT_DIAG_FS`, the `draw` line names the render pass of the draw in the frame and the size of its
  attachments. The `ubo` category prints every float of the uniform buffers of a listed draw. The knob `fsquiet` holds
  the listed draws back until the game shows the scene to look at.
- `nxkit_metal::TemporalUpscaler`: MetalFX temporal scaling (`MTL4FXTemporalScaler`) of a jittered picture with its
  depth, motion, jitter and an optional reactive mask. The types make sure that no input can be left out. A GPU test
  scales a still green picture from 32x32 to 64x64.

### Changed

- The Unreal heap policy moved from `nxkit-host` to `nxkit-ue` (`wire`, `settings`). The policy is the 40 % share of the
  alias region, the 32 MiB steps, the fixups keys `UE_MALLOC_VT` and `UE_MALLOC_SLOT` and `NXKIT_UE_HEAP`. The host
  wires the observation gates by id and knows no Unreal name. The behaviour is the same. The heap line now starts with
  `nxkit-ue:`.

### Fixed

- Octopath Traveler has sound after "New Game". A write to a file opened with `OpenMode_AllowAppend` goes to its offset,
  as on the console. The flag only lets the write grow the file. The host wrote it at the end. Thus each save of
  `KSSystemData` (opened with Write and AllowAppend, written at 0) went after the old one. The next load read the first
  copy (zeros of the presized file) and set the music and effect volumes to 0. A save file damaged this way is repaired
  by the game's next save.
- Octopath Traveler: the first story scene (Cyrus, Atlasdam) renders lit and sharp instead of a white plane over black.
  A depth and stencil clear honours its masks: Unreal Engine 4 clears only the stencil between its lights and its
  translucency, and the host cleared the depth with it (`ClearKeeps` in the pass plan, separate Metal load actions for
  depth and stencil). The host honours `nvnDeviceSetDepthMode`. With the depth mode 0 to 1, the draws use the vertex
  entries that keep the clip depth (`main0_z`, `main0_lz`). Thus the depth that the game reads back (depth of field) is
  its own and not `0.5 + z / 2`. The archive step plans these entries when the recorded pipeline list shows the mode.
- The host writes the runtime pipeline cache 5 s after a burst of at least 16 compiles. `SIGTERM`, `SIGINT` and `SIGHUP`
  stop the host as a closed window does, so a killed load keeps what it compiled.
- Octopath Traveler: the load after confirming a traveler no longer stalls for about 50 s. GPU counter and timestamp
  reports are written when their batch completes on the GPU, also when no CPU wait follows.
- A float frame limit is written 5 % above a target of 120 (126 for 120). A limit of exactly 1/120 s padded each frame
  to the tick, and the work after the limiter made it a little late. The load-driven step held two ticks where most
  frames fit.
- The host passes the `args` setting of the title module to the game as its program arguments (`argv` after
  `game`), as the old engine passed `game_args`. Before, `argv` was `game` alone and `args` went unread.
- A buffer texture may have up to 2^27 texels, the size the device reports. The layout check and the texture header
  allowed 2^20 as for a 2D width. Thus OCTOPATH TRAVELER at a 1080p back buffer (`-ResX=1920 -ResY=1080`) stopped at a
  buffer of one texel per pixel (1920x1088).
- The rewriter finds Unreal console variables that Unreal Engine 4.18 registers in inlined static constructors, from a
  page base made far before the name (`base_of` of the engine's `ue_cvar.py`). OCTOPATH TRAVELER's `t.MaxFPS` and
  `nvn.SyncInterval` were not found.
- `NXKIT_METAL_HUD=1` shows the Metal performance HUD. The host sets `MTL_HUD_ENABLED=1` in its own environment
  before it makes a Metal device. The `developerHUDProperties` of the window's layer alone showed nothing.
- Octopath Traveler: towns are sunlit and no longer red. The game streams the higher mips of a texture into a sparse
  pool: it maps the pages, then fills them with the CPU without `nvnMemoryPoolFlushMappedRange`. The host loaded the
  texture at the mapping, while the pages were still zeros, and never again. The cloud texture of the sun's light
  function was black in those mips, so the sun lit almost nothing. The town's colour grading turned the dark scene red.
  Each mapping request now starts a watch on its physical pages, and a flush that finds them changed loads the textures
  over them again.
- A GPU-written texture with `NVN_TEXTURE_FLAGS_COMPRESSIBLE` in compressible pool memory is not copied back into
  guest memory at the end of the frame. On the console its bytes are compressed, so the CPU cannot read them.
  Octopath Traveler (Unreal Engine 4) copied back about 105 MB of render targets in each frame, 2.3 ms of GPU time.
- `nvnQueueFlush` sends the submitted work to the GPU when no present, wait or other flush did so within 50 ms. On
  the console flushed work runs by itself, and Unreal Engine 4.18 polls the report of an occlusion query with no
  present and no wait. In a normal Octopath Traveler run it flushes in about 1 of 1600 frames.

## 0.14.0 - 2026-11-21

### Added

- `nxb build` puts the stand-ins for the console's six shared fonts into every app (`Contents/Resources/nxkit/font/`,
  new crate `nxb-font`). Type 5 holds the controller button icons, so a game shows its button prompts instead of "?"
  (Super Mario Bros. Wonder, Ocarina of Time). Types 0 to 4 are unhinted cuts of macOS's Arial Unicode with the
  characters of each type. The fonts are those of NX2Apple's `make_shared_fonts.py`, made in Rust from the macOS
  system fonts at build time. `nxb fonts <app>` adds them to an app of an older build.
- Launch options `NXKIT_FPS_TARGET` (30, 60 or 120, the rates the title offers), `NXKIT_STICK_DEADZONE_L` and
  `NXKIT_STICK_DEADZONE_R` (a radial dead zone per stick, 0 to 50 %), `NXKIT_PAD_MERGE` (every controller is player 1)
  and `NXKIT_PAD_PRESS_TO_JOIN` (a new controller gets a player when one of its buttons is pressed), as the `DM_*`
  switches of the old engine (R65).
- The button map `NXKIT_PAD_MAP` and the key map `NXKIT_KEYMAP`, in the value format of `DM_PAD_MAP` and `DM_KEYMAP`
  of the old engine. A launcher sets them (R66).

### Changed

- The system service loads each shared font type from its own file in the font folder, as the old engine does. A type
  without its file uses the standard font.

### Fixed

- A game started with `NXKIT_OVERLAY=1` ran with sound but never showed its window. The window now goes on the screen
  at once, transparent, because its display link ticks only while the window is on a screen.
- A game that mounts both saves (Mario Kart 8 Deluxe) gets its device save in a folder of its own. Thus it reads the
  `_device` save that `nxb build` copies over (R35).

## 0.13.0 - 2026-11-21

### Added

- The app owns its launch options (R65). `nxb build` writes them as `Contents/Resources/nxkit/launcher.json` in the
  schema of the old engine's launcher. Thus NX2Apple draws the rows without knowing them. The host fills the unset ones
  from the saved choices `launcher.<env>` in the app's preferences (`NXKIT_SAVED_CHOICES=0` ignores them). The options
  are `NXKIT_OP_MODE` (docked or handheld, the title's mode by default), `NXKIT_FULLSCREEN`, `NXKIT_PAUSE_UNFOCUSED`,
  `NXKIT_HOME_MENU`, `NXKIT_HOME_QUIT`, `NXKIT_LANGUAGE` (the Mac's language or one of the game's, from `control.nacp`),
  `NXKIT_RUMBLE`, `NXKIT_RUMBLE_GAIN`, `NXKIT_RUMBLE_MIN` and `NXKIT_METAL_HUD`.
- `NXKIT_OVERLAY=1`: the game opens over the launcher's full-screen Space instead of a Space of its own. It fades in
  with its first picture that is not black and fades out when it ends. It gives the launcher the progress of its start
  (`org.nxkit.loading.<pid>`, `org.nxkit.shown.<pid>`). NX2Apple's console mode uses it. `nxkit_gpu::when_shown` tells
  the host when a presented picture first shows something.
- The Home screens blur the game's picture under the card. The pointer over the game hides after 3 seconds without
  movement (`NXKIT_CURSOR_HIDE`, `NXKIT_CURSOR_HIDDEN`). `NXKIT_LAUNCHER_PID` names the launcher by its process.

### Changed

- The loading window of the start is a dark card in the look of NX2Apple's console mode. The game's window is black
  before its first picture, so nothing white shows.
- The game asks for the front again once it has launched, so it comes forward when a launcher hands the front over.
- The shader step makes smaller GPU code: `air-bc` removes every result that no side effect needs, also cycles of
  phis that only feed each other (one forward lighting shader had 5444 phis, Apple's library 231). A raw global memory
  lookup keeps the pool it hit last, so a hit in the same pool reads nothing from the table (`TRANSLATOR_ID` msl-2.22).

### Fixed

- The shader step no longer panics in `emit/alu/flow.rs` when a late jump table target splits a block with SSY/PBK/PCNT
  push ops. The sync targets now follow the push ops into the new block. Xenoblade Chronicles 3 lost 89 shaders to it
  (#42).
- `-o` may name an app that NX2Apple built at the same place with the old engine (nxnative). Before, `nxb build`
  stopped with "exists and is not an app this build made". The new app gets a copy of the old engine's save, which
  stays in its place (#43).
- The main stack is mapped without its guard page, as on the console. Patrick's Parabox (Unity's GC scans the whole
  main stack) read the guard page and stopped with SIGBUS.

## 0.12.0 - 2026-11-21

### Added

- Vulkan games build and run: Hades (`0100535012974000`, 1.0.38233) shows its title screen and plays at about 60 fps.
  - The title says its API (`BuildHooks::graphics_api`, `game.json` `"graphics"`), and the host installs only that layer.
  - `nxb-spirv` translates the game's SPIR-V with naga (D21). The build writes `shaders/vk_shaders.metallib` and
    `vk_shaders.tsv` (`nxkit_abi::vk_table`). A Vulkan game has no shader split and no pipeline archive.
  - `nxkit-vk` (R2) is the Vulkan model, `nxkit-rt::vk` the exports, `nxkit-vk-gpu` (R3) the backend on Metal (R64).
  - `Settings::optional_imports` lets a title name imports that stay 0.
- A launcher can start a game in full screen with `NXKIT_FULLSCREEN=1` (the app bundle starts the host with no
  arguments). The request waits until the game is active and on the active Space. Thus a game opened from a launcher in
  full screen goes full screen too. `NXKIT_SCREEN=id:<n>` picks the screen by its display id.
- A short press of a controller's Home button opens a Home menu (Resume, Back to the launcher, Quit). A long press opens
  a quit prompt. Both are in the look of NX2Apple's console mode. Back to the launcher pauses the game in the background
  and shows the launcher (`NXKIT_LAUNCHER_BUNDLE_ID`). `org.nxkit.resume.<pid>` and `org.nxkit.quit.<pid>` resume or
  quit it. `nxkit-host home-preview <folder>` draws the screens into PNG files.

## 0.11.1 - 2026-11-21

### Added

- `mslcheck --sema` checks Metal source with nxkit's own parser and semantic analyzer, without emitting AIR or
  compiling. It finds what the syntax check misses (a 2D-array `gradient2d` sample parses, the analyzer refuses it).
  The default, parser-only output and its JSON stay as they were (#37).
- The shader step translates NVN tessellation evaluation shaders for triangle patches with fractional-odd spacing and
  counterclockwise winding. It reads these from the control record of the shader. It refuses the other modes and
  conflicting stage data. Before, every tessellation evaluation shader was refused and a build could stop on it. The
  runtime does not draw patches yet (#38).

### Fixed

- `nxkit-gpu` fills the binding kinds `tex_ubo` and `samp_ubo`: a bindless texture whose handle the shader reads from a
  uniform buffer. Before, every program with such a member was refused and its draws were left out (`skip.binding`): in
  Super Mario Bros. Wonder 3955 of 16268 programs, about 200 draws per frame, so the ground, the figures and the
  foreground were missing. The scene showed only the fog colour. The host reads the handle word of each draw and
  dispatch before the frame resolves its handles. It binds it as a texture slot of its own (`ubotex.rs`). A handle word
  that cannot be read is counted as `tex.ubo-handle-unread`.
- The vsync test `the_wait_ends_on_the_nth_tick` drives the display ticks itself. On a busy runner it timed out and
  failed (#39).

## 0.11.0 - 2026-11-20

### Changed

- Architecture: the workspace has two worlds of layers. The build crates keep L0 to L3, F, T and dev. The runtime
  crates have their own layers R0 (contract: `nxkit-abi`, `nxkit-native-plan`) to R4 (the composition root
  `nxkit-host`), and the 14 sideways edges that the old layers needed are gone (W25). `xtask layers` also checks the
  macOS-only dependencies (`[target.'cfg(..)'.dependencies]`), which it did not read before.
- Module cycles inside a crate are measured and may only shrink: `cargo run -p xtask -- modules` against
  `xtask/module-cycles.txt`, and `cargo run -p xtask -- graph <crate>` shows the edges of a cycle (W24). From 34 cycle
  groups with 159 modules on 0.10.3 to 21 groups with 70 modules.
- `nxb-xlate` has module layers and no cycle group (was 10 of 16 modules). The pipeline of a translation is the module
  `front`. The `EmitterContext` is in `emit`, and the helper functions are `helper` (W28). No output changes and
  `TRANSLATOR_ID` stays.
- `nxkit-gpu` has module layers and no cycle group (was 38 of 54 modules): `drawctx` holds what the planning of a draw
  reads, and `encode::EncodeCtx` holds what only the encoder reads. The encode path reaches the opt-in analyses
  (`nanscan`, `lum`, `passprof`, `meshvis`) only through the observer interface `probe` (W29).
- The smaller cycles of `nxb-split`, `nxb-rewrite`, `nxb-build`, `nxkit-hos`, `nxkit-host` and `nxkit-metal` are gone.
  The shared parts moved into small modules of their own (`prim`, `options`, `sync`, `fields`, `rawcopy`, ...).
- The runtime reads its `NXKIT_*` settings from one snapshot (`nxkit_abi::env`), taken once at the start of `nxkit-host`
  and passed to the parts it builds (W27). `xtask settings` fails on a direct read in a runtime crate. `xtask statics`
  counts the process-wide statics of each runtime crate (443) and lets the number only fall. The anchor static of each
  crate says why it is process-wide (W26).
- Every runtime crate has typed settings in its `settings.rs`: the keys, the defaults, the parsing and the docs in one
  place. `nxkit-host` parses all of them once from the snapshot (`RunSettings`) and passes them. Code with no context
  reads its crate's settings through one accessor over `nxkit_abi::env::Slot`. A second install, or a read before the
  install, stops the run with an error instead of taking a snapshot of its own. The global `nxkit_abi::env::var` is
  gone, and `xtask settings` fails on any `NXKIT_*` read outside the settings modules (79 reads through the global
  accessor before, 0 now).
- The frame path is made of objects that the host owns. These are the present ring `nxkit_nvn::screen::Screen`, the
  refresh plan `Refresh` and the timed presents `nxkit_metal::TimedPresent`. They are also the command buffer seam of
  `nxkit-rt` and the present diagnostics of the GPU backend. The batch hooks, the overlap key of `game.json` and the
  guest-write hook of the video service are passed in when the parts are made. `set_done_hook`, `set_commit_hook`,
  `set_batch_hooks`, `set_timed_present`, `set_screen_hz` and `set_guest_write_hook` are gone. The process-wide statics
  of the runtime fall to 393 (`xtask/statics.txt` now also counts the settings slots). W33 says what may stay
  process-wide.
- More module cycles are gone. The layer crop of `nxkit-rt` is its own module. `nxkit-metal` has small modules for the
  frame interval, the drawable, the hooks, the timed presents and the pass descriptor. `nxkit-nvn` moved the counters,
  the render conditions, the decode cache, the record extensions and the texture life to their own places. From 21 cycle
  groups with 70 modules to 14 groups with 48 modules.
- `nxkit-gpu` takes the loading screen of the start in `GpuSettings::prewarm_screen` (`set_prewarm_screen` is gone), and
  `nxkit-rt` takes the NVN command settings in `nvn::Settings::commands` (`set_command_settings` is gone).
- The thread roles of a title are words of the title API (`nxtitle::threads`). The BotW title no longer depends on the
  kernel crate.
- `nxb-profile` is a dev crate (W31). `deps.toml` lists `foldhash` and is valid TOML again.

### Removed

- The skeleton crates `nxb-air`, `nxb-bundle`, `nxb-crypto`, `nxb-hos`, `nxb-plist`, `nxb-pso` and `nxb-zip`, the
  unused crate `nxb-io`, the empty placeholder modules of `nxb-codec`, `nxb-romfs`, `nxb-shader` and `nxb-stages`, and
  11 dependencies that no code used (W30).

## 0.10.3 - 2026-11-19

### Added

- The release workflow signs `SHA256SUMS` with Ed25519 and uploads the detached signature `SHA256SUMS.sig` (base64 of the 64 raw bytes) with the other assets. The release fails when the repository secret `NXKIT_SIGNING_KEY` is missing or does not belong to the public key in `release-signing.pub`. `tools/release-sign.py` makes keys, signs and verifies. A front end installs a release only when the signature checks against its built-in public key.
- The own MSL front end compiles more forms. It compiles thread and threadgroup array references as helper parameters (the overload follows the address space of the argument). It compiles static `threadgroup` arrays at the top of a kernel body (internal `addrspace(3)` globals with clang's local names). It compiles `threadgroup_barrier(mem_flags::mem_threadgroup)` in kernels and fragment shaders (a vertex shader that reaches one is refused). It compiles `ulong(simd_ballot(b))` and `thread_index_in_threadgroup` on kernels. It also compiles relaxed `atomic_fetch_add_explicit`, `atomic_fetch_min_explicit` and `atomic_fetch_max_explicit` on a `threadgroup atomic_uint*` made from a `threadgroup uint*` (#33). Other forms (a cast between address spaces, a `const` array reference, an initialized threadgroup array, another memory order) are refused, so the build uses Apple's compiler for them.

### Changed

- The own front end acts like Apple's front end with `-fwrapv`. It writes no `inbounds` on device pointer offsets and on dynamic array indices in any address space. On the test shaders the function bodies after `air-opt -O1` are the same as Apple's. `air_front::FORMAT` is 11, so every shader library is built again.

## 0.10.2 - 2026-11-19

### Changed

- The ZIP of a release holds `nxkit-host` beside `nxb`, built with the same `dist` profile, and a `MANIFEST.json` (version, platform, `macos_min` and the SHA-256 of the two programs). `SHA256SUMS` lists the ZIP and each file in it. A front end can download one ZIP, check it and build games without Rust. The release is built with `MACOSX_DEPLOYMENT_TARGET=26.0` (the host needs Metal 4), and `tools/release-package.sh` checks the value in both programs.

## 0.10.1 - 2026-11-18

### Changed

- nxkit is licensed under MIT again (`LICENSE`, `license` in `Cargo.toml`). Releases 0.9.3 to 0.10.0 stay under GPL-3.0-only.

### Fixed

- `SetMemoryPermission` preserves neighbouring guest permissions on larger host pages, rejects writable-executable projections, and restores host permissions after failure. An incomplete rollback requests process termination.

## 0.10.0 - 2026-11-16

### Added

- `nxb build --auto-analyze` (experimental, #23): prepares a Mac app for a game without a title module. The module order, build IDs, NPDM settings and NVN names come from the input. They go through the same extractor, rewriter and shader front end as the title builds. Inputs are NSP, NSZ, XCI, XCZ, a folder of packages or a NUP file, with `--update FILE_OR_FOLDER` (repeatable) and DLC. `--base-package FILE` backs the encrypted delta updates of a NUP, and a code-only update uses the base's resources. Resource patches apply only when asked for. The extracted data may be 256 MiB at most. The empty RomFS of a program without a data section and the newest-DLC rule of a NUP are only on in this path. A title build still refuses them as before. `nxkit-host` finds its run folder in the app bundle when Finder starts it. `nxkit-hos` lets writable CODE_DATA back a MapMemory stack alias, as Horizon does.
- `nxb` builds on Windows (x86-64, MSVC), and `nxb extract` runs there. `nxb-extract` reads and writes at offsets through its own `fileext::FileExt`, which is `std::os::unix::fs::FileExt` on Unix and uses `seek_read` and `seek_write` on Windows. `nxb-build` takes the modification time from `Metadata::modified`. `nxb-sys` links zlib statically through `libz-sys` on Windows, because Windows has no system zlib. On Unix nothing changes.
- Title modules for every game nxnative plays (at `034e91a8`): 149 new crates `nxgame-<short name>` under `titles/games/<title id>`, each behind its own cargo feature of `nxtitles`, and build data for Animal Crossing: New Horizons and Mario Tennis Fever. Each module gives `nxb build` the version, the modules and build IDs, the shader groups, the romfs marker and the run settings of the game's `game.tsv`. It reads the NVN function names from the modules and runs every service on nxkit. It has rewrite rules: the build row, the byte cuts, capabilities and function-matched rules of the game's `patches.py`, and the sdk cuts of `sdk_patches.py`. It also has the engine's SDK-wide rules for `sdk` and, for Unity 2018 games, the engine-wide ThreadedStreamBuffer rule. Ten games name the family `agl`. Frame step stubs and code stubs are left out (eight games), and a game whose `fps_target` needs a left-out stub gets 0. The Vulkan and OpenGL games (Hades, Super Mario Galaxy 1 and 2, Balatro, Well Dweller, Digimon Story Cyber Sleuth) and Super Mario 3D All-Stars get no module. The list is in `docs/titles.md`, "The games of nxnative".
- `nxb build` builds Super Mario Bros. Wonder (`010015100B514000`, update 1.2.1, v327680): the title module `nxgame-smbw` (family `agl`, cargo feature `smbw`) gives the build IDs of `main` and `sdk` and the shader groups. It gives the romfs marker `System/HeapSize/Product.Nin_NX_NVN.HeapDef.byml.zs` and the run settings of the engine's `game.tsv` (the 5 GB guest layout with a 2.875 GB alias region). It reads the NVN function names from the modules, runs every service on nxkit and decodes the shared font as BFTTF. Its rewrite rules are the build row and the engine's two SDK-wide rules for `sdk` (node area 62 MB, regions of 4 MB and more aligned to 2 MB), which match sdk build `e4bd58ca…` once.
- `NXKIT_PRIVATE=1`, step 8: late results where the CPU reads them. `NXKIT_DIAG=private` says why a page lost its snapshot (`DIAG private snapshots`, by reason). The completion of a frame now also copies the pages that the frame still tags (with `NXKIT_PRIVATE_AHEAD=1` frame N completes before N + 1 is flushed). A page whose guest bytes are a completed frame's stays readable while a frame writes it (`PROT_READ` instead of `PROT_NONE`, and `NXKIT_PRIVATE_READOPEN=0` turns it off). A read takes no trap and gets the last completed frame's bytes, and only stores fault. A completion that drops the snapshot takes the access away. In Ocarina of Time the emulated loads per frame go from 16 700 to under 1. System call reads outside the written blocks of a page with a snapshot no longer wait (0.4 waits per frame). The fault handler emulates `ST1`/`LD1` of one lane and accesses across the page border (the last waits for a writer, 0.5 per frame of 10 to 47 ms). The waits for a writer per frame go from 0.5 to 0.01.
- `NXKIT_REC_LOCK=0`: `nvnCommandBufferEndRecording` does not take the lock of the front end. The spans of the recording go into a list that the next `Gpu::lock` applies before it decodes anything. Off by default: in Ocarina of Time the frame took 47 ms without the lock against 40 ms with it.
- `NXKIT_PRIVATE=1`, step 7: the CPU sees the GPU's results one frame late (`NXKIT_PRIVATE_LATE=0` turns it off). Guest memory serves a game thread's access to bytes that a frame in flight writes, without a wait. Guest memory holds the last completed frame's bytes (the completion of each frame copies the blocks it wrote for the pages game threads read, `Pages::set_late`). The CPU's stores and atomics land there too. They win over the frame's copy-back and reach the mirror at the next flush (per-page CPU-owned blocks). Thus the CPU no longer waits for a result of the frame it just submitted. The GPU stays above the utilization at which its clock rises. `DIAG private late results` counts late reads and writes, the age of the data and the waits for a writer that remain. See "Private GPU memory, step 7" in `docs/nxkit-gpu.md`.
- The build archives each recorded render pipeline fully specialized, so the host's start loads it instead of specializing an archived base (the first start of Ocarina of Time specialized about 1 600 colour states in 70 to 75 s at every start): For each `R` line of the pipeline lists with a fragment stage, `nxb-archive` `exact.rs` writes the descriptor that the host builds (colour formats, blend factors and operations, write masks, vertex layout, primitive class, samples, alpha to coverage, ICB support). It writes them in batches of their own (one per stream group, `cut::whole`) and so in shards of their own. Thus a change of the list recompiles those and leaves the plain and state bases in the store. The shard index is version 2 (`nxkit_abi::shards`, the reader takes 1 and 2) with a section of exact entries by pair. `PipelineCache::render_traced` asks the exact shards of the pair and then the runtime archives first. The pair is accepted as for a base, but the functions may be the `_bp` library and the integer entry `main0_u` that the host draws with. The states that `applegpu-nt` refuses (62 of 1 676 in Ocarina of Time, an attribute past its stream's stride) stay at run time. `nxb pso --pipeline-list` writes them into its archive too. Ocarina of Time, 1 676 recorded render pipelines through the host's prewarm from a `nxb pso` archive: 1 614 archive loads and 62 compiles in 0.3 s.
- The compute pipelines that the host recorded (`C` lines of the pipeline lists) get compute pipelines in the archive (`read_computes_with`, after the manifest's rows). The host asks the archive of the shard for a compute pipeline directly (`PipelineCache::compute_traced`, `Source::Archive`). Thus the prewarm line counts them as `archive` and not as `compute`.
- A CPU event signal that releases held submits with at least 64 draws, dispatches and copies flushes the frame at once (`FlushReason::Release`). Some games wait for the previous frame, signal their event and present a few ms later (Ocarina of Time with honest fence waits: about 12 ms of GPU idle per frame, which lets the GPU clock drop). Such a game now hands its main work to the encoder at the signal and not at the present. The flush runs no held op. Fences stay right (a held fence is made again when it runs). `NXKIT_RELEASE_FLUSH=0` turns it off, `NXKIT_RELEASE_FLUSH_MIN` sets the work. The encode streams its command buffers: a small lead chunk comes first and is committed with the first command buffer while the others encode (`NXKIT_STREAM_COMMIT=0` turns it off, `Batch::stream_prefix`). `NXKIT_DIAG=frame` counts flushes by reason with the time from the flush to the first commit and to the GPU start. `gateseq` prints both on the `BATCH` line.
- The list of recorded pipelines survives a rebuild of the app (`pipecache/seen-<scheme>.list`, outside the identity folders, the archives stay per identity). `nxb build` compiles the recorded states that a plain base cannot serve (vertex layout, samples, alpha to coverage, ICB support) into the pipeline archive. It takes them from the list of the app it replaces or from `--pipeline-list FILE` (`--gpu none` skips). The first start of a build that has not made its list waits for all pipelines instead of the 20 s limit. It shows a loading screen ("Preparing pipelines: x of y"). The build keeps the lists in the new app. It plans the recorded states with the `_b` library and stage inputs as the host draws them (also for pull shaders). `NXKIT_DIAG=stats` says why a prewarm compile missed the archive. The build leaves out a recorded state with a vertex descriptor that the compiler refuses (an attribute past its stride) and lists it in `<work>/pso/mac/dropped.tsv`. It tries a batch that the compiler fails again without its states. Thus one bad entry no longer drops the archive. See `docs/pipeline-stages.md` "Recorded states" and `docs/shader-step.md`.
- Raw global memory loads of a translated shader that read near one 64-bit base share one resolve of the pool table. The translator groups the loads whose address is the same base plus a constant within 2 KiB. It resolves the whole range once in a block that dominates them and loads each word from the entry it found. When no single entry holds the range, it falls back to the per-word search. Ocarina of Time's probe shader went from 253 full resolves per fragment to 61 range resolves, and its fog shader from 218 to 42. The translator id is `msl-2.21`, so every shader is translated again.
- The host registers the virtual window of `nvnMemoryPoolMapVirtual` with the copy-back, with the flags of its virtual pool (`Backend::map_pool_window`, `unmap_pool_window`). Thus the copy-back no longer copies back render targets in a `CPU_NO_ACCESS` virtual pool over a CPU-visible physical pool (Ocarina of Time: about 18 textures, 53 MB and 2 ms of GPU per frame). `NXKIT_DIAG=copyback` prints the decision and its reason for each texture. See "Copy-back of render targets" in `docs/nxkit-gpu.md`.
- `NXKIT_PRIVATE_AHEAD=<n>` (default 1): with `NXKIT_PRIVATE=1`, a wait for fence N returns once flush N is captured and frame N - n has completed on the GPU. Thus the CPU runs n frames ahead. It was always 3, and a CPU read of a GPU result waited behind the whole queue. 0 is the honest wait. `DIAG private fences` shows the time spent on frame N - n.
- `NXKIT_PRIVATE=1`, step 6 of the GPU-private copies of guest memory: some game threads read or write a page that a frame in flight really writes (a result the CPU reads back each frame). Such a thread waits for the pass that writes the page, not for the whole batch and not for the encode of the frame. The handler learns the pages game threads waited for (`Pages::readers`, decay after 240 frames). `encode_frame_inner` finds the last pass of the frame that may write each (per pass from the same rules as the flush). It cuts the frame into command buffers after those passes (at most 3 cuts, no pass moves). It commits the batch in groups (`Batch::on_prefix_complete`), each with its own feedback. The callback of a group sets the pages of its cut released (`Pages::release_early`) and wakes the waiters. The waiters copy the stale blocks from the mirror and go on. The first group is committed while the rest of the frame is still being encoded (`Batch::commit_ahead`, `Ahead::finish`) unless the frame has a late stage. Knobs `privnosplit` and `privnoahead`. `DIAG private pass signals` counts the waits by what ended them, the cuts and their position, the learned set and its changes. See "Private GPU memory, step 6" in `docs/nxkit-gpu.md`.
- `NXKIT_PRIVATE=1`, step 5 of the GPU-private copies of guest memory. The flush makes a binding range that touches a member page whole. The closure runs to a fixed point and cuts ranges at the end of guest memory. It learns ranges that no binding announces, like texture upload sources, from the first resolve that finds them split. `DIAG private partial resolves per frame` counts splits by class. The flush no longer sets the 256 stale-block bits of every written page one at a time (3 ms of a 3.7 ms flush in a synthetic frame of the live shape). A completed frame copies back the pages that game threads faulted on for a copy on a thread of its own (knob `privnoeager`). Pages that the CPU dirties in several flushes in a row stay writable, and each flush compares them (knob `privnohot`). `DIAG private cost per frame` splits the flush and the fault handler. See "Private GPU memory, step 5" in `docs/nxkit-gpu.md`.
- `NXKIT_PRIVATE=1`, step 4 of the GPU-private copies of guest memory: a CPU access can go to a page that a frame in flight writes. It can go outside the 64-byte blocks that the frame may write. Such an access no longer waits for the frame. Each tracked page keeps the blocks its frames may have written (stale in guest memory). The copy from the mirror into guest memory moves those blocks only. The fault handler decodes the faulting load or store (`LDR`/`STR` in every addressing mode and width, `LDRS*`, `LDP`/`STP`/`LDPSW`/`LDNP`/`STNP`, the SIMD forms for `b` to `q`, `LDAR`/`STLR`/`LDAPR`). It does the access through a second mapping of guest memory made with `mach_vm_remap`, and steps the program counter. A store reaches the next frame through the flush. The flush stages the page with the mask of its stale blocks and a copy-in pass that skips them. The large-system-extension atomics (`LDADD` and the other seven, `SWP`, `CAS`, `CASP`), exclusives (`LDXR`/`STXR`, `LDXP`/`STXP`, as a remembered value and a compare-exchange) and `LD1`/`ST1` of one to four registers are emulated too. `LD2` to `LD4`, lane forms, `DC ZVA` and accesses that touch written bytes wait as before, and the host counts them by class and program counter (`NXKIT_DIAG=private`). The knob `privnoemu` turns it off.
- `NXKIT_PRIVATE=1`, step 3 of the GPU-private copies of guest memory: a wait for a fence returns when the flush of that frame has run. Then the CPU's writes are in the staging buffer, and the pages the frame may write have no access. The wait no longer returns when the GPU is done, and the frame 3 before it bounds it (`nxkit-gpu` `wait_early`). `nvnQueueFinish`, the frames after a copy-back and the knob `privhonest` keep the full wait. Every wait writes the counter and timestamp reports of the frames the GPU finished, without waiting. The walk copies the bound uniform and read-only storage ranges that are not private, as with the overlap. The flush is the boundary for the data a frame reads through the mirror. Some flushes must run submits before the CPU signals that they wait for (the queue gate reports the waits, `Backend::forced_waits` and `cpu_event_signalled`). Such a flush leaves the capture open until the signals come (at most 15 ms of the encode, then a second copy-in pass). `DIAG private` counts the waits answered at the flush and the full ones by reason. It counts the CPU's waits for a writer (reads and writes, count, time, longest, before the commit). It shows the first accesses to pages in flight sorted by address (in the measurement all of them lie outside the bytes the frame may write: false sharing of 16 KiB pages). It also shows the first writes between flush and commit by what the frame binds, and an exact byte comparison at the commit. See "Private GPU memory, step 3: fences at the flush" in `docs/nxkit-gpu.md`.
- `NXKIT_PRIVATE=1`, step 2 of the GPU-private copies of guest memory: the GPU reads and writes a private mirror of the guest pages that frames write. It does not read and write guest memory for them. The waits do not change (the overlap and the renamer are off). Thus the picture and the frame rate stay those of a run without it. The mirror is a host reservation as large as guest memory. It has 2 MiB segments that become usable on demand and one no-copy buffer per run of adjacent segments (`nxkit-metal` `mirror`). A page becomes a member when a frame may write it or a binding touches a member. Its guest bytes are copied in once. The flush stages the pages that the CPU wrote. A compute pass at the start of the frame's first command buffer copies them into the mirror. The pages that a frame writes lose all access. A CPU access copies the page from the mirror, and if the batch still runs, it waits for the batch first (`nxkit-metal` `pages`). These all follow the overlay of the flush: pool resolution (`PoolSnapshot::resolve`), the uniform, storage, vertex, index, indirect, copy and upload sites, the ICB signature and the table of raw global memory. The knob `privpoison` fills the stale guest bytes with a NaN pattern to find a site that still reads guest memory. `DIAG private mirror` counts the mirror, the staged pages, the copies back and the waits for writers. See "Private GPU memory, step 2: the mirror" in `docs/nxkit-gpu.md`.
- `NXKIT_PRIVATE=track`, step 1 of the GPU-private copies of guest memory, as a diagnostic. A signal handler in `nxkit-metal` (`pages`) tracks, in 16 KiB pages, the pages that a frame may write on the GPU. These are storage bindings that a shader may write, buffer copy and fill destinations, and pools that shaders wrote through raw pointers. Tracked pages are read only, so that the handler counts CPU writes per frame. The pages of the newest frame have no access until its batch completes. Thus the handler counts CPU reads and writes while it runs, with their program counter. Nothing is copied, redirected or waited for. `before_host_access` in `nxkit-abi` and `nxkit-hos` opens pages for system calls and permission changes. `DIAG private` (also on with the variable) prints a line every 300 frames. It has the tracked MiB, faults per frame by kind and origin and the time in the handler. It also has the pages dirtied, the `mprotect` calls and the top program counters. Unset, it costs one load per guest slice access. See "Private GPU memory, step 1: tracking" in `docs/nxkit-gpu.md`.
- With the overlap on, each frame reads and writes its own copy of the small storage ranges that both the CPU and the GPU write. An example is a sum that a compute shader adds into and the CPU reads and resets. Another example is a block that the CPU re-initialises every frame and shaders accumulate into. The host learns these ranges from the bytes at the flush, after the GPU finished the frame and at the next flush. A range is renamed after 8 frames in which the CPU re-initialised every word that the GPU wrote. It is never renamed when the GPU keeps a word, and it is checked again every 300 frames. At the flush, the host copies their bytes into a buffer of the frame's batch slot and binds every storage buffer inside them to that copy. In the CPU wait for the frame, it writes the words that the GPU changed back into guest memory with a compare-and-swap. `overlap.renamed`, `overlap.writeback-words`, `overlap.writeback-skipped` and `overlap.rename-excluded` count it, and one `DIAG overlap rename` line says each decision. The CPU can rewrite read-only storage ranges while a frame runs (per-frame instance data). These ranges get the same per-frame copy as snapshots without a write-back (at most 1 MiB each and 8 MiB per frame, `overlap.snapshot-bytes`, `overlap.snapshot-over-budget`). In some written ranges, the words that the CPU writes in flight are disjoint from the words that the GPU writes. The GPU merges these ranges. A kernel before the first pass copies the guest range and the CPU's captured words into the copy. A kernel after the last pass writes the GPU's words back. The host writes back the words that both write in the wait. A range whose masks keep growing makes the wait for its frame a full one (`overlap.merge-ranges`, `overlap.merge-conflict`, the knob `conflictwait`). `DIAG rename cost` shows the CPU cost of the renamer. The judging backs off to one frame in 300 when nothing new appears. A written or read-only range that the CPU writes in flight in any judged frame gets its copy at once and keeps it. It is given up only after 30 quiet judged frames. The host also keeps a class for the binding (program, stage, slot and size in blocks of 256 bytes). Thus the next address of a ring of buffers has its class from the first frame. `overlap.key-disagree` counts ranges that two bindings need in ways that cannot be combined.
- Every 120 frames, `NXKIT_DIAG=passprof` prints the GPU time of each pass of a frame. It takes precise timestamps at the end of each render, compute, copy and CPU-read pass, and of the copy-back at the end of the frame. It prints the 40 most expensive passes, their programs, targets and copies, and the mean total.
- `NXKIT_DIAG=gateseq` traces the calls that matter to the queue gate of one frame in 300, with their thread. It also traces the waits and their return times, the flushes and the GPU start and end of the batches.
- `NXKIT_DIAG=ubodump` prints values for the dispatches of the compute programs in `NXKIT_DIAG_FS`. It prints the 64-bit values at the offsets 192 to 448 of each uniform buffer and the push constants. With these, you can compare the pointers a compute pass reads with the addresses of empty indirect records (`meshvis`).
- `NXKIT_DIAG=nanscan` also counts the float storage images that the dispatches of a compute pass bind, before the pass (`at load`) and after it. With this, you can find the dispatch that writes non-finite values into an image. The `image` lines come once per frame for each texture and program set, when the count changed or the texture first shows non-finite texels. It also counts the float textures that listed compute programs sample (`samples`, stage `cs`). It runs for the dispatches of the compute programs listed in `NXKIT_DIAG_FS`, or for every dispatch with the knob `nancomp`. `DIAG comp` lists the images of a dispatch (slot, texture, size and format).
- `NXKIT_DIAG=nanscan` says more. It shows the non-finite texels per channel and, for those with a non-finite RGB, by alpha (0, finite, non-finite). It shows 3D, array and cube targets with the slices that hold them. It shows the count before the pass for a pass that loads its target (`at load`, with `NXKIT_DIAG_FS`, or every pass with the knob `nanload`). It also shows the float textures that the listed programs sample (`samples`), and the programs of each scanned pass once per run. `NXKIT_SKIP_PROGRAMS` and `NXKIT_SKIP_FILE` also leave out draws whose vertex, task, mesh or fragment program is listed, counted as `skip.listed` in the health report. Without a list the check costs one cached load per draw.
- `NXKIT_INPUT_FILE=<path>` scripts buttons for player 1 (`nxkit-svc-input`), for a test run that nobody attends. The file is read again twice a second, and its lines are `hold <action>` and `pulse <action> <on_ms> <period_ms>`. The actions join the keyboard's before the sticks are worked out. Player 1 has them without a controller. The host prints `nxkit-input: scripted input: ...` when the content changes. See `docs/diagnostics.md`.
- `NXKIT_DIAG=nanscan` finds float render targets that hold NaN or Inf. After each render pass, a kernel counts the non-finite texels of every stored float colour target. A frame that has some prints one line per pass with the count and the first texels. It runs on every frame. `NXKIT_DIAG_FS=<key>,...` limits it to the passes that hold a draw of the listed fragment programs. It makes the `draw` line print every draw of these programs, with the formats of the pass targets and the blend factors of each. A Metal test (`blend_nan`) measures what the blender does with a source colour of NaN or Inf under a blend factor of 0.
- `NXKIT_DIAG=meshvis` counts the samples that each task and mesh draw passes. With this, you can tell a mesh draw that rasterizes nothing from one that fails the depth test. On a sampled frame (the first 3 frames with a mesh draw, then every 120th frame, or every frame with the knob `meshvisall`) every mesh draw counts into a visibility offset of its own. It prints a line for each render pass with mesh draws. It prints a line for each group of draws with the same programs, depth state and cull mode (draws, draws with samples, samples, largest count). It prints a line for each depth pass on the same texture without mesh draws, and a summary. A draw that the game's own occlusion report counts stays uncounted and is marked `shared`. Each group line also gives the workgroups of its draws and how many have none (an indirect draw is read from its record after the frame). The time line of each depth texture that a pass with mesh draws uses lists its passes, its depth clears under a render condition and its copies. It lists them in the order of the frame. The summary names the knobs that are on. The category turns the recording of render conditions on.
- The knob `nosupersede` turns off the supersede rule of the texture store while the game runs. The memory report has a new line, `nxkit-mem tex remade`, when a texture was remade after it was superseded. The line has the total and the most remade shapes (format and size), each as `count/gpu-newer`. `gpu-newer` counts the remakes whose newest content was only on the GPU.
- A probe of the frame step that failed makes the next slowed or same-scene probe wait longer (`nxkit-svc-pacing`). A heavy scene at 60 Hz failed 50 of 50 probes, one about every 4 seconds. The wait doubles with each probe that fails in a row, from 4 s (16 s without `work`) up to 60 s (`FSTEP_RETRY_MAX`). It ends early when the cost at the longer hold falls by the share that the probe missed its hold. It never forbids a probe, because a lowered GPU clock can hide a lighter scene. The record ends when `kmin` holds or changes. The `diag state` line shows `retry` and `wait`.
- Native NDSR in `nxkit-gpu`. The crate `nxkit-ndsr` replaces the in-game upscaler of the agl family (NDSR) by own Metal kernels. It has the network table and fingerprint of the packs `vr` and `vr_light` (15 programs), the pack reader and the weight packing. It also has one kernel per program, a CPU reference (bit for bit against the emulated SASS) and the plan. The hook in `nxkit-gpu` (`native_ndsr`) finds the run by its program key and the bound weights, and gives each input and output size its own plan. When anything does not match, it falls back to the game's dispatch (`ndsr.fallback`). `NXKIT_NDSR=0` turns it off, `NXKIT_NDSR_COMPARE=1` compares both on a sampled frame, `NXKIT_DIAG=ndsr` prints the capture list. The kernel is 1.7 to 2.2 times faster on the full picture than the first version (measured, `docs/design/ndsr-native.md` 14.1). The plan types are shared in the new crate `nxkit-native-plan`, and a replacement can shape its run by key, sizes and formats.
- `NXKIT_DIAG=nativeprof` times every step of a native plan with GPU timestamps. `NXKIT_SKIP_PROGRAMS` and `NXKIT_SKIP_FILE` (read again while the game runs) leave out dispatches by program key, also the kernels of a plan, to measure what a step costs.
- NDVE (the movie network) on the Neural Engine, on by default. The crate `nxkit-coreml` runs a Core ML ML Program on the Neural Engine over IOSurface tensors, and `nxkit-metal` wraps such a surface as a texture. The `ane` module of `nxkit-ndve` writes the movie network (U-Net and resampler, without bilinear ops) as an `.mlpackage` in Rust. The model is made at decode time: `nxkit-svc-video` reports every decoded picture and the guest memory the game reads it into. A feeder thread converts the picture on the CPU and starts the prediction. The game's dispatch finds the result ready, so the frame adds only the GPU epilogue. The hook finds the picture of a dispatch by address, by the chain of the game's copies (the copy records carry the plain GPU address) or by a luma fingerprint. It gives up a stream that matches nothing. Without a result in time the Metal plan runs as before. `NXKIT_NDVE_ANE=0` keeps NDVE on the GPU, `NXKIT_NDVE_ANE_CACHE=<dir>` moves the model cache, and `NXKIT_DIAG=ndvetrace` reports why no picture is found. New dependencies: `objc2-core-ml` and `objc2-io-surface`. See `docs/design/ndve-ane.md`.
- Render pipelines are specialized. `nxkit-gpu` and `nxkit-metal` make a pipeline from the unspecialized base of the archive with Metal 4 specialization instead of compiling it for every colour state. Missing pipelines build on background threads (`NXKIT_PIPELINE_THREADS`, user-initiated QoS, the jobs of the latest frame first). Compiled bases are off by default (`NXKIT_PIPELINE_BASES=1`), `NXKIT_PIPELINE_SPECIALIZE=0` never specializes, and `NXKIT_DIAG=pipe` shows the backlog.
- The runtime pipeline cache. The host keeps the pipelines it made in `rt-*.mtl4archive` files and a list of their descriptions (`pipelines.seen`) beside the title. It makes them before the first frame at the next start, so nothing is rebuilt after playing (`NXKIT_PIPELINE_CACHE`, `_RECORD`, `_PREWARM`, `_CACHE_DIR`, `_CACHE_MB`, `_CACHE_FLUSH`, `_PREWARM_WAIT`). See `docs/design/pipeline-prewarm.md`.
- Vertex pulling. A vertex shader whose reflection has a `pull` field draws through its `_bp` library, which reads the streams from a `dm_vlayout` block at buffer 16. Its pipelines have no vertex layout, so one archived base per shader pair serves every layout. The archive plan archives the `_bp` function that the host loads. `NXKIT_PULL=0` keeps `stage_in`, and `NXKIT_DIAG=pipe` counts pulled and `stage_in` draws.
- `nxkit-mem tex` lines in the memory report (`NXKIT_MEM_REPORT`, and at the end of a run when it was on): an inventory of the Metal textures of the texture store. Each texture is in one class (memoryless, attachment, gpu-written, cpu-read, scaled, widened, sampled), with count and MiB, the block shadows, the retired textures and the views. The inventory also shows the guest bytes against the Metal bytes of the sampled and widened textures, and the top 8 formats. It shows the sampled textures by idle age (60, 600 frames, older), and the scaled textures at their size and at scale 1. It shows the entries that share one guest range and description or overlap another entry's range. It also shows the 8 largest textures. `nxkit-gpu` takes it in the idle scan every 60 frames (`nxkit_gpu::inventory`, one pass over the entries, only while the report is on). The store keeps the guest address, guest size and scale of each Metal texture for it. It measures only. The eviction and the upload do not change.
- `nxkit-mem pools` in the memory report (`NXKIT_MEM_REPORT`, and at the end of every run). It shows the live NVN memory pools, the pools made and gone and their bytes. It shows the union of their 16 KiB pages split into heap, alias and other, and the pools that are not page aligned. It also shows the bytes with and without `GPU_NO_ACCESS` and the pools by size. It measures how much guest memory the GPU must reach. `nxkit-nvn` keeps the record (`pools`), filled where the front end registers and unregisters a pool.
- Memory diagnostics in `nxkit-host`: `NXKIT_MEM_REPORT=<s>` prints the memory of the process by category (the guest range counted per page), and `NXKIT_MEM_ALLOC=<MiB>` names who makes large heap allocations.
- Pace profiles. `pace_profile` in `game.json` is `hold` (the default), `work` or `steady`. `work` judges a frame by its work only. `steady` keeps the cap's frame rate: no longer hold and no thermal cap. A frame that runs long shows late once, and the game pays the time back. `NXKIT_DIAG=codecall` logs every codec call with its time. `game.json` has the key `overlap`, which lets the CPU run a frame ahead of the GPU.
- `NXKIT_AV1_FRAMES` sets the frames in flight of the rav1d worker (1 to 8, default 2). `NXKIT_LANGUAGE` sets the console language and `NXKIT_PAUSE_UNFOCUSED=1` reports a focus loss to the game.
- The pipeline archive as shards. `nxb build` of a standalone app ships each archive batch as `Contents/Resources/nxkit/pipelines/<batch key>.mtl4archive` with an index (`index.nxpi`, `nxkit_abi::shards`) instead of one merged `pipelines.mtl4archive`. `MTL4Archive` read that file whole into memory (4.8 GB for Ocarina of Time, which pushed a 32 GB Mac into swap). `PipelineCache` opens a shard when the first pipeline in it is asked for and keeps at most 32 open (`NXKIT_SHARD_LRU`). An app with only the single archive loads it as before, `NXKIT_ARCHIVE_SHARDS=0` ignores the shards, `NXB_ARCHIVE_LAYOUT=merged|both` makes the merged file. `NXKIT_MEM_REPORT` and `mem_stats()` count the open archive files and their sizes.
- Feature revisions in `nxb-xlate` (`msl::revision`): a translator change that alters only the shaders of one feature (now `hmma`) increases that feature's revision instead of `TRANSLATOR_ID`. The translation key of a shader whose code holds the feature gets the field `features`. Thus only these shaders translate, compile and enter new archive batches again. A shader without a feature keeps its key.
- Variable refresh (VRR) presentation in `nxkit-host`. This applies to an adaptive screen (ProMotion, Adaptive-Sync) and a variable frame step (the variable step runs only under VRR). The display link gets a rate range (60 to the screen's highest, `NXKIT_VRR_MIN`). The `Pacer` keeps the drawable of a tick that found no frame. It draws the next ready frame into it at once, with at most one frame queued. The variable step measures its time between shown frames. `NXKIT_VRR=0` keeps the fixed grid, the screen line says `VRR on`, and `NXKIT_PACE_DIAG=1` prints the mean and spread of the interval between shown frames.
- AV1 on the CPU decodes on a worker thread (`nxkit-svc-video`). For a stream that rav1d decodes, `Submit` only queues the packet. A worker thread of the stream owns rav1d with all cores (up to 16) and frame threading. It waits for pictures by itself, so they reach the game when they are decoded and not when the next packet is sent. It signals the submission ready event and the sync points. Each picture keeps its own timestamp. `HOLD` counts packets queued, frames in flight and pictures held. Stop, Flush and `Finalize` wait for the worker or stop it. The title movie of Ocarina of Time (Switch 2) is 1080p at 60 fps. It juddered at about 43 pictures a second on a Mac without an AV1 decoder in hardware (M1, M2).
- HMMA rounding in `nxb-xlate` (`TRANSLATOR_ID` `msl-2.19`). The accumulator of a chain of `HMMA.16816.F16` is rounded to half after every HMMA, as the hardware does. This is also true when it stays in a `simdgroup_float8x8` slot. The movie network of Ocarina of Time (Switch 2) gave a different picture with the more precise chains.
- Storage images and raw global memory in `nxkit-gpu`. The binding kinds `img`, `gmem_map` and `gmem_log` are filled, so the draws and dispatches of Ocarina of Time (Switch 2) are no longer all `skip.binding`. `img` binds a view of the texture of the image handle (`BindImage`, now in `DrawDetail::images` and `DispatchDetail::images`) in the type the shader declares. The barrier planner and `gpu_wrote` know the textures that fragment shaders write. A texture on which a shader runs image atomics is made with the new `TextureDesc::shader_atomic`: `R32Uint` and `R32Sint` get the Metal atomic usage. A 4 byte colour format such as RGBA8 is stored as `R32Uint` with its own format as a view (`Texture::atomic_view`). `gmem_map` is the table of the memory pools (8192 entries of 32 bytes, with the 2 MiB hint), built again when a pool comes or goes. `gmem_log` is a zeroed bitmap for each draw or dispatch, read when the batch slot comes round, to learn the pools that shaders wrote (`Gpu::gmem_written_pools`). The health report has `binding.refused` (with the kind), `bind.img`, `bind.img-unbound`, `bind.gmem-map`, `bind.gmem-log`, `gmem.pools-over`, `gmem.logs-shared` and `gmem.pool-written`.
- AV1 in `nxkit-svc-video`. The `nn::codec` Av1 decoders (`InitializeAv1Decoder` and the other 15 calls of the family) decode now, behind the same API as VP9. A Mac with an AV1 decoder in hardware (Apple M3 and newer) uses VideoToolbox for 8-bit 4:2:0 streams and keeps the pictures in `CVPixelBuffer`s. Any other Mac, a stream that VideoToolbox refuses (10-bit, 4:2:2, 4:4:4) and `NXKIT_AV1_SOFTWARE=1` use rav1d, the Rust port of dav1d, on the CPU. A 10-bit picture goes to the game as 8-bit NV12. The sequence header comes from the stream, and a changed one opens a new decoder. A corrupt packet gives the same answer as in VP9: a warning line, no picture, and the stream goes on. Ocarina of Time (Switch 2) aborted at start with `Result 0xfa86f` after `AV1 decoders are not implemented`. The new dependency `rav1d` is in `deps.toml`.
- Pipeline archive coverage at run time (`NXKIT_DIAG=stats`, `health`). `nxkit-gpu` counts, for each run, the pipelines that the archive had, the pipelines that it lacked and Metal compiled, and the compile time. With a diagnostic on, the host explains each miss. It asks the archive again with the state of the pipeline taken apart. Either the pair of shaders is not archived, or the pair is archived and some state differs from the state the build assumed. This state is the attachment formats, blend, write mask, vertex layout, topology class, sample count, alpha to coverage or ICB flag. The health report has the reason `pipeline.archive-miss`. `nxkit-metal` has `PipelineCache::render_traced`, `mesh_traced` and `explain_miss`.
- The archive step of `nxb build` counts its batches from the start. A streamed archive counts one batch for each group of pairs when it starts, and it corrects the count when the group is planned. Thus the progress has a total before the first shader is done.
- `nxb build --progress bar` shows one live line at the bottom of a terminal. The line has a spinner, the stage and step, a bar with the count and percent, the time left and the time spent. The bar shows the count in bytes for the extract and the shader split. It shows the count for the RomFS unpack, the rewrite of modules and NROs, the module files and the shader translation and compile. It also shows the count for the shader library copy, the pipeline archive batches and the app staging. Finished stages and `say` lines stay above the bar. `--progress auto` and `--progress lines` stay plain lines and never print escape codes, also on a terminal. `--progress json` gets `progress` events for the newly counted steps.
- `nxkit-host` wires its seams to the kernel and the service crates. These seams are the kernel registration, the memory profile and the main thread of the NPDM, the IPC server and the big-stack exports. They are also the start of every selected service, one symbol lookup of the game for all service crates, and the focus. A guest thread gets its thread-local regions from the kernel. The main stack lies at the start of the stack region and a shared memory area follows the thread blocks.
- `nxkit-rt` has `kernel()` and `attach_main_thread()` for the host. `nxkit-hos` has `Config.on_close`, which tells the system service about a closed handle, and `Kernel::system_event_writable_handle`. `nxkit-svc-input` has `Config.pad_layout` and `set_focus`.
- `game.json` has the optional settings `shared_font_decode` and `sf_services`.
- Render scale in the shaders. The reflection has `pass_scale` and, on a `tex` or `img` binding, `rscale`. `nxkit-gpu` writes the scale of the pass and of each bound scaled texture into the `render_scale` array of the support buffer of a stage (the buffer stays the shared static one at native size). Thus the pixel position, integer texel fetches and size queries of a shader work in native units at `NXKIT_SCALE` above 1. The translator scales image stores and atomics like loads. `TRANSLATOR_ID` is `msl-2.17`, so the store translates the shaders again.
- `nxkit-gpu` has `GpuBackend`, the `Backend` of the NVN front end. It reads the draw detail of each frame from the recordings and encodes a flushed frame with `Gpu::encode_frame`. It queues each presented frame and shows it on a display tick with a full-screen blit at `target_presentation_timestamp`.
- `nxkit-host` installs the backend, the `Pacer` and the pacing service from `frame_hooks` (`crates/nxkit-host/src/frames.rs`). `Backend::flush_frame` takes a `FlushCx`. `nxkit-metal` has `Pacer::set_source`.
- The need `vertex_stream_null_bind` is written to `settings` of `game.json` and read by the host, which gives it to `nxkit_rt::nvn::set_command_settings`.
- `nxkit-rt` gives the cmdbuf group the texture and sampler pool bases and the texture address through `cmdbuf::set_seam`. A texture stores its GPU address in its guest object.

- The crate `nxkit-ipc` is the IPC server of the nxkit host. It parses HIPC and CMIF, keeps sessions and domains, serves `sm:`, counts every command and stops the game on an unknown service or command. It has no global lock.
- The crate `nxkit-svc-fs` is the `fs` service. It has the `nn::fs` functions at SDK level (`exports()` and `big_stack_exports()`) and `fsp-srv` over IPC. The romfs is mapped, and the saves use a committed folder with `.work` and `.new` folders and a commit by clone and swap. `nxkit-rt` exports `nxkit_hle_find_big` for the functions that need the big host stack.
- The service `offline` moved from `nxkit-rt` into the crate `nxkit-svc-offline`.
- `nxb build` makes the app of a game with a title module with no other engine (R48 to R50). The stages are extract, romfs, rewrite, manifest, link, shaders and bundle. The app has `nxkit-host` as its program and `Contents/Resources/nxkit/` with `game.json`, `nxgame.dylib`, `romfs/`, `shaders/` and `pipelines/` (the archive shards, see below). `nxb` writes `nxgame.dylib` as a Mach-O file with each module at its fixed address and signs it ad hoc. (This entry is the first step. The engine path is removed, see Removed.) Refer to `docs/build-botw.md`. The code was not compiled or run on game files when it was written.
- The title hook `standalone` of `nxtitle` carries the NVN function list, the shader facts, the run settings and the memory layout of a game. `nxgame-botw` fills it.
- `nxb build` unpacks DLC into `aoc/<index>/` in the run folder and lists it in `game.json`.
- The crate `nxkit-host` is the main program of the nxkit host (`nxkit-host <run folder>`, macOS only). It reserves one range of guest memory that is also the no-copy GPU buffer. It loads `nxgame.dylib` with `dlopen`, takes the slide of dyld and relocates the modules for it. When dyld cannot, it copies them. It fills the import slots from the service crates. It runs the svc and TLS gates, the big-stack entry for service functions, the game threads and the AppKit window. `nxkit-host probe` measures the address and copy costs of R18. The contract with the build stage is `docs/nxkit-host.md`. The parts that other crates provide are seams in `crates/nxkit-host/src/seams.rs`.
- The crate `nxkit-rt` builds `libnxkit_rt.a` for the host, for `aarch64-apple-darwin` and `aarch64-apple-ios`. It exports `nxkit_init` and `nxkit_hle_find` (header `crates/nxkit-rt/include/nxkit_rt.h`). It implements no service yet, so every lookup gives NULL. Refer to `docs/design/runtime-hooks.md`.
- `nxkit-rt` also builds `libnxkit_rt.dylib`, which the Mac host loads at run time. It answers the `offline` service. `nxb build --platform mac` puts the service list and the library path into the run command.
- `nxgame-botw` runs the `offline` service on nxkit.
- The crate `nxkit-svc-input` is the `input` service. Its exports answer the `nn::hid` calls that a game makes (npad, six-axis, vibration, mouse, keyboard, touch screen, gesture, Nmouse, Palma). It reads `GCController`, `GCMotion`, `GCKeyboard` and `GCMouse` at each call and plays rumble with `CHHapticEngine`. The `hid` IPC service hands out the HID shared memory in the Horizon layout. The host calls `nxkit_svc_input::tick()` on each display tick, sets `SystemEventHooks` once and sends touch points through `set_touches` (R39, R40).
- The crate `nxkit-hos` holds the Horizon thread model of the nxkit host. One guest thread is one host thread. Guest locks, condition variables and address waits wait with `os_sync_wait_on_address` and have no global lock. It has handles, threads, events and `WaitSynchronization`. The QoS class of a thread follows its role, which a title supplies as a table. The core rules are off by default and opt-in. Per-thread counters are always on and `Kernel::dump_stats` prints them. `nxgame-botw` has a role table that is marked unverified. A waiter of a higher QoS class lends it to the owner of the lock. The handle table has 16 shards. `ThreadSpec.stack_size` sets the host stack.
- `nxkit-rt` exports `nxkit_kernel_init`, `nxkit_svc`, `nxkit_kernel_set_thread_name` and `nxkit_kernel_dump_stats` for the service `kernel`. The host gates call `nxkit_svc` with the svc number and registers x0 to x7.
- The crate `nxkit-metal` is the base of the Metal 4 backend of the nxkit host. It builds on macOS only. It has the Metal 4 queue and command allocators, and guest memory as one no-copy buffer with the GPU address mapping. It has a pipeline cache with an optional binary archive. It has a drawable path, CPU and GPU time per command buffer, a block-linear deswizzle kernel and a data-driven pass encoding API. It also has full pipeline state, mipmapped, layered, 3D and cube textures with views, and block-linear deswizzle and swizzle for them. It has sub-rectangle copy-back, a residency API, a barrier API, indirect command buffers and a `CAMetalDisplayLink` driver for 60 and 120 Hz. It binds Metal with a pinned commit of `objc2-metal` from GitHub, listed in `deps.toml`.
- The crate `nxkit-nvn` is the first part of the nxkit GPU. It is pure Rust and has no Metal code. It maps guest memory to GPU addresses and models textures (layout, block-linear reference, TIC and TSC headers, pools, a resource table with residency flags). It records into the command memory of the game with a cache of recording summaries (R17). It holds a frame until a present or a CPU wait, and infers render passes with load, store and memoryless choices. It also lists the NVN functions that a game can call and the ones it handles. It is not wired into the host. Refer to `docs/nxkit-nvn.md`.
- `nxkit-nvn` has the trait `Backend`, which the GPU backend implements. A queue keeps the state that its last submit left, as on the GPU. The doc comment of `tic.rs` records how each TIC and TSC field was checked. No bit position is checked against hardware.
- `nxkit-rt` has the module `nvn`, the NVN C ABI of the host (R22 to R24). It has the device, queue, sync, memory pool, buffer, window, event and program functions, the GPU context, and the helpers for objects in guest memory. A name that is in the NVN function list and that nxkit does not implement stops the game with its name. The service `gpu` exports `nvnBootstrapLoader`. The host installs the backend with `nxkit_rt::nvn::install`.
- `nxkit-rt` `nvn` also has the texture, sampler and state groups (R51, R52). These are the texture builder, texture, view and texel access, and the texture and sampler pools with their TIC and TSC headers. They are also the sampler builder and sampler, and the blend, color, channel mask, depth stencil, multisample, polygon, vertex attribute and vertex stream state objects. The `state` module has a reader for each state object for the command buffer.

- `nxkit-hos` models the process memory of Horizon over the host's reservation: `SetHeapSize`, `SetMemoryPermission`, `SetMemoryAttribute`, `MapMemory`, `UnmapMemory`, `QueryMemory`, `MapPhysicalMemory`, `UnmapPhysicalMemory`, shared and transfer memory, `GetInfo`, resource limits, `GetSystemTick`, `ExitProcess`, `Break`, `OutputDebugString`, `ReturnFromException`, `GetProcessId`, `GetThreadId` and the cache flush svcs. A thread has a thread-local slot with the IPC buffer. The kernel implements `nxkit_abi::kernel::Kernel`, so `ConnectToNamedPort`, the three request svcs and `CloseHandle` reach the sessions of a server. Refer to `docs/nxkit-hos.md`.
- `nxkit-hos` exports the SDK take-overs of the kernel side: `getentropy`, the csrng bytes, `getenv` and `StandardAllocator::Allocate`. `nxkit-rt` lists them under the service `kernel` and adds `nxkit_kernel_set_guest_sym`, `nxkit_kernel_os_init`, `nxkit_kernel_set_deterministic`, `nxkit_kernel_forced_names` and `nxkit_kernel_thread_tls`.
- `NxkitKernelConfig` has `main_thread_priority`, `main_thread_core`, `main_thread_stack_size`, `process_id`, `process_exit` and `memory`.

- The crate `nxkit-svc-video` is the `video` service of the nxkit host. It replaces `movie::Decoder` of the Nintendo SDK and decodes VP9 with VideoToolbox into Metal compatible `CVPixelBuffer`s. A `CVMetalTextureCache` turns them into textures with no copy. It also replaces the `nn::codec` video decoders of the Switch 2 SDK (101 entries, VP9 only, the other codecs answer Initialize with an error). The service has exports and no named services, and `big_stack_exports()` is empty. Its `Config` takes a guest symbol resolver, a guest thread runner and an optional texture sink. Refer to R43 and R44.

- The crate `nxkit-svc-audio` is the audio service of the nxkit host (R41, R42). It takes over the audio functions of the SDK and keeps `audout:u`, `audren:u` and `IAudioDevice` as the IPC fallback. One AUHAL output unit mixes in its callback with vDSP and joins the `os_workgroup` of the device. The game hands blocks over through lock-free rings. `nxkit-rt` has the service under `Service::Audio`, and a new lookup `nxkit_hle_find_big` for the functions that need a big host stack. It has `nxkit_audio_init` for the host callbacks and settings. It is not compiled or tested yet.
- `nxkit-metal` has the present path of R19. Every tick of the 120 Hz display link drives the `Pacer`, which shows a game frame with `presentAtTime` or holds the last one. At most two frames are in flight (before: three). It adds the present plan policy, the render scale policy, and `SpatialUpscaler` and `FrameInterpolator` over MetalFX (`objc2-metal-fx`, pinned in `deps.toml`). It adds `PacingStats` for present time, missed ticks and the frame interval histogram.
- The crate `nxkit-svc-pacing` is the `pacing` service. It exports `nn::vi::GetDisplayVsyncEvent`, clocks it from the display ticks, and owns the frame step state page and the variable step. `nxkit-rt` lists its exports under `Service::Pacing`.
- `nxgame-botw` carries the frame step, the interval controller cuts and the render scale stubs as data in `rules/01007EF00011E000.toml`, with the evidence of each rule. It sets its `pacing()` hook. `tools/gen_botw_rules.py` makes the file.
- `nxkit-svc-pacing` has the frame limit logic. `StepMode::Load` is the load-driven step (`fstep_tick`: the cap, the hold in vsyncs, the extra vsync for a late frame, the thermal cap and the CPU watch). `Limits` is the frame rate lock mechanism: it writes the target into value rows, found offsets and a reflected class. The data comes from title and family modules through the new `nxtitle` hook `RuntimeHooks::limits`. `interval.rs` holds the target and present interval rules. `frame_presented`, `hold`, `present_vsyncs` and `deadline_vsyncs` are the calls of the host. The frame rate lock has no SDK export, so `exports()` has not changed.
- `nxtitle` has the hook `RuntimeHooks::pace_profile` and the type `PaceProfile` (`fps_target`, `fps_hold`, `present_snap`, `present_interval`). `nxgame-botw` sets it.
- The crate `nxkit-gpu` is the frame encoder of the nxkit host. It builds on macOS only and has no `unsafe` code. It turns a held `nxkit-nvn` frame into Metal 4 work. It has pipelines keyed by the translated state, one indirect command buffer for each reused recording, and bindless textures and samplers. It has barriers only where data flows, memoryless attachments and parallel encoding on a small job system. It also has a render target scale for native 4K, and counters for the CPU and GPU time. `nxkit-metal` gained the formats, samplers, data buffers, compute indirect command buffers, ICB data commands and split render tables that it needs. It is not wired into the host. Refer to `docs/nxkit-gpu.md`.
- The crate `nxkit-svc-system` holds the system services as `Service` objects for the IPC server: `set`, `set:sys`, `apm`, `apm:p`, `time:u`, `time:a`, `time:s`, `acc:u0`, `acc:u1`, `appletOE`, `appletAE`, `pctl`, `pctl:a`, `pctl:s`, `pctl:r`, `nifm:u`, `friend:u`, `prepo:u`, `lm`, `psm`, `ssl`, `bcat:u` and `aoc:u`. Command IDs follow libnx and switchbrew. `nxkit-rt` lists it under `Service::System`. The host sets the focus and operation mode with `set_focus` and `set_operation_mode`.
- The crate `nxkit-svc-system` also exports the SDK functions that the host takes over (`exports()`, and `big_stack_exports()` for the two that need a big stack) and a `quit` function for the graceful exit. The host passes the functions that the exports need in `set_seams`. `Config` has the fields `previous_program`, `aoc_dir`, `font_dir`, `shared_font`, `shared_font_ext`, `shared_font_decode` and `sf_services`.
- `RuntimeHooks` has the hooks `shared_font_decode` and `sf_services`. The title module `nxgame-botw` answers the first, and the new title module `nxgame-acnh` (Animal Crossing: New Horizons, behind the feature `acnh`) answers the second.

### Changed

- The published `nxb` is built with fat LTO (from relay4, #4). The release workflow builds the new cargo profile `dist` (`release` with `lto = "fat"`). This makes the binary about a fifth smaller (14.7 to 11.6 MB), and it links for about two minutes. `cargo build --release` stays without LTO. `tools/release-package.sh` takes the binary of the profile in `PROFILE` (default `release`).
- Memory pool calls no longer wait for an encode: `Backend::register_pool`, `unregister_pool`, `map_pool_window` and `unmap_pool_window` change the encoder state of `Gpu` at once when its lock is free. Otherwise they queue the change, and the next lock of `Gpu` applies it first, in order (`backend/poolops.rs`, `GpuBackend::lock_gpu`). The range check runs before, so a bad range still fails at the call. In Ocarina of Time (about 10 pools made and finalized per frame) the render thread spent about 16 % of its time in `nvnMemoryPoolInitialize` waiting for the encode of the frame. `Gpu::pools` drops a pool when it is finalized (it grew by every pool at a new address). `NXKIT_DIAG=pools` counts the ops applied at once and queued: in one run 532 of 17 614 ops (3 %) found the lock taken. The effect on the frame time is not measured yet (the window was not on screen during the runs).
- The runtime pipeline cache survives a new host build. Its folder was named by the size and time of the host executable. Thus every host build removed the cache, and a game compiled all its pipelines again while it ran. The folder is now named by the app build, a constant for the key scheme (`KEY_SCHEME`), the macOS build and the GPU. Tests pin one key of each kind of pipeline, so a change of a key function cannot go unnoticed. The first start after this change has an empty cache.
- Shaders compile with relaxed math on Mac too. Apple's compiler gets `-fmetal-math-mode=relaxed` (as on iOS), and the own front end writes no `nnan ninf` flags. The shader code of the console relies on NaN and Inf (`0 x Inf` in `.FMZ`, the `isnan` guard of a texture coordinate). Fast math could fold both away, which let NaN into the frame (white blooms). The identity of every shader library changes, so the next build compiles all shaders again.
- Signed integer arithmetic in shaders wraps on overflow. Apple's compiler gets `-fwrapv` (Mac and iOS) and the own front end writes no `nsw` on signed add, sub, mul and negation. The identity of every shader library changes, so the next build compiles all shaders again.
- Variable frame step only under VRR. On a fixed screen the game keeps the load-driven step at 60. Ocarina of Time ran at about 10 fps on a fixed 120 Hz screen. Under VRR each frame is presented when it is ready inside the range of the screen, and the step follows the shown interval. Timed presents are off by default, because on a ProMotion screen frames waited several vsyncs.
- NDVE is faster. The layers 1+2 and 11+12 are fused, and the weights of fused pairs stay in registers. It has one colour conversion pass, 8 simdgroups in the resampler and unrolled channel blocks. 5.8 to 4.9 ms on the full picture (measured, M2 Max, `docs/design/ndve-impl.md`). A timing harness runs the whole network at the movie size.
- The movie decoder: rav1d decodes two frames at once for the AV1 worker, which never drains it before the end of the stream (a drain in the middle of a stream waited for ever). The worker decodes at most three pictures ahead. An 8-bit 4:2:0 picture of rav1d becomes NV12 by rows.
- The work pace profile ignores the verdict of the screen too (on a ProMotion screen it called frames of 0.17 vsyncs late).
- Archive batches are content keys. A rebuild redoes only what changed: a translator change gets a feature revision, and the crate version is in no key of the shader step.
- The memory of the host is bounded. `PipelineCache` opens at most 32 shards, and the cache of native plans keeps 4 plans (`NXKIT_NATIVE_CACHE`). The batch scratch starts at 8 MiB per slot and grows by doubling up to 64 MiB. Compressed uploads share one pooled staging buffer and skip the CPU zero fill. The host drops the Metal copy of a texture that no frame used for 600 frames when the guest copy is current (`NXKIT_TEX_EVICT`). The memory report counts the guest pages per page, not per VM region.
- The log tag. The `nxkit-*` crates print `nxkit-<area>: warning:` and not the inherited `[RED]`, and own Rust names lose the `dm_` prefix (the names the translator emits into MSL keep it).
- The large files of `nxb`, `nxkit-nvn`, `nxkit-metal`, `nxkit-gpu`, `nxkit-ndve`, `nxkit-svc-video`, `nxkit-rt`, `nxkit-hos` and `nxkit-host` are directory modules under 600 lines.
- Ocarina of Time (Switch 2): the frame-step stub follows the host's variable step at 120 fps, and `prepo:u` is answered on the `nn::sf` path. The title uses the `work` pace profile (`steady` let the presents fall behind and the game waited up to 400 ms for a window texture). `overlap` is on.
- `sm:` returns sessions that carry the name of the requested service, and the add-on content query of `fs` answers the exact work size.
- The crate version is in no cache key of the shader step. V of a build without the engine and the own front-end id (`air-front@0.10.0+f<FORMAT>`) keep a fixed base. Thus a release no longer translates and compiles every shader of every game again. The keys of 0.10.0 stay as they are.
- `imports.json` has `addend` and `weak` for every undefined-symbol relocation, and `exports.json` lists only global, non-hidden symbols. The host adds the addend and stores 0 for a weak import with no provider. It stops if the image and the list disagree on the number of slots. A relocation of a defined symbol binds to a service, then to the first export in load order.
- Each module in `game.json` has `low` and `span`, so the part below `base` of a far layout counts in the host's address map.
- The rules of Breath of the Wild live only in its title module. `data/rewrite-rules/01007EF00011E000.toml` and its rows in `snapshot.tsv` and `files.toml` are gone, and `tools/gen_rewrite_patches.py` skips games that have a title module.
- The host resolves the names of the big-stack exports to their stubs. Before, the loader looked up the plain entries only, so no big-stack export reached the game.
- The main thread attaches with the priority, core and stack size of the NPDM instead of a guessed priority 44. Without them it does not attach.
- A QoS lend no longer reads a `pthread_t` of an owner that may have exited. The lend table lives in the owner's thread record (R31).
- `nxtitle::Settings` names no engine. `ue_texture_pool` is now `texture_pool_mb`, and `ue_fps_cvar` is now `fps_cvar`, with no default. `game.json` writes `fps_cvar` only when a title sets it. The settings of `nxgame-botw` are marked as a record, and R10, R17 and R19 replace some of them.
- `nxkit-rt` has the NVN command buffer group (`nvn::cmdbuf`) with the 145 `nvnCommandBuffer*` functions. A recording call takes no lock, makes no lookup and allocates nothing. The write position lives in the guest `NVNcommandBuffer` (R54). The host installs the texture seam with `cmdbuf::set_seam` and the title settings with `nvn::set_command_settings`.
- `nxkit-nvn` has the extension record `Record::Ext` with `ExtCode`, `Setting`, `StateKind` and `DrawKind` (R53). It has the writer `Cursor` with `write_encoded` and `commit`, `FrontEnd::recorded`, and a list of NVN names that are not implemented.
- The title module `nxgame-mtf` for Mario Tennis Fever (`0400D4201C6EA000`), behind the `nxtitles` feature `mtf`. It states the need `vertex_stream_null_bind`.

- The MSL of a shader is smaller. A local without a read before its one assignment has no initial value, and the locals of one type share a declaration. The entries of a vertex library call one body function, and each entry no longer carries a copy of it. A `.FTZ` comparison with a normal constant flushes nothing, and the `isnan` of a constant is folded. A vertex library is about 75% smaller, a pixel or compute library about 20%. The metallib and the pipelines stay as large as before. `TRANSLATOR_ID` is `msl-2.18`, so the store translates the shaders again.
- `MAX_RECORD_BYTES` of `nxkit-nvn` is 120. The memory callback of a command buffer runs with no lock held.

### Fixed

- On macOS 26 the own front end and the raw tier wrote Metal 4.1 libraries (macOS 27.2, AIR 2.9). macOS 26 refuses to load them ("language version 4.1 which is not supported on this OS"). The game showed a black screen and the Mac pipeline archive failed, so the app had no `pso` folder (issue 21). The macOS target now follows this Mac's major version as Apple's `metal` does. macOS 26 gets macOS 26.0, AIR 2.8 and Metal 4.0 (`air_emit::Target::macos_for`, `nxb_tool::airfront::mac_target`). macOS 27 and later keep the 27.2 target. The cache key of those libraries gets `+macosx26` (`key_id`), so they never mix with Metal 4.1 ones. The verdict and allow-list folders keep the plain front-end id.
- Pitch-linear textures that the CPU writes in their pool without telling the GPU now show the writes: Super Mario Bros. Wonder rasterizes its menu glyphs on the CPU into a linear 2048x8192 R8 atlas in a CPU-visible pool and never flushes it. Thus after the first upload every new glyph stayed empty ("utzer   en" for "Nutzer wählen", `NXKIT_DIAG=stale`: `changed, residency InSync needs upload false`). A pitch-linear 2D texture of one level is now a Metal texture over the no-copy buffer of its pool (`Texture::over_guest`, `TextureStore::place_of`). This is how the console samples it from the pool: no upload, no memory of its own, every CPU write seen. One that cannot lie there (`NXKIT_PRIVATE=1`, a first byte or stride Metal cannot take, an attachment, `NXKIT_TEX_INPLACE=0`) is uploaded in every frame that uses it unless the GPU wrote it last. The menus of Super Mario Bros. Wonder show all letters. Its sky ramps and a 256x256 sRGB texture lie in place too.
- A GPU event signal (`nvnCommandBufferSignalEvent`) now reaches the counter word in guest memory. Before, only the queue gate of the runtime kept the new counter, so `nvnEventGetValue` saw the CPU's signals only. A game that polls an event that the GPU signals waited for ever or read a stale value. The walk turns each signal into an event report with the address of the counter word (`REPORT_EVENT_WRITE`, `REPORT_EVENT_ADD`). The completion of the frame's batch writes the signals of that frame and every older one in order (`backend::events`): ADD as an atomic add, every other mode as an atomic write, from a thread marked internal so `NXKIT_PRIVATE` serves it without a wait. Signals of held submits are written only once their work ran and finished. Sometimes the CPU signalled the same word after a wait that returned before the frame was done (the early wait of `NXKIT_PRIVATE=1`, the overlap). Then the host drops the GPU write, because that CPU signal is newer on the console. `NXKIT_DIAG=events` counts the writes. See "GPU event signals" in `docs/nxkit-gpu.md`.
- `NXKIT_PRIVATE=1` with late results (the default): a white haze covered most of the picture of Ocarina of Time in the Kokiri forest. The game reads a sum that a GPU pass adds up, and resets it while the next frame runs. The completion of the frame kept the CPU's reset for the reader instead of the frame's sum. It copied the frame's bytes from the mirror, where the next frame had already copied in the reset. The GPU now copies the pages that game threads read late at the start and at the end of each frame (`Pages::late_copy_pages`, `Overlay::late`). The completion takes the frame's own bytes from the copy of its end. A block that the CPU wrote and the frame changed gets the frame's bytes for the reader. The CPU's bytes still go into the mirror at the next flush (`stage_carry`). A page without a copy that a newer frame tags loses its snapshot. `DIAG private late results` counts the copies and the blocks the frame won. Frame time unchanged (39.3 and 39.7 ms against 40 ms). See "Private GPU memory, step 9" in `docs/nxkit-gpu.md`.
- The runtime pipeline cache kept nothing of what the start specialized. The pipeline data set serializer captures a compile and not a specialization (60 pipelines, 59 specialized and one compiled: an archive of 43 600 bytes, and the same 60 compiled: 3.6 MB). Thus every start specialized the same colour states again (`cached 7, specialized 1600` in the second start of Ocarina of Time). The start now compiles a listed pipeline that no archive holds (`RenderPipelineDesc::persist`). It asks the runtime archives for the exact pipeline directly before it specializes (`Source::Archive` and no hidden compile). It writes the runtime archive and the list when its last worker is done, before it writes `prewarm.done` and reports the start. Before, it wrote them only at the exit or 30 s later. The flush thread started after the start, so a start of 70 s was killed before a first write. `runtime_archive_keeps_what_the_start_made` (ignored, real data) checks the second start.
- The title `0400486024DEC000` runs without the overlap. With it on, the game's CPU writes for frame N+1 (the storage buffers of its GPU foliage culling, which the overlap does not copy) raced with frame N on the GPU, and the foliage showed large white blotches. The opening movie runs at 18-30 fps without it, where it was faster with it.
- The pool tables of `nxkit-gpu` (`tex_pool`, `samp_pool`) are copied for each batch slot in flight. Thus a frame that still runs never reads an element that a later frame cleared or rewrote. The foliage of a game no longer gets white blotches when the encoder does not wait for the GPU after each frame. The host keeps a master table and a log of the changed elements. When its batch starts, each slot copies only the changes it missed. ICBs with a pool binding are kept for each slot. The tables cost 24 MiB of address space instead of 8 MiB.
- A compute shader of an NVN2 title reads the workgroup counts. It reads them from c0 at the bytes 4, 8 and 12, but the host writes them only into its driver block at 0x200. Thus the shader read 0 (a spherical-harmonics projection divided by a sample count of 0 and filled the frame with Inf and NaN). The translator maps these three words to the driver block (`map_c0`), and the reflection lists the read in `drv_reads` without `drv_unfillable`. A compare-and-swap of the shader (a float atomic add is a loop of them) tries again when the weak exchange fails with the expected value still in memory, so no contribution is lost. `TRANSLATOR_ID` is `msl-2.20`.
- `nvnCommandBufferCopyTextureToTexture` with a destination region of another size than the source region stretches the source onto it on the GPU. The host refused it (`skip.copy`, `scaled copy ...`), so a game that copies its 2048x1152 `Rg11B10Float` HDR target down to 1280x720 every frame got an empty destination. A host kernel in the copy pass takes the nearest source texel, or with `NVN_COPY_FLAGS_LINEAR_FILTER_BIT` a bilinear mix clamped to the source region. Integer formats always take the nearest texel. Depth, stencil, compressed and 3D textures and a destination without shader write are still refused with a reason. The walker keeps the copy flags (`CopyDetail::flags`), and the health report counts `copy.scaled` and `copy.scaled-linear`.
- `nvnCommandBufferDispatchComputeIndirect` runs. The host recorded it but encoded a dispatch of 0 groups. Some games size their dispatch from an earlier dispatch. The GPU culling of such a game never ran, and whole geometry classes did not draw. The walker keeps the guest address of the counts (`DispatchDetail::indirect`). The pass encodes a Metal 4 indirect dispatch (`ComputeCommand::DispatchThreadgroupsIndirect`) from the pool buffer that holds them. A one-thread host kernel first copies the three counts into the driver block of the dispatch. Thus a shader that reads the number of workgroups sees them. The dispatch waits for all earlier work before it, because dispatches and passes overlap without a barrier. An address outside one pool is skipped (`skip.buffer`). `DIAG comp` prints `indirect 0x..`.
- `nvnCommandBufferCopyBufferToBuffer` and `nvnCommandBufferClearBuffer` run on the GPU, in the order of the frame. They were recorded and walked but never executed. Some games fill their indirect mesh draw records with a copy from their culling output, or reset counters with a buffer clear. Such a game drew nothing of those classes. Each is a copy pass of its own (`Cmd::BufferCopy`, which cuts a render pass). A host kernel moves or fills the bytes in guest memory through the pool buffers. It works by words when the addresses and the size are multiples of 4, and by bytes otherwise. Ranges that overlap run on one thread in `memmove` order. The pass waits for all earlier work, and the passes after it wait for it. A range outside one pool is skipped (`skip.copy`). The health report counts `copy.buffer-ops` and `copy.buffer-serial`.
- GPU timestamp reports carry the right tick rate and the times of their own batch. The host wrote every report in 614.4 MHz ticks and converted with 625/384 on both consoles. On the Switch 2 a report tick is a system tick of 32 ns (31.25 MHz). Thus a game that read the raw ticks got times 19.66 times too long (the wind and the particles of Ocarina of Time moved too fast). `Platform::report_ticks_from_ns` and `report_ns_from_ticks` now convert by console, in the reports and in `nvnDeviceGetTimestampInNanoseconds`. Every `TIMESTAMP_TOP` and every other timestamp of every frame that finished in one wait got the start and the end of the last finished batch. Thus two frames written together had equal times. The difference of their reports was 0 or a whole frame (a game that divides by it kept Inf and NaN from frame to frame). A report now gets the GPU start or end of the batch of its own frame, and an empty batch no longer writes the time 0. The host keeps the last time written, so a time is never 0 and never goes back (a batch that overlaps the one before starts at its end). A batch keeps its own numbers when its slot comes round. A wait that finds the reports already taken by another wait now returns after they are written. `nvnDeviceGetCurrentTimestampInNanoseconds` is on the host clock of the GPU times and of the system tick (`mach_absolute_time`). It no longer starts at 0 at the first call. `NXKIT_DIAG=gputs` prints the reports and the reads. The unused title setting `gpu_ts_segment` is removed.
- Raw global memory in `nxkit-gpu` keeps every registered memory pool until its own removal. A new pool used to remove the older pools it overlapped, with the part it did not cover. The removal of an old pool also took out a new pool at the start of the old one. Raw loads into the lost range read 0, so a mesh shader that takes its vertex data through them drew nothing. The table is now the union of all pools, and a removal takes the oldest registration with its start. A pool that the pool snapshot does not resolve is counted as `gmem.pool-unresolved`. The `gmem` line prints the registrations, the overlapping and the unresolved pools. The copy-back registry of the memory pools had the same defect. A new pool made the registry forget the pools it overlapped. Thus a texture in the lost range was never copied back, and the CPU read stale bytes. The registry now keeps every pool until its removal too. An address in several pools takes the flags of the newest one.
- A blend term whose factor is exactly 0 contributes 0 again, also when the colour is NaN or Inf, as on the console. The Apple blender computes `0 x NaN = NaN`. Thus a shader that wrote `Inf * 0 = NaN` with alpha 0 under `SRC_ALPHA` blending into a float target put the NaN into the target. The bloom spread it as very bright white blots. Every pixel shader has a new argument buffer member `dm_bz` (binding kind `blendz`). The host fills one word per draw with the kind of the source RGB factor of each colour target (`ZERO`, `SRC_ALPHA`, `ONE_MINUS_SRC_ALPHA`). When the factor is 0 for a pixel, the shader writes RGB 0 to that target. Alpha is never changed. The feature revision `blendz` (new) is 1, so every pixel shader translates, compiles and enters new archive batches again. The knob `nobz` turns the rule off while the game runs. A target whose destination RGB factor reads the source colour (`SRC_COLOR`, `ONE_MINUS_SRC_COLOR`, as in the multiply blend) gets no rule, so translucent dark panels stay translucent. See `docs/translator.md`.
- Texture and sampler pools in `nxkit-gpu`. A shader that indexes the whole ID range of the driver pool read element 0 of the host tables for every ID (the null texture and sampler). The cause was that the host wrote neither the head of the tables nor any element that a draw did not bind. In one game, 4,754 pixel shaders, 58 vertex shaders and 11 mesh shaders got no texture. These were a third of the material shaders of its main colour pass. Thus alpha-tested foliage was discarded and whole objects were missing. The tables now follow the contract of the translator: `n` is the highest ID of the texture pools (the highest registered ID for samplers), `seen` is the address of a bitmap (131072 bytes for textures, 512 for samplers), and the elements start at byte 16. The host reads the bitmap every frame and sweeps it every 60 frames (an atomic AND, `DataBuffer::fetch_and_u32`). In frames that have a `tex_pool` binding, it fills the element of every marked ID with the usual `ensure` and `view` steps. A new ID shows its texture one frame after the first read. Every registered sampler is filled when `Descriptors::sampler_epoch` changes. An element is set to 0 when the store drops or replaces the Metal texture behind it. The health report has `bind.tex-pool`, `bind.samp-pool`, `pool.wanted`, `pool.filled`, `pool.unresolved` and `pool.cleared`.
- The position of a mesh shader is `invariant` in `nxb-xlate`, as the position of a translated vertex shader is. A game draws its foliage with two mesh shaders, a depth pre-pass and a colour pass with the depth test EQUAL. Without the mark, the depths of the two can differ in the last bit. Thus pixels of the colour pass can fail the test for single frames (white shapes on plants that flicker). The feature revision `meshpos` (new) is 1, so only the mesh shaders translate, compile and enter new archive batches again.
- A command memory block that the end of its pool cut short no longer ends the game. `nvnCommandBufferAddCommandMemory` clips a request to the pool end (games ask for `max(size, 512)` near the end). The clip could leave less than the 64 bytes that `CommandBuffer::add_command_memory` required. Thus a request that is valid on the console aborted with `value does not fit the descriptor field command memory block`, without the values. Now the rules (a minimum of 64 bytes, a multiple of 8 for the length and the start) apply to the request of the game (`nxkit_nvn::cmdbuf::check_request`). The clipped block (`clip_block`, rounded down to 8, also 0 bytes) is used for as many bytes as it has. The recorder takes any block of a multiple of 8. A record that does not fit goes to the next block behind a jump. A block with less room than a jump stays without one when nothing of the recording is in it. The recorder passes over a block that comes during a recording and is too small for the record. Before, such a block stopped the recording from ever reaching a later block. A refusal is the new `NvnError::BadCommandMemory { start, len, rule }`. The message of the abort, printed without `NXKIT_DIAG`, has the requested length, the pool offset, size, flags and memory.
- A `CancelSynchronization` that comes while `WaitSynchronization` starts is no longer lost (`nxkit-hos`). Ocarina of Time froze when the title movie stopped.
- `GetCurrentProcessorNumber` answers cores 3 to 5. The core of a thread was capped at 3. Thus the job workers of Ocarina of Time pinned to cores 3, 4 and 5 shared one render list. The game crashed when the title movie ended.
- A vertex stream of stride 0 gets a constant step with a stride that covers its attributes. Metal aborted on stride 0 after the opening of Ocarina of Time.
- The guest range falls back to an over-sized reservation trimmed to the alignment. A hinted range came back unaligned and the game did not start about one time in three.
- The steady profile drops lost time instead of paying it back. With no longer hold the debt never cleared and frames stepped and showed two vsyncs.
- A clear whose value type differs from the format's is converted, as the hardware does (Ocarina of Time clears an `Rg16Uint` target with floats every frame). `ClearTexture` packs every uncompressed colour format (16 bit and signed integers, snorm, unorm16, packed 16 bit, RGB10A2Uint, RGB9E5), and `nvnCommandBufferClearTexturei` is in the entry tables.
- Depth, stencil and 3D compressed textures go through the staging buffer and a blit, since the deswizzle kernel cannot write them.
- An attachment of a compressed texture renders into a block shadow that is copied into its blocks after the pass (GPU BC encoders such as the 3D BC4 noise of Ocarina of Time).
- A texture handle of id 0 is an unbind, not unresolved, and `decode.unresolved` keeps the handle or address as an example. A draw or clear without a render target is left out and counted, not an error (the game stopped in `nvnQueuePresentTexture` after its opening movie).
- A base of a point-size vertex function is made without a class, and the point size fallback is remembered per vertex function.
- The NVN window origin reaches the picture. A draw under a lower-left device origin (`nvnDeviceSetWindowOriginMode`) gets a viewport of negative height from its bottom row (`walk/origin.rs`). The front face follows the origin its queue captured. The identity and `NEGATIVE_Y` viewport swizzles of viewport 0 compose with the origin in plain and cached walks (other swizzles are reported once and ignored). A present keeps the origin of its image and flips Y within the crop. A submit captures the device origin when the game makes it. Thus a walk on the helper thread or of a held submit does not see a later mode change. The full-screen test of the `coverload` knob makes a flipped viewport upright first.
- `nvnCommandBufferCopyTextureToTexture` honours `NVN_COPY_FLAGS_MIRROR_X_BIT` and `NVN_COPY_FLAGS_MIRROR_Y_BIT`: a mirrored copy runs on the stretch kernel of the copy pass (`passes/scale.rs`), which reverses the source within the region. A mirrored copy of an equal size that the kernel cannot take (depth, stencil, compressed or 3D, or no shader read or write) is still a blit, without the mirror, and counts as `copy.mirror-lost`. A stretched or mirrored copy within one backing texture is refused only when its source and destination share texels (the same level, slices and an intersecting box). Thus a mip chain downsample from level N to N+1 still runs. A copy between textures whose in-place bytes overlap is refused.

### Removed

- nxb builds only nxkit apps: a game with a title module, built into an app with `nxkit-host` as its program. The path that ran an external engine folder is gone.
  - Options and variables of `nxb build`: `--engine` and `NXB_ENGINE`, `--shaders`, `--companion-app` (`--launcher`), `--dump`, `--program`, `--package`, `--language`, `--env-file`, `--motion`, `--show-fps`, `--keep-extracted`, `--romfs`, `--seen-shaders`, `--mac-sign`, `--allow-other-metal`, `--allow-shader-regressions`, `--provisional`, `--survey-only`, `--no-heap-check`, `--profile-out`, `--also-ios`, `--team-id`, `--framework`, `--shell-framework`, `--prepare-xcode` and `--xcode-workspace`. They are unrecognized arguments now (exit code 2). The `DM_*` environment variables and the `dm/...` paths are not read or written any more. A game without a title module stops with exit code 4. The default platform is `mac`.
  - Commands: `nxb rewrite`, `nxb nro`, `nxb rewrite-rules`, `nxb profile`, `nxb app`, `nxb ipa` and `nxb ios`, and the exit code 4 "run the reference script" paths that went with them.
  - iOS building is out of `nxb` (nxkit has no iOS host yet): the IPA writer, the Xcode workspace flow, the iOS shader libraries (`nxb shaders build --ios`, `--also-ios`, `NXB_OWN_RAW_IOS`) and the iOS raw tier.
  - Stages and crates: the provisional profile and the survey of games without a title module, and the engine boots (Mac host, Oodle host, GLSL and NRO captures). Also the companion app, the app icon and the app settings of the engine, and the Mac app stage of the engine (`nxb_pack::macapp`, the incremental update). Also the dump folder input (`nxb_extract::dump`), the Vulkan and OpenGL layer (crate `nxb-layer`, with naga and glslang in `Cargo.lock`) and the NRO collection (crate `nxb-nro`). Also the reading of the engine's `game.tsv` files (`nxb_profile::tsv`) and of `dmsh_chain.py` (`nxb_shader::chain::version`).
  - Data and tools: `data/rewrite-rules` (the SDK patch table, `snapshot.tsv` and the rule files of 150 engine games), `tools/gen_rewrite_patches.py` and `tools/gen_botw_rules.py`. No standalone build read these rule files, because the rules of a title come from its title module. Only `NOTICE` stays in `data/rewrite-rules`. The release archive has no `rewrite-rules` folder.
- Output of `nxb build` that other tools read: its own lines begin with `nxb: error:` or `nxb: warning:` and not `[RED]`. `nxb-obs` classifies `nxb: error:` as an error and `<program>: warning:` (`nxb: warning:`, `nxkit-rt: warning:`) as a warning, beside `[RED]` and `[YELLOW]`. The other `nxb` stages (extract, split, shaders) still print `[RED]`.

## 0.9.3 - 2026-11-08

### Fixed

- The rewrite step follows the engine `f25fa956`: the rules in `data/rewrite-rules` come from that engine with the patches of NX2Apple, as before. They have the two new frame step sites of Hyrule Warriors: Age of Calamity (in-engine cutscenes at 30 frames a second under the 60 fps frame step, upstream `922679a1`) and the build rows of three new profiles. Without them a profile of the new engine stopped the rewrite with "not in the patch snapshot". The rules come from Haseenesss (#17). The three changes of `patch_nso.py` since `88c7e03f` were already ported (upstream `10fd9705`, `e49afb1e` and `9671a581`).

### Changed

- `nxb rewrite` and `nxb build` no longer pin the engine (LNPANDY/NX2Apple#942). The table of expected hashes of the engine files (`patch_nso.py` and the other Python files of `dm/tools`) is gone, with its comparison and its message. Thus a newer engine no longer stops the build. The engine's files are read as they are, and `build_src.sha256` lists their hashes. A missing engine file is still an error. A patch file that differs from the rule snapshot or is missing in it still stops the rewrite.
- nxkit is licensed under GPL-3.0-only. Releases up to 0.9.2 stay under MIT. Code ported from Ryujinx and from other MIT-licensed projects keeps its MIT notice in `THIRD_PARTY.md`.

## 0.9.2 - 2026-11-07

### Fixed

- `nxb build` names a version that the input lacks. Before, the rewrite stage stopped with an NRO collection error about a missing `extract/<version>/RomFS.img`. Now the build stops before the extraction. Where the NSP script derives a profile from the version it has (the `package` or a `shader_versions` entry of the profile is not in the input), the exit code is 4, so a launcher can run the script. `-p` with a version that the input lacks is an error (exit code 1), as in the script.

## 0.9.1 - 2026-11-07

### Added

- The title module `nxgame-botw` for The Legend of Zelda: Breath of the Wild (`01007EF00011E000`), behind the `nxtitles` feature `botw`.
- `nxtitle` splits the host into services (`Service`). `RuntimeHooks::runtime` lets a family or title move one service of its game to nxkit. `Resolved::nxkit_services` lists them.
- `docs/design/runtime-hooks.md` plans how needs reach the host and how the nxkit runtime takes over one service at a time.

### Changed

- `render_cond`, `tex_flush_upload` and `tex_dirty_upload` are needs of `nxgame-oot`, not of `nxfamily-agl`. Breath of the Wild runs on agl and sets none of them.

### Fixed

- The shell framework build links its own host and writes loader `FH` when the engine has the `DmShellGame` target (#11, @STRML). Before, it built the target `DmGame` and wrote loader `FR`, and the shell refused the framework. An engine without that target keeps `DmGame` and `FR`.
- The framework keeps `dm/env.txt` in that case. The shell reads the build-time defaults of the player from it, for example the setting that turns on CPU texture decoding for older devices.
- The check for the `DmShellGame` target no longer depends on the indent of `project-framework.yml`.
- The manifest key is `launcher`, as the engine's script writes it. Before, it was `app binary`.

## 0.9.0

### Changed

- The repository is now `v0lumehi/nxkit`. GitHub redirects the old `v0lumehi/nxbuild` URLs, including release downloads. The binary `nxb`, the crate names and the release file names stay the same.

### Added

- The title layer in `titles/`: the API `nxtitle` (families, title modules, hooks, evidence, the catalog) and the registry `nxtitles` with one cargo feature per module. Also the family `nxfamily-agl` and the title module `nxgame-oot` for `0400486024DEC000`. Refer to `docs/titles.md`.
- `xtask layers` checks layer `T`: a family or title crate uses only `nxtitle` and L0, and only `nxtitles` uses a family or title crate.
- `tools/hmma-precision/run.sh` shows how the GPU of the Mac sums a half `simdgroup_matrix` product.
- The `nxb-xlatedev` tool `xlate-msl` writes the MSL of a list of shader keys.
- `docs/analysis/oot-open-issues.md` gives the cause of three defects of one title on Apple GPUs (upstream issues 1547, 1568 and 1326). The cause of 1326 is in the upstream runtime.

### Fixed

- A byte or half-word store to shared memory is one Metal store, not a compare-and-swap loop on its word (upstream `ffebfd59`). A task or mesh shader's primitive index bytes no longer retry.
  A call passes each argument as a variable, because the helper's parameters are references. Before, a literal argument gave MSL that did not compile.
- A pixel shader's depth output is read from register 4 times the number of enabled colour targets plus 1 (upstream `473c9026`). Before, it counted enabled components, which is wrong when a target has fewer than four.
- The stage memory of a mesh shader reserves the primitive index bytes for every block of 32 primitives (upstream `d365496d`). Before, the bytes were 4 plus 3 times `max_p`.
  Lanes 126 and 127 of a mesh with `max_p` 126 wrote past the array, into the memory of the next workgroup.
- A mesh shader reads its attributes as the guest lays them out (upstream `3ccb7da0`). All vertex blocks come before the primitive blocks, and each block has only the components of its own SPH.
  The point size is the first vertex component and becomes `[[point_size]]`. The topology and the index bytes of a primitive come from control +0x5f. The job carries `verts` and a `"psiz"` component.
- Mesh shaders get the outputs that their paired pixel shaders read and they do not write, as (0, 0, 0, 1). The split pairs a mesh key with its pixel key and the pipeline archive plan leaves mesh pairs out (upstream `5e344a87`).
- Mesh outputs are as wide as the pixel shaders that read them, so a large mesh fits the Metal limit of 32 KB (upstream `d777f0a3`). `Varying` has a new field `read`, the mask of the components that the pixel shader reads.
- The entry of the library `_bf` is `main0_f` and its result struct is `main0_out_f` (upstream `c8bfa161`). The host asks for `main0_f`. Not ported: the cut of `_bf` out of the one compile of `_b`. `nxb` still compiles `_bf` as a source of its own, so the build speed gain is not there. Every extra pixel entry already calls the one `dm_body_main0`.
- A short NDSR pack no longer stops the shader split (upstream `ff33639c`, issue 1296). The record-start score counts only complete 16-byte records. Before, a pack with a partial last record gave the error "NDSR records: a buffer that is not a multiple of 16 bytes". The split of every pack that was read before is unchanged.
- The pipeline archives hold a compute pipeline for each compute shader of the profile (the `C` rows of `pso_manifest.tsv`, then the compute rows of `shader_map.tsv`). They are compiled offline in groups of 16, apart from the render bases. Shaders with function constants are left out. `archive.tsv` gets a `compute` line. `nxb pso` takes `--shader-map`, `--manifest` and `--no-compute`. The host side (`cps_new` looks the pipeline up in the bundle) is not part of nxb. (upstream 30fb2136)
- The rewriter keeps the branches of an exclusive window in its copy (upstream `10fd9705`). A conditional branch to the
  store of its own window is no longer taken for a retry block. A `b` in a window is relocated to the copy or to an exit
  stub. A window with a `b` may not leave with a live reservation. A direct branch from another function into the middle
  of such a window is refused. A retry copy that branches into the middle of its window is also refused. Before, the
  first case stopped with "retry block overlaps a window" and the second case was copied without relocation.
- The `simdgroup_matrix` body of `HMMA.16816.F16` sums in FP32 and rounds D to half once, as Ampere does. Before, it
  summed in half. On an M2 Max a half product rounds after each step and gives infinity when a partial sum is larger
  than 65504. A GPU test on the M2 Max with random matrices gave the exact half result for 31 % of the values with the
  old body. With the new body, it gave it for more than 99.9 %. The cost is about 1 %. This is the likely cause of the
  coloured speckles of upstream issue 1568 on M1 and M2. No game was run.
- `TRANSLATOR_ID` is `msl-2.16`.

## 0.8.0

### Added

- A passthrough geometry shader gets the lean geometry kernels `_bl0`, `_bl1` and `_bl3` (upstream `dmsh_geometry.lean`). They write only the viewport mask and the indices.
  Their `.json` has `geometry` with `stride` 1, `lean` true and `capture_reads`. When the full kernel does not fit the transform, the shader has no `_bl` and `notes` gives the reason.
- `TRANSLATOR_ID` is `msl-2.15`.
- The Unreal decode of `nxb build` reads the shader libraries of Unreal Engine 5.6 IoStore containers (`.utoc` and `.ucas`).
  Each library becomes a version 2 shader code archive in `<version>/ue_shaders`. The archive name comes from the `Manifest_*.txt` files.
  Stored, zlib and LZ4 blocks decode in nxb. Oodle blocks and shader groups decode with the game's own decoder in the Mac host.
  An encrypted container opens with the AES-256 key that main holds for the paks.
  The tests use synthetic containers and a fake decoder. No real IoStore game was run.
- `nxb build --platform ios` builds the iPhone app of a Vulkan or OpenGL game. The stage `Vulkan shaders` (or `GL shaders`) writes `<work>/shader/ios/vk` (or `gl`), and the IPA has it in `msl/vk` (or `msl/gl`). The NVN split and chain do not run. Unit tests only, no real game IPA and no device test.
- The JIT capture is ported. An iOS build of a game whose main imports `nn::jit` boots the game in the Mac host. It builds `jit/jit.img` with `nxb_rewrite::jit`, the port of `jit_capture.py`. The build no longer stops when `jit.img` is missing. `--platform mac` sets the JIT capture mode for such a game.

### Fixed

- The split reads the export chunks of IoStore containers of TOC version 4 and later. Before, it found none in these containers.
- A patch container `<name>_P.utoc` mounts after the game's containers, like `<name>_0_P.utoc`.
- The split skips the global shader cache of a pak only when the IoStore containers in its folder hold the cooked packages. This is the rule of the reference.
- A damaged IoStore TOC gives an error. Before, a TOC of 16 bytes made the split panic, and a directory index with a loop did not end.

### Known gaps

- The known gaps of 0.7.0 apply, with some exceptions. The exceptions are the IoStore shader libraries, the lean geometry kernels, the JIT capture and the iPhone app of a Vulkan or OpenGL game.

## 0.7.0

### Added

- Vulkan and OpenGL games build. The new crate `nxb-layer` translates their shaders with naga (SPIR-V) and the `glslang` crate (GLSL).
  The Mac shader stage writes `shader/vk/vk_shaders.{metallib,tsv}` or `shader/gl/gl_shaders.*` in the format of the host's `vk_shaders.py` and `gl_shaders.py`.
  The shader split and the pipeline archive are skipped for these games. The Mac app ships `msl/vk` or `msl/gl`.
  The stage also reads the `vk_capture` or `gl_capture` folder of the capture boot, so shaders the game makes at run time are in the library.
  On Hades, 74 of 74 shaders translate and compile.
- `nxb build` boots the game in the Mac host after the rewrite. The host runs headless with a time limit, and its output
  goes to `<work>/logs`. The boots are the NRO capture, and the heap check and the region check of a provisional
  profile. They are also the GLSLC capture, the Vulkan and GL captures and the Unreal decode. A step whose output is
  complete does not boot again.
- The split decodes Oodle and LZ5 streams with the game's own decoder in the Mac host. `nxb build` starts it when the profile names Oodle packs or legacy Unreal paks.
- The split reads Trinity packs, Frostbite superbundles, the NROs of the NRO capture, the outputs of the GLSLC capture and the decoded Unreal shader archives.
- The Unreal decode opens pak indexes encrypted with AES-256. The key comes from main. LZ4 shaders decode in nxb. Oodle shaders decode in one boot of the Mac host.
- `nxb-nro` finds NROs, reads NRR version 1 and `.nrolz` files, and writes `missing.tsv`.

### Fixed

- The shader split finds the shaders of NVN2 games that it missed.
  It reads the NVN2 shaders of agl `BAHS` files, the task and mesh shaders of `BNSH` programs, and nn::ndve `NDVE` files.
  An `NDSR` pack may hold data entries of 8 bytes between its shaders. The split steps over them.
  On one NVN2 title the split now finds 42,854 shaders, the same keys as the profile's map. Before, it found 35,732.
- The shader step reads each record through the split's own `shader_map.tsv`.
  Before, it took the record indices from the profile's map. When the two maps differed, a shader was built from another shader's record.
  A profile key that the split did not find fails with "the split did not find it" in `_b_build.json`.
- A gather with four offsets kept its coordinates in a scalar `float`. Metal rejected the shader when the coordinates had two or three components.
- A size query can ask for a component that the texture does not have, such as the depth of a 2D texture. Such a query
  failed with "size component out of range". It now returns 1. A size query on a 1D texture or a texture buffer returns
  the width for every component.
- The translator emits `ATOMG.CAS` of NVN2 shaders as a compare and swap. Before, the instruction was unknown.
  `ATOMG` and `RED` with `INC` or `DEC` run as a compare and swap loop with the wrap of the hardware.
  A memory descriptor in the uniform register of `LDG`, `STG`, `ATOMG` and `RED` is no longer added to the address.
- The Metal compiler takes up to 1,024 nested brackets (`-fbracket-depth=1024`). Before, a deep expression failed with "bracket nesting level exceeded maximum of 256".
- The split no longer reads the words of an NVN2 control section in a `BAHS` file as a program entry.
- A raw global access first checks the storage buffer it chose last. A loop over one buffer no longer searches all buffers on each access.
- HMMA chains of compute shaders keep the accumulator and A in the SIMD-group between calls (upstream `bd9f422d`).
  A that an `LDSM` read is loaded from shared memory where the `LDSM` read it. Upstream measured the Ocarina of Time movie network at 11.4 ms instead of 14.8 ms.
- An HMMA call outside every chain no longer overwrites the accumulator that a chain holds in slot 0 (upstream `13b432b4`, issue 1537). Upstream saw dotted rows in Ocarina of Time from it.
- An `LDSM` sits between two SIMD-group barriers (upstream `16776913`). Without them, an `LDSM` could read rows before other lanes stored them. Upstream saw dotted streaks in the Ocarina of Time movie networks and white blotches through the game's upscaler.
- `ATOMS.INC` and `ATOMS.DEC` run as a compare and swap loop (upstream `1a410e6e`). Before, they gave 0 and did not touch shared memory.
  `ATOMS.CAS` gives the old value. Only `CAST` and `CAST.SPIN` give 1 or 0.
- Five Ampere ALU instructions compute what the hardware computes (upstream `b97f0dc6`). Upstream found them by differential tests of single instructions.
  `IADD3` sets its first carry predicate for sum >= 2^32 and its second for sum >= 2 * 2^32. Before, a carry of 2 lost 2^32 in a 64-bit add.
  `PLOP3` computes both results before it writes the first.
  `POPC` and `FLO` take bit 63 as a bitwise not only in the register, uniform register and constant forms. In the immediate form it is the immediate's top bit.
  `LEA.HI.SX32` takes the sign extension of A as the high word.
  `LEA` with a negated B adds ~B with `.X` and ~B + 1 without it. The + 1 counts in the carry out.
- Half pairs read their operands as the hardware does (upstream `9dc81953`). A constant operand applies its swizzle. Before, `HMUL2 R6, R19.H0_H0, c[0x0][0x168].H0_H0` gave the high lane the other half of the constant.
  Swizzle value 1 is `.F32`, the 32-bit float in both lanes. `HSETP2` and `HSET2` with `.FTZ` compare a subnormal half as zero.
- `I2F` from a 32-bit integer to a 32-bit float and `F2F.F16.F32` apply `.RM`, `.RP` and `.RZ` (upstream `645d3029`). Before, both rounded to nearest.
  The 32-bit integer division of the compiler starts with `I2F.U32.RP`. Rounded to nearest, a value above 2^24 came out one ulp off in about half the cases.
- `MUFU.SIN` and `MUFU.COS` keep the fraction of a large number of turns (upstream `b5948342`). The lowering is sin or cos of (t - rint(t)) * 2pi.
  Before, t * 2pi lost the fraction, and Metal's fast sin and cos gave 0 past 2^20 turns. Upstream saw the SSAO of Donkey Kong Bananza lose its ambient occlusion in the lower right.
- The rewriter takes a compare as a jump table's bound only when a branch on its flags guards the table load (upstream `e49afb1e`).
  `b.hi` out of the dispatch gives N + 1 entries and `b.hs` gives N. `b.ls` and `b.lo` into the dispatch count the same way when the instruction before their target is a `b`, `br` or `ret`.
  A compare with no such branch only sets the flags, and the walk goes on to the check before it. With none the site is refused.
  Before, `cmp w18,#4; b.hi exit; cmp w18,#1; ldrsw ...` read 2 entries of a table of 5. `cmp #5; b.hs` read 6.
- The rewriter's walk for a jump table's base passes a `mov` of a constant that would put the table in page zero (upstream `9671a581`, issue 1532).
  Horizon never maps page zero, so no path of a working game carries that value to the table load. Any other write still ends the walk.
  Cuphead 1.3.7 `main+0x59dc90` holds the constant 1 in the base register of another loop (`mov w12,#1`). Before, its jump table was not found.
- The Mac app holds the `c1_full.tsv` and `cb_extent.tsv` of its own shader build, as the IPA does. Before, it held the tables of the game profile.
  Those tables name the stamp of another build, so the host ignored them. Each c1 then got a buffer of its own and whole uniform bindings were copied.
  `nxb build --platform mac` gives the host the same tables in `<work>/run/tables`. `nxb-macapp` takes them with `--guard-tables`.
- `TRANSLATOR_ID` is `msl-2.14`.

### Known gaps

- The iOS app build of Vulkan and OpenGL games.
- Standalone `nxb extract` and `nxb split` have no host. They still stop with exit code 4 for Oodle and LZ5 formats.
- The JIT capture is not ported. `nxb build --platform ios` stops for a game that imports `nn::jit` and has no `jit/jit.img`.
- Unreal Engine 5.6 IoStore shader libraries are not read. The Unreal decode stops with an error.
- No boot and no host decoder was tested with a real game. The tests use synthetic data.

## 0.6.6

### Changed

- The raw tier of the own front end also makes the iOS libraries of `nxb build`. Before, Apple's `metal` and `metallib` made all iOS libraries.
  When the raw tier rejects a shader, Apple's compiler makes the iOS library.
  The iOS library key gets the `frontend` field, so raw and Apple libraries do not share a store entry.
- No GPU test and no device test covers the iOS raw libraries.
  Of a sample of 1,000 shaders from two titles, 997 built and Apple's `air-validate` accepted all 997 for iOS. The 3 others were rejects.
- The run note of the shader step counts the iOS raw libraries and fallbacks.
- The docs describe the current code. Claims about features that do not exist are removed.
  The chain version V, the translator identity, the archive batches and the security gaps now match the code.

### Added

- `NXB_OWN_RAW_IOS=0` turns the raw tier off for the iOS libraries only. `NXB_OWN_RAW` and `NXB_OWN_FRONT` also apply to iOS.

## 0.6.5

### Changed

- The shader step needs less CPU time and memory.
  On the reference title the standalone `nxb shaders build` took 327 s and 2,222 s of CPU time with 0.6.4.
  The `air-bc` changes below bring it to 170 s and 1,115 s. All changes of 0.6.5 bring the CPU time to 879 s.
  Peak memory went from 1.5 GB to 1.2 GB.
- `air-bc` runs `mem2reg` in one pass over the definition blocks, with an undo log instead of a map for each block.
  It also uses an Fx hasher, a structural key for CSE and a cache for TBAA nodes.
  The writer finds constants and metadata through a hash index. Dead code removal uses a work list.
  The output stays byte-identical.
- Fewer shaders go to Apple's `metal`. On the reference title Apple makes 35 libraries. With 0.6.4 it made 1,079 of 23,601.
  On a second title 14,780 of 14,796 shader sources build in process and pass `air-validate`. Before, 10,276 did.
- The extract stage shows byte progress for a NUP and a dump, as it does for a package.
- On a virtual machine without the `vm.page` sysctls, the machine load reads memory from `host_statistics64`.

### Added

- The own front end compiles texture pools. A pool is an argument buffer with an `array<texture2d<float>, N>` or `array<sampler, N>` member.
- The own front end compiles the translator's helper `dm_pool_mark`, with one instantiation for each pool type.
  Its relaxed device atomics become `air.atomic.global.load.i32` and `air.atomic.global.or.u.i32`.
  Apple's IR wraps arrays and atomics in struct types. Thus pool libraries pass `air-validate`, but they are not byte-identical to Apple's libraries.
- The own front end compiles `reinterpret_cast` from pointer to pointer and from integer to pointer.
- The own front end accepts `mulhi`, `simd_shuffle`, `simd_any` and `simd_all`.
  It also accepts the `front_facing` stage-in field and the `thread_index_in_simdgroup` parameter.
  `calculate_clamped_lod` and `calculate_unclamped_lod` work on `texture2d_array` too.
  For these builtins the IR has the same intrinsics, attributes and metadata as the IR of Apple's front end.
  Apple's front end writes a `freeze` of the data operand of `simd_shuffle`. The own front end does the same, and `air-bc` writes `freeze`.
- `air_front::FORMAT` is 8.
- `airc rawcheck` writes the reason of a reject or a failed build (`error`) and the SHA-256 of each library (`lib_sha256`).

### Fixed

- A full shader build for iOS wrote no stamp to the iOS library. The framework step then rejected the output with "their stamp: none".
  The build now writes the game ID and profile digest to the Mac and the iOS library.
  A rebuild removes old iOS outputs. An interrupted or key-limited rebuild leaves no iOS stamp.
  The iOS packager takes the guard tables from the work folder of the build, not from the game profile. (#10)
- The raw path failed with "unknown %v1" for a function with code after its last `return`.
  `mem2reg` removed the variable but kept its loads and stores in the block that no path reaches.
  These blocks now lose their accesses to promoted variables, and their loads read `undef`.
  The other raw libraries stay byte-identical.
- A call of a user function got the attributes of `dfdx` and `dfdy` (`convergent nounwind willreturn`) when the shader also used one of them.
  The two attribute groups had the same number. The call has `convergent nobuiltin "no-builtins"`, as in Apple's IR.
  On the reference title 2 libraries changed for this reason.

## 0.6.4

### Changed

- The pipeline archive starts compiler runs by the load of the Mac. 3 runs always go when the memory budget holds them. More start while CPU and memory use stay below 90 %, up to one run for each core and what the memory budget holds.
  Before, 3 runs went while the shader step ran, and more only after it.
- The compiler runs of the archive have nice 10. The shader step keeps the cores that it needs.
- The default of `--threads` comes from the cores of the Mac, `round(P + 0.4 × E)`. Before, it was 10 on every Mac.
  An M2 Max still gets 10. An M1 gets 6, and an M4 Max with 12 P cores gets 14.
  `nxb shaders build --jobs` has the same default instead of a fixed 12.
- The archive starts at most as many compiler runs as the memory budget holds, at least one.
  Before, 3 runs always started. On a Mac with 8 GB the budget holds one run of about 2 GiB.
- The new option `--load-limit PERCENT` sets the limit for CPU and memory. The default is 90.
- The archive line of the summary says how many compiler runs went at once.
- `nxb-sched::Headroom` admits runs by load. `nxb-sys` reads the CPU ticks, the memory in use (as Activity Monitor's "Memory Used") and the memory pressure.

## 0.6.3

### Fixed

- `nxb build` stopped in the Mac shader step with "own front end: .../data/own-front: No such file or directory" in every release binary.
  The default verdicts folder is a path on the build machine, and the step read it as a verdict file.
- There can be no own-identical allow list for this front end and toolchain. Then the own front end stays on and only
  the raw path runs, as the README says. Before, a missing list turned off all own tiers, and Apple's front end made
  every library. A verdict file given with `--own-front <file>` must still exist.
- Measured on one title (16,268 shaders, cold store, M2 Max): the shader step took 5.2 minutes with the raw path and 10.3 minutes without it.
  The shader step and the pipeline archive together took 7.3 minutes instead of 11. The pipeline archive is 7 % larger.
  The game looked the same in a check by eye. This is not a GPU test.
- The vertex variants step their loops with `+= 1` instead of `++`. The own front end rejects `++` and `--`, so the raw path sent these shaders to Apple.
  `TRANSLATOR_ID` is `msl-2.3`, so the store translates the shaders again.
- The translator writes the helper functions with every callee before its callers and without prototypes. The own front end rejects prototypes.
  Prototypes stay only when the calls form a cycle.
- The own front end accepts `#pragma clang fp contract(off)` at file scope and at the start of a block. It writes no `llvm.fmuladd` where the pragma is in effect, as clang does.
  On 2 shaders with the pragma, the IR after `air-opt -O1` had the same counts of `fmuladd`, `fadd` and `fmul` as Apple's front end. `air_front::FORMAT` is 7.
- A scan of all 31,433 translated libraries of one title found 11,729 rejects by the own front end: 10,148 with `++`, 1,016 with prototypes and 867 with the pragma.
  63 rejects remain (`front_facing`, `point_coord`, a `threadgroup` value and `texture2d_ms`).

## 0.6.2

### Changed

- The rewrite step follows the engine `88c7e03f`. `nxb rewrite` no longer stops with "patch_nso.py of the engine differs from the version this rewriter was checked against".
  The pins have 13 files. `ue_ring.py` is new, and `patch_nso.py` and `nso_match.py` have new hashes.
- The finder `ue_ring` in `nxb rewrite`. A main module of Unreal Engine 4 with the ring of 3 copies for dynamic buffers gets 4 copies, as `dm/tools/ue_ring.py` does.
  The output is byte-identical to the script on 11 synthetic main modules (`crates/nxb-rewrite/tests/ring.rs`).
- The matcher reads the word `0xe7ffdefe` as `brk #0`, and the fingerprint still covers the word itself.
  It checks each rule like `nso_match.validate` and accepts a replacement branch that stays inside the matched function.
- `data/rewrite-rules` is made again from the engine `88c7e03f` (149 files). It has one new patch, two new game profiles and one changed `game.tsv`.
- The output is byte-identical to the script of the engine `88c7e03f` on 6 real modules (`main`, `rtld` and `sdk` of the base package and the update of one title).

### Fixed

- The extract stage of a package build reports the bytes written with `--progress json`. A launcher shows a bar with the time left. Before, it only showed that the stage was running.
- The extract stage is named after the versions it extracts, for example `extract v0 + v327680`, as the script names it. NX2Apple showed the bare name `extract` as "%@ extrahieren".
- `nxb_extract::Request` has a `progress` field with a byte counter (`nxb_extract::Counter`).

## 0.6.1

### Fixed

- `nxb build` reads the engine folder from `NXB_ENGINE` when `--engine` is not given. NX2Apple passes the engine this way. Before, the build stopped with "--engine <engine folder> is required".

## 0.6.0

### Changed (read this first)

- One Rust translator writes MSL directly (D20). The shader step calls `nxb_xlate::msl::translate` in the process for each key.
  Each library of the translation becomes `<key><suffix>.metal`, a `.metallib`, and a `.json` when it has a reflection.
  The translator fills the reflection. Nothing parses MSL text.
- The translation store key uses the translator identity (the chain version V, which covers the sources of `nxb-xlate`).
  Entries of the C# translator and `spirv-cross` are not used.
- A vertex shader waits for its pixel shaders and gets their varyings from the translator (`StageInputs`).
  It no longer reads `_b.metal` files.
- The `shaders done` event has the fields `xlate_hits` and `xlate_refused`. The fields `xlate_starts`, `xlate_restarts` and `xlate_fallbacks` are gone.
- The output is not compared byte for byte with another implementation. No game ran with it yet. Unit tests and Metal compile tests on built samples cover it.

### Removed

- The C# translator bridges: the `Translator` trait, the translator host, the process bridge and the Rust bridge in `nxb-tool`.
- The tools `spirv-cross` and `dotnet`. `nxb self-check` does not look for them.
- The options `--xlate`, `--xlate-host`, `--xlate-rust`, `--dotnet-root` and `--spirv-cross`, and the variables `NXB_XLATE_RUST` and `NXB_XLATE_HOST`.
- The command `nxb shaders recompile`. It depended on the MSL text passes.
- The SPIR-V generator: the crate `nxb-spvgen` and the module `nxb-xlate::codegen` (the shader definitions in `codegen::props` move to `nxb-xlate::props`). With it go the `.spv` and `res.json` outputs of the driver, the SPIR-V lowering of one vertex shader, the `<key>.iface.json` writer and the `xlate-diff` tool.
- The MSL text passes of `nxb-shader` (`msl`, `reflect`, `variants` and the side unit builder). The job writer, the chain version, the guards and the side library cut stay.

### Added

- Transform feedback in the MSL back end. A vertex job with `tf` gets the entry `main0_tf` in `_b`, and a geometry job gets it in `_bgv`. The `.json` has `entry_tf` and `tf_strides`. `Job.tf` holds the buffer layout of the job.
- `nxb build --platform mac` (the development build) and `nxb build --program N` for N more than 0. They no longer give exit code 4.
  `--platform mac` ends with the command that runs the game on the Mac. The pipeline prebuild, which starts the host, is not run.
  The other programs of a multi-program profile are built for `mac` and `mac-app`. The first program is in `programs.tsv` (`mac`) or in the app (`mac-app`).
- `nxb extract --program <title ID>` picks the Program NCA of one program of a multi-program application.
- The finder `ue_region` in `nxb rewrite`. A main module with `SwitchVirtualAddressSpaceSize` no longer gives exit code 4.
  The output is byte-identical to `dm/tools/ue_region.py` on 13 synthetic main modules (`crates/nxb-rewrite/tests/region.rs`).
- The census of the rewrite sites (`dm/tools/insn_census.py`) as `nxb_rewrite::census`. The survey report of `nxb build` and `--census` of `nxb profile guess` have it now.
  The output is identical to the script on 3 synthetic modules. The `--sites` file of the script is not ported.
- The source checks of `nxb build` read the files of `RomFS.img` (Unreal paks with IoStore tables, Frostbite, PKZ, GFPAK, Unreal 3, SPIR-V, GLSL, Trinity and the NRO imports),
  as `profile_guess.build_sources` does. The counts are identical to the script on a synthetic RomFS (`crates/nxb-build/tests/sources.rs`).
- The split reads zip members compressed with bzip2 or lzma. The decoders are `nxb-split::bzip2` (new) and `nxb-split::unity::lzma`.
- The split reads BND3 archives whose entry names are Shift JIS with double-byte characters. The decoder is `nxb-split::sjis` (new). Its table is made by `tools/gen_sjis_table.py`.
- The split reads the CRA archive family (`nxb-split::cra`, new). The file tables come from the NROs of the NRO folder, and each NRO is scanned like main. New `jobs::plan_with` takes the NROs. It was checked with a synthetic fixture made by `tools/gen_cra_fixture.py`.
- The extract reads a sparse base program together with its update NSP (`nxb-extract::sparse`, new). The base alone still stops with exit code 4. The reader follows the Atmosphere sparse storage and was checked with a synthetic fixture.

### Fixed

- The profile header follows the current engine `game.py`. It has the keys `fps_max` and `draw_barriers` now.
  The key `tex_bc_cpu` is gone. The headers of all profiles, the multi-program header and the app settings files are identical to the engine scripts again.

## 0.5.1

### Changed (read this first)

- **The Rust translator is off by default.** The entries of 0.4.0 and 0.5.0 said that it is on by default. That is not correct for this release.
  The Rust translator does not follow the current engine translator, for example its Maxwell denormal flush.
  Its output can thus differ from the output of the C# translator on the current engine.
  `--xlate-rust on` (for `nxb shaders build`) or `NXB_XLATE_RUST=1` (also for `nxb build`) turns it on.
  In the default mode, the translator host does the work, and the process bridge is the fallback. Both are C# programs, thus the .NET runtime is necessary.
  The Rust translator was byte-identical to the C# translator only on the engine version that it was ported from. Nobody compared it again with the current engine.
- **The chain value in each `_b.json` file is the computed value.** In 0.5.0, the vertex shader files had the constant `0ad559cdbb28`.
  The folder name had the computed value, and the two values were not equal. As a result, the pipeline archive found no base library.
  In a full Mac run with the 0.5.0 code, the archive step gave an error. The build packed the app without an archive.
  The computed value uses the engine files that `dmsh_chain.py` names.
- **`nxb rewrite` follows the current engine.** The script `patch_nso.py` changed in 551 lines after 0.5.0. This release ports the changes.
  The rules in `data/rewrite-rules` come from the current engine (147 rule files). The pins give the two hashes in the message.
  `nxb build` stops at the rewrite step when the engine files differ from the pinned files. It gives exit code 1 and the message. `nxb rewrite` gives exit code 4.
  The finder `ue_region` was not ported in this release.
- `nxb build` has more inputs, more options and fixed exit codes (the next section).

### Added

- Port of two changes of the MSL and the reflection step: the point size and the kinds of bindless handles.
- Rewrite step: the order of lock acquires (`ldaxr`), the Trinity barrier and `changed.tsv` as the sixth output. Also
  the observation gates at each instruction that can move. Also `BACK_MIN`, the recognizers of jump tables, the proof of
  tail calls and the finders `ue_cvar`, `ue_malloc`, `fps_target` and `snowdrop_pools`.
- The split reads NSO segments with ZBIC compression. The decoder is in `nxb-codec::zbic`.
- `nxb build`:
  - With `--progress json`, standard output has NDJSON events only.
  - The exit codes are 0, 1, 2, 3, 4, 6 and 130 (130 for SIGINT and SIGTERM).
  - The Mac host stage makes the font file. The shader stage reports `total` from its first progress event.
  - New inputs: NSZ, XCZ, XCI, merged packages (`--app`), `.nup` (`--nup`), dump folders (`--dump`) and DLC (`--aoc`).
  - New options: `--env-file`, `--motion`, `--seen-shaders`, `--allow-other-metal`, `--mac-sign`, `--romfs`, `--keep-extracted` and `--show-fps`.
  - The iOS options are connected to the iOS stages: `--team-id`, `--framework`, `--shell-framework`, `--prepare-xcode` and `--xcode-workspace`.
  - `--gpu` has a default: the GPU architecture of this Mac. `--gpu none` skips the pipeline archive.
    If the archive gives an error, the build writes a `[RED]` line and packs the app without an archive. The exit code is 0.
  - Provisional profiles. A game without a registered profile gets a survey and a provisional profile.
    The options are `--provisional`, `--survey-only`, `--no-heap-check` and `--profile-out`.
    A game that has a heap check, a region check or a shader capture gives exit code 4. The message names `--no-heap-check`.
- The command `nxb profile` with `guess`, `show`, `check` and `manifest`.

### Checked

All results are **measured**.

- Libraries and `_b.json` of a full Wonder run (C# translator, `NXB_OWN_FRONT=0`) against a Python build of the same current engine:
  0 of 41,883 libraries differ in a sample. 5 shaders are stubs that the Python run itself left.
- Rewrite: 111 of 111 modules are byte-identical to the current `patch_nso.py` (9 real modules of 3 titles, 4 synthetic main modules and 98 NRO modules).
- Profile files: 1,115 of 1,115 tables of 145 profiles are identical. The guess reports are identical in 11 of 11 cases.
  The survey reports and provisional profiles are identical in 6 of 6 cases. The checks of registered profiles are identical in 10 of 10 cases.
- The survey of the Switch 2 package, the profile, the rewrite (3 modules), the split (35,732 shaders) and the Mac host stage passed with `--no-heap-check`.
- A run that was stopped with SIGTERM after 4 s ended with exit code 130.
- The check script of the repository passes.

### Not checked

- **Nobody ran the shader step, the pipeline archive and the app stage on the Switch 2 package.** The checks above stop at the Mac host stage.
  Thus the shader step for a NUP package is not tested.
- The new inputs (XCI, XCZ, merged packages, dump folders and DLC) were checked on synthetic fixtures only. The NSZ block mode was not checked on real data.
- The iOS options and `nxb build --platform ios` were not run on a device. Each stage was checked with a real `xcodebuild`, but not in one run.
- `--mac-sign` was not run with a real identity.
- The complete `nxb build` was not run again after the fix of the chain value. A cold full run was not timed.
- The rewrite step was not checked again with the current script on TotK, BotW and the Smash main module (the images are not extracted).
  The finders `ue_cvar`, `ue_malloc`, `fps_target` and `snowdrop_pools` have no real positive sample.
- The exit-code-4 paths of the unified commands have no test.

### Not ported (open items)

- The Rust translator must follow the current engine translator before it can be the default again.
- The paths that go to the C# translator (geometry, tessellation, vertex shaders as compute, transform feedback, task and mesh shaders, `SharedStoreSmallIntCas`) stay open. Refer to the README.
- The census of the rewrite sites, and `--program N` for N more than 0.
- The heap check, the region check and the shader captures of the survey. They start the game.
- DLC shader content is not split. The shader step does not write cache entries at this time.

## 0.5.0

### Changed (read this first)

- **At this time, there is one program: `nxb`.** The release ZIP file holds `nxb`, the folder `rewrite-rules`, `LICENSE` and `THIRD_PARTY.md` and nothing else.
  The separate program names are gone: `nxb-extract`, `nxb-split`, `nxb-ios`, `nxb-macapp`, `nxb-ipa`, `nxb-pack`, `nxb-pso`, `nxb-archive`, `shaderbuild` and `airc`.
  There are no links and no other names. The program does not use its own file name to select a command.
  **This breaks a caller that runs a program by its old name.** Use the command instead. The command line after the command name is the same as before,
  and the exit codes are the same.

  | old program | new command |
  |---|---|
  | `nxb-extract` | `nxb extract` |
  | `nxb-split` | `nxb split` |
  | `nxb-ios` | `nxb ios` |
  | `nxb-macapp` | `nxb app` |
  | `nxb-ipa` | `nxb ipa` |
  | `nxb-pack` | `nxb sign` |
  | `nxb-pso` | `nxb pso` |
  | `nxb-archive` | `nxb archive` |
  | `shaderbuild` | `nxb shaders` |
  | `airc` | `nxb airc` |

- The usage text of `nxb shaders` and its error lines name `nxb shaders`. They do not name `shaderbuild` any more.
- Some error lines still start with an old program name, for example `nxb-extract:`, `nxb-split:`, `nxb-archive:`, `nxb-macapp:`, `nxb-ios:` and `airc:`.
  Only the text is old. The exit codes stay the same. A script must not read these prefixes.
- If you downloaded the ZIP file with a browser, run `xattr -dr com.apple.quarantine <folder>` once on the unpacked folder.
  A download with `gh release download` or `curl` has no quarantine flag.

### Added

- The command `nxb airc`. It is the own front end compiler (`emit`, `bc`, `check`, `build`, `rank`, `deny`, `repack`, `time`).
  The crate `airc` has a library entry point, `airc::main`. The layer rule lets `nxb-cli` use `airc` (ADR W23).
- The commands `nxb help` and `nxb <command> --help`. `nxb help` shows the commands in groups. `nxb version` shows the version.
- The commands `nxb prune` (the same as `nxb cache prune`), `nxb regressions` and `nxb self-check`.
  `nxb self-check` finds the external tools and shows their versions. It returns 1 if a required tool is missing.
- The release script checks the ZIP file. It holds `nxb`, the rules and the two text files, and it holds no link and no
  second program. `nxb` has a valid signature, and the checksum matches.

### Checked

- The test `stage_commands` of `nxb-cli` runs the program on small inputs. It checks the exit codes for a missing
  argument or a missing file of `extract`, `split`, `ios`, `archive`, `pso`, `ipa`, `app` and `sign`. It also checks the
  IPA writer on one text file, and `nxb airc emit` on one kernel.
- The check script of the repository (format, clippy, tests, documentation, layer and size rules) passes.

### Not checked

- Exit code 4 (unsupported input) of the unified commands was not run again with the new command names. The code is the same as before, but no test covers it.
- The new command names were not used with real game data. The earlier real-data results in this file and in the README are for the old program names.
- The exit codes are the same as before only by design and in the small tests above. No full comparison exists.

## 0.4.0

### Changed (read this first)

- **The raw container tier is now on for each Mac shader that the own front end accepts.** In 0.3.0 it was on only for shaders on an allow list.
  The tier makes the library itself and does not start an Apple tool. If the front end rejects a shader, the shader goes to Apple's compiler.
  The shader also goes to Apple's compiler when the library does not pass a check in the process.
  **The raw libraries are not byte-identical to Apple's libraries.** A GPU test was done for a part of the corpus only.
  It covered 3,625 of 23,752 candidates (about 15 %). In that test, 3,375 shaders gave the same output as Apple's library and 220 gave a different output.
  Nobody ran a GPU test for the other shaders, thus the rate of different output for them is not known.
  A smoke test of the GPU harness on 8 shaders gave 7 equal and 1 different (the largest error was 166 ulp). This is not a sample and gives no rate.
  To turn the tier off, set `NXB_OWN_RAW=0`. To turn off all own tiers, set `NXB_OWN_FRONT=0` or use `--own-front off`.
  `NXB_OWN_RAW=list` gives the old behavior (only the shaders of a raw allow list, which is not in this repository, thus the tier stays off unless you give a list).
  The cache key of a raw library has the field `own-raw@<front-end id>` for each shader. Entries from the 0.3.0 list mode are not reused.
- The exit code for an unsupported input is now 4 for `nxb extract`, `nxb-extract`, `nxb-split`, `nxb rewrite`, `nxb nro`, `nxb-ios` and `nxb build`. Exit code 3 means damaged data.
  The 0.3.0 text said that `nxb-ios` returned 3. The signer binary `nxb-pack` still returns 3 for an unsupported input.
- The translator host is the default when its binary is next to the translator (`--xlate-host off` turns it off).
  The Rust translator is on by default (`--xlate-rust off` or `NXB_XLATE_RUST=0` turns it off). **Version 0.5.1 reverses this: it is off by default.**
- Events have two new fields, `code` and `severity`. The old fields do not change, and `t` stays last.

### Added

- The code rewrite step in Rust (`nxb rewrite`, crates `nxb-a64` and `nxb-rewrite`). It has the command line of `patch_nso.py`. The extract stage of `nxb build` uses it.
  It reads NSO and NRO modules, including modules with ZBIC compression. The decoder `nxb-a64` follows Capstone 5 for the fields that the rewriter uses.
- The rewrite rules are data in `data/rewrite-rules` (117 rule files, `snapshot.tsv` and the licence notice of the engine that they come from).
  The release ZIP file has the folder `rewrite-rules` next to the binaries. `nxb rewrite` finds it there. `nxb rewrite-rules` makes the files from a snapshot.
- NRO collection in Rust (`nxb nro`, crate `nxb-nro`). It has the command line of `nro_collect.py`.
- Translator host as the default (`xlatehost` in `nxb-stages`). One host process does the work of all batches. The counters for starts, restarts and fallbacks are in the run report.
- Rust translator (crates `nxb-xlate`, `nxb-maxwell`, `nxb-spvgen`). It translates in the process, for Maxwell and for Ampere machine code (Switch 2).
  A key that it cannot do goes to the C# translator, and the reason is counted. The translator also writes `<key>.iface.json` (the `ShaderInterface`) next to `<key>.res.json`.
- `nxb-extract` and `nxb-split`: zstd dictionaries, many more readers (Unity bundles and serialized files, archive families with ranges, Needle, Sumo, Unreal Engine and more),
  and the options `--allow-damaged`, `--manifest` and `--aoc`. A format that is not ported stops with exit code 4 and a named message.
- iOS: games with more than one program and framework builds.
- Also for iOS: the button-icon font, the header of multi-program profiles, the own signer for the iOS executable and the reuse of the previous IPA.
  `nxb build --platform ios` runs the iOS flow with the usual events.
- `nxb cache export`, `import`, `prune` and `list`: the cache of a title as one export file with a checksum.
- Manifest-first order for `nxb build`: `--shader-manifest <file>` builds the listed shaders first. `--partial` builds only these shaders and writes `_b_partial.json`.
- The crate `nxb-profile` (the profile of a game as typed data with a TOML reader and writer).

### Checked

- Rewrite: byte-identical to `patch_nso.py` on 25 of 25 real modules (all five tables, `.patched.bin` and the fixups). The modules include one Switch 2 title,
  modules with ZBIC compression, modules with an NRO table and modules with frame step stubs. The 98 NRO modules of one title are also identical (98 of 98).
  With the rules from `data/rewrite-rules`, 120 of 130 earlier cases ran again and all were identical. 14 cases cannot run again, because their input files are deleted (their rules are unchanged).
- NRO collection: `nro.tsv` and 98 of 98 modules are byte-identical to `nro_collect.py` on one real image.
- Rust translator: SPIR-V and `res.json` are byte-identical to the C# translator for all keys of three titles,
  first-attempt jobs only (16,268 of 16,268, 19,592 of 19,592 and 28,669 of 28,669). They are also byte-identical for
  42,299 of 42,331 keys of one Switch 2 title (Ampere). Of the 32 other keys, 17 fail in the C# translator also and 15
  go to the C# path (`SharedStoreSmallIntCas`). The corpus has no job for task and mesh shaders.
- Translator host: 802 of 802 results equal to the process bridge.
- Extract and split: one real update image with a 17.6 GB archive gave all package files and tables as expected. Real zstd dictionaries: byte-identical to `zstd -D`.
  The readers for the other formats were checked on synthetic files.
- iOS: 142 of 142 profiles checked in the profile port. The framework flow, the multi-program flow and the IPA reuse were checked on synthetic fixtures
  (the framework IPA also with a real `xcodebuild` run: 47 of 47 entries equal, the executable, the framework binary and the font file equal in part).

### Only synthetic or only partly checked

- These have only synthetic files or fixtures: Unity readers, archive families without a local sample and layouts of
  very large text segments (100, 125.3 and 185.6 MB). Also three frame step builds, one build with registered cuts,
  framework builds and multi-program builds. The rules for real code of those builds are not tested.
- Switch 2 packages with an update and DLC. Ampere translation was checked on one title.
- `nxb build --platform ios` was not run end to end. The wiring is checked up to the first check of the inputs.
- `nxb-ios shell --build` was not run.
- `nxb cache` makes and reads export files. The shader step does not yet write cache entries for it.
- A full `nxb build` in one run with the new defaults was not timed.

### Measured and estimated

- Rewrite (release build, machine not quiet): 3.4 s for a 29 MB main module against 63 s for the script, and 8.9 s against 121 s for a larger one. Synthetic large modules: 1 to 3.5 s against 183 to 672 s.
- NRO collection: 3.5 s against 4.5 s. The archive table dominates both times, so there is no gain in speed.
- Translator host: 1.0 to 1.7 s against 6.3 to 8.4 s for 802 jobs (one start instead of 19). In a subset run of a shader step, the wall time was 20.2 s against 20.7 s, because the Metal compile dominates.
  The change of the .NET starts from 667 to about 1 in a full build is an **estimate**. Nobody measured it on a full build.
- Rust translator: in a subset run (160 keys, load average about 10) the wall time was 17 s against 16 s with the C# translator. The Metal compile dominates.
- Raw tier on all shaders: in a subset run (160 keys, 261 shaders), 363 library compiles gave 363 raw libraries with no
  fallback. All 699 output libraries load in Metal. The wall time was 6.5 s against 14.4 s with the tier off. This is
  not a benchmark. The gain on a full cold build is **not measured**.

### Limits

- Not ported in the Rust translator (the key goes to the C# translator): geometry, tessellation, transform feedback and
  vertex shaders as compute. Also the interlock function match, `SharedStoreSmallIntCas` and the task and mesh jobs. No
  corpus has the first four, thus they are not ported blind.
- Not ported: the CRA archive family, and each format that needs Oodle (these stop with exit code 4). Also not ported: zip members in bzip2 or lzma, and encrypted Unreal indexes.
- The rewrite port stops with exit code 4 when the engine files differ from the files that the rules come from. It needs the same engine version.
- `nxb split`, `nxb app`, `nxb ipa`, `nxb pso` and `nxb sign` print "not implemented yet". Use `nxb-split`, `nxb-macapp`, `nxb-ipa`, `nxb-pso` and `nxb-pack`.
- The own-identical allow list is not in this repository. The raw path does not use a list by default.
- Mac only for the build tools. The raw tier is not available for iOS.

## 0.3.0

### Added

- iOS stages in `nxb-build::ios` and a new binary `nxb-ios`. It does the work of the iOS build with the same command lines
  and environment: `nxb-ios ipa [<out.ipa> | --prepare-xcode]` and `nxb-ios shell --prepare-xcode | --build`.
  `xcodegen`, `xcodebuild`, `codesign` and the other Apple tools stay external. Exit code 3 means unsupported.
- Stage overlap in `nxb build`. The Mac host starts at the same time as the extract. The companion app, the icon and the settings file
  start when the extract and the host are done, beside the shader step. The stream of the pipeline archive gets more workers
  (one for each slot, if the memory is sufficient) when the shader step stops. The events are the same as in a run in series, except the times.
- Raw container tier `own-raw` in the shader step (Mac only). The own front end writes the bitcode and the library container itself
  for shaders on a second allow list. No Apple tool and no process is necessary for these shaders.
  `NXB_OWN_RAW=0` turns the tier off. `NXB_OWN_RAW=<file>` selects a different list.
- The front end has an optimizer for the raw path in `air-bc` (`mem2reg`, removal of dead code, block-local CSE) and the commands `airc raw`, `rawcmp` and `rawcheck`.
- The release ZIP file holds `nxb-ios` in addition to `nxb`, `nxb-extract`, `nxb-split` and `airc`.

### Checked

- iOS stages, each on real or synthetic inputs. The manifest, resource, embed and build-setting generators
  and the Xcode workspace writer: byte-identical. The shell project: all files equal, except the font file (equal in size only,
  because the font tool writes a time stamp). The IPA flow on one title: 75 of 75 entries equal in name, method, sizes, CRC and attributes.
  Two entries are equal only in part. In the executable, only `__LINKEDIT` differs (debug map paths and signature), and the bytes before it are identical.
  The font file is equal in size only. In this run each side used its own `xcodebuild`.
- Overlap: on one title, with extract, split and shaders reused, the event streams of the old and the new binary are identical (except the times).
  58,211 of 58,211 paths are present in both outputs. All files are byte-identical, except the two rebuilt Mach-O files (`LC_UUID` and debug map) and their two lines in `CodeResources`.
- Raw tier: the allow list has 3,365 shaders. Each one gave the same GPU output as Apple's library on 12 test vectors.
  The test covered 3,625 of 23,752 candidates (3,375 the same, 220 different, 29 not deterministic, 1 not built).
  The raw libraries are not byte-identical to Apple's libraries. They are different by design.
  On a sample of 40 shaders, the tier made 44 raw libraries with no fallback. The 61 other libraries were byte-identical to the reference.
  With the tier off, all 105 libraries were byte-identical to the reference.

### Measured and estimated

- Raw tier, measured on a small sample on a loaded machine: median compile CPU of 97.5 ms for each library. This is
  about 11 % less than the 109 ms without the tier. This is not the full corpus and not a full build. The estimate of 4
  to 6 minutes less on a cold build is **not** measured.
- Overlap, measured on one run with reused extract, split and shaders: 133.0 s against 136.2 s. The change is small, because the host and the app stages
  are the critical path there. The gain on a cold build is an **estimate** (the host build of 22 to 30 s and the app parts leave the critical path).
  Nobody timed a cold build with overlap.

### Limits

- `nxb build` still takes only the Mac target. `nxb build` refuses `--platform` for iOS. The iOS stages run through `nxb-ios` only.
- `nxb-ios` returns exit code 3 for games with more than one program and for framework builds.
- The default name of the shell app is `NxbShell`. An environment variable sets the name.
- Not run: `nxb-ios shell --build`, and an IPA with a pipeline archive. The IPA is always packed in full (no reuse of the previous IPA).
  The `codesign` of the host signs the executable. The own signer does not.
- The allow lists for the own front end and for the raw tier are not in this repository. Without a list, the tier is off.
  The raw list covers about 14 % of the corpus. The raw tier is not available for iOS (there is no GPU test for iOS libraries).
- After a change of the front end, make the raw list again and change the front-end id. If you do not, the cache keys stay the same.
- Not ported: code rewrite, button-icon font, header of multi-program profiles, zstd dictionaries.

## 0.2.0

### Added

- `nxb-extract` reads game cards (`.xci`), compressed packages (`.nsz`, `.xcz`) and dump folders (`--dump`).
  The zstd decoder streams the data and has an output limit. `--app <id>` selects one application in a merged package.
- Mac stages in `nxb build`: the Mac host (`make` and `clang`), the companion app, the app settings file and the app icon.

### Checked

- XCI, merged packages and dump folders: synthetic fixtures only. The output matches the expected files.
  No real sample was available.
- NSZ: one real file. The decoded NCA is as expected. The NCZ block mode was not checked on real data.
- App icon and companion app: byte-identical on one title.
- App settings file: 425 of 425 outputs are as expected for 142 profiles. One multi-program header is not ported.
- Mac host: the reuse key and the decoder inputs are byte-identical. The binary is not byte-identical.
  The binary differs on each run (`LC_UUID` and the debug map). The code part is identical.

### Limits

- `nxb build` end to end with the new stages was not run on a real title.
- Not ported: the button-icon font, the header of multi-program profiles, zstd dictionaries, code rewrite.

## 0.1.1

### Added

- Reads Switch 2 packages (`.nup`) without keys. Same output layout as for the other packages.
  Use `nxb extract --nup <game.nup>` or `nxb-extract` with the same arguments.
- Checked on one real package and on synthetic containers, including damaged ones.
- Not checked on real data: packages with base game, update and DLC, and the control data.

## 0.1.0 (first public release)

### Added

- Foundation and runtime crates: ids, hashes, errors, system calls, events, process runner, store, scheduler, parallel I/O.
- `shaderbuild`: the shader step in Rust (`build`, `recompile`, `guards`). On the reference title, 74,421 of 74,422 output files
  are byte-identical to the reference build.
- `nxb-extract` and `nxb-split`: NSP extract and shader split. Compared on three titles.
- `nxb-pack`, `nxb-macapp`, `nxb-ipa`: Mac app stage, ad-hoc signer, IPA writer. The signer matches `codesign` on the tested bundles.
- `nxb-pso`, `nxb-archive`: plan and merge of the pipeline archive.
- `nxb`: the orchestrator that runs the ported stages in one process graph.
- Own front end in layer F: `msl-lex`, `msl-parse`, `msl-sema`, `air-emit`, `air-bc`, `air-lib`, `air-front`, `airc`, `mslcheck`.
  It is on only for shaders on an allow list. A switch turns it off.
- Robustness tests for the NSP and NCA parsers and the zstd decoder.
- Release workflow that builds, signs (ad-hoc) and publishes the binaries for macOS on Apple silicon.

### Limits

- Mac only.
- Not ported: code rewrite, host app build, app binary build, app settings file and icon, XCI and NSZ input, geometry and mesh shaders.
- Verified on one reference title. The shader step for iOS was compared on a sample only.
- Stages that are not ported are not available in `nxb`.
