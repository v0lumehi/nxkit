# nxkit-host

`nxkit-host` is the main program of nxkit. It reads a run folder, puts the game's rewritten code into memory, answers the game's svc calls and runs the window. This page is the contract between the build stage (`nxb build`) and the host. The decisions are R18, R45 to R47c and R57 in [decisions.md](decisions.md#part-3-runtime-decisions).

## Command line

```text
nxkit-host [--fullscreen] <run folder>
nxkit-host probe <run folder>
nxkit-host home-preview <folder>
nxkit-host --save-sync-report[=<ms>] [<run folder>]
nxkit-host --save-sync-send [<run folder>]
```

The run folder is `Contents/Resources/nxkit/` of the app bundle. `probe` prints the measurements of R18 and starts no game. The app bundle starts `nxkit-host` with no arguments. Thus a launcher that opens the app asks for full screen with `NXKIT_FULLSCREEN=1` in the environment, the same as `--fullscreen`. `home-preview` draws the screens of the Home button (below) into PNG files in the folder, wide and compact. With these files, you can check the look without a game or a controller.
`--save-sync-report` and `--save-sync-send` are the cloud save entries for a launcher (Saves, below). Without a run folder they use the one of the bundle.

## The run folder

### game.json

A number is a JSON number or a string in decimal or with a `0x` prefix. Every path is relative to the run folder. The host stops with the key name when a required key is missing or has the wrong type. It has no defaults, because the title module answers every value (R2).

| key | meaning |
|---|---|
| `title_id` | The title ID as a hex string. |
| `name` | The name of the game. |
| `version` | The game version as a string, for example `1.6.0`. |
| `version_number` | The version as the number of the update. |
| `modules` | The modules, in load order. |
| `services` | The enabled services, by lowercase name: `fs`, `input`, `audio`, `video`, `system`, `offline`, `pacing`, `kernel`, `gpu`. `kernel` is required. |
| `graphics` | The graphics API: `nvn` or `vulkan`. The host installs the layer of that API. An app without the key renders with NVN. |
| `romfs` | The romfs folder. |
| `patches` | The patch data of the title module. It may be absent. The host does not apply it, because the build applied the patches (R2). |
| `main_thread` | `priority`, `core` and `stack_size` from the NPDM of the game. |
| `npdm` | The raw `main.npdm`. It may be absent. |
| `memory` | The memory profile of the game. See below. |
| `settings` | The run settings of the title module. See below. |
| `aoc` | The DLC packages. It may be absent, which means no DLC. See below. |
| `render_args` | `{ "size" }`: the program arguments that set the render size, with `{w}` and `{h}` (`RuntimeHooks::render_args`). It may be absent. The host fills it in from `NXKIT_RENDER_SIZE` and puts it after `args` (R71). |
| `limits` | The frame limit rules of the family and the title module (`RuntimeHooks::limits`). It may be absent, which means no rule. See below. |
| `dylib` | The library with the module segments, `nxgame.dylib`. |
| `page_size` | The page size of the build, 16384. The host stops if it differs from its own. |
| `nvn_functions` | The NVN functions that the game imports. The GPU backend reads it. The loader ignores it. |

### Modules

| key | meaning |
|---|---|
| `name` | `rtld`, `main`, `subsdk0` and so on, and `sdk`. The NROs of the RomFS follow as `nro0`, `nro1` and so on (R76). |
| `base` | The preferred guest address of offset 0. It is a multiple of 0x4000. dyld may slide the library, and the host moves the guest below `1 << 39`, so the real address can differ (R47a, R56). |
| `size` | The offset after the last byte of the highest segment, counted from `base`. A far layout has a patch segment below `base` that `size` does not count. |
| `low` | The offset of the first byte of the lowest segment. It is 0 or negative. |
| `span` | The memory the module maps, `size - low`. The host reserves `[base + low, base + low + span)` for the module, and it stops if `low` and `span` do not fit the segments. |
| `text`, `rodata`, `data` | `{ "offset", "size" }` relative to `base`. The offset of `data` is a multiple of 0x4000. |
| `bss_size` | The size of the bss. It starts at the end of `data`. |
| `image` | The rewritten flat image. Byte 0 belongs to `base`. The loader reads it for the data segments and the relocations. |
| `imports` | A JSON list of `{ "name", "slot", "addend", "weak" }`, one entry for each relocation of an undefined symbol in the image, in the order of the relocation tables. `slot` is the offset from `base` of an 8-byte slot in a writable segment. The host stores the address of the name plus `addend`. `addend` is 0 for a `JUMP_SLOT`. `weak` is `true` for a weak undefined symbol. The host stops if the image has another number of undefined relocations than the list has entries. |
| `exports` | A JSON list of `{ "name", "slot" }`. `slot` is the offset of the symbol. Only global and weak symbols that the module defines and that are not hidden are listed. |
| `entry` | Exactly one module has it, and that module is the main module. The host does not start there. The offset 0 of a module is its header (R57). |
| `key_page` | The offset of the key page. The page is 0x4000 bytes (`KEY_PAGE_OFF` of the rewriter). |
| `gates` | The gate list of the rewriter for this module (`<name>.gates.tsv`). |
| `segments` | The segments of the library for this module, lowest offset first. Each has `name`, `offset` (negative for the patch of a far layout), `size` (a multiple of 0x4000), `file_offset` and `file_size` (the bytes in `image`) and `prot` (`r-x` or `rw-`). |
| `patch` | `{ "offset", "size" }` of the patch area of the rewriter. It lies in the `__NX_<NAME>_PATCH` segment. |
| `build_id` | The build ID of the module as 64 hex digits. The host reads it and keeps it. |
| `fixups` | The path of `<name>.fixups.tsv`. It holds header comments of the rewriter. The host does not read the file, and it is not a relocation table. |
| `nro` | Only an NRO module has it: the SHA-256 of the NRO file as 64 hex digits. `nn::ro::LoadModule` finds the module by the hash of the image that the game gives (R76). |
| `nro_path` | The path of the NRO file in the RomFS, for the log. |

The relocations are not in `game.json`. The host reads `RELATIVE`, `RELR`, `ABS64`, `GLOB_DAT` and `JUMP_SLOT` from the dynamic section of the `image` file (through MOD0) and applies them at the real base. The build lists only what the image cannot say, the undefined symbols, in `imports`. A relocation of a symbol that the module defines binds to a service first. If no service has it, it binds to the export of the first module that has the name. Else it binds to the module itself.

### nxgame.dylib

The Mach-O library of all modules. Each module has three segments: `__NX_<NAME>_TEXT` (r-x) at `base`, `__NX_<NAME>_DATA` (rw-) at `base + data.offset`, and `__NX_<NAME>_PATCH` (r-x) for the patch area. In a near layout the patch segment lies behind the data. In a far layout it lies below `base`. `<NAME>` is the module name in upper case. The library has a header segment (`__TEXT`, one page) below the first module segment and an `__LINKEDIT` of one page behind the highest. It has no symbols and no rebase information, so dyld only maps it and slides it. The header page lies below the start of the first module and is never part of the guest range. The host starts its own regions behind `__LINKEDIT` and reserves the rest of the range behind it. The pages inside the module range that no segment covers are mapped by the host read and write. In a near layout this includes the zero bytes between the key page and the patch area, which the rewriter aligns to 64K.

### The gate list

One row for each rewritten site, with four tab-separated columns: the return address, the kind, the argument and the original instruction word. The return address is hex with an optional `-` and an optional `0x`, relative to the real base of the module. The kind is `svc` (the argument is the svc number), `cntpct` or `cntvct` (the argument is the target register), `obs` or `spin`. Lines that start with `#` are comments.

### settings

The title module and its family module answer the settings through their `nxtitle` hooks. The build writes them here. The host types the keys that name a mechanism of the core and gives them to the part that uses them (see Seams). It does not use them itself.

Required keys: `args` (the program arguments of the game, split at white space, after `game` in `argv`), `env`, `launch_param`, `display_versions` (a list of `{ "build_id", "version" }`), `core_preempt`, `present_display`, `fps_target` (`NXKIT_FPS_TARGET` wins where the title offers the rate, see launcher.json), `fps_max`, `fps_hold`, `present_snap`, `pso_mtl4`, `enc_thread`, `screen_aspect`, `pad_layout`, `op_mode` (`NXKIT_OP_MODE` wins, see launcher.json), `perf_boost`, `tex_flush_upload`, `tex_dirty_upload`, `tex_dyn_slots`, `render_cond`, `vertex_stream_null_bind`, `vconv_range`, `draw_barriers_game`, `shader_key_skip` (`{ "offset", "length" }`) and `upscaler_keys`.

Optional keys:

- `shared_font`.
- `nvn_api` (`{ "major", "minor" }`).
- `optional_imports`: a list of import names that can stay 0, because the game checks them before it calls them.
- `shared_font_decode`: a flag, false when absent.
- `set_refresh`: a refresh rate in Hz that the display is switched to for the run, 0 when absent. `NXKIT_SET_REFRESH` wins.
- `fps_free`: a flag, false when absent. It means that the game accepts any frame rate (see `docs/pacing.md`).
- `render_size`: the height of the render size when `NXKIT_RENDER_SIZE` is not set. It is 0 when absent, which means the game's own size.
- `spatial_audio`: a flag, false when absent. It is the default of `NXKIT_SPATIAL_AUDIO`, which wins (see launcher.json).
- `sf_services`: a list of service names that the system service answers with zeroed output.
- `temporal_upscale` (below).

Any other import that nothing provides stops the load.

`temporal_upscale` names the draws that the encoder replaces by MetalFX temporal upscaling (R72, docs/nxkit-gpu.md, "Temporal upscale"). The host reads it in `tupscale.rs` and passes it in `GpuSettings::temporal_upscale`. `NXKIT_TEMPORAL_UPSCALE=0` turns it off. A program is named by the 16 hex digit key of its fragment shader, a texture by its fragment texture slot. A key that starts with `_` is a note. Every key is required except `passthrough`, which is an empty list when absent.

```json
"temporal_upscale": {
  "upscale": { "fragment": "<key>", "color_slot": 0 },
  "source": { "fragment": "<key>", "depth_slot": 3, "velocity_slot": 0,
              "view": { "stage": "fragment", "slot": 0 } },
  "passthrough": [ { "fragment": "<key>", "slot": 2 } ],
  "view": { "clip_to_prev_clip": 1760, "jitter": 1824, "view_size": 1888 },
  "velocity": { "scale": [4.008, 4.008], "bias": [-2.00397, -2.00397], "y_up": true, "zero_means_camera": true },
  "depth_reversed": true
}
```

- `upscale`: the game's upscale draw and the slot of the jittered picture it reads. The scaler's output replaces what the draw writes into colour attachment 0 of its pass.
- `source`: the draw whose bindings give the depth, the velocity and the view uniform buffer (`stage` is `vertex` or `fragment`). The encoder uses the last such draw before the upscale draw.
- `passthrough`: draws that the encoder replaces by a copy of the texture at `slot` into colour attachment 0 of their pass.
- `view`: the byte offsets of three values in the view uniform buffer. They are the clip to previous clip matrix (16 floats by rows, for a row vector), the jitter of this frame in clip units (2 floats) and the view size in pixels (2 floats).
- `velocity`: a texel `raw` of the velocity texture is the velocity `raw * scale + bias` in clip units, this position minus the previous one. `y_up` says that its y points up. With `zero_means_camera`, a texel of 0 in both channels means that no velocity was written. Then the camera motion from the depth and the matrix stands in.
- `depth_reversed`: the depth is 1 at the near plane.

Any other key goes unread, in order, to the service that the title module addressed. The core has no name for it. An engine setting is one example.

### aoc

A list of `{ "index", "title_id", "version", "path" }`. `title_id` is a hex string and `path` is `aoc/<index>`. The host passes the list to the fs service as `Config.aoc`.

### limits

A list of rules, the family's first. A row is `{ "what", "build", "site", "kind", "copies" }`. `build` (32 hex digits) is there only for a row of one build. `site` is `{ "ptr_off", "field" }` for a place in the main module of that build. For an offset that the rewriter writes into the fixups of the main module as `# <found>\t<offset>` (`UE_CVAR:t.MaxFPS`), it is `{ "found", "add" }`. `kind` is `{ "id" }`, one of `fps_f32`, `vsyncs_i32`, `ms_f32`, `fps_i32`, `ticks_u32` (with `scale`), `secs_f32`, `mode_u32`, `fps_f64`, `interval_minus_one_u32` and `pin_u32` (with `from` and `to`). A reflected class is `{ "reflected": { "class", "int_field", "float_field", "record_size", "fields_at", "field_stride", "field_offset_at", "instance_type_at" } }`. The host reads the offsets of the `found` keys from the fixups and passes the rules with `fps_target` to the pacing service as `LimitsConfig` (R30b). It knows no engine in them.

### Other files

`romfs/`, `shaders/` and `pipelines/` (the pipeline archive shards and `index.nxpi`, or the single `pipelines.mtl4archive` of an older build) are read by the services and the GPU backend, not by the loader.

### font/

The stand-ins for the console's six shared fonts, one file for each type: `standard.ttf` (0), `chinese_simplified.ttf` (1), `chinese_simplified_ext.ttf` (2), `chinese_traditional.ttf` (3), `korean.ttf` (4) and `nintendo_ext.ttf` (5, the button icons). `nxb build` makes them with `nxb-font` from the macOS system fonts, and `nxb fonts <app>` makes them for an app of an older build. The system service loads a type when the game first asks for it. A type without its file uses `standard.ttf`. Without `standard.ttf`, the host uses macOS's Arial Unicode as it is. The font engine of some games cannot load that font. Without `nintendo_ext.ttf` the game draws its button icons as "?". The setting `shared_font` names one font for types 0 to 4.

### launcher.json

The launch options of the host, for a launcher such as NX2Apple. The host does not read the file. The table is `nxkit_abi::launch::OPTIONS`, the one definition that the build writes and the host reads. The file has the schema 1 of the old engine's `dm/launcher.json`: `{"schema": 1, "game": "<title id>", "settings": [...]}`. Each row has these fields:

- `env`: the variable.
- `kind`: `choice` with `options` as `[value, label]` pairs, `toggle` with `on` and `off`, or `range` with `min`, `max` and `step`.
- `label` and `note` in English.
- `default`.
- `section`: `Game`, `Controls` or `Performance`.
- `level`: `basic` for a row that the launcher shows first.
- `needs` (`<env>=<value>`): for a sub-setting that the launcher shows only while that row has that value.

A launcher can show its own text for the keys `launch.set.<env>`, `launch.set.<env>.note` and `launch.opt.<env>.<value>`.

The file may have one more key, the object `build`: `{"profile": "title" | "generic", "engine": "<engine family id>" | null, "graphics": "nvn" | "vulkan" | "opengl" | null, "nxkit_version": "<version of the nxb that built the app>", "evidence": ["<short marker>", ...]}`. `nxkit_version` is written for both profiles. A build with a title module writes `"profile": "title"` with its engine family and graphics API, and no evidence. The generic path (a game with no title module) writes `"profile": "generic"`, the engine family that the markers settled (`null` when none did), the graphics API found in the modules and the short names of the markers that hit. A launcher can show it, and a launcher without the key treats the app as built with a title module. `game.json` of such a build has `generic` and `engine` too, and the host prints a line at its start.

| variable | kind | values | default |
|---|---|---|---|
| `NXKIT_OP_MODE` | choice | `docked`, `handheld` | the mode of the title module: `handheld` for a touch screen game, else `docked` |
| `NXKIT_FPS_TARGET` | choice | `30`, `60`, `120` up to `fps_max` of the title module, and its own `fps_target`. A title with `fps_target` 0 or with one rate gets no row. | the `fps_target` of the title module |
| `NXKIT_RENDER_SIZE` | choice | `0` (the game's own size), `720`, `1080`, `1440`, `2160` (16:9). Only a title whose family or module names `render_args` gets the row (R71). | `render_size` of the title module, `0` when it sets none |
| `NXKIT_FULLSCREEN` | toggle | `1`, `0` | `0` |
| `NXKIT_LANGUAGE` | choice | empty (the Mac's language) and the languages of `SupportedLanguageFlag` in the game's `control.nacp`, all 16 without a NACP. A game with one language gets no row. | empty |
| `NXKIT_PRESENT_UPSCALE` | choice | `off` (Standard), `metalfx` (MetalFX): how the present scales a picture that is smaller than the window (R70) | `metalfx` |
| `NXKIT_PAUSE_UNFOCUSED` | toggle | `1`, `0` | `0` |
| `NXKIT_RUMBLE` | toggle | `1`, `0` | `1` |
| `NXKIT_RUMBLE_GAIN` | range, needs `NXKIT_RUMBLE=1` | 0 to 3, step 0.1 | `1.0` |
| `NXKIT_RUMBLE_MIN` | range, needs `NXKIT_RUMBLE=1` | 0 to 0.9, step 0.05 | `0` |
| `NXKIT_HD_RUMBLE` | toggle, needs `NXKIT_RUMBLE=1` | `1`, `0` | `1` |
| `NXKIT_STICK_DEADZONE_L` | range | 0 to 50, step 1 (percent) | `0` |
| `NXKIT_STICK_DEADZONE_R` | range | 0 to 50, step 1 (percent) | `0` |
| `NXKIT_PAD_MERGE` | toggle | `1`, `0` | `0` |
| `NXKIT_PAD_PRESS_TO_JOIN` | toggle | `1`, `0` | `0` |
| `NXKIT_HOME_MENU` | toggle | `1`, `0` | `1` |
| `NXKIT_HOME_QUIT` | toggle | `1`, `0` | `1` |
| `NXKIT_METAL_HUD` | toggle | `1`, `0` | `0` |
| `NXKIT_GPU_CAPTURE` | not a launcher option | `1` (the host sets `MTL_CAPTURE_ENABLED=1`, so `gputrace` works) | off |
| `NXKIT_SPATIAL_AUDIO` | toggle | `1` (the game gets 5.1, played as spatial audio), `0` (stereo) | the `spatial_audio` of the title module, else `0` |
| `NXKIT_HEAD_TRACKING` | toggle, needs `NXKIT_SPATIAL_AUDIO=1` | `1`, `0` | `0` |

The launcher keeps the choice of the player for a row only when it is not the default. It keeps it as the string `launcher.<env>` in the preferences domain of the app, the bundle identifier. At the start the host reads these strings before it reads any setting (`sys/prefs.rs`, `hostenv::with_saved`). A choice that the row does not accept is ignored, and the environment wins over a choice. The log gets one line for each choice. `NXKIT_SAVED_CHOICES=0` ignores the choices. A run outside an app bundle has none. So a start from Finder or the Dock gets the choices too. A new option is one row in the table and its read in `hostenv.rs`. The test `every_value_of_a_launch_option_is_read` fails when the host does not read a value of the table.

Two more variables come from the launcher, but they are no rows of the table (R66). A launcher with its own button map editor sets them when it starts the app. They have the format of `DM_PAD_MAP` and `DM_KEYMAP` of the old engine, so a launcher passes the same text to both engines. Neither has a saved choice, so a start from Finder or the Dock has no map.

| variable | value | meaning |
|---|---|---|
| `NXKIT_PAD_MAP` | `<button>=<button>,…`, for example `A=B,B=A` | The button of a controller that sends the first button by default, by its position, sends the second one. `none` sends nothing. Buttons that are not named stay. |
| `NXKIT_KEYMAP` | `<function>=<key code>,…`, for example `A=40,B=38` | Puts a function on the key with that macOS virtual key code (`NSEvent.keyCode`, decimal, below 128), or on no key for `none`. The function leaves every key that held it, and the old function of the key leaves that key. |

The buttons are `A`, `B`, `X`, `Y`, `LS`, `RS`, `L`, `R`, `ZL`, `ZR`, `Plus`, `Minus`, `Left`, `Up`, `Right` and `Down`. A key map function is also a direction of a stick, `LUp`, `LDown`, `LLeft`, `LRight`, `RUp`, `RDown`, `RLeft` and `RRight`. The names are case-insensitive. A trailing comma is allowed. `Shake` is accepted so that a value of the old engine parses whole. nxkit has no shake, so a `Shake` entry of the key map changes nothing and a button mapped to `Shake` sends nothing.

A value is taken whole or not at all. A blank value is no value. If one entry is malformed, the log gets one line that names the bad entries, and the default stays. A key code of a key that nxkit does not read (the keypad, F13 and above, the ISO and JIS keys) puts the function on no key, with a line in the log.

The pad map changes the controllers only, not the keyboard. The host reads Home and the buttons of the Home menu before the pad map, so they keep the printed buttons. The key map changes the keys only. A mouse button or the wheel keeps its function.

### input.json

The keyboard and mouse layout of player 1 (R63) can be changed in `input.json`. The host reads `~/Library/Application Support/nxkit/input.json` first and `input.json` of the run folder second, each if it exists. A later value wins. Each file has a top-level section and an optional `titles` object with a section per title ID, which follows the top-level one. A file or key that does not parse gives a warning on stderr and is skipped.

```json
{
  "keyboard": true,
  "mouse": { "sensitivity": 1.0, "invert_y": false, "deadzone": 0.12, "capture": true },
  "bind": { "f": "rstick", "mouse4": "zr", "c": "none" },
  "titles": { "01007EF00011E000": { "mouse": { "sensitivity": 1.5 } } }
}
```

| key | meaning |
|---|---|
| `keyboard` | Keyboard and mouse for player 1. Default `true`. |
| `mouse.sensitivity` | Scales the mouse speed, 0.05 to 20. At 1 a motion of 1500 points per second is a full stick. |
| `mouse.invert_y` | Mouse up turns the camera down. |
| `mouse.deadzone` | The stick value of the smallest mouse motion, 0 to 0.9, to get past the dead zone of the game. Default 0.12. |
| `mouse.capture` | The window may hold the mouse. `false` turns the mouse off for the game. |
| `bind` | `key: action` pairs, applied in key order. A pair replaces the action of that key. `none` removes it. |

The layout is built in three steps. The default layout comes first. `NXKIT_KEYMAP` of the launcher changes it. The `bind` pairs of the input files change the result. So `bind` wins for every key that it names, and the key map wins for the other keys.

Keys: `a` to `z`, `0` to `9`, `f1` to `f12`, `space`, `enter`, `tab`, `backspace`, `delete`, `escape`, `up`, `down`, `left`, `right`, `shift`, `ctrl`, `alt` (both sides, or `lshift`, `rshift`, `lctrl`, `rctrl`, `lalt`, `ralt` for one side), `capslock`, `minus`, `equal`, `lbracket`, `rbracket`, `backslash`, `semicolon`, `quote`, `grave`, `comma`, `period`, `slash`, `mouse_left`, `mouse_right`, `mouse_middle`, `mouse4`, `mouse5`, `wheel`, `wheel_up`, `wheel_down`. Actions: `a`, `b`, `x`, `y`, `l`, `r`, `zl`, `zr`, `plus`, `minus`, `lstick`, `rstick` (the stick clicks), `dpad_up`, `dpad_down`, `dpad_left`, `dpad_right`, `ls_up`, `ls_down`, `ls_left`, `ls_right`, `rs_up`, `rs_down`, `rs_left`, `rs_right`, `walk` (half deflection of the left stick) and `none`.

The default layout:

| input | Switch |
|---|---|
| W A S D | left stick, full |
| Alt + W A S D | left stick, half (walk) |
| mouse motion | right stick (camera) |
| E, J | A |
| Shift, K | B |
| Space, U | X |
| left mouse button, I | Y |
| Q | L |
| R | R |
| right mouse button, Z | ZL |
| wheel (either way), F | ZR |
| Ctrl, C | left stick click |
| middle mouse button, G | right stick click |
| Tab, Return | Plus |
| M | Minus |
| 1 2 3 4 | D-pad up, right, down, left |
| arrows | D-pad |

## Saves

The save of a game is outside the app (R67). The committed save of user 1 is the folder `~/Library/Application Support/nxkit/<title id>/save`. The title ID has 16 hex digits in capitals, as the folders of the old engine. A launcher that keeps the save elsewhere sets `NXKIT_SAVE=<folder>`. That folder is the committed save, as `DM_SAVE` of the old engine. The host passes it to the fs service as `Config.save`. The layout of the folders next to it is the one of `dm/host/hle_fs.c`:

| folder | what it holds |
|---|---|
| `<save>` | the committed save of user 1 |
| `<save>.work`, `<save>.new` | the work folder of the running game and the next committed version (`nxkit-svc-fs`, `commit.rs`) |
| `<save>_device` | the device save, for a game that mounts it next to an account save |
| `<save>_user<n>` | the committed save of user `n`, 2 to 8, with its own `.work` and `.new` |
| `<save>.users` | the user registry |
| `<save>.sync`, `<save>.pull`, `<save>.sync-tmp`, `<save>-backups` | the state of the cloud saves, the journal of a pull, its staging folder and the backups |

The temporary storage is `~/Library/Application Support/nxkit/<title id>/temp`, and the cache storages are its siblings `temp_cache<index>`. It stays there when `NXKIT_SAVE` is set. Without a home folder both stay in the run folder, where an older build had them. The log says `nxkit-host: save <folder>` at every start.

### Users

A game sees up to eight local users (R68), as in `dm/host/hle_account.c` of the old engine. User 1 has the uid of the one user of older builds and the save `<save>`, so its save does not move. User `n` has the uid `{0x78626c0000000001 + n - 1, 0x53574e4154495645}` and the save `<save>_user<n>`, a save transaction of its own. A uid that is not a registered user has no save: `MountSaveData` answers "target not found". A mount name that holds the save of one user gives "path exists" for the save of another.

The registry is the file `<save>.users`, in the format of the old engine. It holds `nxnative-users-1 <mask>` and a newline. The mask is in hex with one bit per user (bit 0 is user 1, which is always there). A missing file means user 1 alone. A launcher lists the profiles from this file. A file that cannot be read stays as it is: user 1 plays and no user is added.

Cloud saves (below) hold the save of user 1 and the device save, as in the old engine.

The launcher chooses the user with `NXKIT_USER=<n>`, 1 to 8. That user is the preselected user that the game opens at its start. The host adds a user that is not in the registry before the game runs. The new mask goes to a file beside the registry, and the host syncs this file and renames it over the registry. So a launcher creates a profile by starting the game with a new number. `NXKIT_NICK` names user 1. The other users are `Player <n>`. The host has no window for the user selector of the game. `ShowUserSelector` picks the launch user, or the first registered user that the game did not exclude. `ShowUserCreator` adds nobody. `ListOpenUsers` lists the users with an open session, and `CloseUser` ends one.

### Cloud saves

The Mac app and the iPhone app of one game play on from the same save through a cloud folder (R69). The crate `nxkit-save-sync` is a port of `dm/host/save_sync.c` of the old engine, and it writes the same files. Thus an app of either engine on any device shares the save. It holds the save of user 1 and the device save. The saves of the other users stay on the Mac.

| variable | value | meaning |
|---|---|---|
| `NXKIT_SAVE_SYNC` | a folder, `icloud`, or `0` | The cloud saves folder, as `DM_SAVE_SYNC`. The file is `<folder>/<title id>/save.dmsync`, or `<folder>/save.dmsync` when the folder is named after the title ID. `icloud` is `~/Library/Mobile Documents/com~apple~CloudDocs/nxnative Saves`, the folder of the old engine. Unset or `0`: off. |
| `NXKIT_SAVE_SYNC_CHOICE` | `ask`, `cloud:<hash>`, `local:<hash>`, `local:none`, `offline` | The player's choice before the start, as `DM_SAVE_SYNC_CHOICE`. |

The file packs both folders with their guest names and the dates of their files. It also holds a hash over the paths, the guest names and the contents. `<save>.sync` holds the hash of the save last known to be the same here and in the cloud. At the first mount of the save of user 1 or of the device save, the host compares the three. It does this before the clone of the work folder. Only the cloud's save changed: it comes in. Only this one changed: it goes out. Both changed: without `NXKIT_SAVE_SYNC_CHOICE` the newer one wins. With a choice for the cloud save that is there now, the chosen save wins. With `ask`, or a choice made on another cloud save, neither replaces the other. The game plays with this Mac's save, and the host sends nothing. `offline` does not wait for the cloud. The host does not use a cloud file that does not come within 10 seconds. It also does not send this Mac's save until the next start compares the two saves. Before the host replaces a save, here or in the cloud, it keeps that save in `<save>-backups/<date> <side>`. The newest 10 of each side stay. A pull writes the journal `<save>.pull` first. When a pull fails or the app is killed in it, the next start puts this Mac's save back before anything else. When that is not possible, the host stops with a message and does not mount a save that is half one and half the other.

A commit wakes a sender thread. It waits until the game did not commit for 3 seconds. Then it clones the committed save while no commit can swap it (`nxkit_svc_fs::clone_committed`). It packs the save and stores the file in the cloud folder as a whole. The game never waits for it. A send replaces only what the start compared against. At the exit the host sends what is left, for half a second, and waits for a send that is running.

A launcher calls two entries of the app, with the environment it starts the game with:

- Before the start, `Contents/MacOS/nxkit-host --save-sync-report[=<ms>]` prints one line in the format of `save_sync_report`: `sync=<0|1> cloud=<1|0|-1> local=<hash|-> saved=<secs> files=<n> size=<bytes> chash=<hash|-> csaved=<secs> cfiles=<n> csize=<bytes> cdevice=<model|-> sametitle=<0|1> conflict=<0|1> pull=<0|1>`. `cloud` is 1 when the host read the cloud's file, and 0 when there is none or it is damaged. It is -1 when the file did not come within `<ms>` (10 seconds without it). With `conflict=1` the launcher shows both saves and starts the game with `NXKIT_SAVE_SYNC_CHOICE=local:<chash>` (`local:none` when `chash` is `-`) or `cloud:<chash>`. Without a conflict it passes `ask`, and with `cloud=-1` it passes `offline`. The exit code is 1 when the save of this Mac cannot be read.
- After the game ended, a crash included, `Contents/MacOS/nxkit-host --save-sync-send` sends what the game committed and did not send. The exit code is 0 when the save is in step with the cloud or sync is off.

### An old save in the app

An app of an older build kept the save in its run folder, `save/<title id>`. `nxb build` moves that folder into the new app, and it copies the save of an app of the old engine there too. At its start the host moves that save and its device save to the new place, once, with one line in the log (`saveplace.rs`). A folder on the same volume is renamed. On another volume it is copied with its attributes, and the old folder is removed after both copies are complete. An existing save is never replaced: when the new place holds a save, the old one stays in the app and the log says so. When a step fails, the old save stays where it was.

## Guest memory

One reservation holds all guest memory. It is the guest range of `nxkit_abi::guest`. The no-copy buffer of R3 covers the part behind the modules. In address order it holds:

1. The modules, at their real addresses. A far layout starts at the patch segment below `base`.
2. The thread blocks: 1024 blocks of 0x4000 bytes, one for each guest thread that runs at the same time. The kernel hands them out as the thread-local regions.
3. The shared memory area, 64 MiB, which backs the shared memory of the services.
4. The heap, aligned to 2 MiB.
5. The stack region, aligned to 2 MiB. The stack of the main thread is at its start, with a guard page at the low end.
6. The alias region, aligned to 2 MiB.

The fixups of the main module can name Unreal's FMallocBinned3 (`UE_MALLOC_VT`). Then the kernel keeps the end of the alias region as an arena for the engine heap of `nxkit-ue`. The arena is 40 % of the alias region in 32 MiB steps, or `NXKIT_UE_HEAP`. `GetInfo` leaves the arena out of the alias region, so the SDK never makes an address region over it. The kernel's map holds the arena as normal memory, so `MapMemory` takes the stacks of the threads that Unreal allocates with `FMemory`. The arena lies in the GPU buffer, so NVN memory pools that the engine allocates from its heap are GPU visible. FMallocBinned3 itself cannot run. It reserves 37 GiB of address space for its pools (74 of 512 MiB) inside the engine region, and the alias region is RAM (see "What the GPU buffer costs").

The reservation is mapped read and write, and the pages are not committed until they are touched. The GPU buffer is created before any page becomes `PROT_NONE`, because Metal refuses a no-copy buffer over such a page. The guard page of the main stack is set after that.

The GPU buffer covers the memory after the modules. It starts at the first thread block and ends with the alias region. The code of the modules is mapped from a file, and a residency set over file-mapped pages makes them unreadable (measured 2026-11-08). So the buffer holds no module page. The data and bss of the modules are not GPU visible. A guest address below the buffer gives an error that names the address and says that module memory is not GPU visible. The address map of the front end uses the host range of the buffer as its base. It is an open question whether a game puts an NVN memory pool into the data or bss of a module.

### What the GPU buffer costs

Measured on 2026-11-09 (32 GB Mac, probe programs, no game): when a no-copy `MTLBuffer` becomes resident, the GPU driver wires every page of it, touched or not. None of it counts in `phys_footprint`. A 4 GiB buffer raised the system's wired memory from 3194 to 7465 MiB while the footprint went from 68 to 69 MiB. An 8 GiB one dropped the free level of `memory_pressure` from 84% to 58%. The first command buffer wires it as well as `requestResidency` does. With the 12.5 GiB split of the first title (8 GiB heap, 4 GiB alias, 256 MiB stack region), the buffer is 12.33 GiB. Thus every run takes about 12.4 GiB of wired RAM besides its footprint, whatever the game uses. That is what pushes the rest of the process (the pipeline archives first) into the compressor on a 32 GB machine.

So the size of the regions is RAM, one to one. At the end of every run, the host prints how much of them the game used (`nxkit-host: region use`, and every report with `NXKIT_MEM_REPORT`). It prints the peak heap size, and the peak of `MapPhysicalMemory` and the highest address it reached in the alias region. It also prints how far `MapMemory` reached into the stack region. The line `nxkit-mem pools` (also at the end of every run) adds the NVN memory pools. It gives how many are live and how many were made and finalized. It also gives `pages`, the guest memory that the pools cover, with each pool rounded out to 16 KiB pages. `pages` is split into the heap, the alias region and the rest. That is how much of the range the GPU must really reach. The rest of the no-copy buffer is wired for nothing. The `nxkit-mem tex` lines (`texreport`, also at the end of a run) add the Metal textures of the texture store. They give the textures by class, guest bytes against Metal bytes, formats, idle age and scale. They also give the entries that share or overlap a guest range, and the largest textures. With these lines, you can compare the bytes of the textures with the pool memory above. `nxkit-gpu` takes the inventory in its idle scan every 60 frames, and only while `NXKIT_MEM_REPORT` is on (see `docs/diagnostics.md`). A title whose peaks are well below its regions can take a smaller `reserve` or `alias` in its title module (see "The memory profile"). `NXKIT_MEM_RESERVE` and `NXKIT_MEM_ALIAS` try a split without a new build. The title's numbers stay the default, because a region smaller than the game's peak makes its `SetHeapSize` or `MapPhysicalMemory` fail.

The driver keeps using the pages it wired. A host call that puts other pages under the buffer (`mmap` with `MAP_FIXED`, `mach_vm_remap` with overwrite) leaves the GPU on the old ones. A GPU copy after `MAP_FIXED` read the old page, and the CPU did not see a GPU fill. The old pages stayed wired until the buffer was freed (measured 2026-11-09). Thus the host pins the range of the buffer in the kernel (`nxkit_hos::pinned`, on unless `NXKIT_GUEST_KEEP=0`). In that range, `SetHeapSize` shrinks, and `UnmapMemory` and `UnmapPhysicalMemory` zero the pages in place and take their access. `MapMemory` copies instead of sharing pages (and copies back at `UnmapMemory`). `MapSharedMemory` still shares the pages of the service, because the service writes them. The GPU does not see such a view, and the kernel logs each one that lies in the buffer. `NXKIT_GUEST_WIRE=1` also wires the range with `mlock` at start. Thus macOS cannot compress guest pages while the driver lets go of them. It takes the whole range in RAM at once. It is off by default until a run shows that it helps.

The whole reservation ends at or below `1 << 39`, the end of the address space that the kernel models. The host regions start behind the highest module. When dyld mapped the library, they start behind the `__LINKEDIT` segment, which lies behind the last module.

### The memory profile

Every key is required. Numbers are JSON numbers or strings with a decimal or `0x` value.

| key | meaning |
|---|---|
| `reserve` | The total that the game gets, as the Horizon memory profile counts it. The heap is `reserve - alias - stack - 0x10000000`. The host derives it, and the build writes no `heap` key (checked on 2026-11-07). |
| `alias` | Size of the alias region. The host does not widen it. |
| `stack` | Size of the stack region. `MapMemory` takes its destination from it. |
| `app_pool` | The application memory pool. `SetHeapSize` and `MapPhysicalMemory` fail beyond it. `GetInfo` reports it as total memory. |
| `mem_used` | The profile baseline for used memory outside the heap. The host adds the declared BSS of far-layout startup modules. It uses this sum for `GetInfo` used-memory queries and application pool checks. |
| `sys_resource` | The system resource size of the NPDM. 0 means no virtual address memory. |
| `map_limit` | `true` makes `MapPhysicalMemory` fail past the application pool. |
| `stdalloc_cap` | The largest block that the standard allocator of the guest hands out. 0 means no cap. |
| `alloc_big_align` | Whether the allocator of the guest aligns big blocks to 2 MiB. |

`NXKIT_MEM_RESERVE` and `NXKIT_MEM_ALIAS` replace `reserve` and `alias` for one run (bytes, `0x` hex, or a number with `M` or `G`). The heap takes what is left, and the host prints the split it used. Every GiB that the heap or alias region loses is a GiB of wired RAM less (see "What the GPU buffer costs").

When the host starts the kernel (`sys::kernel_init`), it gives it these numbers and the region ranges. It also gives it the modules, the thread-local area, the shared memory area, the main stack and the main thread of the NPDM. `settings.core_preempt` turns the core rules of the kernel on.

## The loader

### Placement

1. The host reads every `image` file.
2. It calls `dlopen` on `nxgame.dylib` and reads the header and the load commands of the mapped image. It checks that every `__NX_<NAME>_*` segment has the offset, size and protection of `game.json` relative to the image.
3. dyld may slide the library. The host takes the slide, moves every module by it and reserves the rest of the guest range behind `__LINKEDIT` with an address hint. It maps read and write memory over the gaps between the segments. If the slid layout would end above `1 << 39`, the host skips this step and gives the reason in the log.
4. If dyld refuses the library, or if the range behind it is not free, the host closes the library. Then it prints the reason and maps the code itself. This is the file map. macOS arm64 does not run code in anonymous pages, even after `mprotect` to `r-x` (measured 2026-11-08). It runs code only from pages of a signed file. The host does these steps:
    1. It reads the load commands of `nxgame.dylib` and checks every `__NX_<NAME>_*` segment against `game.json` by offset, size and protection. The library must have an `LC_CODE_SIGNATURE`.
    2. It registers the signature once with `fcntl(F_ADDFILESIGS_RETURN)`.
    3. It reserves the whole range, read and write. It asks for the preferred address first if the range ends at or below `1 << 39`. Otherwise it asks for `0x70_0000_0000`, which is the only range that macOS gives below that limit. It takes the address only if the range ends at or below `1 << 39` and the slide is a multiple of 2 MiB.
    4. It moves every module by the slide, plans the layout again and prints `nxkit-host: the guest moved by <slide> to <base>`. If the system gives no such address, the host stops and names the range.
    5. It maps every `r-x` segment (the text and the patch area) from the library file with `MAP_FIXED` over the reservation, at the moved address. The bytes of the file are the file bytes of the segment. The rest of the segment stays read and write and zero.
    6. It copies each data segment from `image` with `file_offset` and `file_size`. The data stays read and write.

    The loader relocates for the moved bases, as for a slid library. All mappings exist before the GPU buffer is created, because a `MAP_FIXED` after that would detach the pages from the buffer. A missing or unsigned library is an error with a message. There is no other way to run the code.

Nothing writes into the code pages after the mapping. The loader refuses a relocation that targets a segment that is not writable.

A mismatch between the library and `game.json` is an error and never a reason to map the code in another way.

### Finishing

For each module:

1. The part of the bss that shares a page with file data is zeroed. The other bss pages come zeroed.
2. The key page is filled.
3. The relocations are applied. The NSO image holds module offsets in its pointers, so the host rewrites each pointer for the real base. It handles `R_AARCH64_RELATIVE`, `DT_RELR`, and `ABS64`, `GLOB_DAT` and `JUMP_SLOT` of defined symbols. A symbol that a service provides is taken from the service first (R14). An unknown relocation type is an error with its number. A relocation of an undefined symbol is left to the import list. The step is the same for the library and the copy, and it gives the same result when it runs again.
4. The import slots are filled. A name comes first from the functions of the enabled services (`nxkit_rt::entries()`), then from the exports of the modules. A name that nothing provides stops the host with the module and the name (R15), unless it is in `settings.optional_imports`. Then it gets 0 and a line on stderr.
5. The key page becomes read-only.

An NRO module (`nro` in `game.json`) gets steps 1, 2 and 5 only. Its code is placed and its gates are installed, but nothing binds it until the game loads it (see "NRO modules"). Its exports are not exports of the modules for step 3 and 4. An import of an ExeFS module that nothing else provides, but that an NRO module exports, gets 0 and is pending: the load of that NRO fills it.

The relocation pass also reads `DT_INIT` from the dynamic section. A module without `DT_INIT` has none. The offset must lie in an `r-x` segment. The host keeps the real address of each one in module order.

Then the host checks the thread-specific data, reads the gate lists with the real bases and installs the gate table.

### NRO modules

`nro.rs` binds an NRO module when the game calls `nn::ro::LoadModule` (R76). The `nro_load` seam takes the SHA-256 of the image bytes and finds the module with that `nro` hash. An unknown hash and a module that is loaded already fail the call with a line on stderr. Else the host copies the data from the image file again and zeroes the bss, so a module that was unloaded starts clean. It applies the relocations and fills the imports with the code of the loader (`bind.rs`). A name comes from the services, then from the exports of the ExeFS modules, then from the exports of the loaded NROs in load order. An import that nothing provides yet, but that another NRO module exports, is pending. Then the pending slots of the loaded modules that the new module exports are written, and the exports become visible to the symbol lookup. `nn::ro` runs `DT_INIT` on the calling thread. `UnloadModule` runs `DT_FINI` (seam `nro_fini`), and `nro_unload` gives each slot that the module filled another loaded provider or 0 and removes the exports. A failure of the binding stops the game (R15).

## Gates and threads

The rewritten code has two kinds of branch into the host. A rewritten `svc #n` branches to the svc gate. A rewritten `mrs tpidrro_el0` loads the thread-local region from a slot of the key page.

The key page has four 8-byte entries. Entry `i` is `8 * key` of a pthread key, so the rewritten code reads its value from the thread-specific data of the thread. The order is fixed: `K18`, `KTLS`, `KTLR`, `KGATE`.

| entry | value on a guest thread |
|---|---|
| `K18` | The saved value of `x18`. It starts as 0. |
| `KTLS` | The ELF thread-local block. The kernel makes it (`nxkit_kernel_thread_tls`). |
| `KTLR` | The Horizon thread-local region. The kernel makes it and its IPC buffer. |
| `KGATE` | The address of the gate stub of the thread. |

Each guest thread owns a slot `k` in a pool of 1024. The host takes a free slot with one atomic operation and holds no lock. Slot `k` is a 0x4000 byte block in the reservation, a gate stub and a gate stack of 1 MiB. The stub loads the top of the gate stack and saves the registers `x0` to `x30`. It calls the kernel's svc table with the number and `x0` to `x7`. Then it writes the results back and returns to the guest. The gate runs on its own stack, so a guest stack of a few KiB is enough.

The rewriter's observation gates (`obs` rows of the gate list) save the registers in the same frame. The argument of a row holds the id in its low 8 bits and a parameter of the handler above them (`nxkit_abi::obs`). The host calls the handler that the composition root registered for the id (`obswire.rs`, from the subsystem that owns it) with `x0` to `x28`. What the handler writes there takes effect when the gate returns, except for `x18`. An id without a handler passes and is logged once. `nxkit-ue` returns the handlers of its ids by itself (`nxkit_ue::wire::handlers`), and the host registers them without knowing the engine. These are the handlers now. The SDK's address regions (`REGION_ASK`, `REGION_GOT`, `REGION_FREE`) go to the kernel's region table. `UE_REGION` caps Unreal's engine region to what the kernel says the alias region has room for (the alias region behind the regions made so far, less 256 MiB for later regions, in 32 MiB steps). `UE_MALLOC` gives Unreal's allocator object the vtable of the engine heap of `nxkit-ue` (see "Guest memory"). `STDALLOC_INIT` has no handler yet.

A thread enters the guest through `nxkit_thread_enter` and leaves through ExitThread or by returning from its entry function. The main thread runs on a host thread named `guest-main`. It attaches to the kernel with the priority and the core of the NPDM and runs the boot sequence on the main stack (see Start of the game). The threads that the game creates run through `thread_entry` of `nxkit_kernel_init`.

### Big stack

A game can give a thread a small stack, and a service function that builds host paths needs more. A service crate lists such functions in `pub fn big_stack_exports()`. For these names the loader writes the address of a stub (`bigstack.rs`) into the import slot or the relocation. The stub switches a call from a guest stack to a host stack of 512 KiB that belongs to the thread, with a guard page. It keeps `x0` to `x8` and `d0` to `d7`, and switches back on return. A call from a host thread or from the host stack goes straight through. A listed function has at most eight integer and eight floating-point arguments and is not variadic. The pool has 512 stubs.

## The window

AppKit runs on the main thread. The host opens one window with a `CAMetalLayer` that has the pixels of the main display. Thus the game renders at the native resolution, for example 4K on a 4K display. The display link runs at the highest rate of the screen, 120 Hz where the screen has it. The game runs on its own threads. A window close, a lost application or ExitProcess sets a stop flag. The next display tick ends the loop. A watchdog ends the process after 5 seconds if the loop does not. `--fullscreen` or `NXKIT_FULLSCREEN=1` starts in full screen (`sys/fullscreen.rs`). A launcher can open the game from its own full-screen Space, and macOS leaves that Space while the game starts. The request waits until the application is active and the window is on the active Space. After a refused request, the host asks once more. A full-screen change by the player while the start waits ends the request. When the game ends, the full-screen Space closes and the launcher gets the front again.

The content view takes the key events, so AppKit plays no alert sound, and passes the mouse events to `sys/mouse.rs`. The window holds the mouse for the camera (R63): the cursor is hidden and does not move, and each motion goes to the input service. It takes the mouse when it becomes the key window while no controller is connected, and on a click, which does not reach the game. Escape, Cmd+Tab or any other loss of the key focus, and a controller that connects let go. The display tick follows the controllers.

### The Home button

A controller's Home button gets a menu and a quit prompt over the game, as the dm front end of NX2Apple has them (`home.rs`, `sys/homeui.rs`). They look like the console mode of NX2Apple (`sys/homeviews.rs`). They use the question card of the console mode with the tokens of NX2Apple's `design-tokens/tokens.json`, and Manrope from the binary. They also have a dim scrim, the cream capsule of the one primary action and the cream focus ring of the controller. A window narrower than 650 points gets the compact sizes.

- A short press of Home (let go within 0.5 s) opens the Home menu: Resume, Back to the launcher (only with `NXKIT_LAUNCHER_BUNDLE_ID`) and Quit. Up and down move the focus, A takes the focused row, B or Home resumes. Quit opens the quit prompt.
- Holding Home for 2 s opens the quit prompt. A ring at the top fills from 0.3 s on. The focus starts on Cancel. Left and right move it, A takes it, and B or Home closes the prompt. Quit stops the game as a window close does.
- A controller without Home counts `-` and `+` held together. A and B are the buttons by their printed labels. The host asks GameController for the Home button (`preferredSystemGestureState`). macOS 27 gives it to the app when the Home button setting for apps lets the app decide.
- While a screen is up, the game gets no controller, keyboard or mouse input. The host tells the game that it is out of focus, as under the console's HOME menu. It gets the input back once Home, A and B are up, so the B that closed a screen does not reach the game. A loss of the key focus closes whatever is shown.
- Back to the launcher pauses the game in the background. The host tells the game that it is in the background, and the window leaves full screen. The launcher gets the activation and the application hides. A game that keeps running in the background focus (most pause there, as on the console) keeps its sound. The game comes back when it is active again (the launcher activates it, the Dock, Command-Tab), when it is shown again, or on the distributed notification `org.nxkit.resume.<pid>`. It goes back to full screen if it was there. `org.nxkit.quit.<pid>` quits it. The host posts `org.nxkit.paused.<pid>` and `org.nxkit.resumed.<pid>`.
- `NXKIT_HOME_MENU=0` turns the menu off, and `NXKIT_HOME_QUIT=0` turns the hold off. `NXKIT_HOME_TEXT` gives the texts in the player's language, one per line. The order is that of the dm front end's `DM_HOME_QUIT_TEXT`: the hold, the prompt's title, its note, Quit, Cancel, Resume, Back to the launcher and the menu's title, then the OK and the title of the text input screen and the hints of its on-screen keyboard (type, delete, space, shift). A missing or empty line is the English one.

With the Home button on, the window's content view is a plain view that holds the game's view (its `CAMetalLayer`) and the screens above it. Under the Home screens the game's picture is blurred (`NSVisualEffectView` within the window) and dimmed.

### The software keyboard

A game that shows the console's keyboard (`nn::swkbd`, the `text_input` seam) waits while the host shows a text input screen over the game (`textinput.rs`, `sys/textinputui.rs`), in the look of the Home screens: the question card with the game's header and sub text, a field in the look of NX2Apple's player and rename sheets at the size of the console mode, a count of the characters, Cancel and OK. The lengths of the request count UTF-16 units, as on the console; OK stays quiet while the text is shorter than the game's minimum, and a longer text than its maximum is cut.

- The Mac keyboard always types. Return sends, Escape cancels, a click takes a capsule.
- While a controller is connected the card shows an on-screen keyboard (QWERTZ with the umlauts for a German system language, else QWERTY) and the controllers belong to the screen: the d-pad or the stick moves the focus (held, it repeats), A types the focused key, B deletes, Y types a space, L is shift, `+` goes to OK and sends from there, `-` cancels. Shift is on at the start of an empty field and goes off after a letter. A controller that connects or goes builds the card again with the text typed so far.
- The screen needs the overlay of the Home button (the content view above the game). Without it the keyboard stops the game with a message.
- `nxkit-host home-preview <folder>` draws the screen (empty, typed, the controller's focus, the on-screen keyboard) next to the Home screens.

### Over a launcher

With `NXKIT_OVERLAY=1` (NX2Apple's console mode) the game does not open a Space of its own (`sys/present.rs`). Its window is borderless, covers the screen of `NXKIT_SCREEN` and joins every Space, the launcher's full-screen Space too (`fullScreenAuxiliary`, floating level). Thus it opens over the launcher with no Space change. It stays transparent until the game's picture shows something, then fades in (0.3 s), asks for the front and posts `org.nxkit.shown.<pid>`. A game presents black pictures while it boots. While the host waits, each present of an NVN game copies an 8 by 5 grid of the picture into a small shared texture. It reads the texture when the GPU is done (`nxkit-gpu` `shown.rs`). Two texels brighter than nearly black end the wait. A Vulkan game shows with its first finished frame, and any game shows at the latest 45 s after its window opened. The application asks for the front only when it shows. If it were active with no window on the launcher's Space, macOS would take the player to the desktop. The start shows no loading window: the progress goes to the launcher as `org.nxkit.loading.<pid>` (`done` and `total`), which shows it on its own starting screen. When the game ends, the window fades out before the application quits, and the launcher is right under it.

Without it, the loading window is a small dark card in the same look (`sys/loading.rs`): the game's name, "Preparing pipelines: x of y" and a cream bar. Both windows have a black background, so nothing white shows before the first picture. The pointer over the game hides after `NXKIT_CURSOR_HIDE` seconds without movement (3) and shows again with the next movement (`sys/pointer.rs`).

## The frame path

`frames.rs` builds the frame path. `seams::frame_hooks` calls it with the run folder.

1. It makes the `GpuBackend` of `nxkit-gpu` over the guest memory. It gives it `GpuSettings` from `game.json` and the `NXKIT_*` snapshot, and the loading screen of the start (`GpuSettings::prewarm_screen`). The shader folder is `<run folder>/shaders`. It holds `<key>_b.metallib`, `<key>_b.json` and `.tsv` files, one set per shader, with the 16 hex digit shader key as the name. The pipeline archive is `<run folder>/pipelines/` (one archive file for each build batch and `index.nxpi`, opened when the first pipeline in it is asked for, 32 open at most). In an app of an older build, it is `<run folder>/pipelines.mtl4archive` (read whole into memory). The host uses the archive when it exists or when `pso_mtl4` is true (`frames.rs`). Refer to docs/shader-step.md, "The pipeline archive as shards". `enc_thread` false encodes on one thread, and true picks the thread count from the cores. The render scale is 2.0.
2. It installs the backend with `nxkit_rt::nvn::install`. The settings are `nvn_api`, `shader_key_skip` and the command settings (`Settings::commands`) with `vertex_stream_null_bind`.
3. It asks `choose_present_plan` for the plan of a 60 Hz game on a 120 Hz display. Then it makes the `Pacer` of `nxkit-metal` with the backend as its tick sink.
4. The returned hooks run on each display tick. They call `nxkit_svc_pacing::on_display_tick`, which signals the vsync event of the game. They read `nxkit_svc_pacing::hold`. A hold above zero sets the source of the `Pacer` to `Hold { ticks_per_frame: hold * ticks_per_vsync }`. Then they pass the tick to the `Pacer`.

At most two frames are in flight on the GPU. The backend presents at the target presentation time of the tick. The game renders at the native size of the display. No title asks for MetalFX.

## Start of the game

The main guest thread does the work of `rtld` and `nn::init::Start` (R57). The sequence was checked on 2026-11-08. The thread calls each guest function with `gate::enter` on the top of the main stack. The call returns when the function returns. Each step prints `>>> <name>` on stderr.

| Step | Call |
| --- | --- |
| 1 | `_init_libc0()` |
| 2 | `nnosInitialize(handle, 0)`. `handle` is the kernel handle of the main thread, which `attach_main_thread` returns. |
| 3 | `_init_libc1()` |
| 4 | `nninitInitializeSdkModule()` |
| 5 | `nn::os::SetHostArgc(argc)` and `nn::os::SetHostArgv(argv)`. `argv` is `{ "game", <the words of the args setting>..., NULL }` in host memory, which is never freed. |
| 6 | `nninitStartup()` |
| 7 | `_init_libc2()` |
| 8 | The `DT_INIT` function of each module, in module order. A module without one is skipped. The log line is `>>> DT_INIT <module> +<offset>`. |
| 9 | `nnMain()`. The line `nnMain returned` follows its end. |

The host finds the guest functions in the export lists of the modules. A missing symbol stops the host before the window opens. The message names the symbol (R15). When `nnMain` returns, the host stops.

## Startup order

`nxkit-host` is the composition root of the runtime (W26): it builds every part and connects them. Before any step it
takes the one snapshot of the `NXKIT_*` environment (`nxkit_abi::env`, W27) and parses it into the typed settings of
every crate (`hostenv::RunSettings`). It installs those that code with no context reads, and an error there stops the
run. It passes the rest to the steps below. After the placement it makes the objects of the frame path, the present
ring (`Screen`) and the refresh plan (`Refresh`), and passes them to the services, the GPU backend and the window.

1. Read `game.json`.
2. Place the modules and call `nxkit_abi::guest::set_range`.
3. Start the kernel with the regions, the memory profile and the main thread. It registers itself with `nxkit_abi::kernel`.
4. Register the IPC server and start the services that `game.json` names.
5. Finish the load: relocations, imports and gates. Then set the symbol lookup of the game.
6. Open the window and the display link.
7. Start the main guest thread, which runs the boot sequence above, and run the loop.

## The probe

`nxkit-host probe <run folder>` runs these measurements and prints each result:

1. Whether each fixed range is free in a fresh process, and whether the whole layout ends below `1 << 39`.
2. Whether `MAP_FIXED` and `mach_vm_allocate` with `VM_FLAGS_FIXED` get each range.
3. The cost of a copy of the size of each module into anonymous memory, which is the cost of the data segments.
4. Where dyld puts the segments of `nxgame.dylib`, and its slide.
5. Whether `newBufferWithBytesNoCopy` accepts the memory behind the modules. The probe makes this memory as the host makes it: read and write, below `1 << 39`, with the guard page set after the buffer.
6. How much wired memory the system has before and after step 5.

## Seams

`src/seams.rs` holds the places where the host calls another crate's API. Each is a function with one job. A seam that has no counterpart returns `HostError::Unwired` and stops the host at start (R15). A hook of a service crate that the host cannot answer yet stops the game with the name of the hook.

| function | job |
|---|---|
| `register_kernel` | Checks that `nxkit_kernel_init` registered the kernel with `nxkit_abi::kernel::set_kernel`. |
| `attach_main_thread` | Attaches the `guest-main` thread with the NPDM priority and core, which the kernel got at its start. |
| `big_stack_exports` | Collects the names of the big-stack entries of the enabled services from `nxkit_rt::entries()`. |
| `register_server` | Builds the IPC server from the `services()` of the enabled service crates and registers it with `set_server`. |
| `init_services` | Starts the kernel's OS facts and the enabled service crates with typed values of `game.json`. The fs service gets the romfs, the save and temp folders (Saves, above) and the DLC folder. The system service gets the console facts and the font facts. The input service gets the pad layout and `input.json`. The audio and video services get the host seams. The pacing service gets the step mode with the state page of the main module and the frame limits of `limits`. It sets
 the symbol lookup of every crate. |
| `focus_changed` | Tells the `system` and `input` services about the focus of the window. |
| `mouse` | Passes the motion, buttons and wheel of the held mouse to the input service. |
| `mouse_mode` | When the window holds the mouse: never when `input.json` turns it off, on a click while a controller is connected, else whenever the window is key. |
| `frame_hooks` | Gives the display link the hooks that encode and present a frame. It calls `frames::install` with the run folder, the settings and the `NXKIT_*` snapshot. |

### The symbol lookup

`guestsym.rs` holds the game's own symbols: every export of every ExeFS module, by Switch mangled name, with the address of the SDK's definition. It is never the take-over export. The loader fills it after the load. A name that no ExeFS module exports is then looked up in the loaded NRO modules, in load order. The kernel, fs, system, audio and video each have their own seam for it, and all of them read this table.

### The hooks of the system service

`wire.rs` holds the adapters. System events bind and signal through the kernel. The guest threads of the audio service and of the video service come from `nxkit_hos::GuestThread`. The system hook `text_input` shows the text input screen. `nro_load`, `nro_fini`, `nro_unload` and `nro_symbol` go to `nro.rs` (see "NRO modules"). `quit` asks the host to stop.

### The display tick

The hooks of the display link call `nxkit_svc_input::tick()` and `nxkit_svc_pacing::on_display_tick()` on each tick.
