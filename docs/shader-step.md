# Shader step

The shader step changes the GPU machine code of a game into Metal libraries. The command is `nxb shaders`. The code is in
`nxb-shader` (L1), `nxb-xlate` (L1), the build runtime crates (L2) and `nxb-stages` (L3).

## Rules

1. **Port rule.** A port gives the same files for the same inputs, and the output does not depend on the number of tasks.
   This applies to orchestration, guards and the store. The translator is the exception (refer to the section on the translator).
2. The tests compare the last output files (`.metallib`, `.json`, `.metal`, tables), not `.air` files.
   The `.air` bytes can differ when the libraries are byte-identical (measured on 300 of 300 libraries).
3. **Front-end rule.** The own front end changes bytes by design. It ships with a fallback to the Apple front end for each shader
   (refer to [frontend.md](frontend.md)). The own-identical tier has proof for each shader. **The raw tier has no proof for each shader since 0.4.0.**
   It is the one exception to the rule. It is on for all shaders, and only a part of the corpus has a GPU test (refer to the section on the raw tier).
4. A port and a front-end change are not in the same pull request.

## Interfaces

| interface | contract |
|---|---|
| input from the split | package files `<stage>_<group>.bin` (`BTCDBTCD` records) and the tables `shader_map.tsv`, `shader_facts.tsv`, `shader_pairs.tsv`, `pso_pairs.tsv` |
| translator | `nxb_xlate::msl::translate(&job, &code, &ctx)`, called in the process for each key. The job is the job JSON of the translator |
| output of the translator | the libraries of the key (`<key><suffix>.metal`), the reflection of the libraries that have one, the inputs of a pixel shader and the side library entries |
| output to the pack stage | `b-<V>/` folders, `inputs.tsv`, `_b_build.json`, `_b_cas.txt`, `c1_full.tsv`, `cb_extent.tsv`, the reuse keys |
| output to the archive stage | `pso_pairs.tsv` and the reflection fields `entry`, `entry_z`, `pull`, `vertex_inputs`, `raster.primitive_id`, `bindings` |
| progress | NDJSON events |

## Task graph

```mermaid
flowchart LR
  IN["package records and tables"] --> R["read record"] --> D["decode NVN"] --> K["cache key"]
  K -->|hit| H["restore from manifest"]
  K -->|miss| T["translate: nxb-xlate, MSL"]
  T --> FE{"front end for this shader"}
  FE -->|raw, all shaders| RW["raw path"] --> ML
  FE -->|own, permitted| OF["own front end"] --> BH["Apple back half"]
  FE -->|Apple, fallback| AF["metal -c -O1 with PCH"]
  BH & AF --> ML["metallib for each target"]
  T --> RF["reflection"]
  ML & RF & H --> S["side library cut"]
  S --> P["publish entry"] --> F["summary and build files"]
```

The step does not run the cache checks in series, then all translations, then two thread-pool passes.
The shader step streams: each shader goes to the next task when its inputs are ready. The only real dependencies are the
vertex shaders that wait for their pixel shaders (the `partners` of the translator context) and the summary at the end.

## Translator

The step translates each key with one Rust translator, `nxb_xlate::msl::translate` (refer to [translator.md](translator.md)). It runs in the process, behind `catch_unwind`.
It needs no .NET runtime and no external translator program. The output is MSL. The translator fills the `Reflection` of each library.

The step does this for each key:

1. It reads the code and the job. It calls the translator with this context:
   - the chain version V
   - the source (`<package>#<index>`)
   - the paired shader (`pc_paired`)
   - the answer-table flag
   - the dual-source and fetch-outputs-only flags (from `dual_want.tsv` and `bf_want.tsv` of the profile)
   - the partners
2. A vertex shader or a mesh shader waits for its pixel shaders. It gets their `StageInputs` (the user varyings) as the partners, in the order of the pairs table. A pixel shader that failed gives no inputs.
3. For each `Library`, it writes `<key><suffix>.metal`, compiles it and writes `<key><suffix>.metallib`. A library with a `Reflection` also gets `<key><suffix>.json`. The step writes `_b.json` last.
4. When the translation has a `Side`, the step compiles `_b` and cuts it into `_b` and `_bx` at the metallib level. The cut keeps the alpha test entries and the logic op entries in `_bx`.
5. The variant libraries `_bf`, `_bp` and `_bv` are optional. If one does not compile, the step skips it and removes its field from `_b.json`. The host and the archive plan rely on that: a `pull` field means that `_bp.metallib` exists, and both draw the vertex shader through it.
6. A geometry shader (`gs`) needs no `geometry_topology` in its job. The translator makes the kernels for all input topologies, so the step writes `_b`, `_bg0` to `_bg4` and `_bgv`, each with its own `.json`. A passthrough geometry shader also gives `_bl0`, `_bl1` and `_bl3`.
7. The job of an NVN2 task or mesh shader (`ts`, `ms`) has stage `cs`, the code without its 0x80 byte SPH, `mesh_stage`, `stage_memory`, `local` and `shared`. `mesh_stage` of a mesh shader has `verts` (control +0x5f, 3 when 0), `max_v`, `max_p` and the lists `vertex` and `primitive`. The point size is the first entry of `vertex`, written as `["psiz", 0]`. It has no answer-table members. A job whose shader has shared memory of its own, or whose stage memory is past Metal's limit, carries `refused` in `mesh_stage`.

The reasons of a failure are fixed reason strings (`translation failed`, `metal failed` and the reasons that the translator names).
A panic and a job that the step cannot read are `translation failed`. The step counts each reason. The run report and the `shaders done` event have the counters `xlate_hits` (translations from the store) and `xlate_refused` (an object of reasons and counts).
A key that the translator does not do is a `ShaderError` of that key. The build continues.

The translation store key has the translator identity, the job, the code, V, the source and the paired shader. It also has the answer-table flag, the dual-source and fetch-outputs-only flags and the partner varyings.
The translator identity is a hash of the label `nxb-xlate msl`, V, `nxb_xlate::msl::TRANSLATOR_ID` (now `msl-2.22`) and `NXB_TEST_XLATE_SALT`.
No Rust source goes into V. A change of the translator translates again only when someone increases `TRANSLATOR_ID` by hand. Without the increase, the store gives the old MSL. A failure is not stored.
A feature revision (`nxb_xlate::msl::revision`) translates again only the shaders whose code uses that feature.

The output is not byte-identical to the output of the former C# translator and `spirv-cross`. No game ran with it yet (D20). Unit tests and Metal compile tests on built samples cover it.

## Versions and keys

| identity | function | made from |
|---|---|---|
| V (chain version) | names the folder `b-<V>/` that the host loads. Each `_b.json` file has the same value | the host's shader chain files, and the options string `debug=True reduced=True` |
| TOOL_FP | the external tools that made a result | translator identity, `metal` identity, SDK version, deployment target, PCH convention, front-end id |
| BIN_ID | the `nxb` binary that ran | SHA-256 of the binary, rustc version, `Cargo.lock` digest, commit, flags |

The rules for these identities:

1. V comes from the host's shader chain files, not from the binary. No Rust source goes into V.
2. `TRANSLATOR_ID` in `nxb-xlate` is a string. Increase it by hand for each change of the translator output. For a change that alters only the shaders of one feature (`HMMA`), increase that feature's revision in `nxb_xlate::msl::revision` instead.
   The crate version is in no key. V of a build without the engine and the front-end id `air-front@0.10.0+f<FORMAT>` keep a fixed base, so a release keeps the store.
3. The build runtime crates (L2) and the nxkit runtime are not in V, and TOOL_FP does not contain BIN_ID. A new binary from the same sources keeps V and all cache keys.
4. The design compares BIN_ID with a lock file at start, and a mismatch is a `[RED]` build error. The code does not have this check at this time. The command `nxb self-check` only finds the external tools and shows their versions.
5. The reuse key of the build contains BIN_ID. After a runtime fix, the shader step runs one more time, with cache hits only.
6. The own front end does not change V. The compiler identity `dmsh_mtlcache 2` (the `chain_compiler` field of the reflection) stays.
   When the own front end is on, the library key `nxb.metallib.v2` gets a `frontend` field. Apple libraries and own libraries thus do not share a store entry.
7. Since 0.5.1, the value of V in each `_b.json` file is the computed V. In 0.5.0, the vertex shader files had the constant `0ad559cdbb28`.
   The folder name had the computed V. The two values were not equal. In a full Wonder run with the 0.5.0 code, the pipeline archive found no base library. The build packed the app without an archive.
   The calculation of V reads the shader chain files of the host.

## Execution model

- **CPU.** The default number of tokens is round(P + 0.4 x E). P is the number of performance cores and E the number of efficiency cores.
  `--jobs` of `nxb shaders build` and `--threads` of `nxb build` set another number. A thread task or a child process holds one token. The target is a use
  of 90 % or more of the PCE until the last 5 % of the tasks.
- **Priorities.** The step translates in key order. First come the keys that wait for no other shader, then the paired vertex shaders.
  A consumer order (the pair groups of the pipeline archive) and the keys of a manifest go to the front. An earlier batch has a higher priority.
  A finish task (compile and publish of one key) has a higher priority than each translate batch.
  The first `--jobs` batches have 16 keys (`--batch-first`). The other batches have 128 keys (`--batch`). Thus each token gets work at once.
- **Memory.** The budget is 0.5 x memory size minus 2 GiB, and at least 1 GiB. For 32 GB, this is 14 GiB.
  Each translate batch reserves 500 MB. Each finish task reserves 200 MB. A task starts only when tokens and memory are free.
- **Single-flight.** The library key prevents two compiles of one input in the process. There is no lock for this across processes.

## External tools

Each child process starts with an empty environment and gets only the variables below. `xcrun` finds each tool path and
each SDK path one time for each target. The step then calls the tools directly. This saves approximately 6 ms for each call (measured on one sample).

| tool | variables |
|---|---|
| `metal`, `metallib` | `SDKROOT` (from `xcrun -sdk macosx` or `-sdk iphoneos --show-sdk-path`), `PATH`, `TMPDIR`, `HOME` |

The step does not pass `DEVELOPER_DIR`, `TOOLCHAINS`, `MTL_*`, `METAL_*`, `CLANG_*`, `CCC_*`, `LLVM_*`, `CPATH`,
`C_INCLUDE_PATH` or the deployment-target variables. Without `SDKROOT`, a direct call of `metal` writes different bytes (measured).

Compile conventions:

- Mac: `-c -O1 -fmetal-math-mode=relaxed -fpreserve-invariance -fwrapv -fbracket-depth=1024`.
- iOS: `-c -O1 -mios-version-min=18.0 -fmetal-math-mode=relaxed -fpreserve-invariance -fwrapv -fbracket-depth=1024`.
- `-fmetal-math-mode=relaxed` keeps NaN and Inf (reassociation stays allowed). The shader code of the console relies on them. Examples are `0 x Inf` in `.FMZ` and the `isnan` guard of a texture coordinate. Fast math may fold both away.
- `-fwrapv` makes signed integer overflow wrap, as it does in the guest shaders. Without it the compiler writes `nsw` on signed arithmetic and may assume that it never overflows.
- `-fbracket-depth=1024` allows more nested brackets than the default of 256. A source within 256 compiles to the same bytes with it. The record string (`chain_metal`) does not name it.
- The source goes to stdin. There is one PCH for each convention and target.

**Recovery.** Each child is in its own process group. On SIGINT or SIGTERM, the step kills all groups (exit code 130).
A panic of the translator is caught and fails one key. For the other tools, a crash or a timeout is a failure of one shader.

## Result store

- **Format 1** is the content-addressed store of this workspace. Each stage output has a key from the stage version and
  the content hash of its inputs. The translation key `nxb.xlate.v2` contains V two times: in the translator identity and in the `chain` field.
  The library key `nxb.metallib.v2` does not contain V. It has the compile record, the compiler identity, the MSL and, with the own front end, the `frontend` field.
- **Manifest.** The store writes the manifest of an entry last. A restore reads it one time and examines the manifest checksum and all sizes.
  After an unclean stop, it examines all digests.
- **Quarantine.** An entry with a bad check goes to `quarantine/`. The store does not delete it. The step compiles that shader again.
- **Durability.** The store writes each file to a temporary name and renames it. It writes the manifest last. The shader step opens the store
  with `Durability::Relaxed`, which does no `fsync`. A dirty marker with a journal of digests in progress replaces `F_FULLFSYNC`.
- **Locks.** A shared lock on the store root for builds, and an exclusive lock for prune and migration.
- **Target keys.** Each key contains the SDK, the deployment target, the compiler target version, the compile convention and the front-end id.

## Raw container tier

The raw tier (`own-raw`) is the first tier of the own front end in `build`. It makes the Mac libraries.
For a shader, the step calls `air_front::build_raw` in the same process. This call does the front end,
the split of the entries, the optimizer, the bitcode writer and the library writer. It uses no Apple tool and starts no process.

**Since 0.4.0, the tier is on for each shader that the own front end accepts.** In 0.3.0, it was on only for shaders on an allow list.
The new default has a check in the process, but no GPU test for each shader.

- **Check in the process.** The library must parse as a metallib and write back to the same bytes. Each function must have a name and a bitcode wrapper with the magic `BC C0DE`.
  A reject by the front end, an internal error, a panic or a failed check sends the shader to the next tier. The next tiers are the own `own-identical`
  path and then Apple's `metal -c` with `metallib`.
- **What the check does not do.** It does not run the shader. A library can load in Metal and still give a different output than Apple's library.
- **Evidence.** An earlier GPU test used 12 test vectors for each shader. It covered 3,625 of the 23,752 candidates (about 15 %).
  3,375 gave the same output as Apple's library, 220 gave a different output, 29 were not deterministic and 1 was not built.
  So 220 of 3,625 (about 6 %) differed in that sample. The other shaders were not tested. The sample was not random, thus 6 % is not an estimate for the whole corpus.
  A smoke test of the harness on 8 shaders gave 7 equal and 1 different (the largest error was 166 ulp).
  The old allow list (3,365 entries, about 14 % of the corpus) has the shaders that matched in the test. It is not in this repository.
- **Switches.** `NXB_OWN_RAW=0` turns only the raw tier off. `NXB_OWN_RAW=list` uses only the shaders of the shipped allow list (old behavior).
  The tier is off when the file is missing. `NXB_OWN_RAW=<file>` uses another list. `NXB_OWN_FRONT=0` or `--own-front off` turns all own tiers off. The tier needs the own front end to be on.
  The run note of the step tells which mode is on and how many libraries came from the raw tier and from Apple.
- **Cache key.** A raw library has the key field `own-raw@` and the front-end id, for each shader. A raw library is thus never given to a run with the tier off.
  Entries that an older version made in the list mode are not used.
- **Output.** A raw library is not byte-identical to Apple's library, and it is larger (1.33 times on 40 samples, measured). This is by design.
  A change of the optimizer does not change `air_front::id()`. Thus change the id when you ship a front-end change.

Measured (subset of 160 keys, 261 shaders, cold store, load average 8 to 12, `nxb shaders build`): 363 library compiles gave 363 raw libraries, with no fallback, and Apple made 0.
All 699 output libraries load in Metal (1,092 functions, 0 failures). The wall time was 6.5 s with the tier and 14.4 s without it. This is not a benchmark.
A smaller measurement (40 shaders, 44 raw libraries, loaded machine) gave a median compile CPU time of 97.5 ms against 109 ms without the tier (about 11 % less).
A full cold build of one title (16,268 shaders, cold store, M2 Max, 0.6.3) took 5.2 minutes in the shader step with the raw path and 10.3 minutes without it.

## Errors

| class | scope | examples | effect |
|---|---|---|---|
| `ShaderError` | one shader | the translator refuses a key, `metal` error | a fixed reason string. The build continues. |
| `ToolError` | one task | crash, timeout, exit code not 0 | recovery, then `ShaderError` |
| `FrontEndReject` | one shader | construct not covered, back-half failure | fallback to the Apple front end, counted |
| `BuildError` | the build | lock mismatch, missing facts table, bad `DMSH_TARGETS` | `[RED]` text, exit code 1 |
| `EnvError` | the machine | `ENOSPC`, `EDQUOT`, `EMFILE`, `ENFILE`, `EIO`, `EROFS`, missing toolchain | abort |
| `Internal` | one task | a panic that `catch_unwind` catches | `internal error` for the shader, a `[RED]` note |

**Abort.** On `EnvError` or `BuildError`, the step kills all process groups. It does not write the stamp, the reuse key
or `_b_cas.txt`. It keeps the completed store entries, writes the `[RED]` lines and an `error` event, and stops with exit code 1.

**Circuit breaker.** `nxb-tool` has a circuit breaker (`CircuitBreaker`). It turns 8 equal failures in sequence into an `EnvError`.
Failures in more than 50 % of the first 200 tasks of a tool also become an `EnvError`.
The shader step does not use it.

## Determinism

- The output order does not come from the completion order or from a hash map. `_b_build.json` and the summary use a fixed key
  order. JSON goes through `nxb-pyjson` (insertion order, `indent=1`, Python float format).
- The tests compare 1 task against N tasks, two runs, and pipes against files. Apple's tools gave the same bytes on 300 of 300 samples (measured).

## Progress and fixed strings

- `nxb build --progress json` writes one JSON object for each line: the events `stage`, `step`, `progress`, `stage_end` and `say`.
- `nxb build --progress bar` draws a live line on the terminal and prints the stage and `say` lines above it. It is the only mode with escape codes.
- Callers parse some strings. Thus these strings must not change: `shaders {N}: ok {K}, ...`,
  `shader regressions against b-XXXX: N`, all `[RED] ` lines, and the failure-classifier keys.

## Results

The JSON writer and the guard tables were checked on the reference title and the Mac target.

| part | compared on | result |
|---|---|---|
| JSON writer | 16,269 JSON files | all byte-identical |
| guard tables | 16,268 shaders | byte-identical |

The libraries and `_b.json` come from the Rust translator. They are not compared byte for byte with earlier output. No game ran with them yet (D20).
The side library cut and the compile conventions are fixed. The raw tier is not byte-identical to Apple's libraries.

## The pipeline archive as shards

`MTL4Archive` (`newArchiveWithURL`) reads an archive file whole into memory. The merged archive of a big title is 4.8 GB. For Ocarina of Time, `heap` of the running host showed one `NSConcreteData` of 4.67 GB. On a 32 GB Mac that put the system into swap. So the standalone build (`nxkit-host`) does not ship the merged file. The archive stage compiles the pipelines in batches (`nxb-archive`, about 2,000 bases each, 387 batches for Ocarina of Time). The build ships each batch archive as a file of its own, with an index:

```
Contents/Resources/nxkit/pipelines/<batch key>.mtl4archive    one for each batch, named by the content key of the batch
Contents/Resources/nxkit/pipelines/index.nxpi                 pipeline to shard
```

The index (`nxkit_abi::shards`, format in the module doc) maps a pipeline to its shard file. It uses what the host has when it asks:

- The file stem of the library of each stage. This is `<key>_b` (the name of `<key>_b.metallib`), or `<key>_bp` for a vertex shader that the host draws by vertex pulling. `plan::plan` archives the `_bp` library and the `entry` of the `pull` field of every vertex shader that has one. This is the same function that `nxkit-gpu` `programs::pull_entry` loads.
- The entry name. For a render pipeline, these are the vertex and the fragment function. For a compute pipeline, this is its function.

The colour state is not in the identity. The build archives each pair with unspecialized state (`plan::script_text_with`). Metal matches the specialized descriptor of the host to it inside the shard. The build takes the identities from the script of the batch (`nxb_archive::shards::idents`). Thus they are the libraries and entries that `metal-tt` compiled.

The build is `nxb_archive::stream::Stream::run` with `Config::merge` false. The batches compile as before, in the store under their batch key. But `metal-pack` does not run, and the merged archive is not stored. `nxb_archive::shards::write` does these steps:

- It links each batch archive from the store into `<work>/pso/mac/pipelines` (a copy when that is another volume).
- It keeps a file of the same name and size.
- It removes the files of batches that are gone.
- It writes `index.nxpi` last, through a temporary file.

`standalone/shaders.rs` copies the folder into the run folder. A rebuild reuses every batch whose key did not change, with its file (see docs/early-cutoff.md).

`NXB_ARCHIVE_LAYOUT` picks the files of the standalone build: `shards` (the default), `merged` (the single `pipelines.mtl4archive`, for a host without shard support) or `both`. The Mac app of the Darwin-Metal host (`stages.rs`, `pso/mac/*.mtl4a`) always gets the merged file.

`NXB_KEEP_MSL=1` makes the standalone build copy the MSL sources of the shader step (`<key><suffix>.metal`) to `<run>/shader-src`. The host reads them for `shader dump` of the shader hot swap (W37, [diagnostics.md](diagnostics.md)). A normal build leaves them out, because they about double the size of `<run>/shaders`.

The host (`PipelineCache` in `nxkit-metal`, `pipeline/shards.rs`). `ArchiveConfig::shards` names the folder, and `nxkit-host` sets it when `pipelines/index.nxpi` is a file. The host reads the index at start and opens nothing else. A lookup for a render pipeline (`render_traced`, `explain_miss`) or a compute pipeline (`compute_with`) asks the index with the stems of the libraries and the function names. `ShaderLibrary` keeps the stem of the file that it was loaded from, or the name of its source. The host compiles a pipeline that is not in the index as before, and opens nothing. Else it opens the shard with `newArchiveWithURL` on the first lookup and asks the shard for the pair. A miss there compiles as before. At most `NXKIT_SHARD_LRU` shards (32 by default) stay open. The least recently used one closes, and the host opens a closed one again when a lookup asks for it. A lookup in flight keeps its shard alive. Thus a close never pulls an archive out from under a thread. When the host cannot open a shard, it reports this once and does not try again. A compute pipeline gets the shard as the lookup archive of its compiler call. The single archive is set on the options of the compiler for the whole run. Mesh pipelines are not archived, as before.

An app without `pipelines/index.nxpi` (an older build) loads `pipelines.mtl4archive` whole, as before. When both exist the shards win. The memory counters count each open archive file with its size (`MemStats::archive_shards`, `archive_shard_bytes`, `archive_opens`), and the single archive as one. `NXKIT_MEM_REPORT` prints them as `archive shards N (M MiB, opened K)`.

Cost: a shard has the libraries of its batches again. The merged archive holds a library once. The shards hold it in each batch that uses it, so the sum of the shards is larger than the merged file. A group of pairs of one vertex shader stays in one batch. The fragment libraries are shared between batches.

## The runtime pipeline cache

The archive of the build holds one unspecialized pipeline for each shader pair. A pipeline of a draw is the pair with a colour state, so the host specializes or compiles it while the title plays. The host keeps what it made, so a later start does not make it again (plan: `docs/design/pipeline-prewarm.md`). The build does not change and nothing is rebuilt after playing.

Where: `<root>/pipecache/`. `<root>` is the run folder when the host can write there, else `~/Library/Caches/nxkit/<title id>/` (`NXKIT_PIPELINE_CACHE_DIR` names another one). The archives are in `id-<identity>/`. The identity hashes the app build (`game.json`, `pipelines/index.nxpi`, the single archive's size and time, the time of `shaders/`), the key scheme (`KEY_SCHEME` in `nxkit-gpu/src/pipelines/keys.rs`), the macOS build and the GPU name. The host executable is not in it: a new host build with the same key scheme keeps the archives and the list. The scheme is raised when the key of a pipeline changes for the same description (the pinned tests in `keys/tests.rs` fail then). A folder of another identity is removed at the start, with its archives (they hold binaries of the old app build).

The list is not in the identity folder. The descriptions in it hold shader keys, Metal state names and the key of the pipeline cache. None of that depends on the shader binaries. Thus the list is the same for every build of the title that has the same key scheme. The host keeps it in `<root>/pipecache/seen-<scheme>.list` (`pipelines/carry.rs`). It merges the list, without repeats, from what the earlier runs and the identity folders had. It writes the list every 30 s when it grew, and at the exit. Lists of the earlier layout (`id-*/pipelines.seen`) have no scheme in them, and the host takes them to have the current one. The host merges them into the list at the first start and does not write them any more. A rebuilt app therefore starts with the list of the builds before it. The host does not use `seen-<other scheme>.list` files.

What: `rt-<seconds>-<n>.mtl4archive` files, and `pipelines.seen`. The cache of `nxkit-metal` uses the pipeline data set serializer (`ArchiveConfig::collect`). Thus it captures every pipeline that Metal **compiled**, and the host writes them with `serializeAsArchiveAndFlushToURL`. The serializer has an internal store of about 10 MB. When it is full, Metal gets nil data and crashes in the compiler. So the host rotates the capture. `PipelineCache::rotate_archive` swaps in a new compiler with a new serializer, because the serializer is bound to the compiler when it is made. It waits until the compiles on the old compiler are done. Only then does it write the archive of the old serializer. A rotation happens at every write. It also happens at once when `NXKIT_PIPELINE_CACHE_ROTATE` (1000) pipelines were inserted since the last one. Old compilers are kept for the life of the process.

The `rt-` files are lookup archives of the cache (`ArchiveConfig::runtime`), beside the shards of the build. The cache asks them directly for the exact descriptor of a pipeline (`Source::Archive`). The compiler finds in them what it is asked to compile.

**A specialization is not captured.** Measured with `runtime_archive_keeps_what_the_start_made` in `nxkit-gpu` `pipelines/prewarm.rs`, on 60 pipelines of Ocarina of Time: 59 specialized and 1 compiled gave an archive of 43 600 bytes. The same 60 compiled gave 3.6 MB. So before this change the runtime archives held only what had been compiled. Every start specialized the same 1 600 colour states again (70 s). This is why the second start still said `specialized 1600`. Therefore the start compiles the pipelines that it makes for the list when no archive has them (`RenderPipelineDesc::persist`). The pipeline of a draw that no archive has is still specialized, because the draw then waits less for it. The list of the next start then compiles and keeps that pipeline.

The list (`seen-<scheme>.list`) is the list of the descriptions that the pipelines were made from. It is text, one line for each pipeline, with these fields:

- the file stems and entries of the stage libraries (what the shard index uses)
- the colour attachments with format, blend and write mask
- the vertex layout, topology class, sample count, alpha to coverage and ICB support
- the key under which the encoder caches the pipeline

Mesh and compute pipelines are in it too. It holds hashes and Metal state names, no game data. The format is in the module doc of `nxkit-gpu/src/pipelines/record.rs`. A line that does not parse is left out, and a file of another version is not used.

The app can ship a list (`pipelines/shipped.list`, see [pipeline-stages.md](pipeline-stages.md#pipeline-seeds-of-a-title)). Its entries have no keys. The host computes them with its key scheme when it reads the list (`keys::entry_keys`). At every start the host makes the shipped pipelines first and waits for all of them, without the time limit, because they are archive loads. Then it makes what the carried list adds. Entries with the same key are made once. The shipped list is read only. The run's list notes only pipelines the shipped list lacks, so the carried list holds what this player met beyond it. The shipped list is part of the build id, so a rebuilt app with other seeds starts a new identity.

Start: before the first frame, the host makes every pipeline of the list under its key, on up to 8 threads (`NXKIT_PIPELINE_THREADS`). The order is:

1. the exact pipeline in the exact shards of its pair (recorded states that the build archived, see [pipeline-stages.md](pipeline-stages.md#recorded-states))
2. the same pipeline in the `rt-` archives
3. when no archive has it, a compile from the functions

The compile happens once. The runtime archive that the host writes before the start reports done holds the pipeline, so the next start loads it. A compute pipeline is asked from its shard and the `rt-` archives directly. The API cannot look up a mesh pipeline in an archive, so a mesh pipeline is a compile at each start. The compiler finds it in an `rt-` archive when it has one. The last worker of the start writes the list and the runtime archive (`Session::flush`). It does this before it writes `prewarm.done` and before the line `pipeline prewarm done` is printed, and not only at the exit or every 30 s. Thus a start that is killed right after has what it made on disk. A draw that asks for a pipeline that the threads have not reached builds it as it did before. The log has `nxkit-gpu: compiling shaders: making N pipelines`, a progress line, and one result line with the counts for each source and the time.

- The start waits up to 20 s (`NXKIT_PIPELINE_PREWARM_WAIT`). What is not done by then goes on in the background. A progress line comes every 2 s.
- When the list is one that this app build has not made yet, the start waits for all of it, without the limit. A progress line then comes every second. This is the case after a rebuild, or at the first start with an older list. Then the identity folder has no `prewarm.done`. This is the file that the last worker writes when every pipeline of the list is made. The wait costs time once. Without it, every pipeline that is in neither the shipped archive nor an `rt-` archive compiled at its first draw. The frame stalled (up to 21 s measured) and the draw was skipped (`skip.pending`). The log line of the cache says `(this build has not made them yet)`.
- The build covers most of what the list holds. The archive has the plain bases. When the build found the list of the old app, the archive also has the bases of the recorded states that a plain base cannot serve (see [pipeline-stages.md](pipeline-stages.md#recorded-states)). Then the wait is specialization and lookup, not compiles.
- Loading screen: after a second of waiting, the host shows a small window with a progress bar and the line `Preparing pipelines: x of y` (`nxkit-host`, `sys/loading.rs`). It closes when the wait ends, and the window of the game opens after that. The GPU crate calls the hook `PrewarmScreen` (`pipelines/screen.rs`) about ten times a second on the thread that waits (the main thread). The host hands it in `GpuSettings::prewarm_screen` when it makes the encoder. The window is made of stock AppKit views, not of the present path of the game. The reason is that the encoder is made before the window of the game exists, and the screen needs no game code. A quick start shows no window. The window itself was not run in a test (only the text of its line is tested).

Writes:

- the list every 30 s when it grew (`NXKIT_PIPELINE_CACHE_FLUSH`)
- an `rt-` file when pipelines were compiled since the last one (at most every 30 s first, then at doubling gaps up to 10 min, so a run makes few files)
- both at the exit (an `atexit` handler, because `process::exit` runs no destructor)

Each is written to a temporary file and renamed. The folder is cut to `NXKIT_PIPELINE_CACHE_MB` (512) and 64 files, oldest first.

Switches: `NXKIT_PIPELINE_CACHE=0` turns the cache off. `NXKIT_PIPELINE_RECORD=0` stops the list (the archives still help). `NXKIT_PIPELINE_PREWARM=0` skips the start work. The build side is in [pipeline-stages.md](pipeline-stages.md#recorded-states): the `nxb-archive` step that adds the recorded states to the archive script, and `--pipeline-list`.
