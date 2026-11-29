# Process configurations

[`server.toml`](server.toml) configures the loopback listener, active run name,
storage root, and replay limits. [`client.toml`](client.toml) configures the
storage root, worker launching, model polling, and request/retry deadlines. For
a local run, both configs can use the same `data_dir`.
See [client usage](../rust/client/README.md) and [server usage](../rust/server/README.md).
All relative paths refer to the process working directory.

## Self-play worker configuration

[`self_play.toml`](self_play.toml) is a runnable CPU configuration for the
`rgo-selfplay` worker launched by `rgo-client`. To debug the worker directly,
run it from the repository root with a separate self-play directory:

```sh
cargo run --release --manifest-path rust/Cargo.toml -p rgo-selfplay -- configs/self_play.toml data/selfplay-debug
```

The worker takes `<config.toml> <selfplay-dir>`. The client learns the run name
from the server and passes `data_dir/<run_name>/selfplay/` to the worker.
Both the temporary chunk and completed chunks go under `<selfplay-dir>/chunks/`.
The worker emits absolute paths, and the client recovers completed chunks from
that subdirectory on startup. Use one worker process per self-play directory.
The worker holds `.selfplay.lock` there through shutdown because its writer
reuses `.pending-chunk.tmp` in `chunks/`.

`rgo-client` supervises the worker over stdin and stdout. It forwards model
paths to the worker and submits completed chunk paths to the server.
Trainer client integration and remote transfers are planned.
[`trainer.toml`](trainer.toml) configures the temporary CPU
trainer used to test the pipe and checkpoint flow; see
[trainer usage](../python/README.md).

## Settings and defaults

The top-level operational settings are required:

- `worker_threads`: positive number of self-play worker threads.
- `workers_per_thread`: positive number of game tasks per worker thread. The
  example's `2 * 4` configuration runs eight tasks.
- `chunk`: publication mode, described below.
- `inference`: executor configurations and cache settings.

The `[inference]` table contains:

- `cache_capacity` and `num_cache_shards`: evaluation-cache dimensions. The
  example uses 65,536 entries and 16 shards; both must be powers of two, with
  the shard count no larger than the capacity.
- `executors`: one or more `[[inference.executors]]` entries. Each executor has
  a `device`, positive `base_batch_size`, and optional `intra_threads`.

`intra_threads` is a session setting on each executor, defaults to 1, and must
be between 1 and 2,147,483,647. It controls ONNX Runtime CPU work, including CPU
fallback operations for GPU providers; it does not control GPU kernel threads.

CPU devices use `device = { type = "cpu" }`. CUDA devices use
`device = { type = "cuda", device_id = 0 }` and require a CUDA-enabled build
and compatible ONNX Runtime. Device IDs must be nonnegative.

CoreML devices use `device = { type = "coreml" }` and require `--features coreml`
and macOS 12+ (or iOS 15+ for an embedding application). The backend uses
MLProgram format and allows dynamic input shapes. Optional device settings:

- `compute_units`: `"all"` (default), `"cpu_and_gpu"`,
  `"cpu_and_neural_engine"`, or `"cpu_only"`. These select hardware CoreML is
  allowed to use; they do not force every operation onto a particular processor.
- `model_cache_dir`: nonempty directory path to cache converted/compiled models
  across session loads. Omitted by default. This is separate from the runtime's
  evaluation-result cache. Keep published model versions immutable so a cached
  compilation cannot be reused for different weights at the same model path.
  ONNX Runtime does not remove old compiled-model cache entries.

WebGPU devices use `device = { type = "webgpu" }` and require `--features webgpu`
and a compatible GPU/driver. Dawn selects Metal on macOS, Vulkan on Linux, and
Direct3D 12 or Vulkan on Windows. Optional device settings:

- `power_preference`: `"high_performance"` (default) or `"low_power"`, an adapter
  selection hint.
- `preferred_layout`: `"nhwc"` (default) or `"nchw"`, the provider's preferred
  layout for operations such as convolution. Model inputs remain NCHW.

WebGPU graph capture is disabled because batches and board dimensions change.
Use `--features coreml,webgpu` to include both providers in an Apple Silicon
build. The pinned dependency has prebuilt CoreML binaries for Apple Silicon
and WebGPU binaries for Apple Silicon, x86-64 Windows, and x86-64 Linux; other
targets or feature combinations may require a custom ONNX Runtime build.
Provider registration failures are errors. Unsupported model operations can
still run through ONNX Runtime's CPU fallback.

`base_batch_size` is the maximum batch size for 19x19 positions. Smaller boards
use `floor(base_batch_size * 361 / board_dim^2)`: a base of 8 permits 35 positions
at 9x9, 17 at 13x13, or 8 at 19x19. Requests are batched by board size. Executors
run with available requests without waiting for a full batch; all executors use
the announced model.

Optional algorithm settings inherit Rust defaults, including when only some
fields are overridden:

- `[self_play.rules]`: `board_dim = 9`, `komi = 7.5`, and
  `multi_stone_suicide_legal = true`. Self-play supports board dimensions 9, 13,
  and 19. Rules use area scoring and positional superko.
- `[self_play]`: `randomize_inference_symmetry = true` and a fixed search budget
  of 512 non-root nodes with a 1,024-playout safety limit per move.
- `[search]`: defaults from
  [`SearchParams::KATAGO_SELFPLAY8_MAIN_B18`](../rust/engine/src/search/params.rs).
  Root symmetry averaging and subtree-value bias are deferred.

Unknown fields and invalid values are rejected before workers start. Search
validation checks numerical/distribution constraints, rather than imposing
recommended tuning ranges. Extremely small Dirichlet concentrations can
underflow during sampling; use the default unless deliberately experimenting
with the sampler. Randomness is controlled by the code-defined `RNG_SEED` in
[`main.rs`](../rust/selfplay/src/main.rs), with separate streams per worker.

To vary the search budget, add probability/budget pairs to `[self_play]`:

```toml
[self_play]
search_budget_policy = [
  { probability = 0.9, budget = { max_nodes = 512, max_playouts = 1024 } },
  { probability = 0.1, budget = { max_nodes = 2048, max_playouts = 4096 } },
]
```

The policy is sampled once per move. Probabilities must be positive, finite,
and sum to one. Each budget's `max_playouts` must be at least its `max_nodes`.

## Chunk publication

The example uses `chunk = { mode = "per_game" }`, publishing at least one
chunk for each finished game, with at most 1,024 records per chunk. Longer
games are split; their partial tails carry into the next game's chunks.
Each new game sets the chunk target to its record count plus any carried
records, capped at 1,024. Shutdown publishes any remaining tail.
To combine or split games into fixed-size chunks, replace that top-level
setting with:

```toml
chunk = { mode = "fixed_records", records = 1024 }
```

The record count must fit a positive `u32`; 1,024 is an example, not a tuned
default. It keeps chunks under 1 MiB even for 19x19 records. Graceful shutdown
publishes a final partial chunk if needed.

Workers retain move records until a game finishes. A dedicated OS thread
replays and encodes those records, writes through `std::fs`, syncs the file,
renames it into its final path, and syncs the directory on Unix. Only then does
it report the chunk to the parent. The completed-game queue and event delivery
are bounded, so a slow consumer applies backpressure.

The initial chunk format has a 24-byte header, encoded records, and a 32-byte
SHA-256 checksum over the header and records. The header contains the
`RGOCHNK\0` magic followed by four little-endian `u32` fields: format version
(currently 1), spatial-feature count (3), record count, and global-feature count
(2). Each record contains, in order:

1. Board dimension as `u8`.
2. Three binary spatial planes, packed at one bit per active cell, each starting
   on a byte boundary.
3. Two player-relative global features as little-endian `f32`.
4. Row-major policy probabilities, followed by pass, as little-endian `f16`.
5. Final win target and final score as little-endian `f32`. Win targets are 0
   for loss, 0.5 for draw, and 1 for win; scores are player-relative.
6. Final ownership at two bits per active cell: 0 opponent, 1 neutral, 2 player.

Packed cells occupy the least significant bits first; unused high bits are
zero. Only active board cells are stored. Records occupy 235 bytes at 9x9,
466 at 13x13, or 970 at 19x19. The layout is still under development; refer to
the [shared schema](../rust/artifacts/src/chunk.rs) and the
[encoder](../rust/selfplay/src/chunk_encoder.rs) for the current definition.

The server's [chunk reader](../rust/server/src/replay/chunk_reader.rs) validates
incoming headers, checksums, record counts, supported dimensions (9, 13, 19),
and record boundaries. Accepted chunks are trusted during sampling; selected
record fields are read directly from their packed bytes.

## Commands and events

Send one JSON command per line on stdin:

```json
{"type":"model_ready","path":"data/run-a/selfplay/models/42.onnx"}
{"type":"finish"}
```

Send `model_ready` only after completely publishing the supplied model file.
Its basename must be canonical `<version>.onnx`, where the version is an unsigned
64-bit integer. The worker derives the version from that filename, checks the
file, and validates the ONNX contract when loading it. Paths can point to different
directories; relative paths use the worker's working directory. Duplicate or
older version announcements are ignored. Unannounced files
do not trigger model changes; adopted versions are switched at move boundaries
through coordinated model handoff. The model must meet the
[V0 tensor contract](../README.md#model-contract).

`finish` stops new games, drains active games, and flushes pending chunks.
Closing stdin requests the same graceful finish, including when no model has
been announced. Commands are limited to 64 KiB including the newline;
malformed JSON, unknown command types, and unknown fields are errors.

Stdout contains newline-delimited JSON events. An illustrative sequence for a
200-record 9x9 chunk is:

```json
{"type":"ready","protocol_version":1}
{"type":"model_loaded","version":42}
{"type":"chunk_ready","path":"/absolute/path/to/data/run-a/selfplay/chunks/chunk-00000000000000000000000000000001.rgo","bytes":47056,"records":200}
{"type":"stopped"}
```

`ready` means the control interface is ready. `model_loaded` follows successful
initialization of all inference executors for the reported version.
`chunk_ready` reports the absolute path of a fully published chunk, its byte
size, and actual record count.
`stopped` follows all final chunk events after a successful drain.

The parent must continuously drain stdout and stderr and monitor exit status.
Diagnostics go to stderr. Runtime and command failures emit a best-effort
`{"type":"error","message":"..."}` event and exit with status 1; failures
before the event interface starts are reported on stderr. Invalid launch
arguments exit with status 2. `--help` prints usage and exits successfully.

On Unix, SIGINT or SIGTERM requests a graceful finish; a second shutdown signal
forces immediate exit. An in-progress model load can delay graceful shutdown.
There is no force-exit pipe command: a supervisor can send `finish`, then kill
the child after a second signal. Pipe commands and OS signal counts
are independent.
