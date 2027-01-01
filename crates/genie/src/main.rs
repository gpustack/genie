//! The `genie` command line.
//!
//! `generate` runs a real text continuation on the Metal device: it opens a
//! quantized weight directory, tokenizes a prompt, and writes the greedy
//! continuation to standard output.
//!
//! `serve` opens the same directory once and serves the minimal
//! OpenAI-compatible text API on a local socket. `Engine::open` loads the
//! resident weights; if the directory cannot be opened the command reports
//! the engine's own error rather than serving a stub.
//!
//! Sampling in `generate` is greedy and only greedy. `--max-tokens` bounds
//! the run, so the command always terminates. Other sampling parameters are
//! not implemented, and the command does not pretend otherwise.

mod adapter;
mod agent_config;
mod completion;
mod hub;
mod launchd;
mod models;
mod oslog;
mod planner;
mod registry;
mod status;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use metal::attribution::{instrument, ForwardKind};
use metal::kv_pool::{KvFormat, DEFAULT_KV_PAGE_SIZE};
use metal::nn::ActivationFormat;
use qwen3_5::model::{Model, BLOCK_ROWS_LIMIT};
use qwen3_5::tokenizer::Tokenizer;
use tokio_util::sync::CancellationToken;
use vision::decode::{decoded_cost, probe_file, SourceDimensions};
use vision::geometry::PatchGeometry;
use vision::limits::{InputKind, LimitError, MAX_MERGED_TOKENS, SAMPLE_FPS};
use vision::VisualPlan;

const TOP_LEVEL_USAGE: &str = "\
Usage: genie <command> [options]

Commands:
  plan       Inspect host UMA and recommend optimal model runtime config
  generate   Run a single text or multimodal completion
  eval-ppl   Evaluate teacher-forced perplexity over a text corpus
  transcribe Run offline speech transcription or forced alignment
  serve      Serve OpenAI and Anthropic HTTP APIs (supports empty boot)
  start      Install and start Genie as a background macOS LaunchAgent
  attach     Attach a model to a running Genie service for on-demand wake
  detach     Detach and unload a model from a running Genie service
  stop       Stop and unload the background Genie LaunchAgent
  ps         Show live Genie services, attached models, and hardware meters
  logs       Show or stream service logs (`genie start` and `genie serve`)
  model      Manage locally cached models (`genie model ls`, `genie model pull`, `genie model rm`)
  cache      Manage SSD prefix caches (`genie cache ls`, `genie cache rm`)
  completion Generate or install shell completions (`genie completion install|bash|zsh`)

Options:
  -V, --version   the version and git short SHA of this binary and the SHA-256
                  digests of every embedded Metal kernel library
  -h, --help      show this help message

Run 'genie <command> --help' for detailed options on a subcommand.
";

const GENERATE_USAGE: &str = "\
genie generate (--model <dir-or-gguf> | --model-hf <owner/repo[:variant][/subdir][@rev]>)
                  [--gguf-shard <path> ... | --ple <path>]
                  [--mmproj <path> | --no-vision]
                  --prompt <text> [--max-tokens <n>] [--context <n|auto>]
                  [--reasoning-effort <0..=100|off|none|low|medium|high|xhigh|max>]
                  [--speculative <dir-or-gguf> | --speculative-hf <owner/repo[/subdir][@rev]> | --no-speculative]
                  [--image <path> ...] [--frames <directory> ...]

  --model       a directory holding index.json (or an mlx-community 4-bit
                group-64 layout, config.json and tokenizer.json), a directory
                holding one GGUF build, or a `.gguf` backbone shard file
                (auto-discovers sibling split shards and sibling/parent PLE)
  --gguf-shard  additional GGUF shard file (repeatable; alias: --ple; env:
                GENIE_GGUF_SHARDS colon/comma-separated, GENIE_PLE single path)
  --mmproj      explicit multimodal vision projector GGUF file (env:
                GENIE_MMPROJ; mutually exclusive with --no-vision)
  --no-vision   disable multimodal vision projector loading and auto-discovery
                (env: GENIE_NO_VISION=1; mutually exclusive with --mmproj)
  --model-hf    Hugging Face Hub repo (with optional :variant, /subdir, and
                @revision) downloaded into the standard HF Hub cache via
                hf-hub/Xet; mutually exclusive with --model (env:
                GENIE_MODEL_HF)
  --prompt      the text to continue
  --max-tokens  how many tokens to generate; defaults to 32 and is required
                to be at least 1
  --context     how many tokens the caches hold, or \"auto\" (default: auto,
                UMA-aware and 1024-aligned)
  --reasoning-effort
                thinking/reasoning effort level (`1..=100`, `0`/`off`/`none`,
                or `low`/`medium`/`high`/`xhigh`/`max`; env: GENIE_REASONING_EFFORT)
  --kv-format   full-attention KV cache precision: bf16 (default), int8, hqk4v3,
                or fp32; Gated DeltaNet states always stay fp32
  --activation-format
                prefill intermediate activation precision: bf16 (default), int8,
                auto, or fp32; residual stream, RMSNorm, and GDN states stay fp32
  --kv-pool-bytes explicit byte ceiling for the unified Metal KV page pool
  --no-ane-accelerate
                disable the Neural Engine prefill lane (frozen once at startup:
                auto-calibrated on Apple9+ dense models when net gain >= 5% and
                UMA headroom holds, pure GPU on Apple7/8 and sparse-MoE models).
                `GENIE_ANE_SHARE` overrides the ANE channel units; see docs/serve.md
  --no-expert-streaming
                disable automatic UMA-aware NVMe streaming for sparse MoE routed
                experts and keep all experts resident (env: GENIE_NO_EXPERT_STREAMING=1)
  --no-async-schedule
                disable asynchronous CPU/GPU/ANE pipeline scheduling (1-step GPU
                lookahead, background checkpoint assembly, ANE co-prefill, visual
                preprocessing/ViT prefetch, Hy4-flash Engram prefetcher, and
                mid-forward non-blocking splits) and run strictly synchronous
                step-by-step execution (env: GENIE_NO_ASYNC_SCHEDULE=1)
  --mask-eos-on-ignore-eos
                when a request explicitly sets ignore_eos=true, mask model EOS
                token logits to -inf coherently across target sampling, draft
                selection, and suffix lookup (env: GENIE_MASK_EOS_ON_IGNORE_EOS=1)
  --image       a PNG, JPEG or WebP file planned as one image. Give it more
                than once for several images; the request admits at most 16
  --frames      a directory of image files, read in byte order of file name
                and planned as one frame sequence. Give it more than once for
                several sequences, and note the sampled-frame budget is
                counted over the whole request. A frame file carries no time
                of its own, so frames are placed at the processor's own 2 fps
                and every frame on disk is kept

  A visual request reports its plan on standard error before anything is
  loaded: one line per asset, then one line for the request. An over-limit
  plan is refused by name, naming the limit and the demand, and nothing is
  loaded and no inference runs. The plan is computed from each file's header
  alone; reporting it decodes no pixels.

Environment variables:
  Every option above (except repeatable --image and --frames) can also be
  supplied via its matching GENIE_<OPTION> environment variable.
  Runtime domain variables: GENIE_CACHE_DIR, GENIE_ANE_SHARE,
  GENIE_EXPERT_CACHE_BYTES, GENIE_CLOVER_ACCEPTANCE,
  GENIE_CLOVER_VERIFY_EXPERTS, GENIE_CLOVER_PENALTIES, GENIE_KERNEL_DISABLE,
  GENIE_SPEC_FORCE, GENIE_TRACE_PROBE, GENIE_TRACE_ATTRIBUTION, HF_TOKEN /
  HF_HOME / HF_HUB_CACHE / HF_ENDPOINT / HF_HUB_OFFLINE.
";

const SERVE_USAGE: &str = "\
genie serve [--model <dir-or-gguf> | --model-hf <owner/repo[:variant][/subdir][@rev]>]
               [--gguf-shard <path> ... | --ple <path>]
               [--mmproj <path> | --no-vision]
               [--served-model-name <name>] [--host <addr>] [--port <n>]
               [--control-socket <path>] [--registry <path>]
               [--idle-timeout <dur|off>] [--max-loaded-models <n|auto>]
               [--context <n|auto>] [--concurrency <n>]

  When started without `--model` or `--model-hf`, Genie boots empty (restoring
  any persisted attached models in `sleeping` state) and wakes models on demand
  when requests arrive or via `genie attach`.

  --model            a local model directory or `.gguf` backbone shard file,
                     preloaded at startup (auto-discovers split shards & PLE)
  --gguf-shard       additional GGUF shard file (repeatable; alias: --ple; env:
                     GENIE_GGUF_SHARDS colon/comma-separated, GENIE_PLE single)
  --mmproj           explicit multimodal vision projector GGUF file (env:
                     GENIE_MMPROJ; mutually exclusive with --no-vision)
  --no-vision        disable multimodal vision projector loading and
                     auto-discovery (env: GENIE_NO_VISION=1; mutually exclusive
                     with --mmproj)
  --model-hf         Hugging Face Hub repo (with optional :variant, /subdir,
                     and @revision) downloaded into the standard HF Hub cache
                     via hf-hub/Xet; mutually exclusive with --model (env:
                     GENIE_MODEL_HF)
  --served-model-name
                     model identifier advertised by /v1/models and matched on
                     OpenAI / Anthropic requests; defaults to \"genie\"
  --host             the address to bind; defaults to 0.0.0.0
  --port             the port to bind; defaults to 8000
  --control-socket   owner-only Unix Domain Socket path for `genie attach`,
                     `genie detach`, and `genie ps` (default:
                     ~/.cache/genie/control.sock; env: GENIE_CONTROL_SOCKET)
  --registry         persistent JSON file storing attached model specs
                     (default: ~/.cache/genie/attached-models.json; env:
                     GENIE_REGISTRY)
  --idle-timeout     sleep any idle loaded model after this duration (e.g. 10m,
                     300s, off; default: 10m; env: GENIE_IDLE_TIMEOUT)
  --max-loaded-models
                     maximum models resident in Metal memory at once (`1` by
                     default, or `auto` for UMA-budgeted co-residency; env:
                     GENIE_MAX_LOADED_MODELS)
  --context          how many tokens the caches hold, or \"auto\" (default: auto,
                     UMA-aware and 1024-aligned)
  --kv-format        full-attention KV cache precision: bf16 (default), int8,
                     hqk4v3, or fp32; Gated DeltaNet states always stay fp32
  --activation-format
                     prefill intermediate activation precision: bf16 (default),
                     int8, auto, or fp32; residual stream, RMSNorm, and GDN stay fp32
  --cached-state-format
                     prefix cache Gated DeltaNet recurrent snapshot format:
                     exact (bf16) or int8 (block-32 int8 + bf16 scale); defaults
                     to int8 when --kv-format int8, exact otherwise
  --kv-pool-bytes    explicit ceiling for the unified Metal KV page pool
                     (bytes or K/M/G/T suffix); auto-sized by default
  --no-ane-accelerate
                     disable the Neural Engine prefill lane above for resident
                     prefills (Apple9+ auto-calibrated on dense models; pure GPU
                     on Apple7/8 and sparse-MoE)
  --no-expert-streaming
                     disable automatic UMA-aware NVMe streaming for sparse MoE
                     routed experts and keep all experts resident (env:
                     GENIE_NO_EXPERT_STREAMING=1)
  --no-gpu-keepalive
                     disable the 250 ms idle GPU residency keep-alive heartbeat
                     (on by default in serve to prevent macOS AGX unwiring stalls)
  --no-private-image-urls
                     reject remote http(s):// image URLs resolving to loopback,
                     private, link-local, or cloud-metadata IP addresses across
                     all API endpoints (env: GENIE_NO_PRIVATE_IMAGE_URLS=1)
  --no-async-schedule
                     disable asynchronous CPU/GPU/ANE pipeline scheduling (1-step
                     GPU lookahead, background checkpoint assembly, ANE co-prefill,
                     visual preprocessing/ViT prefetch, Hy4-flash Engram
                     prefetcher, and mid-forward non-blocking splits) and run
                     strictly synchronous step-by-step execution (env:
                     GENIE_NO_ASYNC_SCHEDULE=1)
  --mask-eos-on-ignore-eos
                     when a request explicitly sets ignore_eos=true, mask model
                     EOS token logits to -inf coherently across target sampling,
                     draft selection, and suffix lookup (env:
                     GENIE_MASK_EOS_ON_IGNORE_EOS=1)
  --concurrency      maximum concurrent active/prefilling requests (>= 1;
                     defaults to 8)
  --max-images       maximum images admitted per request (>= 1; defaults to 16;
                     env: GENIE_MAX_IMAGES)
  --max-audio-bytes  maximum multipart upload body size for /v1/audio/* in bytes
                     (optional K/M/G suffix; defaults to 100 MiB; env:
                     GENIE_MAX_AUDIO_BYTES)
  --log-level <lvl>  server log verbosity: error, warn, info (default), debug
                     (env: GENIE_LOG_LEVEL)
  --no-generation-config
                     skip the model's generation_config.json and use neutral
                     sampling defaults

  Speculative decoding auto-loads `<model>/speculator/`, `<model>/dflash2/`, or
  a compatible sibling `dspark-*.gguf` sidecar (for DeepSeek-V4.1-Flash GGUF)
  unless `--no-speculative` is set, or uses an explicit `--speculative <dir-or-gguf>`.
  If an auto-discovered speculator fails to load or does not fit with headroom,
  Genie logs a warning and continues without it.

  The drafter loads only when its resident set fits the device alongside the
  target with headroom to spare. When it does not fit, it is never loaded, the
  feature stays off, and the reason is logged with the bytes needed and the
  bytes available. GENIE_SPEC_FORCE=1 forces that gate open for a
  measurement leg; it overrides the gate and nothing else.

  --speculative <dir-or-gguf> explicit drafter directory or `.gguf` DSpark file
                              (overrides auto-discovery; alias: --draft-model <dir-or-gguf>)
  --speculative-hf <repo>     Hugging Face Hub safetensors drafter (<owner/repo[/subdir][@rev]>)
                              downloaded into the standard HF Hub cache (env:
                              GENIE_SPECULATIVE_HF; mutually exclusive with
                              --speculative and --no-speculative)
  --no-speculative            disable bundled/sidecar drafter auto-discovery
  --speculative-auto          let the policy decide within this session rather
                              than running on every request; the default without
                              this flag is on
  --speculative-min-proposals how many proposals a walk must yield before its
                              block is kept at all; defaults to 1
  --speculative-max-proposals upper bound on draft proposals verified per round
                              (unset: automatic Roofline / acceptance-rate tree
                              width up to 15; explicit N clamped to drafter/tree cap)
  --speculative-lookup-window <n|k>
                              trailing token window for online suffix lookup
                              (accepts k/m suffixes e.g. 32k, 64k, 128k; 0
                              disables suffix lookup; defaults to 128k / 131072;
                              env: GENIE_SPECULATIVE_LOOKUP_WINDOW)
  --no-speculative-lookup     disable suffix lookup completely (equivalent to
                              --speculative-lookup-window 0 with zero SAM
                              allocation; env: GENIE_NO_SPECULATIVE_LOOKUP)
  --speculative-confidence    stop the walk early below this confidence; unset by
                              default, which runs the walk ungated

Launch sampling overrides (a request beats these, these beat the model):
  --temperature <f> --top-k <n> --top-p <f> --min-p <f>
  --repetition-penalty <f> --presence-penalty <f> --frequency-penalty <f>
  --suffix-repetition-length <n> --banned-tokens <id,id,...>

Hot prefix cache (genie serve only; ON by default, disable with --no-prefix-cache):
  --no-prefix-cache                  disable zero-copy radix prefix reuse and LPM
                                     request scheduling (disables hot and cold tiers)
  --no-prefix-cache-cold             disable the default cold tier SSD store while
                                     keeping the in-memory hot prefix cache active
  --prefix-cache-page-size <n>       tokens per physical KV page (default: 32)
  --prefix-cache-hot-bytes <size>    ceiling for retained hot pages (bytes or K/M/G/T;
                                     default: 25% of remaining UMA headroom, 1-16 GiB)
  --prefix-cache-ttl <duration>      how long a page survives untouched (ms or
                                     s/m/h suffix; default: 30m)
  --prefix-cache-peak-headroom <size> transient bytes admitted above hot-bytes
                                     (bytes or K/M/G/T; default: matches hot-bytes)
  --prefix-cache-session-cap <size>  per-session ceiling (bytes or K/M/G/T;
                                     default: hot + headroom)
  --prefix-cache-salt <text>         namespace salt (default: \"genie\")
  --prefix-cache-cold-dir <path>     cold tier SSD directory (default in serve/start:
                                     ~/.cache/genie/prefix-cache)
  --prefix-cache-disk-quota <size>   cold tier SSD quota (bytes or K/M/G/T; default: 8 GiB)

  Prefix caching runs automatically with adaptive defaults; every value flag can
  be overridden individually unless --no-prefix-cache is set. The gated-delta
  chunk is fixed at one token because this model advances that state one token
  per forward.

Environment variables:
  Every CLI option above can also be supplied via its matching GENIE_<OPTION>
  environment variable (for example --kv-format -> GENIE_KV_FORMAT,
  --no-prefix-cache -> GENIE_NO_PREFIX_CACHE=1). Explicit CLI arguments always
  override environment variables.

  Runtime domain variables (non-CLI):
    GENIE_CACHE_DIR          cache directory override
    GENIE_ANE_SHARE          ANE prefill channel share (blocks of 512)
    GENIE_EXPERT_CACHE_BYTES override routed MoE expert residency pool cap in
                             bytes (B/K/KB/KiB, M/MB/MiB, G/GB/GiB, T/TB/TiB;
                             all suffixes use binary multiples of 1024)
    GENIE_CLOVER_ACCEPTANCE  Clover self-speculative acceptance mode: entropy
                             (default) or exact
    GENIE_CLOVER_VERIFY_EXPERTS
                             Clover verifier routed experts per token
                             (1..=num_experts; default: num_experts_per_tok)
    GENIE_CLOVER_PENALTIES   Clover response-only penalties and linear ramps:
                             on (default) or off
    GENIE_KERNEL_DISABLE     comma-separated kernel/path disable list
    GENIE_SPEC_FORCE         set to 1 to bypass the drafter memory gate
    GENIE_TRACE_PROBE        when set, log probe/timing/group trace to stderr
    GENIE_TRACE_ATTRIBUTION  <path> | split:<path> | kernel:<path>
    HF_TOKEN / HF_HOME / HF_HUB_CACHE / HF_ENDPOINT / HF_HUB_OFFLINE
                             standard Hugging Face Hub download settings
";

const START_USAGE: &str = "\
genie start [--model <directory> | --model-hf <owner/repo[:variant][/subdir][@rev]>]
               [--no-completion] [same options as `genie serve`]

  Install and start Genie as a macOS LaunchAgent (`ai.gpustack.genie`) with
  auto-start on login (`RunAtLoad = true`). Can be started empty (no `--model`
  or `--model-hf`) and populated dynamically with `genie attach`. When
  `--model-hf` or `--speculative-hf` is not yet cached, the background
  LaunchAgent downloads it automatically while streaming progress to Apple
  Unified Logging (follow with `genie logs -f` or inspect with `genie model ls`).
  Accepts the exact same options and `GENIE_*` environment variables as
  `genie serve` (run `genie serve --help` for the full list). Automatically
  installs shell tab completion into your shell RC file (`~/.zshrc` or
  `~/.bash_profile`) idempotently unless `--no-completion` or
  `GENIE_NO_SHELL_COMPLETION=1` is set. Logs are routed to Apple Unified Logging
  (`subsystem == \"ai.gpustack.genie\"`, query via `genie logs`) and mirrored to
  `~/Library/Logs/genie/genie.{out,err}.log`.
";

const ATTACH_USAGE: &str = "\
genie attach --served-model-name <name>
             (--model <dir-or-gguf> | --model-hf <owner/repo[:variant][/subdir][@rev]>)
             [--gguf-shard <path> ... | --ple <path>]
             [--mmproj <path> | --no-vision]
             [--preload] [--replace]
             [--agent <pi|codex|claude-code|kimi-code|qwen|all>]
             [--idle-timeout <dur|off>] [--control-socket <path>]
             [per-model `genie serve` options...]

  Register a model with a running Genie service over its local Unix Domain
  Socket control plane. By default the model is registered in `sleeping` state
  (0 GPU memory) and wakes automatically on the first matching OpenAI or
  Anthropic API request.

  --served-model-name <name>  required model name exposed by `/v1/models` and
                              matched by API requests
  --model <dir-or-gguf>       local model directory or `.gguf` shard file
                              (canonicalized to an absolute path before sending)
  --gguf-shard <path>         additional GGUF shard file (repeatable; alias:
                              --ple; canonicalized before sending)
  --mmproj <path>             explicit multimodal vision projector GGUF file
                              (env: GENIE_MMPROJ; canonicalized before sending)
  --no-vision                 disable vision projector loading and auto-discovery
                              (env: GENIE_NO_VISION=1)
  --model-hf <repo>           Hugging Face repo spec (`owner/repo[:variant][/subdir][@rev]`)
  --preload                   download (if needed) and load into Metal memory
                              immediately instead of waiting for the first request
  --replace                   overwrite an existing model with the same name
  --agent <target[,...]>      sync model config to coding agent(s): pi, codex,
                              claude-code, kimi-code, qwen, or all (repeatable
                              or comma-separated; client-side only)
  --idle-timeout <dur|off>    override per-model idle sleep timeout
  --control-socket <path>     override control UDS path (env: GENIE_CONTROL_SOCKET)
";

const DETACH_USAGE: &str = "\
genie detach (--served-model-name <name> | <name> | --all)
             [--agent <pi|codex|claude-code|kimi-code|qwen|all>]
             [--control-socket <path>]

  Remove one or all attached models from a running Genie service over its local
  Unix Domain Socket control plane, unloading them from Metal memory if resident.

  --served-model-name <name>  attached model name to remove
  --all                       detach and unload every attached model
  --agent <target[,...]>      remove detached model(s) from coding agent config(s):
                              pi, codex, claude-code, kimi-code, qwen, or all
                              (repeatable or comma-separated; client-side only)
  --control-socket <path>     override control UDS path (env: GENIE_CONTROL_SOCKET)
";

const LOGS_USAGE: &str = "\
genie logs [-f|--follow] [--last <duration>] [--level <error|warn|info|debug>]
           [-d|--domain <domain,...>] [-m|--model <model,...>]

  Show or stream Genie server logs from macOS Apple Unified Logging
  (`subsystem == \"ai.gpustack.genie\"`), covering both background LaunchAgents
  (`genie start`) and foreground `genie serve` instances.

  -f, --follow                 stream live log entries continuously
  --last <duration>            lookback window for historical logs (default: 1h)
  --level <lvl>                minimum log level: error, warn, info (default), debug
  -d, --domain <name[,...]>    filter by domain (repeatable or comma-separated):
                               server, scheduler, hub, engine, cache, speculative, metal
  -m, --model <name[,...]>     filter by model label (repeatable or comma-separated)
";

const PS_USAGE: &str = "\
genie ps [-w|--watch] [--interval <duration>] [--control-socket <path>]
genie ps --args [model] [--control-socket <path>]

  Show an htop-style live status dashboard for running Genie services
  (macOS `launchd` LaunchAgent or foreground `genie serve`), including
  CPU/GPU utilization, UMA/RSS memory, cold-tier SSD prefix cache occupancy,
  active process table, and attached models (`loaded` / `loading` / `sleeping`).

  -w, --watch               continuously refresh status until Ctrl-C
  -n, --interval <dur>      refresh interval for --watch (e.g. 500ms, 1s, 2s;
                            default: 1s, minimum: 200ms)
  --args [model]            print copy-pasteable `genie attach ... --replace`
                            commands for all (or one named) attached models
                            (mutually exclusive with -w/--watch)
  --control-socket <path>   override control UDS path (env: GENIE_CONTROL_SOCKET)
";

const COMPLETION_USAGE: &str = "\
genie completion (<bash|zsh> | install [bash|zsh] | uninstall [bash|zsh])

  Generate or install shell tab completion for Bash or Zsh, covering all Genie
  subcommands, flags, enum values, paths, and attached model names.

  Commands:
    bash                  print the Bash completion script to standard output
    zsh                   print the Zsh completion script to standard output
    install [bash|zsh]    idempotently add completion to your shell RC file
                          (auto-detects $SHELL when omitted)
    uninstall [bash|zsh]  remove Genie's completion block from your shell RC file

  Examples:
    # Auto-detect your shell ($SHELL) and install idempotently:
    genie completion install

    # Or load manually without editing RC files:
    eval \"$(genie completion zsh)\"
    eval \"$(genie completion bash)\"
";

const STOP_USAGE: &str = "\
genie stop

  Stop and unload the managed Genie LaunchAgent (`ai.gpustack.genie`) and any
  running foreground `genie serve` processes. Exits cleanly without error if no
  Genie service is running.
";

const MODEL_USAGE: &str = "\
genie model [<subcommand> | <name>] [options]

Commands:
  ls       List locally downloaded models across HF Hub and Genie caches (default)
  <name>   Inspect a cached model's directory tree and file sizes (`tree -h` style)
  pull     Pre-download a Hugging Face Hub model into the standard HF cache
  rm       Remove one or more locally cached models (asks for confirmation)

Run 'genie model' to list models, 'genie model <name>' to inspect files, or
'genie model <subcommand> --help' for detailed options.
";

const MODEL_PULL_USAGE: &str = "\
genie model pull --model-hf <owner/repo[:variant][/subdir][@rev]>
                 [--speculative-hf <owner/repo[/subdir][@rev]>]

  Pre-download a Hugging Face Hub model (and optional drafter) into the
  standard HF Hub cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or
  `~/.cache/huggingface/hub`) via hf-hub/Xet without opening a Metal device or
  starting a server.

  --model-hf <repo>        Hugging Face Hub repo (`<owner/repo[:variant][/subdir][@rev]>`)
                           to download or verify in cache (env: GENIE_MODEL_HF)
  --speculative-hf <repo>  optional Hugging Face Hub drafter repo
                           (`owner/repo[/subdir][@rev]`, env: GENIE_SPECULATIVE_HF)

Environment variables:
  GENIE_MODEL_HF, GENIE_SPECULATIVE_HF, HF_TOKEN, HF_HOME, HF_HUB_CACHE,
  HF_ENDPOINT, HF_HUB_OFFLINE.
";

const MODEL_LS_USAGE: &str = "\
genie model [ls]
  (aliases: genie model, genie model list)

  List locally downloaded models across the standard Hugging Face Hub cache
  (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`) and
  `~/.cache/genie/models`, showing disk occupancy, architecture, quantization,
  bundled speculator status, readiness, size, and cache source.
";

const MODEL_RM_USAGE: &str = "\
genie model rm (<name> [<name>...] | --all) [-y|--yes] [--control-socket <path>]

  Remove one, several, or all locally cached models (as shown by `genie model ls`)
  and prune any unreferenced shared HF blobs while strictly preserving
  `datasets--*` and other cached models. Prompts for confirmation before
  deleting unless `-y`/`--yes` is passed.

  --all                     remove every locally cached model
  -y, --yes                 skip interactive confirmation prompt
  --control-socket <path>   override control UDS path used to check if a model
                            is currently attached to a running Genie service
                            (env: GENIE_CONTROL_SOCKET)
";

const CACHE_USAGE: &str = "\
genie cache [<subcommand>] [options]

Commands:
  ls       List SSD cold-tier prefix caches and their disk usage (default)
  rm       Remove one, several, or all SSD prefix caches (asks for confirmation)

Run 'genie cache' (or 'genie cache -w') to list caches, or
'genie cache <subcommand> --help' for detailed options.
";

const CACHE_LS_USAGE: &str = "\
genie cache [ls] [-w|--watch] [--interval <duration>] [--prefix-cache-cold-dir <path>]
  (aliases: genie cache, genie cache list)

  List SSD cold-tier prefix cache scopes under `~/.cache/genie/prefix-cache`
  (or the active LaunchAgent / `--prefix-cache-cold-dir` directory), showing
  short cache ID, model label, entry count, chunk count, disk size, and last
  update time.

  -w, --watch                      continuously refresh until Ctrl-C
  -n, --interval <duration>        refresh interval for --watch (default: 1s,
                                   min: 200ms; e.g. 500ms, 1s, 2s)
  --prefix-cache-cold-dir <path>   inspect a custom prefix cache directory
                                   (env: GENIE_PREFIX_CACHE_COLD_DIR)
";

const CACHE_RM_USAGE: &str = "\
genie cache rm (<id|model>... | --all) [-y|--yes]
               [--prefix-cache-cold-dir <path>] [--control-socket <path>]
  (alias: genie cache remove)

  Remove one, several, or all SSD cold-tier prefix caches (as shown by
  `genie cache ls`). Accepts a full cache ID, a unique ID prefix, or a unique
  model label. Prompts for confirmation before deleting unless `-y`/`--yes`
  is passed.

  --all                            remove every prefix cache under the root
  -y, --yes                        skip interactive confirmation prompt
  --prefix-cache-cold-dir <path>   target a custom prefix cache directory
                                   (env: GENIE_PREFIX_CACHE_COLD_DIR)
  --control-socket <path>          override control UDS path used to verify no
                                   loaded model is actively using the cache
                                   (env: GENIE_CONTROL_SOCKET)
";

const PLAN_USAGE: &str = "\
genie plan (--model <dir-or-gguf> | --model-hf <owner/repo[:variant][/subdir][@rev]> | <path-or-hf-repo>)
           [--gguf-shard <path> ... | --ple <path>]
           [--mmproj <path> | --no-vision]
           [--context <n|auto>] [--kv-format <bf16|int8|hqk4v3|fp32>]
           [--activation-format <bf16|int8|auto|fp32>]
           [--cached-state-format <exact|int8>] [--concurrency <n>]
           [--speculative <dir-or-gguf> | --speculative-hf <repo> | --no-speculative]
           [--no-prefix-cache] [--no-expert-streaming] [--json]

  Inspect this Mac's unified memory and GPU architecture alongside a local
  model directory, local `.gguf` shard, or remote Hugging Face repository
  (fetching only lightweight config.json and safetensors headers — no weights
  are downloaded), then print:
  - Safe UMA budget reserving >= 35% of total memory for macOS and other apps
  - Model weight footprint (GPU-resident vs disk-backed PLE/Engrams)
  - Recommended runtime configuration (context, KV/activation/state formats,
    concurrency) and rationale
  - Max configurable context matrix across BF16 KV and INT8 KV for c=1,2,4,8
  - Ready-to-run `genie attach` and `genie start` commands

  Any explicitly supplied option acts as a hard constraint so you can preview
  exact UMA headroom and achievable context under your preferred overrides.

  --model <dir-or-gguf>       local model directory or `.gguf` backbone shard
  --gguf-shard <path>         additional GGUF shard file (repeatable; alias:
                              --ple; env: GENIE_GGUF_SHARDS, GENIE_PLE)
  --mmproj <path>             include an explicit multimodal vision projector
                              GGUF in the UMA budget (env: GENIE_MMPROJ)
  --no-vision                 exclude vision projector auto-discovery from the
                              UMA budget (env: GENIE_NO_VISION=1)
  --model-hf <repo>           Hugging Face repo spec (`owner/repo[:variant][/subdir][@rev]`)
  --context <n|auto>          pin a target context window (default: model max,
                              capped at 256k)
  --kv-format <fmt>           pin KV cache precision (`bf16`, `int8`, `hqk4v3`, `fp32`)
  --activation-format <fmt>   pin prefill activation precision (`bf16`, `int8`,
                              `auto`, `fp32`)
  --cached-state-format <fmt> pin GDN prefix-cache snapshot format (`exact`, `int8`)
  --concurrency <n>           pin concurrent active request lanes (>= 1)
  --speculative <dir-or-gguf> include an external local drafter dir or `.gguf` in UMA budget
  --speculative-hf <repo>     include a remote HF safetensors drafter (metadata only)
  --no-speculative            exclude bundled `<model>/speculator/`,
                              `<model>/dflash2/`, or sibling `dspark-*.gguf`
                              drafter from UMA budget
  --no-prefix-cache           plan without hot prefix-cache residency
  --no-expert-streaming       plan with all MoE routed experts resident in UMA
                              (env: GENIE_NO_EXPERT_STREAMING=1)
  --speculative-lookup-window <n|k>
                              trailing suffix-lookup window (default: 128k; 0 disables)
  --no-speculative-lookup     plan with suffix lookup disabled
  --json                      emit machine-readable JSON instead of the report
";

const TRANSCRIBE_USAGE: &str = "\
genie transcribe (--model <directory> | --model-hf <owner/repo[/subdir][@rev]>)
                 <audio-path> [--language <iso|auto>]
                 [--transcript-mode <verbatim|clean>]
                 [--response-format <json|text|verbose_json|srt|vtt>]
                 [--timestamps <none|word|segment>]
                 [--timestamp-resolution <10ms|80ms>]
                 [--align <text>]

  Run offline speech-to-text transcription or standalone encoder-only forced
  alignment on an Apple Silicon Metal GPU using a `cohere_asr_v2` checkpoint.

  <audio-path>             path to an audio file (WAV, FLAC, MP3, M4A/AAC, OGG)
  --model <directory>      local ASR model directory
  --model-hf <repo>        Hugging Face Hub repo (`owner/repo[/subdir][@rev]`);
                           mutually exclusive with --model
  --language <iso|auto>    optional ISO-639-1 language code (ar, de, el, en, es,
                           fr, it, ja, ko, nl, pl, pt, vi, zh) or `auto`
  --transcript-mode <mode> verbatim (default) or clean
  --response-format <fmt>  json, text (default without --timestamps),
                           verbose_json (default with --timestamps), srt, or vtt
  --timestamps <mode>      none (default), word, or segment
  --timestamp-resolution <res>
                           10ms (default) or 80ms
  --align <text>           run standalone encoder-only forced alignment for
                           <text> and emit alignment JSON (skips the decoder)
";

const EVAL_PPL_USAGE: &str = "\
genie eval-ppl (<path-or-hf> | --model <dir-or-gguf> | --model-hf <owner/repo[:variant][/subdir][@rev]>)
               [--gguf-shard <path> ... | --ple <path>]
               --corpus <path> [--max-tokens <n>] [--kv-format <bf16|int8|hqk4v3|fp32>]
               [--activation-format <auto|bf16|int8|fp32>]

  Compute teacher-forced negative log-likelihood and perplexity over a UTF-8
  text corpus and print one JSON line to stdout:
    {\"perplexity\": <f64>, \"token_count\": <usize>, \"mean_nll\": <f64>}

  <path-or-hf>             local checkpoint directory, `.gguf` file, or HF repo spec
  --model <dir-or-gguf>    local checkpoint directory or `.gguf` shard file
  --gguf-shard <path>      additional GGUF shard file (repeatable; alias: --ple)
  --model-hf <repo>        Hugging Face Hub repo (`owner/repo[:variant][/subdir][@rev]`)
  --corpus <path>          UTF-8 text file evaluated with teacher forcing
  --max-tokens <n>         optional maximum tokenized corpus length (>= 2)
  --kv-format <fmt>        global KV cache precision: bf16 (default), int8, hqk4v3, or fp32
  --activation-format <f>  activation precision: auto (default), bf16, int8, or fp32
";

fn subcommand_usage(name: &str) -> Option<&'static str> {
    match name {
        "plan" => Some(PLAN_USAGE),
        "generate" => Some(GENERATE_USAGE),
        "eval-ppl" => Some(EVAL_PPL_USAGE),
        "transcribe" => Some(TRANSCRIBE_USAGE),
        "serve" => Some(SERVE_USAGE),
        "start" => Some(START_USAGE),
        "attach" => Some(ATTACH_USAGE),
        "detach" => Some(DETACH_USAGE),
        "stop" => Some(STOP_USAGE),
        "ps" => Some(PS_USAGE),
        "logs" => Some(LOGS_USAGE),
        "model" => Some(MODEL_USAGE),
        "cache" => Some(CACHE_USAGE),
        "completion" => Some(COMPLETION_USAGE),
        _ => None,
    }
}

fn main() -> ExitCode {
    // Out-of-process isolated macOS AVFoundation video decode helper:
    // intercept BEFORE logging, tokio, or Metal initialization.
    if std::env::args().nth(1).as_deref() == Some(video::HELPER_SUBCOMMAND) {
        return ExitCode::from(video::run_helper_stdio() as u8);
    }
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("genie: {message}");
            ExitCode::FAILURE
        }
    }
}

/// The version of this binary and the digest of the kernel library it carries.
///
/// The version is the one the crate manifest declares, so the binary, the
/// artifact's file name and the generated `@gpustack/genie` npm package all read the same
/// string. The digest is the SHA-256 of the metallib bytes this binary
/// embeds, computed by the `metal` crate's own digest function: the crate
/// that embeds the bytes owns the rule that describes them.
///
/// The report touches no device, so it answers on a machine with no GPU and
/// on a machine with no repository tree.
fn version_report() -> String {
    let git_sha = option_env!("GENIE_GIT_SHA")
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "unknown");
    let mut lines = Vec::with_capacity(1 + metal::metallib::EMBEDDED_METALLIBS.len());
    match git_sha {
        Some(sha) => lines.push(format!("genie {} ({sha})", env!("CARGO_PKG_VERSION"))),
        None => lines.push(format!("genie {}", env!("CARGO_PKG_VERSION"))),
    }
    for lib in metal::metallib::EMBEDDED_METALLIBS {
        lines.push(format!(
            "{} sha256 {}",
            lib.label,
            metal::identity::sha256_hex(lib.bytes),
        ));
    }
    lines.join("\n")
}

#[cfg(test)]
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;
const DEFAULT_PREFIX_CACHE_TTL_MS: u64 = 1_800_000;
const EXPERT_CACHE_BYTES_ENV: &str = "GENIE_EXPERT_CACHE_BYTES";

/// Parse a non-negative integer byte size string with optional case-insensitive binary suffix
/// (`B`, `K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB`, `T`/`TB`/`TiB`).
fn parse_byte_size_u64(raw: &str, allow_zero: bool) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("byte size must not be empty".to_string());
    }
    let split = trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trimmed.len());
    let (num_str, suffix_raw) = trimmed.split_at(split);
    if num_str.is_empty() {
        return Err(format!("invalid byte size '{raw}'"));
    }
    let value = num_str
        .parse::<u64>()
        .map_err(|_| format!("byte size '{raw}' overflows u64"))?;
    let multiplier: u64 = match suffix_raw.trim().to_ascii_uppercase().as_str() {
        "" | "B" => 1,
        "K" | "KB" | "KIB" => 1024,
        "M" | "MB" | "MIB" => 1024 * 1024,
        "G" | "GB" | "GIB" => 1024 * 1024 * 1024,
        "T" | "TB" | "TIB" => 1024u64
            .checked_pow(4)
            .ok_or_else(|| format!("byte size '{raw}' overflows u64"))?,
        _ => return Err(format!("unknown byte-size suffix in '{raw}'")),
    };
    let bytes = value
        .checked_mul(multiplier)
        .ok_or_else(|| format!("byte size '{raw}' overflows u64"))?;
    if !allow_zero && bytes == 0 {
        return Err("byte size must be at least 1".to_string());
    }
    Ok(bytes)
}

/// Parse a positive byte size string with optional case-insensitive binary suffix
/// (`B`, `K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB`, `T`/`TB`/`TiB`).
fn parse_byte_size(raw: &str) -> Result<usize, String> {
    let bytes = parse_byte_size_u64(raw, false)?;
    usize::try_from(bytes).map_err(|_| format!("byte size '{raw}' overflows usize"))
}

/// Default `--cached-state-format` derived from `--kv-format` when the caller
/// did not explicitly specify `--cached-state-format` / `GENIE_CACHED_STATE_FORMAT`.
fn derive_cached_state_format(kv_format: KvFormat) -> engine::CachedStateFormat {
    match kv_format {
        KvFormat::Int8 | KvFormat::HqK4V3 => engine::CachedStateFormat::Int8,
        KvFormat::Bf16 | KvFormat::Fp32 => engine::CachedStateFormat::Exact,
    }
}

/// Resolve the routed MoE expert UMA residency policy from `--no-expert-streaming`
/// and the optional `GENIE_EXPERT_CACHE_BYTES` environment variable.
fn resolve_expert_residency_policy(
    disable_expert_streaming: bool,
    cache_bytes_env: Option<&str>,
) -> Result<inkling2::ExpertResidencyPolicy, String> {
    let cache_bytes_env = cache_bytes_env.map(str::trim).filter(|s| !s.is_empty());
    if disable_expert_streaming && cache_bytes_env.is_some() {
        return Err(
            "--no-expert-streaming cannot be combined with GENIE_EXPERT_CACHE_BYTES \
             (unset GENIE_EXPERT_CACHE_BYTES or omit --no-expert-streaming)"
                .to_string(),
        );
    }
    if disable_expert_streaming {
        return Ok(inkling2::ExpertResidencyPolicy::ForceResident);
    }
    if let Some(raw) = cache_bytes_env {
        let cap = parse_byte_size(raw).map_err(|err| format!("{EXPERT_CACHE_BYTES_ENV}: {err}"))?;
        return Ok(inkling2::ExpertResidencyPolicy::CappedBytes(cap));
    }
    Ok(inkling2::ExpertResidencyPolicy::Auto)
}

/// Total safetensors weight bytes in `directory`, falling back to `index.json`
/// or `model.safetensors.index.json` `metadata.total_size` when shards are absent.
#[cfg(test)]
fn directory_weight_bytes(directory: &Path) -> u64 {
    let mut shard_sum = 0u64;
    if let Ok(entries) = std::fs::read_dir(directory) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
                if let Ok(meta) = std::fs::metadata(&path) {
                    if meta.is_file() {
                        shard_sum = shard_sum.saturating_add(meta.len());
                    }
                }
            }
        }
    }
    if shard_sum > 0 {
        return shard_sum;
    }
    for index_name in ["index.json", "model.safetensors.index.json"] {
        if let Ok(doc) = std::fs::read_to_string(directory.join(index_name)) {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&doc) {
                if let Some(total) = value
                    .get("metadata")
                    .and_then(|meta| meta.get("total_size"))
                    .and_then(serde_json::Value::as_u64)
                {
                    return total;
                }
            }
        }
    }
    0
}

/// Colon/comma-separated auxiliary GGUF shard paths fallback environment variable.
const GGUF_SHARDS_ENV: &str = "GENIE_GGUF_SHARDS";

/// Single PLE/Engram GGUF shard path fallback environment variable.
const PLE_ENV: &str = "GENIE_PLE";

/// Single multimodal vision projector (`mmproj`) GGUF path fallback environment variable.
const MMPROJ_ENV: &str = "GENIE_MMPROJ";

/// Disable multimodal vision projector loading (`--no-vision`) environment variable.
const NO_VISION_ENV: &str = "GENIE_NO_VISION";

/// Detect whether `path` is a `.gguf` file on disk.
fn is_gguf_file_path(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

/// Detect whether `dir` directly contains at least one `.gguf` file.
fn dir_contains_gguf_files(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries
        .flatten()
        .any(|entry| is_gguf_file_path(&entry.path()))
}

/// Validate a local `--speculative` / `--draft-model` path accepting either a
/// safetensors drafter directory or a header-verified DSpark / DFly2.1 `.gguf` file.
fn validate_local_drafter_path(drafter: &Path) -> Result<(), String> {
    if drafter.is_dir() {
        return Ok(());
    }
    if is_gguf_file_path(drafter) {
        let is_dfly_hint = drafter
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(blocks::gguf::is_dfly_filename_hint);
        let file = blocks::gguf::GgufFile::open(drafter).map_err(|err| {
            let kind = if is_dfly_hint { "DFly2.1 " } else { "" };
            format!(
                "invalid GGUF {kind}speculative drafter '{}': {err}",
                drafter.display()
            )
        })?;
        if is_dfly_hint
            || file.metadata_str("general.architecture")
                == Some(hy4_flash::HY4_DFLY_GGUF_ARCHITECTURE)
        {
            blocks::gguf::inspect_dfly_gguf(drafter).map_err(|err| {
                format!(
                    "invalid GGUF DFly2.1 speculative drafter '{}': {err}",
                    drafter.display()
                )
            })?;
            return Ok(());
        }
        blocks::gguf::inspect_dspark_gguf(drafter).map_err(|err| {
            format!(
                "invalid GGUF speculative drafter '{}': {err}",
                drafter.display()
            )
        })?;
        return Ok(());
    }
    if drafter.is_file() {
        return Err(format!(
            "speculative drafter '{}' must be a drafter directory or a DSpark/DFly .gguf file",
            drafter.display()
        ));
    }
    Err(format!(
        "speculative drafter '{}' does not exist",
        drafter.display()
    ))
}

fn speculative_hf_gguf_error(spec: &hub::HfRepoSpec) -> String {
    format!(
        "--speculative-hf '{spec}' is only supported for safetensors drafters; for GGUF-only drafters, download a compatible drafter .gguf file locally and pass --speculative <path/to/drafter.gguf>"
    )
}

fn detect_local_gguf_architecture(path: &Path) -> Option<String> {
    if is_gguf_file_path(path) {
        return blocks::gguf::GgufFile::open(path)
            .ok()?
            .metadata_str("general.architecture")
            .map(str::to_string);
    }
    if path.is_dir() && !path.join("config.json").is_file() && dir_contains_gguf_files(path) {
        if let Ok(discovered) = blocks::gguf::discover_gguf_shards(path) {
            if let Some(primary) = discovered.backbone_shards.first() {
                return blocks::gguf::GgufFile::open(primary)
                    .ok()?
                    .metadata_str("general.architecture")
                    .map(str::to_string);
            }
        }
    }
    None
}

/// Detect whether `path` is a `hy_v4_flash` GGUF checkpoint (file or GGUF-only directory).
pub(crate) fn is_hy4_flash_gguf_model(path: &Path) -> bool {
    detect_local_gguf_architecture(path).as_deref() == Some(hy4_flash::HY4_GGUF_ARCHITECTURE)
}

/// Reject `--speculative-hf` when targeting a GGUF model whose architecture does
/// not support cross-format SafeTensors `DFlash2` drafters (`deepseek41` uses
/// DSpark `.gguf`, `hy_v4_flash` uses `dfly-*.gguf`), or when `--speculative-hf`
/// itself carries a GGUF `:variant` selector.
///
/// Cross-format SafeTensors `DFlash2` drafters are permitted on `qwen4exp`,
/// `nemochonk`, and `muse-glimmer` GGUF targets.
fn reject_speculative_hf_for_gguf_architecture(
    architecture: planner::ModelArchitecture,
    spec: &hub::HfRepoSpec,
) -> Result<(), String> {
    if spec.variant().is_some() {
        return Err(speculative_hf_gguf_error(spec));
    }
    match architecture {
        planner::ModelArchitecture::DeepSeekV4Flash => Err(format!(
            "--speculative-hf '{spec}' is only supported for safetensors drafters; for DeepSeek-V4.1-Flash GGUF models, download the DSpark .gguf file locally and pass --speculative <path/to/dspark-*.gguf>"
        )),
        planner::ModelArchitecture::Hy4Flash => Err(format!(
            "--speculative-hf '{spec}' is only supported for safetensors DFlash2 drafters; for Hy4.1-Flash GGUF models, use the bundled dfly-*.gguf sidecar or pass --speculative <path/to/dfly-*.gguf>"
        )),
        planner::ModelArchitecture::Qwen4Moe
        | planner::ModelArchitecture::MistralLarge5
        | planner::ModelArchitecture::MuseGlimmer => Ok(()),
        _ => Err(speculative_hf_gguf_error(spec)),
    }
}

fn reject_speculative_hf_for_gguf_model(
    model_path: &Path,
    drafter_hf: Option<&hub::HfRepoSpec>,
) -> Result<(), String> {
    let Some(spec) = drafter_hf else {
        return Ok(());
    };
    if is_deepseek_v4_flash_model(model_path) {
        return reject_speculative_hf_for_gguf_architecture(
            planner::ModelArchitecture::DeepSeekV4Flash,
            spec,
        );
    }
    if is_hy4_flash_gguf_model(model_path) {
        return reject_speculative_hf_for_gguf_architecture(
            planner::ModelArchitecture::Hy4Flash,
            spec,
        );
    }
    if is_qwen4_gguf_model(model_path) {
        return reject_speculative_hf_for_gguf_architecture(
            planner::ModelArchitecture::Qwen4Moe,
            spec,
        );
    }
    if mistral_large5::is_mistral_large5_gguf_path(model_path) {
        return reject_speculative_hf_for_gguf_architecture(
            planner::ModelArchitecture::MistralLarge5,
            spec,
        );
    }
    if muse_glimmer::is_muse_glimmer_gguf_path(model_path) {
        return reject_speculative_hf_for_gguf_architecture(
            planner::ModelArchitecture::MuseGlimmer,
            spec,
        );
    }
    if spec.variant().is_some() || is_gguf_file_path(model_path) {
        return Err(speculative_hf_gguf_error(spec));
    }
    Ok(())
}

/// Reject `--speculative-hf` upfront before any download when `--speculative-hf`
/// itself specifies a GGUF `:variant` selector (cross-format SafeTensors `DFlash2`
/// repos paired with GGUF `--model-hf` backbones are validated once the backbone
/// architecture is resolved).
fn reject_speculative_hf_for_hf_gguf_spec(
    _model_hf: Option<&hub::HfRepoSpec>,
    drafter_hf: Option<&hub::HfRepoSpec>,
) -> Result<(), String> {
    if let Some(spec) = drafter_hf {
        if spec.variant().is_some() {
            return Err(speculative_hf_gguf_error(spec));
        }
    }
    Ok(())
}

/// Detect whether `path` (a `.gguf` file or directory without `config.json`)
/// declares a `DeepSeek-V4.1-Flash` (`deepseek41`) checkpoint.
fn is_deepseek_v4_flash_model(path: &Path) -> bool {
    engine::is_deepseek_v4_flash_path(path)
}

/// Parse colon- or comma-separated paths from `GENIE_GGUF_SHARDS`.
fn parse_gguf_shards_env(raw: &str) -> Vec<PathBuf> {
    raw.split([':', ','])
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(PathBuf::from)
        .collect()
}

/// Resolve auxiliary GGUF shards (`--gguf-shard` / `--ple`), with explicit CLI
/// flags overriding `GENIE_GGUF_SHARDS` and `GENIE_PLE` environment fallbacks.
fn resolve_extra_gguf_shards(
    cli_shards: Vec<PathBuf>,
    env: &impl Fn(&str) -> Option<String>,
) -> Result<Vec<PathBuf>, String> {
    if !cli_shards.is_empty() {
        for shard in &cli_shards {
            if shard.as_os_str().is_empty() {
                return Err("--gguf-shard / --ple path must not be empty".to_string());
            }
        }
        return Ok(cli_shards);
    }
    let mut out = Vec::new();
    if let Some(raw) = env(GGUF_SHARDS_ENV) {
        out.extend(parse_gguf_shards_env(&raw));
    }
    if let Some(raw) = env(PLE_ENV) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let path = PathBuf::from(trimmed);
            if !out.contains(&path) {
                out.push(path);
            }
        }
    }
    Ok(out)
}

/// Reject blank `--mmproj` path values consistently across CLI parsers and
/// programmatic option resolution.
fn ensure_non_empty_mmproj_path(path: &Path) -> Result<(), String> {
    if path.to_string_lossy().trim().is_empty() {
        return Err("--mmproj path must not be empty".to_string());
    }
    Ok(())
}

/// Resolve `--mmproj` / `GENIE_MMPROJ` and `--no-vision` / `GENIE_NO_VISION`.
///
/// Precedence mirrors [`ExclusiveSource`]:
/// - Combining `--mmproj` and `--no-vision` on the CLI is rejected immediately.
/// - Combining `GENIE_MMPROJ` and `GENIE_NO_VISION=1` with neither CLI flag is rejected.
/// - Explicit CLI `--mmproj` overrides both `GENIE_MMPROJ` and `GENIE_NO_VISION`.
/// - Explicit CLI `--no-vision` overrides both `GENIE_NO_VISION` and `GENIE_MMPROJ`.
fn resolve_vision_mmproj_options(
    cli_mmproj: Option<PathBuf>,
    cli_no_vision: bool,
    env: &impl Fn(&str) -> Option<String>,
) -> Result<(Option<PathBuf>, bool), String> {
    if let Some(ref path) = cli_mmproj {
        ensure_non_empty_mmproj_path(path)?;
    }
    if cli_mmproj.is_some() && cli_no_vision {
        return Err("--mmproj and --no-vision cannot be combined".to_string());
    }

    let env_no_vision = match env(NO_VISION_ENV) {
        Some(raw) => parse_env_bool(NO_VISION_ENV, &raw)?,
        None => false,
    };
    let env_mmproj = env(MMPROJ_ENV).and_then(|raw| {
        let trimmed = raw.trim();
        (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
    });

    if cli_no_vision {
        return Ok((None, true));
    }
    if let Some(path) = cli_mmproj {
        return Ok((Some(path), false));
    }
    if env_mmproj.is_some() && env_no_vision {
        return Err(format!(
            "{MMPROJ_ENV} and {NO_VISION_ENV} cannot both be set \
             (--mmproj and --no-vision are mutually exclusive)"
        ));
    }
    Ok((env_mmproj, env_no_vision))
}

/// Validate an explicit `--mmproj` path exists, is a regular file, and parses
/// as a valid `mmproj` GGUF v3 header.
fn validate_mmproj_path(
    mmproj_path: Option<&Path>,
) -> Result<Option<blocks::gguf::MmprojHeaderMetadata>, String> {
    let Some(path) = mmproj_path else {
        return Ok(None);
    };
    ensure_non_empty_mmproj_path(path)?;
    if !path.is_file() {
        return Err(format!(
            "mmproj file '{}' does not exist or is not a regular file",
            path.display()
        ));
    }
    let meta = blocks::gguf::inspect_mmproj_gguf(path)
        .map_err(|err| format!("invalid --mmproj '{}': {err}", path.display()))?;
    Ok(Some(meta))
}

/// Validate an explicit `--mmproj` path and, for local `DeepSeek-V4.1-Flash`
/// or `qwen4exp` GGUF checkpoints, verify `projector_type` and `projection_dim`
/// compatibility.
fn validate_mmproj_for_local_model(
    model_path: &Path,
    extra_gguf_shards: &[PathBuf],
    mmproj_path: Option<&Path>,
) -> Result<(), String> {
    let Some(path) = mmproj_path else {
        return Ok(());
    };
    let Some(meta) = validate_mmproj_path(Some(path))? else {
        return Ok(());
    };
    if is_deepseek_v4_flash_model(model_path) {
        let shards = planner::open_local_gguf_shard_set(model_path, extra_gguf_shards)?;
        let cfg = deepseek_v4_flash::DeepSeekV4FlashConfig::from_shard_set(&shards)
            .map_err(|err| format!("cannot parse DeepSeek-V4.1-Flash GGUF metadata: {err}"))?;
        deepseek_v4_flash::DeepSeekV4VisionConfig::from_mmproj_metadata(&meta, cfg.hidden_size)
            .map_err(|err| format!("incompatible --mmproj '{}': {err}", path.display()))?;
    } else if is_qwen4_gguf_model(model_path) {
        let shards = planner::open_local_gguf_shard_set(model_path, extra_gguf_shards)?;
        let cfg = qwen4::Qwen4Config::from_gguf_shard_set(&shards)
            .map_err(|err| format!("cannot parse qwen4exp GGUF metadata: {err}"))?;
        let _ = planner::validate_qwen4_mmproj_header(path, &meta, cfg.text.hidden_size)?;
    } else if is_hy4_flash_gguf_model(model_path) {
        let shards = planner::open_local_gguf_shard_set(model_path, extra_gguf_shards)?;
        let cfg = hy4_flash::Hy4Config::from_gguf(&shards)
            .map_err(|err| format!("cannot parse hy_v4_flash GGUF metadata: {err}"))?;
        let file = blocks::gguf::GgufFile::open(path)
            .map_err(|err| format!("cannot open --mmproj '{}': {err}", path.display()))?;
        hy4_flash::Hy4VisionConfig::from_mmproj_gguf(&file, &meta, cfg.text.hidden_size)
            .map_err(|err| format!("incompatible --mmproj '{}': {err}", path.display()))?;
    } else if mistral_large5::is_mistral_large5_gguf_path(model_path) {
        let shards = planner::open_local_gguf_shard_set(model_path, extra_gguf_shards)?;
        let cfg = mistral_large5::MistralLarge5Config::from_gguf_shard_set(&shards)
            .map_err(|err| format!("cannot parse nemochonk GGUF metadata: {err}"))?;
        let file = blocks::gguf::GgufFile::open(path)
            .map_err(|err| format!("cannot open --mmproj '{}': {err}", path.display()))?;
        mistral_large5::MistralLarge5VisionConfig::from_mmproj_metadata(
            &meta,
            &file,
            cfg.text_config.hidden_size,
        )
        .map_err(|err| format!("incompatible --mmproj '{}': {err}", path.display()))?;
    } else if muse_glimmer::is_muse_glimmer_gguf_path(model_path) {
        let shards = planner::open_local_gguf_shard_set(model_path, extra_gguf_shards)?;
        let cfg = muse_glimmer::MuseGlimmerConfig::from_gguf_shard_set(&shards)
            .map_err(|err| format!("cannot parse muse-glimmer GGUF metadata: {err}"))?;
        let file = blocks::gguf::GgufFile::open(path)
            .map_err(|err| format!("cannot open --mmproj '{}': {err}", path.display()))?;
        muse_glimmer::MuseGlimmerVisionConfig::from_mmproj_gguf_with_metadata(
            &file,
            &meta,
            cfg.text_config.hidden_size,
        )
        .map_err(|err| format!("incompatible --mmproj '{}': {err}", path.display()))?;
    }
    Ok(())
}

/// Plan `--image` (and `--frames`) inputs for `qwen4exp` GGUF checkpoints
/// directly from `qwen3vl_merger` `mmproj` GGUF headers (no `config.json` needed).
fn plan_qwen4_gguf_visuals(
    model_path: &Path,
    extra_gguf_shards: &[PathBuf],
    mmproj_path: Option<&Path>,
    disable_vision: bool,
    visuals: &[VisualInput],
) -> Result<Vec<String>, String> {
    if disable_vision {
        return Err(
            "vision is disabled (--no-vision); remove --no-vision to use --image with qwen4exp GGUF"
                .to_string(),
        );
    }
    if visuals
        .iter()
        .any(|visual| visual.kind != VisualInputKind::Image)
    {
        return Err(
            "qwen4exp GGUF supports static --image inputs only (--frames is not supported)"
                .to_string(),
        );
    }
    let shards = planner::open_local_gguf_shard_set(model_path, extra_gguf_shards)?;
    let cfg = qwen4::Qwen4Config::from_gguf_shard_set(&shards)
        .map_err(|err| format!("cannot parse qwen4exp GGUF metadata: {err}"))?;

    let resolved_mmproj = if let Some(explicit) = mmproj_path {
        explicit.to_path_buf()
    } else {
        match blocks::gguf::discover_compatible_mmproj(
            model_path,
            qwen4::QWEN3VL_MERGER_PROJECTOR_TYPE,
            cfg.text.hidden_size,
        )
        .map_err(|err| format!("mmproj auto-discovery failed: {err}"))?
        {
            blocks::gguf::MmprojDiscovery::Disabled => {
                return Err(format!(
                    "qwen4exp GGUF requires a compatible {} mmproj GGUF file for --image inputs; pass --mmproj <path>",
                    qwen4::QWEN3VL_MERGER_PROJECTOR_TYPE,
                ));
            }
            blocks::gguf::MmprojDiscovery::Selected { path, .. } => path,
        }
    };

    let meta = blocks::gguf::inspect_mmproj_gguf(&resolved_mmproj)
        .map_err(|err| format!("invalid --mmproj '{}': {err}", resolved_mmproj.display()))?;
    let _ = planner::validate_qwen4_mmproj_header(&resolved_mmproj, &meta, cfg.text.hidden_size)?;
    let edge = |name: &str, value: usize| {
        u32::try_from(value).map_err(|_| format!("the mmproj's {name} {value} does not fit u32"))
    };
    let geometry = PatchGeometry::new(
        edge("patch_size", meta.patch_size)?,
        2,
        edge("spatial_merge_size", meta.projector_scale_factor)?,
    )
    .map_err(|err| format!("the mmproj's patch geometry refuses: {err}"))?;
    plan_visuals_with_config(visuals, geometry, None)
}

/// Plan `--image` (and `--frames` on `muse-glimmer`) inputs for `hy_v4_flash`,
/// `nemochonk`, and `muse-glimmer` GGUF checkpoints directly from their `mmproj`
/// GGUF headers (zero `config.json` read).
fn plan_multimodal_gguf_visuals(
    model_path: &Path,
    extra_gguf_shards: &[PathBuf],
    mmproj_path: Option<&Path>,
    disable_vision: bool,
    visuals: &[VisualInput],
) -> Result<Vec<String>, String> {
    let shards = planner::open_local_gguf_shard_set(model_path, extra_gguf_shards)?;
    let arch = shards
        .primary()
        .metadata_str("general.architecture")
        .unwrap_or("unknown");

    let (arch_label, expected_projector, hidden_size, allow_frames) = match arch {
        hy4_flash::HY4_GGUF_ARCHITECTURE => {
            let cfg = hy4_flash::Hy4Config::from_gguf(&shards)
                .map_err(|err| format!("cannot parse hy_v4_flash GGUF metadata: {err}"))?;
            (
                "hy_v4_flash GGUF",
                hy4_flash::HY4_MMPROJ_PROJECTOR_TYPE,
                cfg.text.hidden_size,
                false,
            )
        }
        mistral_large5::NEMOCHONK_GGUF_ARCHITECTURE => {
            let cfg = mistral_large5::MistralLarge5Config::from_gguf_shard_set(&shards)
                .map_err(|err| format!("cannot parse nemochonk GGUF metadata: {err}"))?;
            (
                "nemochonk GGUF",
                mistral_large5::PIXTRAL_MMPROJ_PROJECTOR_TYPE,
                cfg.text_config.hidden_size,
                false,
            )
        }
        muse_glimmer::GGUF_ARCHITECTURE => {
            let cfg = muse_glimmer::MuseGlimmerConfig::from_gguf_shard_set(&shards)
                .map_err(|err| format!("cannot parse muse-glimmer GGUF metadata: {err}"))?;
            (
                "muse-glimmer GGUF",
                muse_glimmer::GGUF_VISION_PROJECTOR_TYPE,
                cfg.text_config.hidden_size,
                true,
            )
        }
        other => {
            return Err(format!(
                "unsupported GGUF visual preflight architecture '{other}'"
            ));
        }
    };

    if disable_vision {
        return Err(format!(
            "vision is disabled (--no-vision); remove --no-vision to use --image with {arch_label}"
        ));
    }
    if !allow_frames
        && visuals
            .iter()
            .any(|visual| visual.kind != VisualInputKind::Image)
    {
        return Err(format!(
            "{arch_label} supports static --image inputs only (--frames is not supported)"
        ));
    }

    let resolved_mmproj = if let Some(explicit) = mmproj_path {
        explicit.to_path_buf()
    } else {
        match blocks::gguf::discover_compatible_mmproj(model_path, expected_projector, hidden_size)
            .map_err(|err| format!("mmproj auto-discovery failed: {err}"))?
        {
            blocks::gguf::MmprojDiscovery::Disabled => {
                return Err(format!(
                    "{arch_label} requires a compatible {expected_projector} mmproj GGUF file for visual inputs; pass --mmproj <path>"
                ));
            }
            blocks::gguf::MmprojDiscovery::Selected { path, .. } => path,
        }
    };

    let meta = blocks::gguf::inspect_mmproj_gguf(&resolved_mmproj)
        .map_err(|err| format!("invalid --mmproj '{}': {err}", resolved_mmproj.display()))?;
    let mm_file = blocks::gguf::GgufFile::open(&resolved_mmproj).map_err(|err| {
        format!(
            "cannot open --mmproj '{}': {err}",
            resolved_mmproj.display()
        )
    })?;
    match arch {
        hy4_flash::HY4_GGUF_ARCHITECTURE => {
            hy4_flash::Hy4VisionConfig::from_mmproj_metadata(&meta, hidden_size).map_err(
                |err| {
                    format!(
                        "incompatible --mmproj '{}': {err}",
                        resolved_mmproj.display()
                    )
                },
            )?;
        }
        mistral_large5::NEMOCHONK_GGUF_ARCHITECTURE => {
            mistral_large5::MistralLarge5VisionConfig::from_mmproj_metadata(
                &meta,
                &mm_file,
                hidden_size,
            )
            .map_err(|err| {
                format!(
                    "incompatible --mmproj '{}': {err}",
                    resolved_mmproj.display()
                )
            })?;
        }
        muse_glimmer::GGUF_ARCHITECTURE => {
            muse_glimmer::MuseGlimmerVisionConfig::from_mmproj_gguf_with_metadata(
                &mm_file,
                &meta,
                hidden_size,
            )
            .map_err(|err| {
                format!(
                    "incompatible --mmproj '{}': {err}",
                    resolved_mmproj.display()
                )
            })?;
        }
        _ => {}
    }

    let edge = |name: &str, value: usize| {
        u32::try_from(value).map_err(|_| format!("the mmproj's {name} {value} does not fit u32"))
    };
    let merge_size = meta
        .spatial_merge_size
        .unwrap_or(meta.projector_scale_factor)
        .max(1);
    let geometry = PatchGeometry::new(
        edge("patch_size", meta.patch_size)?,
        2,
        edge("spatial_merge_size", merge_size)?,
    )
    .map_err(|err| format!("the mmproj's patch geometry refuses: {err}"))?;
    plan_visuals_with_config(visuals, geometry, None)
}

/// Plan static `--image` inputs for `DeepSeek-V4.1-Flash` (`deepseek41v`)
/// directly from GGUF headers and image file headers (no `config.json` needed).
fn plan_deepseek_v4_visuals(
    model_path: &Path,
    extra_gguf_shards: &[PathBuf],
    mmproj_path: Option<&Path>,
    disable_vision: bool,
    visuals: &[VisualInput],
) -> Result<Vec<String>, String> {
    if disable_vision {
        return Err(
            "vision is disabled (--no-vision); remove --no-vision to use --image with DeepSeek-V4.1-Flash"
                .to_string(),
        );
    }
    if visuals
        .iter()
        .any(|visual| visual.kind != VisualInputKind::Image)
    {
        return Err(
            "DeepSeek-V4.1-Flash (deepseek41v) supports static --image inputs only (--frames is not supported)"
                .to_string(),
        );
    }
    if visuals.len() > engine::DEFAULT_MAX_IMAGES {
        return Err(format!(
            "the visual plans are refused: {} images requested, limit is {}",
            visuals.len(),
            engine::DEFAULT_MAX_IMAGES
        ));
    }

    let shards =
        deepseek_v4_flash::DeepSeekV4FlashWeights::open_shard_set(model_path, extra_gguf_shards)
            .map_err(|err| format!("cannot inspect DeepSeek-V4.1-Flash shards: {err}"))?;
    let cfg = deepseek_v4_flash::DeepSeekV4FlashConfig::from_shard_set(&shards)
        .map_err(|err| format!("cannot parse DeepSeek-V4.1-Flash GGUF metadata: {err}"))?;

    let resolved_mmproj = if let Some(explicit) = mmproj_path {
        explicit.to_path_buf()
    } else {
        match blocks::gguf::discover_compatible_mmproj(
            model_path,
            deepseek_v4_flash::VISION_PROJECTOR_TYPE,
            cfg.hidden_size,
        )
        .map_err(|err| format!("mmproj auto-discovery failed: {err}"))?
        {
            blocks::gguf::MmprojDiscovery::Disabled => {
                return Err(
                    "DeepSeek-V4.1-Flash requires a compatible deepseek41v mmproj GGUF file for --image inputs; pass --mmproj <path>"
                        .to_string(),
                );
            }
            blocks::gguf::MmprojDiscovery::Selected { path, .. } => path,
        }
    };

    let meta = blocks::gguf::inspect_mmproj_gguf(&resolved_mmproj)
        .map_err(|err| format!("invalid --mmproj '{}': {err}", resolved_mmproj.display()))?;
    let vision_cfg =
        deepseek_v4_flash::DeepSeekV4VisionConfig::from_mmproj_metadata(&meta, cfg.hidden_size)
            .map_err(|err| {
                format!(
                    "incompatible --mmproj '{}': {err}",
                    resolved_mmproj.display()
                )
            })?;
    let preprocess_cfg = vision_cfg.preprocess_config();

    let mut lines = Vec::with_capacity(visuals.len() + 1);
    let mut total_tokens = 0usize;
    for (index, input) in visuals.iter().enumerate() {
        let dimensions = probe_source(&input.source)?;
        let grid =
            deepseek_v4_flash::plan_grid(dimensions.width, dimensions.height, &preprocess_cfg)
                .map_err(|err| named_refusal(input.source.display(), err))?;
        total_tokens = total_tokens.saturating_add(grid.token_count);
        lines.push(format!(
            "visual plan {}: image {} source {}x{} planned {}x{} grid h={} w={} merged {}",
            index + 1,
            input.source.display(),
            dimensions.width,
            dimensions.height,
            grid.best_width,
            grid.best_height,
            grid.merged_rows,
            grid.merged_cols,
            grid.token_count,
        ));
    }
    lines.push(format!(
        "visual plan request: {}, 0 sequences, {total_tokens} vision tokens",
        counted(visuals.len() as u64, "image"),
    ));
    Ok(lines)
}

/// Validate a local `--model` path (directory or `.gguf` shard file) and any
/// explicit `--gguf-shard` / `--ple` auxiliary shard files.
fn validate_local_model_path_and_shards(
    model_path: &Path,
    extra_gguf_shards: &[PathBuf],
) -> Result<(), String> {
    validate_extra_gguf_shards(extra_gguf_shards)?;
    if model_path.is_file() {
        if !is_gguf_file_path(model_path) {
            return Err(format!(
                "model path '{}' is a file, not a model directory or .gguf shard",
                model_path.display()
            ));
        }
        if matches!(blocks::gguf::is_ple_only_shard(model_path), Ok(true)) {
            return Err(format!(
                "'{}' is a PLE-only Engram shard ({}); pass the backbone .gguf shard to --model and this file to --ple / --gguf-shard",
                model_path.display(),
                blocks::gguf::PLE_TENSOR_NAME,
            ));
        }
        if let Ok(file) = blocks::gguf::GgufFile::open(model_path) {
            if file.is_mmproj() {
                return Err(format!(
                    "'{}' is a multimodal vision projector (mmproj) GGUF file; pass the backbone .gguf shard to --model and this file to --mmproj",
                    model_path.display(),
                ));
            }
            if file.is_speculator_draft() {
                return Err(planner::format_speculator_draft_as_model_error(
                    &model_path.display().to_string(),
                    &file,
                ));
            }
        }
        blocks::gguf::discover_gguf_shards_with_auxiliary(model_path, extra_gguf_shards)
            .map_err(|err| planner::format_gguf_discovery_error(&err))?;
        return Ok(());
    }
    if model_path.is_dir() {
        if !model_path.join("config.json").is_file() && dir_contains_gguf_files(model_path) {
            blocks::gguf::discover_gguf_shards_with_auxiliary(model_path, extra_gguf_shards)
                .map_err(|err| planner::format_gguf_discovery_error(&err))?;
        }
        return Ok(());
    }
    Err(format!(
        "model directory or GGUF shard '{}' does not exist",
        model_path.display()
    ))
}

/// Validate every explicit `--gguf-shard` / `--ple` path exists and parses as GGUF v3.
fn validate_extra_gguf_shards(extra_gguf_shards: &[PathBuf]) -> Result<(), String> {
    for shard in extra_gguf_shards {
        if shard.as_os_str().is_empty() {
            return Err("--gguf-shard / --ple path must not be empty".to_string());
        }
        if !shard.is_file() {
            return Err(format!(
                "GGUF shard file '{}' does not exist",
                shard.display()
            ));
        }
        blocks::gguf::GgufFile::open(shard)
            .map_err(|err| format!("invalid GGUF shard '{}': {err}", shard.display()))?;
    }
    Ok(())
}

/// Validate CLI `--reasoning-effort` against the unified `1..=100`, `0`/`off`/`none`,
/// and `low`/`medium`/`high`/`xhigh`/`max` contract.
fn parse_cli_reasoning_effort(raw: &str) -> Result<String, String> {
    deepseek_v4_flash::parse_reasoning_effort(raw)
        .map_err(|err| format!("--reasoning-effort: {err}"))?;
    Ok(raw.trim().to_string())
}

/// Apply CLI `--reasoning-effort` onto an [`engine::GenerationRequest`].
fn apply_generate_reasoning_effort(
    req: &mut engine::GenerationRequest,
    is_deepseek_v4_flash: bool,
    reasoning_effort: Option<&str>,
) -> Result<(), String> {
    let Some(raw) = reasoning_effort else {
        return Ok(());
    };
    if is_deepseek_v4_flash {
        let effort = deepseek_v4_flash::parse_reasoning_effort(raw)
            .map_err(|err| format!("--reasoning-effort: {err}"))?;
        if req.messages.is_empty() {
            if let Some(prompt) = req.prompt.take() {
                req.messages = vec![engine::Message::new(engine::Role::User, prompt)];
            }
        }
        match effort {
            deepseek_v4_flash::ReasoningEffort::Disabled => {
                req.enable_thinking = Some(false);
                req.reasoning_effort = None;
            }
            deepseek_v4_flash::ReasoningEffort::Numeric(level) => {
                req.enable_thinking = None;
                req.reasoning_effort = Some(level.to_string());
            }
        }
    } else {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "0" | "off" | "none" | "no_think" => {
                req.enable_thinking = Some(false);
                req.reasoning_effort = None;
            }
            _ if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) => {
                return Err(format!(
                    "--reasoning-effort: numeric level '{trimmed}' is only supported on \
                     DeepSeek-V4.1 models; use one of: off, none, minimal, low, medium, high, xhigh, max"
                ));
            }
            _ => {
                req.reasoning_effort = Some(trimmed.to_string());
            }
        }
    }
    Ok(())
}

/// Detect whether `directory` declares a `Hy4-flash` (`hy_v4_flash`) SafeTensors or GGUF checkpoint.
fn is_hy4_flash_model(directory: &Path) -> bool {
    engine::is_hy4_flash_directory(directory) || is_hy4_flash_gguf_model(directory)
}

/// Detect whether `directory/config.json` declares a `minicpm5_moe` checkpoint.
fn is_minicpm5_model(directory: &Path) -> bool {
    engine::is_minicpm5_directory(directory)
}

/// Detect whether `directory` declares a `Qwen4` (`qwen4_moe` / `qwen4_moe_text` or `qwen4exp` GGUF) checkpoint.
fn is_qwen4_model(directory: &Path) -> bool {
    engine::is_qwen4_directory(directory)
}

/// Detect whether `path` is a `qwen4exp` GGUF checkpoint (file or directory without SafeTensors `config.json`).
fn is_qwen4_gguf_model(path: &Path) -> bool {
    !qwen4::config::is_qwen4_directory(path) && is_qwen4_model(path)
}

/// Detect whether `directory/config.json` declares a `Clover` (`clover_moe`) checkpoint.
fn is_clover_model(directory: &Path) -> bool {
    engine::is_clover_directory(directory)
}

/// Detect whether `directory` declares a `muse_glimmer` SafeTensors or GGUF checkpoint.
fn is_muse_glimmer_model(directory: &Path) -> bool {
    engine::is_muse_glimmer_directory(directory)
        || muse_glimmer::is_muse_glimmer_gguf_path(directory)
}

/// Detect whether `directory` declares a `mistral_large5` SafeTensors or `nemochonk` GGUF checkpoint.
fn is_mistral_large5_model(directory: &Path) -> bool {
    engine::is_mistral_large5_directory(directory)
        || mistral_large5::is_mistral_large5_gguf_path(directory)
}

/// Detect whether `directory/config.json` declares an `Inkling2Loop` checkpoint.
fn is_inkling2_model(directory: &Path) -> bool {
    let Ok(doc) = std::fs::read_to_string(directory.join("config.json")) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&doc) else {
        return false;
    };
    let top_type = val.get("model_type").and_then(serde_json::Value::as_str);
    if matches!(
        top_type,
        Some(inkling2::MODEL_TYPE | inkling2::TEXT_MODEL_TYPE)
    ) {
        return true;
    }
    let text_type = val
        .get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(serde_json::Value::as_str);
    matches!(
        text_type,
        Some(inkling2::MODEL_TYPE | inkling2::TEXT_MODEL_TYPE)
    )
}

/// Waiting intake queue capacity derived from `--concurrency` so short agent
/// bursts queue cleanly while active GPU execution stays strictly bounded.
fn serve_queue_capacity(concurrency: usize) -> usize {
    concurrency.saturating_mul(4).max(16)
}

/// Parse `--context <n|auto>` (`None` selects automatic UMA-aware sizing).
fn parse_context_arg(raw: &str) -> Result<Option<usize>, String> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    if let Ok(value) = trimmed.parse::<usize>() {
        return Ok(Some(value));
    }
    let lower = trimmed.to_ascii_lowercase();
    let (num_str, mult) = if let Some(prefix) = lower.strip_suffix('k') {
        (prefix, 1024usize)
    } else if let Some(prefix) = lower.strip_suffix('m') {
        (prefix, 1024usize * 1024)
    } else {
        return Err("--context needs a number (optional k/m suffix) or \"auto\"".to_string());
    };
    let count = num_str
        .parse::<usize>()
        .map_err(|_| "--context needs a number (optional k/m suffix) or \"auto\"".to_string())?;
    count
        .checked_mul(mult)
        .map(Some)
        .ok_or_else(|| format!("--context value '{raw}' overflows usize"))
}

/// Model or drafter weight source: either a local directory or a Hugging Face Hub repo spec.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ModelSource {
    LocalDir(PathBuf),
    HfRepo(hub::HfRepoSpec),
}

impl ModelSource {
    fn hf_spec(&self) -> Option<&hub::HfRepoSpec> {
        match self {
            Self::LocalDir(_) => None,
            Self::HfRepo(spec) => Some(spec),
        }
    }
}

/// Tracks a mutually exclusive local-path vs Hugging Face repo flag pair while
/// keeping environment-derived values distinct from explicit CLI overrides.
#[derive(Debug, Default)]
struct ExclusiveSource {
    env_local: Option<PathBuf>,
    env_hf_raw: Option<String>,
    cli_local: Option<PathBuf>,
    cli_hf_raw: Option<String>,
}

impl ExclusiveSource {
    fn set_local(&mut self, path: PathBuf, is_cli: bool) {
        if is_cli {
            self.cli_local = Some(path);
        } else {
            self.env_local = Some(path);
        }
    }

    fn set_hf(&mut self, raw: String, is_cli: bool) {
        if is_cli {
            self.cli_hf_raw = Some(raw);
        } else {
            self.env_hf_raw = Some(raw);
        }
    }

    fn resolve(
        self,
        local_flag: &str,
        hf_flag: &str,
        local_env: &str,
        hf_env: &str,
    ) -> Result<Option<ModelSource>, String> {
        if self.cli_local.is_some() && self.cli_hf_raw.is_some() {
            return Err(format!("{local_flag} and {hf_flag} cannot be combined"));
        }
        if let Some(path) = self.cli_local {
            return Ok(Some(ModelSource::LocalDir(path)));
        }
        if let Some(raw) = self.cli_hf_raw {
            let spec = hub::parse_hf_repo_spec(&raw).map_err(|err| format!("{hf_flag}: {err}"))?;
            return Ok(Some(ModelSource::HfRepo(spec)));
        }
        if self.env_local.is_some() && self.env_hf_raw.is_some() {
            return Err(format!(
                "{local_env} and {hf_env} cannot both be set \
                 ({local_flag} and {hf_flag} are mutually exclusive)"
            ));
        }
        if let Some(path) = self.env_local {
            return Ok(Some(ModelSource::LocalDir(path)));
        }
        if let Some(raw) = self.env_hf_raw {
            let spec = hub::parse_hf_repo_spec(&raw).map_err(|err| format!("{hf_env}: {err}"))?;
            return Ok(Some(ModelSource::HfRepo(spec)));
        }
        Ok(None)
    }
}

/// The parsed command line.
#[derive(Debug)]
struct Options {
    model: ModelSource,
    extra_gguf_shards: Vec<PathBuf>,
    mmproj_path: Option<PathBuf>,
    disable_vision: bool,
    prompt: String,
    max_tokens: usize,
    context: Option<usize>,
    reasoning_effort: Option<String>,
    kv_format: KvFormat,
    kv_format_explicit: bool,
    activation_format: engine::ActivationFormat,
    activation_format_explicit: bool,
    cached_state_format: engine::CachedStateFormat,
    cached_state_format_explicit: bool,
    kv_pool_bytes: Option<u64>,
    /// Disable the startup-frozen Neural Engine prefill lane (`--no-ane-accelerate`).
    disable_ane_accelerate: bool,
    /// Disable automatic UMA-aware NVMe streaming for sparse MoE routed experts
    /// (`--no-expert-streaming` / `GENIE_NO_EXPERT_STREAMING=1`).
    disable_expert_streaming: bool,
    /// Disable asynchronous CPU/GPU/ANE pipeline scheduling
    /// (`--no-async-schedule` / `GENIE_NO_ASYNC_SCHEDULE=1`).
    disable_async_schedule: bool,
    /// When `true`, requests with `ignore_eos = true` mask EOS logits to `-inf`
    /// (`--mask-eos-on-ignore-eos` / `GENIE_MASK_EOS_ON_IGNORE_EOS=1`).
    mask_eos_on_ignore_eos: bool,
    /// Optional speculative decoding flags for `genie generate`.
    speculative: SpeculativeFlags,
    /// The visual inputs, in the order the command line gave them. Empty is a
    /// text-only request, which is the path this command took before visual
    /// inputs existed.
    visuals: Vec<VisualInput>,
}

fn run(arguments: &[String]) -> Result<(), String> {
    let Some(first) = arguments.first() else {
        return Err(format!("no subcommand given\n\n{TOP_LEVEL_USAGE}"));
    };
    if first == "--help" || first == "-h" {
        print!("{TOP_LEVEL_USAGE}");
        return Ok(());
    }
    if first == "help" {
        if let Some(sub) = arguments.get(1) {
            if let Some(help) = subcommand_usage(sub) {
                print!("{help}");
                return Ok(());
            }
            return Err(format!("unknown subcommand '{sub}'\n\n{TOP_LEVEL_USAGE}"));
        }
        print!("{TOP_LEVEL_USAGE}");
        return Ok(());
    }
    if first == "--version" || first == "-V" {
        println!("{}", version_report());
        return Ok(());
    }
    if first == "plan" {
        return plan_command(&arguments[1..]);
    }
    if first == "eval-ppl" {
        return eval_ppl_command(&arguments[1..]);
    }
    if first == "transcribe" {
        return transcribe_command(&arguments[1..]);
    }
    if first == "serve" {
        return serve_command(&arguments[1..]);
    }
    if first == "start" {
        return start_command(&arguments[1..]);
    }
    if first == "attach" {
        return attach_command(&arguments[1..]);
    }
    if first == "detach" {
        return detach_command(&arguments[1..]);
    }
    if first == "stop" {
        return stop_command(&arguments[1..]);
    }
    if first == "ps" {
        return ps_command(&arguments[1..]);
    }
    if first == "logs" {
        return logs_command(&arguments[1..]);
    }
    if first == "model" {
        return model_command(&arguments[1..]);
    }
    if first == "cache" {
        return cache_command(&arguments[1..]);
    }
    if first == "completion" {
        return completion_command(&arguments[1..]);
    }
    if first != "generate" {
        return Err(format!("unknown subcommand '{first}'\n\n{TOP_LEVEL_USAGE}"));
    }
    if arguments[1..].iter().any(|a| a == "--help" || a == "-h") {
        print!("{GENERATE_USAGE}");
        return Ok(());
    }
    let mut options = parse_with_env(&arguments[1..], env_lookup)?;
    let expert_residency = resolve_expert_residency_policy(
        options.disable_expert_streaming,
        env_lookup(EXPERT_CACHE_BYTES_ENV).as_deref(),
    )?;

    if let ModelSource::LocalDir(local_model) = &options.model {
        reject_speculative_hf_for_gguf_model(local_model, options.speculative.drafter_hf.as_ref())?;
    }
    reject_speculative_hf_for_hf_gguf_spec(
        options.model.hf_spec(),
        options.speculative.drafter_hf.as_ref(),
    )?;
    if let Some(ref drafter) = options.speculative.drafter {
        validate_local_drafter_path(drafter)?;
    }

    // Resolve any Hugging Face model/drafter specs via a single lightweight
    // tokio runtime into the standard HF Hub cache before opening weights.
    let drafter_hf_spec = if options.visuals.is_empty() {
        options.speculative.drafter_hf.as_ref()
    } else {
        None
    };
    let download_options = hub::HfDownloadOptions {
        skip_bundled_drafter: options.speculative.disabled
            || options.speculative.drafter.is_some()
            || drafter_hf_spec.is_some(),
        ..Default::default()
    };
    let (downloaded_model, downloaded_drafter) =
        hub::download_hf_model_specs_blocking_with_options(
            options.model.hf_spec(),
            drafter_hf_spec,
            &download_options,
        )
        .map_err(|err| err.to_string())?;
    let model_dir = match (&options.model, downloaded_model) {
        (ModelSource::LocalDir(path), _) => path.clone(),
        (ModelSource::HfRepo(_), Some(resolved)) => {
            let (merged_shards, merged_mmproj) = planner::merge_resolved_hf_aux(
                &resolved,
                &options.extra_gguf_shards,
                options.mmproj_path.as_deref(),
                options.disable_vision,
            );
            options.extra_gguf_shards = merged_shards;
            options.mmproj_path = merged_mmproj;
            options.speculative.hf_bundled_drafter = planner::merge_resolved_hf_drafter(
                &resolved,
                options.speculative.drafter.as_deref(),
                options.speculative.drafter_hf.as_ref(),
                options.speculative.disabled,
            );
            resolved.primary_path
        }
        (ModelSource::HfRepo(_), None) => unreachable!("HF model spec must resolve to a path"),
    };
    validate_local_model_path_and_shards(&model_dir, &options.extra_gguf_shards)?;
    validate_mmproj_for_local_model(
        &model_dir,
        &options.extra_gguf_shards,
        options.mmproj_path.as_deref(),
    )?;
    guard_generate_model_dir(&model_dir)?;
    reject_speculative_hf_for_gguf_model(&model_dir, options.speculative.drafter_hf.as_ref())?;
    if let Some(drafter) = downloaded_drafter {
        options.speculative.drafter = Some(drafter.primary_path);
        options.speculative.drafter_hf = None;
    }

    // A visual command line is planned and reported before the tokenizer or the
    // weights are touched, so an over-limit plan is refused without a model
    // ever being loaded, and a plan inside the bounds says what it is before
    // anything claims to have run it. A text-only request runs none of this.
    if !options.visuals.is_empty() {
        if is_deepseek_v4_flash_model(&model_dir) {
            for line in plan_deepseek_v4_visuals(
                &model_dir,
                &options.extra_gguf_shards,
                options.mmproj_path.as_deref(),
                options.disable_vision,
                &options.visuals,
            )? {
                eprintln!("genie: {line}");
            }
        } else if is_qwen4_gguf_model(&model_dir) {
            for line in plan_qwen4_gguf_visuals(
                &model_dir,
                &options.extra_gguf_shards,
                options.mmproj_path.as_deref(),
                options.disable_vision,
                &options.visuals,
            )? {
                eprintln!("genie: {line}");
            }
        } else if is_hy4_flash_gguf_model(&model_dir)
            || mistral_large5::is_mistral_large5_gguf_path(&model_dir)
            || muse_glimmer::is_muse_glimmer_gguf_path(&model_dir)
        {
            for line in plan_multimodal_gguf_visuals(
                &model_dir,
                &options.extra_gguf_shards,
                options.mmproj_path.as_deref(),
                options.disable_vision,
                &options.visuals,
            )? {
                eprintln!("genie: {line}");
            }
        } else {
            for line in plan_visuals_with_config(
                &options.visuals,
                patch_geometry(&model_dir)?,
                vision_processor_config(&model_dir)?,
            )? {
                eprintln!("genie: {line}");
            }
            if !is_hy4_flash_model(&model_dir)
                && !is_qwen4_model(&model_dir)
                && !is_muse_glimmer_model(&model_dir)
                && !is_mistral_large5_model(&model_dir)
            {
                return Err(refuse_visual_inference());
            }
            if (is_hy4_flash_model(&model_dir) || is_mistral_large5_model(&model_dir))
                && options
                    .visuals
                    .iter()
                    .any(|v| v.kind != VisualInputKind::Image)
            {
                return Err(
                    "this model currently supports --image inputs only (--frames is not supported)"
                        .to_string(),
                );
            }
        }
    }

    if is_qwen4_model(&model_dir)
        || is_muse_glimmer_model(&model_dir)
        || is_mistral_large5_model(&model_dir)
    {
        let spec_config = options
            .speculative
            .clone()
            .into_config_for_model(&model_dir)?;
        return generate_via_engine(&model_dir, &options, spec_config, expert_residency);
    }

    if is_hy4_flash_model(&model_dir)
        || is_minicpm5_model(&model_dir)
        || is_clover_model(&model_dir)
        || is_deepseek_v4_flash_model(&model_dir)
    {
        let spec_config = options
            .speculative
            .clone()
            .into_config_for_model(&model_dir)?;
        return generate_via_engine(&model_dir, &options, spec_config, expert_residency);
    }

    let tokenizer_document = std::fs::read_to_string(model_dir.join("tokenizer.json"))
        .map_err(|error| format!("cannot read the tokenizer: {error}"))?;
    let tokenizer = Tokenizer::from_json(&tokenizer_document)
        .map_err(|error| format!("cannot use the tokenizer: {error}"))?;

    let prompt = tokenizer
        .encode(&options.prompt)
        .map_err(|error| format!("cannot tokenize the prompt: {error}"))?;
    if prompt.is_empty() {
        return Err("the prompt produced no tokens".to_string());
    }

    let spec_config = options
        .speculative
        .clone()
        .into_config_for_model(&model_dir)?;

    if is_inkling2_model(&model_dir) {
        return generate_inkling2(
            &model_dir,
            &options,
            &tokenizer,
            &prompt,
            spec_config,
            expert_residency,
        );
    }
    if let Some(scfg) = spec_config {
        return generate_via_engine(&model_dir, &options, Some(scfg), expert_residency);
    }
    if !options.speculative.disabled && qwen3_5::Weights::has_mtp_weights(&model_dir) {
        return generate_via_engine(&model_dir, &options, None, expert_residency);
    }

    let model_label = match &options.model {
        ModelSource::HfRepo(spec) => spec.to_string(),
        ModelSource::LocalDir(_) => model_dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| model_dir.display().to_string()),
    };
    eprintln!(
        "genie: loading {} layers from {}",
        model_label,
        model_dir.display()
    );
    let resolved_gen = resolve_generate_plan(&model_dir, &options, None, 0, expert_residency)?;
    let context = resolved_gen.context;
    let kv_format = resolved_gen.kv_format;
    let activation_format = resolved_gen.activation_format;
    let pool_pages = options.kv_pool_bytes.and_then(|bytes| {
        let document = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
        let cfg = qwen3_5::config::Config::from_json(&document).ok()?;
        let slot_bytes = metal::kv_pool::KvPoolLayout::new(
            kv_format,
            cfg.text.full_attention_count(),
            DEFAULT_KV_PAGE_SIZE,
            cfg.text.num_key_value_heads,
            cfg.text.head_dim,
        )
        .ok()?
        .slot_bytes();
        (bytes as usize)
            .checked_div(slot_bytes)
            .map(|pages| pages.max(1))
    });
    let disable_ane_prefill = options.disable_ane_accelerate || options.disable_async_schedule;
    let startup_prefill_plan = metal::nn::system_prefill_acceleration(disable_ane_prefill);
    let mut model = Model::open_with_kv(
        &model_dir,
        context,
        if startup_prefill_plan == metal::routing::PrefillAccelerationPlan::Ane {
            metal::ane_ffn::KERNELS
        } else {
            &[]
        },
        false,
        kv_format,
        DEFAULT_KV_PAGE_SIZE,
        pool_pages,
    )
    .map_err(|error| format!("cannot open the model: {error}"))?;
    model.set_activation_format(activation_format);
    // Prefill acceleration is frozen once at startup from the device family,
    // cached Roofline calibration, `--no-ane-accelerate`, and `--no-async-schedule`.
    // Any build, verify, or runtime failure retires the ANE lane for the process's
    // life while generation continues on the GPU.
    let prefill_summary = if options.disable_ane_accelerate {
        engine::startup_log::PrefillAccelerationSummary::gpu_disabled_flag()
    } else if options.disable_async_schedule {
        engine::startup_log::PrefillAccelerationSummary::gpu_reason(
            "disabled (--no-async-schedule)",
        )
    } else if qwen3_5::Weights::is_uzu_directory(&model_dir) {
        engine::startup_log::PrefillAccelerationSummary::gpu_reason("rht-incoherence weights")
    } else if model.device().prefill_acceleration(false)
        != metal::routing::PrefillAccelerationPlan::Ane
    {
        engine::startup_log::PrefillAccelerationSummary::gpu_unsupported_family(
            model.device().architecture(),
        )
    } else {
        let outcome = ane::prefill::AnePrefillLane::install_auto(&mut model, Default::default());
        engine::startup_log::PrefillAccelerationSummary::from_ane_outcome(&outcome)
    };
    engine::startup_log::StartupEntryLog {
        device: engine::startup_log::DeviceSummary::from_device(model.device()),
        model: engine::startup_log::ModelSummary {
            model_type: qwen3_5::config::MODEL_TYPE.to_string(),
            topology: engine::startup_log::ModelTopology::Dense,
            context: model.context(),
            concurrency: 1,
        },
        precision: engine::startup_log::PrecisionSummary {
            weight_format: engine::startup_log::detect_weight_format(&model_dir),
            kv_format: model.kv_format().to_string(),
            activation_format: model.activation_format().to_string(),
        },
        prefill_acceleration: prefill_summary,
        experts: None,
        ple: None,
        speculative: engine::startup_log::SpeculativeSummary::Off {
            reason: if options.speculative.disabled {
                "disabled (--no-speculative)".to_string()
            } else {
                "no drafter".to_string()
            },
        },
        prefix_cache: engine::startup_log::PrefixCacheSummary::Off,
    }
    .emit();
    eprintln!(
        "genie: {} hidden, {} layers, {} full-attention every {} layers, kv={} ({:.1} MiB pool)",
        model.config().hidden_size,
        model.config().num_hidden_layers,
        model.config().full_attention_count(),
        model.config().full_attention_interval,
        model.kv_format(),
        model.kv_pool().total_bytes() as f64 / (1024.0 * 1024.0),
    );

    // The stop indices the model directory records (generation_config.json
    // plus config.json), so generation stops cleanly on both Genie converted
    // and mlx-community checkpoints.
    let eos = stop_tokens(&model_dir);

    let probe = std::env::var("GENIE_TRACE_PROBE").is_ok();
    if probe {
        eprintln!("genie: prompt tokens {prompt:?}");
    }

    // The prompt is fed in blocks, the way the server's prefill feeds it.
    //
    // A one-token forward reads every projection's whole weight for that one
    // token, so a prompt of a thousand tokens reads the weights a thousand
    // times over. The block reads them once for the block, and the block's
    // rows are the grid's dimension rather than a register array.
    //
    // The prompt's last token is fed by the step below, and that step's
    // prediction is the first generated one: the same token the one-token
    // path produced, because the block prefill writes the same state and the
    // same logits. `crates/models/qwen3_5/tests/block_prefill.rs` pins that.
    let last = prompt.len() - 1;
    let mut index = 0;
    let mut blocks = 0usize;
    while index < last {
        let rows = prefill_rows(model.context(), model.position(), last - index);
        if rows == 0 {
            return Err(format!(
                "the prompt could not be run: the context holds {} tokens and all of them are used",
                model.context()
            ));
        }
        label_forward(ForwardKind::PrefillBlock, rows);
        let chunk = &prompt[index..index + rows];
        if !model
            .try_forward_prefill_state_only(chunk)
            .map_err(|error| format!("the prompt could not be run: {error}"))?
        {
            model
                .forward_block(chunk, |_, _| Ok(()))
                .map_err(|error| format!("the prompt could not be run: {error}"))?;
        }
        index += rows;
        blocks += 1;
    }
    if probe {
        eprintln!("genie: the prompt was fed in {blocks} blocks");
    }
    label_forward(ForwardKind::DecodeStep, 1);
    let mut next = model
        .step(prompt[last])
        .map_err(|error| format!("the prompt could not be run: {error}"))?;
    if probe {
        print_logits(&model)?;
    }

    let mut emitted = 0usize;
    let out = &mut std::io::stdout().lock();
    // Generated bytes are held back until they form complete UTF-8, so a
    // character split across tokens is never written broken.
    let mut pending: Vec<u8> = Vec::new();
    while emitted < options.max_tokens {
        if eos.contains(&next) {
            break;
        }
        if probe {
            print_logits(&model)?;
        }
        eprintln!("genie: token {next}");
        let piece = tokenizer
            .decode_bytes(&[next])
            .map_err(|error| format!("cannot decode a token: {error}"))?;
        pending.extend_from_slice(&piece);
        emit_complete_utf8(out, &mut pending)?;
        emitted += 1;
        // The step past the last emitted token is not run: the bound is met,
        // and an unused step could fail at the context edge.
        if emitted < options.max_tokens {
            if model.position() >= model.context() {
                eprintln!("genie: the context is full after {emitted} tokens");
                break;
            }
            label_forward(ForwardKind::DecodeStep, 1);
            next = model
                .step(next)
                .map_err(|error| format!("the generation stopped: {error}"))?;
        }
    }
    if !pending.is_empty() {
        let rest = std::mem::take(&mut pending);
        write!(out, "{}", String::from_utf8_lossy(&rest))
            .map_err(|error| format!("cannot write the output: {error}"))?;
        out.flush()
            .map_err(|error| format!("cannot write the output: {error}"))?;
    }
    println!();
    eprintln!("genie: generated {emitted} tokens");
    Ok(())
}

/// The rows the prompt's next block holds.
///
/// The block is bounded by the model's own block size, by the room the
/// context has left, and by the tokens that are left to feed. A context with
/// no room left holds no rows, and the caller reports that.
fn prefill_rows(context: usize, position: usize, remaining: usize) -> usize {
    let room = context.saturating_sub(position);
    remaining.min(room).min(BLOCK_ROWS_LIMIT)
}

/// Name the forward that is about to run, for the attribution instrument.
///
/// The instrument records every forward the encoders run and names the
/// families the forward's dispatches belong to, but it cannot say which kind
/// of forward a record describes unless the caller names it. The server's
/// forwards are named by the engine; the command line's are named here, so
/// the two kinds of record can be told apart in the table the kit builds.
///
/// The name is set before the forward's first encoder, so the record carries
/// it.
fn label_forward(kind: ForwardKind, rows: usize) {
    if let Some(instrument) = instrument() {
        instrument.label(kind, rows);
    }
}

/// The distribution of the step just run, when the probe asks for it.
fn print_logits(model: &Model) -> Result<(), String> {
    let logits = model
        .last_logits()
        .map_err(|error| format!("cannot read the logits: {error}"))?;
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| {
        logits[*b]
            .partial_cmp(&logits[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let finite = logits.iter().filter(|v| v.is_finite()).count();
    let mean = logits.iter().sum::<f32>() / logits.len() as f32;
    eprintln!(
        "genie: logits len={} finite={} mean={:.4} min={:.4} max={:.4}",
        logits.len(),
        finite,
        mean,
        logits.iter().cloned().fold(f32::INFINITY, f32::min),
        logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
    );
    let top: Vec<String> = order
        .iter()
        .take(5)
        .map(|i| format!("{}={:.3}", i, logits[*i]))
        .collect();
    eprintln!("genie: top5 {}", top.join(" "));
    Ok(())
}

/// Write the bytes that form complete UTF-8; hold an incomplete tail back.
///
/// Bytes that can never join a character go out lossily rather than being
/// dropped, so the output keeps flowing.
fn emit_complete_utf8(
    out: &mut std::io::StdoutLock<'_>,
    pending: &mut Vec<u8>,
) -> Result<(), String> {
    match std::str::from_utf8(pending) {
        Ok(text) => {
            if !text.is_empty() {
                write!(out, "{text}")
                    .map_err(|error| format!("cannot write the output: {error}"))?;
                out.flush()
                    .map_err(|error| format!("cannot write the output: {error}"))?;
            }
            pending.clear();
            Ok(())
        }
        Err(error) => {
            let split = error.valid_up_to();
            if split > 0 {
                let text = std::str::from_utf8(&pending[..split])
                    .map_err(|error| format!("cannot decode a token: {error}"))?;
                write!(out, "{text}")
                    .map_err(|error| format!("cannot write the output: {error}"))?;
                out.flush()
                    .map_err(|error| format!("cannot write the output: {error}"))?;
                pending.drain(..split);
            }
            if error.error_len().is_some() {
                let rest = std::mem::take(pending);
                write!(out, "{}", String::from_utf8_lossy(&rest))
                    .map_err(|error| format!("cannot write the output: {error}"))?;
                out.flush()
                    .map_err(|error| format!("cannot write the output: {error}"))?;
            }
            Ok(())
        }
    }
}

/// The end-of-sequence indices the model directory records.
///
/// Combines `generation_config.json` and `config.json` so both scalar and list
/// `eos_token_id` declarations (including `<|im_end|>` and `<|endoftext|>`)
/// terminate generation cleanly.
fn stop_tokens(directory: &std::path::Path) -> std::collections::BTreeSet<u32> {
    let mut ids = std::collections::BTreeSet::new();
    if let Ok(stop_ids) = qwen3_5::generation::GenerationDefaults::eos_ids(directory) {
        ids.extend(stop_ids.0);
    }
    if let Ok(document) = std::fs::read_to_string(directory.join("config.json")) {
        if is_hy4_flash_model(directory) {
            if let Ok(config) = hy4_flash::Hy4Config::from_json(&document) {
                if let Some(eos) = config.eos_token_id {
                    ids.extend(eos.to_set());
                }
                if let Some(eos) = config.text.eos_token_id {
                    ids.extend(eos.to_set());
                }
            }
        } else if is_minicpm5_model(directory) {
            if let Ok(config) = minicpm5::MiniCpm5Config::load(directory) {
                ids.extend(config.stops.eos_token_ids);
            }
            if let Ok(Some(gen_cfg)) = minicpm5::MiniCpm5GenerationConfig::load_optional(directory)
            {
                if let Ok(gen_eos) = gen_cfg.eos_token_ids() {
                    ids.extend(gen_eos);
                }
            }
        } else if is_clover_model(directory) {
            if let Ok(config) = clover::CloverMoeConfig::from_dir(directory) {
                ids.extend(config.eos_token_ids);
            }
            if let Ok(Some(gen_cfg)) = clover::CloverGenerationConfig::from_dir(directory) {
                ids.extend(gen_cfg.eos_token_ids);
            }
        } else if is_qwen4_model(directory) {
            if let Ok(config) = qwen4::Qwen4Config::from_dir(directory) {
                ids.extend(config.eos_token_ids);
                ids.extend(config.text.eos_token_ids);
            }
        } else if is_muse_glimmer_model(directory) {
            if let Ok(config) = muse_glimmer::MuseGlimmerConfig::from_dir(directory) {
                ids.extend(config.text_config.eos_token_ids);
                ids.extend(config.generation_config.resolved_eos_token_ids());
                ids.remove(&muse_glimmer::EOM_TOKEN_ID);
            }
        } else if is_mistral_large5_model(directory) {
            if let Ok(config) = mistral_large5::MistralLarge5Config::from_dir(directory) {
                ids.insert(config.text_config.eos_token_id);
                ids.extend(config.generation_config.eos_token_ids);
            }
        } else if is_inkling2_model(directory) {
            if let Ok(config) = inkling2::Inkling2Config::from_json(&document) {
                ids.extend(config.stop_ids());
            }
        } else if let Ok(config) = qwen3_5::config::Config::from_json(&document) {
            ids.extend(config.text.stop_ids());
        }
    }
    ids
}

/// Resolved `genie generate` plan aligned onto [`planner::plan_runtime`].
struct ResolvedGeneratePlan {
    context: usize,
    kv_format: KvFormat,
    activation_format: engine::ActivationFormat,
    cached_state_format: engine::CachedStateFormat,
    auto_expert_pool_cap_bytes: Option<usize>,
}

/// Build [`planner::PlannerConstraints`] for `genie generate` so `generate`,
/// `plan`, `serve`, `start`, and `attach` share the single unified solver.
fn build_generate_planner_constraints(
    _model_dir: &Path,
    default_target_context: usize,
    options: &Options,
    drafter: Option<(&Path, bool)>,
    lookup_window_tokens: usize,
    expert_residency: blocks::ExpertResidencyPolicy,
) -> planner::PlannerConstraints {
    let external_drafter_bytes = match drafter {
        Some((path, false)) => planner::estimate_local_drafter_bytes(
            path,
            options.context.unwrap_or(default_target_context),
        ),
        _ => 0,
    };
    planner::PlannerConstraints {
        context: options.context,
        kv_format: options.kv_format_explicit.then_some(options.kv_format),
        activation_format: options
            .activation_format_explicit
            .then_some(options.activation_format),
        cached_state_format: options
            .cached_state_format_explicit
            .then_some(options.cached_state_format),
        concurrency: Some(1),
        prefix_cache_enabled: false,
        speculative_disabled: options.speculative.disabled,
        external_drafter_bytes,
        lookup_window_tokens,
        expert_residency,
        mode: planner::PlannerMode::Generate,
        hotset_profile: None,
        hotset_knee_bandwidths: None,
        live_genie_ceiling_bytes: None,
    }
}

/// Resolve the active cold-tier directory from environment (`GENIE_NO_PREFIX_CACHE_COLD`,
/// `GENIE_PREFIX_CACHE_COLD_DIR`, or the default `~/.cache/genie/prefix-cache`).
fn default_cold_dir_from_env_fn(
    env: &impl Fn(&str) -> Option<String>,
) -> Result<Option<PathBuf>, String> {
    if let Some(raw) = env("GENIE_NO_PREFIX_CACHE_COLD") {
        if parse_env_bool("GENIE_NO_PREFIX_CACHE_COLD", &raw)? {
            return Ok(None);
        }
    }
    if let Some(raw) = env("GENIE_PREFIX_CACHE_COLD_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Ok(Some(PathBuf::from(trimmed)));
        }
    }
    Ok(default_cold_cache_dir(env))
}

fn resolve_generate_plan(
    model_dir: &Path,
    options: &Options,
    drafter: Option<(&Path, bool)>,
    lookup_window_tokens: usize,
    expert_residency: blocks::ExpertResidencyPolicy,
) -> Result<ResolvedGeneratePlan, String> {
    let profile = planner::ModelProfile::from_local_path_with_gguf_options(
        model_dir,
        planner::GgufAuxOptions {
            extra_gguf_shards: &options.extra_gguf_shards,
            mmproj_path: options.mmproj_path.as_deref(),
            disable_vision: options.disable_vision,
            skip_bundled_drafter: options.speculative.disabled
                || options.speculative.drafter.is_some()
                || options.speculative.drafter_hf.is_some(),
        },
    )?;
    if options.kv_format_explicit
        && options.kv_format == KvFormat::HqK4V3
        && !profile.supports_hqk4v3_kv()
    {
        return Err(profile.hqk4v3_unsupported_message());
    }
    let host = planner::HostProfile::probe_current();
    let mut constraints = build_generate_planner_constraints(
        model_dir,
        profile.default_target_context(),
        options,
        drafter,
        lookup_window_tokens,
        expert_residency,
    );
    let cold_dir = default_cold_dir_from_env_fn(&env_lookup)?;
    constraints.apply_local_expert_hotset(
        &host,
        model_dir,
        &options.extra_gguf_shards,
        &profile,
        cold_dir.as_deref(),
    );
    let is_streaming_shards =
        host.should_reserve_streaming_ubc(&profile, &constraints, planner::EvictableBytes::ZERO);
    constraints.live_genie_ceiling_bytes =
        host.live_genie_ceiling_bytes_for_streaming(is_streaming_shards);
    let plan = planner::plan_runtime(&host, &profile, &constraints);
    if let Some(warning) = &plan.warning {
        metal::log_warn!(metal::log::LogDomain::Engine, "{warning}");
    }
    Ok(ResolvedGeneratePlan {
        context: plan.context,
        kv_format: if options.kv_format_explicit {
            options.kv_format
        } else {
            plan.kv_format
        },
        activation_format: if options.activation_format_explicit {
            options.activation_format
        } else {
            plan.activation_format
        },
        cached_state_format: if options.cached_state_format_explicit {
            options.cached_state_format
        } else {
            plan.cached_state_format
        },
        auto_expert_pool_cap_bytes: plan.auto_expert_pool_cap_bytes,
    })
}

fn generate_via_engine(
    model_dir: &Path,
    options: &Options,
    spec_config: Option<engine::SpeculativeConfig>,
    expert_residency: blocks::ExpertResidencyPolicy,
) -> Result<(), String> {
    let drafter = spec_config
        .as_ref()
        .map(|s| (s.drafter.as_path(), s.fail_open));
    let lookup_window_tokens = if options.max_tokens <= 1 {
        0
    } else {
        spec_config
            .as_ref()
            .map_or(0, engine::SpeculativeConfig::suffix_lookup_window)
    };
    let resolved_plan = resolve_generate_plan(
        model_dir,
        options,
        drafter,
        lookup_window_tokens,
        expert_residency,
    )?;
    let cfg = engine::EngineConfig {
        context: resolved_plan.context,
        queue_capacity: 4,
        max_concurrency: 1,
        ignore_model_generation_config: true,
        overrides: engine::SamplingOverrides {
            temperature: Some(0.0),
            ..Default::default()
        },
        prefix_cache: None,
        speculative: spec_config,
        disable_ane_accelerate: options.disable_ane_accelerate,
        kv_format: resolved_plan.kv_format,
        kv_pool_bytes: options.kv_pool_bytes,
        activation_format: resolved_plan.activation_format,
        gpu_keepalive: false,
        max_images: options
            .visuals
            .iter()
            .filter(|v| matches!(v.kind, VisualInputKind::Image))
            .count()
            .max(engine::DEFAULT_MAX_IMAGES),
        extra_gguf_shards: options.extra_gguf_shards.clone(),
        mmproj_path: options.mmproj_path.clone(),
        disable_vision: options.disable_vision,
    };
    let eng = engine::Engine::open_with_options(
        model_dir,
        cfg,
        engine::DecodeMlp::default(),
        engine::EngineOpenOptions::default()
            .with_cached_state_format(resolved_plan.cached_state_format)
            .with_disable_speculative(options.speculative.disabled)
            .with_expert_residency(expert_residency)
            .with_auto_expert_pool_cap_bytes(resolved_plan.auto_expert_pool_cap_bytes)
            .with_disable_async_schedule(options.disable_async_schedule)
            .with_mask_eos_on_ignore_eos(options.mask_eos_on_ignore_eos)
            .with_speculative_max_proposals(options.speculative.max_proposals)
            .with_speculative_lookup_window(if options.speculative.disable_lookup {
                Some(0)
            } else {
                options.speculative.lookup_window
            }),
    )
    .map_err(|error| format!("cannot open the model: {error}"))?;
    let mut req = if options.visuals.is_empty() {
        engine::GenerationRequest::from_prompt(&options.prompt)
    } else {
        let mut parts = Vec::with_capacity(options.visuals.len() + 1);
        for visual in &options.visuals {
            match visual.kind {
                VisualInputKind::Image => {
                    let bytes = std::fs::read(&visual.source).map_err(|error| {
                        eng.shutdown();
                        format!("cannot read image '{}': {error}", visual.source.display())
                    })?;
                    parts.push(engine::ContentPart::Visual(engine::VisualPart {
                        kind: engine::VisualKind::Image,
                        frames: vec![engine::RawFrame {
                            seconds: 0.0,
                            source: engine::VisualSource::Inline(bytes),
                        }],
                    }));
                }
                VisualInputKind::Frames => {
                    if is_qwen4_gguf_model(model_dir) {
                        eng.shutdown();
                        return Err(
                            "qwen4exp GGUF supports static --image inputs only (--frames is not supported)"
                                .to_string(),
                        );
                    }
                    if !is_qwen4_model(model_dir) && !is_muse_glimmer_model(model_dir) {
                        eng.shutdown();
                        return Err(
                            "only --image inputs are supported for multimodal generation on this model"
                                .to_string(),
                        );
                    }
                    let files = read_frame_directory(visual).inspect_err(|_| eng.shutdown())?;
                    let timestamps = frame_timestamps(files.len());
                    let mut raw_frames = Vec::with_capacity(files.len());
                    for (file, seconds) in files.iter().zip(timestamps) {
                        let bytes = std::fs::read(file).map_err(|error| {
                            eng.shutdown();
                            format!("cannot read frame '{}': {error}", file.display())
                        })?;
                        raw_frames.push(engine::RawFrame {
                            seconds,
                            source: engine::VisualSource::Inline(bytes),
                        });
                    }
                    parts.push(engine::ContentPart::Visual(engine::VisualPart {
                        kind: engine::VisualKind::FrameSequence,
                        frames: raw_frames,
                    }));
                }
            }
        }
        if !options.prompt.is_empty() {
            parts.push(engine::ContentPart::Text(engine::TextPart::from(
                options.prompt.clone(),
            )));
        }
        let mut chat_req = engine::GenerationRequest::from_user("");
        chat_req.messages = vec![engine::Message::with_content(
            engine::Role::User,
            engine::Content::from_parts(parts),
        )];
        chat_req
    };
    req.max_tokens = Some(u32::try_from(options.max_tokens).unwrap_or(u32::MAX));
    req.sampling.temperature = Some(0.0);
    if let Err(err) = apply_generate_reasoning_effort(
        &mut req,
        is_deepseek_v4_flash_model(model_dir),
        options.reasoning_effort.as_deref(),
    ) {
        eng.shutdown();
        return Err(err);
    }
    let stream = eng
        .submit(req)
        .map_err(|error| format!("cannot submit request: {error}"))?;
    let out = &mut std::io::stdout().lock();
    let mut generated_tokens = 0usize;
    while let Some(event) = stream.next_event() {
        match event {
            engine::StreamEvent::Chunk { text } => {
                write!(out, "{text}")
                    .map_err(|error| format!("cannot write the output: {error}"))?;
                out.flush()
                    .map_err(|error| format!("cannot write the output: {error}"))?;
            }
            engine::StreamEvent::Done(outcome) => {
                generated_tokens = outcome.generated_tokens;
                break;
            }
            engine::StreamEvent::Failed(error) => {
                eng.shutdown();
                return Err(format!("the generation stopped: {error}"));
            }
        }
    }
    println!();
    eprintln!("genie: generated {generated_tokens} tokens");
    eng.shutdown();
    Ok(())
}

fn build_inkling2_generate_kv_config(
    model_dir: &Path,
    kv_format: KvFormat,
    context: usize,
    kv_pool_bytes: Option<u64>,
) -> Result<inkling2::Inkling2KvConfig, String> {
    let page_size = DEFAULT_KV_PAGE_SIZE;
    let mut kv_cfg = inkling2::Inkling2KvConfig {
        kv_format,
        page_size,
        context_limit: context,
        max_concurrency: 1,
        global_pages: None,
        local_pages: None,
        prefix_hot_bytes: 0,
    };
    if let Some(pool_bytes) = kv_pool_bytes {
        let document = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|error| format!("cannot read model config: {error}"))?;
        let inkling_cfg = inkling2::Inkling2Config::from_json(&document)
            .map_err(|error| format!("cannot parse Inkling2 config: {error}"))?;
        let schedule = inkling_cfg
            .loop_schedule()
            .map_err(|error| format!("invalid loop schedule: {error}"))?;
        let total_visits = schedule
            .total_virtual_layers()
            .map_err(|error| format!("invalid loop schedule: {error}"))?;
        let global_v = (0..total_visits)
            .filter(|&v| {
                schedule
                    .physical_layer(v)
                    .map(|p| !inkling_cfg.text.is_local_layer(p))
                    .unwrap_or(false)
            })
            .count();
        let local_v = total_visits.saturating_sub(global_v);
        let g_slot = metal::kv_pool::KvPoolLayout::new(
            kv_format,
            global_v.max(1),
            page_size,
            inkling_cfg.text.num_key_value_heads,
            inkling_cfg.text.head_dim,
        )
        .map_err(|error| format!("cannot compute global KV pool layout: {error}"))?
        .slot_bytes();
        let l_slot = metal::kv_pool::KvPoolLayout::new(
            kv_format,
            local_v.max(1),
            page_size,
            inkling_cfg.text.num_key_value_heads,
            inkling_cfg.text.head_dim,
        )
        .map_err(|error| format!("cannot compute local KV pool layout: {error}"))?
        .slot_bytes();
        let total_v = (global_v + local_v).max(1) as u64;
        let g_budget = pool_bytes.saturating_mul(global_v as u64) / total_v;
        let l_budget = pool_bytes.saturating_sub(g_budget);
        let min_ctx_pages = context.div_ceil(page_size).max(1);
        let min_win_pages = inkling_cfg
            .text
            .sliding_window_size
            .min(context)
            .div_ceil(page_size)
            .saturating_add(2);
        kv_cfg.global_pages = Some(if global_v == 0 {
            1
        } else {
            (g_budget as usize / g_slot.max(1)).max(min_ctx_pages)
        });
        kv_cfg.local_pages = Some(if local_v == 0 {
            1
        } else {
            (l_budget as usize / l_slot.max(1)).max(min_win_pages)
        });
    }
    Ok(kv_cfg)
}

fn generate_inkling2(
    model_dir: &Path,
    options: &Options,
    tokenizer: &Tokenizer,
    prompt: &[u32],
    spec_config: Option<engine::SpeculativeConfig>,
    expert_residency: inkling2::ExpertResidencyPolicy,
) -> Result<(), String> {
    let model_label = match &options.model {
        ModelSource::HfRepo(spec) => spec.to_string(),
        ModelSource::LocalDir(_) => model_dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| model_dir.display().to_string()),
    };
    eprintln!(
        "genie: loading {} layers from {}",
        model_label,
        model_dir.display()
    );

    let drafter = spec_config
        .as_ref()
        .map(|s| (s.drafter.as_path(), s.fail_open));
    let lookup_window_tokens = if options.max_tokens <= 1 {
        0
    } else {
        spec_config
            .as_ref()
            .map_or(0, engine::SpeculativeConfig::suffix_lookup_window)
    };
    let resolved_plan = resolve_generate_plan(
        model_dir,
        options,
        drafter,
        lookup_window_tokens,
        expert_residency,
    )?;
    let context = resolved_plan.context;
    if prompt.len() >= context {
        return Err(format!(
            "the prompt could not be run: the prompt has {} tokens and the context holds {context}",
            prompt.len()
        ));
    }

    let mut extra_kernels: Vec<&'static str> = sampling::KERNELS
        .iter()
        .copied()
        .chain(sampling::ARGMAX_KERNELS.iter().copied())
        .collect();
    if spec_config.is_some() {
        for &k in dflash2::STANDALONE_DRAFTER_KERNELS {
            if !extra_kernels.contains(&k) {
                extra_kernels.push(k);
            }
        }
    }
    let mut preopened_drafter: Option<(dflash2::Drafter, usize)> = None;
    let mut drafter_reserve_bytes = 0usize;
    if let Some(scfg) = spec_config
        .as_ref()
        .filter(|s| s.enablement != engine::Enablement::Disabled)
    {
        let open_attempt = dflash2::Drafter::open(&scfg.drafter)
            .map_err(|e| format!("cannot open speculative drafter: {e}"))
            .and_then(|d| {
                d.planned_resident_bytes()
                    .map_err(|e| format!("drafter resident planning failed: {e}"))
                    .map(|planned| (d, planned))
            });
        match open_attempt {
            Ok((drafter, planned)) => {
                drafter_reserve_bytes = planned;
                preopened_drafter = Some((drafter, planned));
            }
            Err(err) if scfg.fail_open => {
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = inkling2::MODEL_TYPE,
                    "drafter skipped: {err}"
                );
            }
            Err(err) => return Err(err),
        }
    }
    // `generate_inkling2` executes strictly synchronous GPU prefill/decode
    // steps (no deferred lookahead or background overlap threads), so
    // `options.disable_async_schedule` requires no extra toggle here.
    let _ = options.disable_async_schedule;

    let kv_cfg = build_inkling2_generate_kv_config(
        model_dir,
        resolved_plan.kv_format,
        context,
        options.kv_pool_bytes,
    )?;

    let (mut model, _) = inkling2::Inkling2Model::open_with_options(
        model_dir,
        inkling2::Inkling2OpenOptions::new()
            .with_extra_kernels(&extra_kernels)
            .with_kv_config(kv_cfg)
            .with_residency_policy(expert_residency)
            .with_auto_expert_pool_cap_bytes(resolved_plan.auto_expert_pool_cap_bytes)
            .with_extra_reserve_bytes(drafter_reserve_bytes),
    )
    .map_err(|error| format!("cannot open the model: {error}"))?;
    model.set_activation_format(resolved_plan.activation_format);
    let total_visits = model
        .schedule()
        .total_virtual_layers()
        .map_err(|error| format!("invalid loop schedule: {error}"))?;
    let local_layers = model.config().text.local_layer_ids.len();
    let global_layers = model
        .config()
        .text
        .num_hidden_layers
        .saturating_sub(local_layers);
    eprintln!(
        "genie: {} hidden, {} physical / {} virtual layers ({} SWA-{} + {} global)",
        model.config().text.hidden_size,
        model.config().text.num_hidden_layers,
        total_visits,
        local_layers,
        model.config().text.sliding_window_size,
        global_layers,
    );

    let spec_requested = spec_config.is_some();
    let mut drafter_state: Option<(
        dflash2::Drafter,
        dflash2::DrafterScratch,
        dflash2::DrafterContext,
        engine::SpeculativeConfig,
    )> = None;
    if let (Some(scfg), Some((mut drafter, planned))) = (spec_config, preopened_drafter) {
        let fail_open = scfg.fail_open;
        let open_res = (|| -> Result<_, String> {
            let dcfg = drafter.config().clone();
            if dcfg.hidden_size != model.config().text.hidden_size {
                return Err(format!(
                    "drafter hidden_size ({}) != model hidden_size ({})",
                    dcfg.hidden_size,
                    model.config().text.hidden_size
                ));
            }
            if dcfg.vocab_size != model.config().text.vocab_size {
                return Err(format!(
                    "drafter vocab_size ({}) != model vocab_size ({})",
                    dcfg.vocab_size,
                    model.config().text.vocab_size
                ));
            }
            let cap_rows = 512usize.max(dcfg.verify_rows());
            let cap_bytes = (dcfg.target_layer_ids.len() as u64)
                .saturating_mul(cap_rows as u64)
                .saturating_mul(dcfg.hidden_size as u64)
                .saturating_mul(4);
            let gate_bytes = spec::GateBytes {
                drafter: (planned as u64).saturating_add(cap_bytes),
                target: model.resident_weight_bytes() as u64,
                kv_cache: 0,
            };
            let dev_rep = spec::DeviceReport {
                max_working_set_bytes: model.device().recommended_max_working_set_bytes(),
            };
            let forced = spec::gate::forced_by_environment();
            let gate_dec = spec::MemoryGate::new().evaluate(&gate_bytes, &dev_rep, forced);
            if !gate_dec.admitted {
                return Err(format!(
                    "drafter needs {} bytes vs {} bytes working set",
                    gate_dec.required, gate_dec.available
                ));
            }
            model
                .configure_capture(&dcfg.target_layer_ids, cap_rows)
                .map_err(|e| format!("cannot configure capture: {e}"))?;
            drafter
                .upload(model.device())
                .map_err(|e| format!("cannot upload drafter weights: {e}"))?;
            let scratch = drafter
                .new_scratch(model.device())
                .map_err(|e| format!("cannot allocate drafter scratch: {e}"))?;
            let dctx = drafter
                .new_context(model.device())
                .map_err(|e| format!("cannot allocate drafter context: {e}"))?;
            Ok((drafter, scratch, dctx, scfg))
        })();
        match open_res {
            Ok(bundle) => {
                metal::log_debug!(
                    metal::log::LogDomain::Speculative,
                    model = inkling2::MODEL_TYPE,
                    "drafter loaded (block_size={}, capture={:?})",
                    bundle.0.config().block_size,
                    bundle.0.config().target_layer_ids
                );
                drafter_state = Some(bundle);
            }
            Err(err) => {
                model.clear_capture();
                if fail_open {
                    metal::log_warn!(
                        metal::log::LogDomain::Speculative,
                        model = inkling2::MODEL_TYPE,
                        "drafter skipped: {err}"
                    );
                } else {
                    return Err(err);
                }
            }
        }
    }

    engine::startup_log::StartupEntryLog {
        device: engine::startup_log::DeviceSummary::from_device(model.device()),
        model: engine::startup_log::ModelSummary {
            model_type: inkling2::MODEL_TYPE.to_string(),
            topology: engine::startup_log::ModelTopology::SparseMoe,
            context,
            concurrency: 1,
        },
        precision: engine::startup_log::PrecisionSummary {
            weight_format: engine::startup_log::detect_weight_format(model_dir),
            kv_format: resolved_plan.kv_format.to_string(),
            activation_format: resolved_plan.activation_format.to_string(),
        },
        prefill_acceleration: engine::startup_log::PrefillAccelerationSummary::gpu_non_dense(),
        experts: Some(
            engine::startup_log::ExpertResidencySummary::from_residency_plan(
                model.residency_plan(),
            ),
        ),
        ple: None,
        speculative: match &drafter_state {
            Some((_, _, _, scfg)) => engine::startup_log::SpeculativeSummary::Dflash2 {
                drafter: engine::startup_log::drafter_label(&scfg.drafter),
                spec_max_lanes: 1,
            },
            None => engine::startup_log::SpeculativeSummary::Off {
                reason: if options.speculative.disabled {
                    "disabled (--no-speculative)".to_string()
                } else if spec_requested {
                    "drafter skipped".to_string()
                } else {
                    "no drafter".to_string()
                },
            },
        },
        prefix_cache: engine::startup_log::PrefixCacheSummary::Off,
    }
    .emit();

    let mut eos = stop_tokens(model_dir);
    if let Some(id) = tokenizer.id_of(inkling2::chat::TOK_END_SAMPLING) {
        eos.insert(id);
    }

    let probe = std::env::var("GENIE_TRACE_PROBE").is_ok();
    if probe {
        eprintln!("genie: prompt tokens {prompt:?}");
    }

    let mut session = model
        .new_session()
        .map_err(|error| format!("cannot allocate GPU session: {error}"))?;

    let prefill_end = prompt.len() - 1;
    let mut index = 0usize;
    let mut blocks = 0usize;
    while index < prefill_end {
        let rows = (prefill_end - index).min(512);
        label_forward(ForwardKind::PrefillBlock, rows);
        let chunk = &prompt[index..index + rows];
        model
            .prefill_state_only(&mut session, chunk)
            .map_err(|error| format!("the prompt could not be run: {error}"))?;
        if let Some((drafter, _, dctx, _)) = &mut drafter_state {
            if let Some(cap) = model.capture_plan() {
                drafter
                    .commit_captured_slots_batched(
                        model.device(),
                        dctx,
                        cap.visit_ids(),
                        cap.width(),
                        cap.max_rows(),
                        cap.slots(),
                        0,
                        chunk.len(),
                        index as u64,
                    )
                    .map_err(|error| format!("drafter prefill commit failed: {error}"))?;
            }
        }
        index += rows;
        blocks += 1;
    }
    if probe {
        eprintln!("genie: the prompt was fed in {blocks} blocks");
    }

    let v_eff = model.config().text.effective_vocab_size();
    let mut sampler = sampling::Sampler::new(model.device(), v_eff)
        .map_err(|error| format!("cannot initialize GPU sampler: {error}"))?;
    sampler
        .reset(
            sampling::Params {
                temperature: 0.0,
                ..sampling::Params::default()
            },
            &std::collections::BTreeSet::new(),
            0,
        )
        .map_err(|error| format!("cannot configure greedy sampler: {error}"))?;

    let mut all_tokens: Vec<u32> = prompt.to_vec();
    let mut anchor = prompt[prefill_end];
    let mut emitted = 0usize;
    let mut spec_rounds = 0usize;
    let mut spec_accepted = 0usize;
    let mut pending_commit: Option<(usize, u64)> = None;
    let out = &mut std::io::stdout().lock();
    let mut pending: Vec<u8> = Vec::new();

    'gen: while emitted < options.max_tokens {
        if session.seq_len() >= context {
            eprintln!("genie: the context is full after {emitted} tokens");
            break;
        }
        let context_room = context - session.seq_len();
        let output_room = options.max_tokens - emitted;
        let max_spec = context_room.min(output_room).saturating_sub(1);

        let mut proposals: Vec<u32> = Vec::new();
        if let Some((drafter, scratch, dctx, scfg)) = &mut drafter_state {
            let dcfg = drafter.config().clone();
            let max_cap = scfg
                .max_proposals
                .map_or(dcfg.max_proposals(), |m| m.min(dcfg.max_proposals()))
                .min(max_spec);
            if max_cap >= 1 && dcfg.block_size > 1 {
                let mut block_tokens = vec![dcfg.mask_token_id; dcfg.block_size];
                block_tokens[0] = anchor;
                scratch
                    .tokens
                    .write_u32(&block_tokens)
                    .map_err(|e| format!("drafter write failed: {e}"))?;
                let deferred = pending_commit.take();
                let vocab = dflash2::TargetVocabulary::borrow_inkling2(model.vocabulary_ref());
                let gate = match scfg.confidence_threshold {
                    Some(t) => metal::dflash::WalkGate::stopping_at(t),
                    None => metal::dflash::WalkGate::OFF,
                };
                let enc = model
                    .device()
                    .encode()
                    .map_err(|e| format!("drafter encode failed: {e}"))?;
                let commit_res = if let Some((c_rows, c_pos)) = deferred {
                    if let Some(cap) = model.capture_plan() {
                        drafter.encode_commit_captured_slots_small(
                            &enc,
                            scratch,
                            dctx,
                            cap.visit_ids(),
                            cap.width(),
                            cap.max_rows(),
                            cap.slots(),
                            0,
                            c_rows,
                            c_pos,
                        )
                    } else {
                        Ok(())
                    }
                } else {
                    Ok(())
                };
                let res = commit_res
                    .and_then(|()| {
                        drafter.forward(
                            &enc,
                            scratch,
                            dctx,
                            &vocab,
                            session.seq_len() as u64,
                            dcfg.block_size,
                        )
                    })
                    .and_then(|()| drafter.select(&enc, scratch, gate));
                let fin = enc.finish();
                res.map_err(|e| format!("drafter forward failed: {e}"))?;
                fin.map_err(|e| format!("drafter finish failed: {e}"))?;
                let sel = drafter
                    .read_selection(scratch)
                    .map_err(|e| format!("drafter readback failed: {e}"))?;
                let mut cand = sel.tokens;
                if cand.len() > max_cap {
                    cand.truncate(max_cap);
                }
                if cand.len() >= scfg.min_proposals {
                    proposals = cand;
                } else {
                    let lw = spec::LookupWindow::new(scfg.lookup.window, max_cap);
                    if let spec::Degraded::Verify(mut lk) =
                        spec::degrade(&lw, &all_tokens, all_tokens.len(), false)
                    {
                        if lk.tokens.len() > max_cap {
                            lk.tokens.truncate(max_cap);
                        }
                        proposals = lk.tokens;
                    }
                }
            } else if let Some((c_rows, c_pos)) = pending_commit.take() {
                if let Some(cap) = model.capture_plan() {
                    let enc = model
                        .device()
                        .encode()
                        .map_err(|e| format!("drafter encode failed: {e}"))?;
                    let res = drafter.encode_commit_captured_slots_small(
                        &enc,
                        scratch,
                        dctx,
                        cap.visit_ids(),
                        cap.width(),
                        cap.max_rows(),
                        cap.slots(),
                        0,
                        c_rows,
                        c_pos,
                    );
                    let fin = enc.finish();
                    res.map_err(|e| format!("drafter commit failed: {e}"))?;
                    fin.map_err(|e| format!("drafter finish failed: {e}"))?;
                }
            }
        }

        let round_tokens = if proposals.is_empty() {
            let snap_pos = session.seq_len();
            label_forward(ForwardKind::DecodeStep, 1);
            let logits_buf = model
                .forward_gpu_logits(&mut session, &[anchor])
                .map_err(|error| format!("the generation stopped: {error}"))?;
            if drafter_state.is_some() {
                pending_commit = Some((1, snap_pos as u64));
            }
            let tok = sampler
                .sample(model.device(), &logits_buf, emitted as u64)
                .map_err(|error| format!("the generation stopped: {error}"))?;
            vec![tok]
        } else {
            let mut verify_in = Vec::with_capacity(1 + proposals.len());
            verify_in.push(anchor);
            verify_in.extend_from_slice(&proposals);
            let snap_pos = session.seq_len();
            label_forward(ForwardKind::Other, verify_in.len());
            let (snapshot, logits_buf) = model
                .verify_draft_gpu_logits(&mut session, &verify_in)
                .map_err(|error| format!("the generation stopped: {error}"))?;
            let outcomes = sampler
                .draw_rows_outcomes(model.device(), &logits_buf, verify_in.len(), emitted as u64)
                .map_err(|error| format!("the generation stopped: {error}"))?;
            let mut draws = Vec::with_capacity(outcomes.len());
            for res in outcomes {
                let tok = res.map_err(|error| format!("the generation stopped: {error}"))?;
                draws.push(sampling::verify_match::RowDraw::argmax(tok));
            }
            let ver = sampling::verify_match::verify_match(
                &proposals,
                &draws,
                sampling::verify_match::StopIds::new(&eos),
            );
            spec_rounds += 1;
            spec_accepted += ver.accepted;
            let keep_inputs = 1 + ver.accepted;
            if keep_inputs < verify_in.len() {
                session
                    .rewind_keep(&snapshot, keep_inputs)
                    .map_err(|error| format!("speculative rewind failed: {error}"))?;
            }
            if drafter_state.is_some() {
                pending_commit = Some((keep_inputs, snap_pos as u64));
            }
            ver.emitted
        };

        for tok in round_tokens {
            if eos.contains(&tok) {
                break 'gen;
            }
            eprintln!("genie: token {tok}");
            let piece = tokenizer
                .decode_bytes(&[tok])
                .map_err(|error| format!("cannot decode a token: {error}"))?;
            pending.extend_from_slice(&piece);
            emit_complete_utf8(out, &mut pending)?;
            emitted += 1;
            all_tokens.push(tok);
            anchor = tok;
            if emitted >= options.max_tokens {
                break 'gen;
            }
        }
    }

    if !pending.is_empty() {
        let rest = std::mem::take(&mut pending);
        write!(out, "{}", String::from_utf8_lossy(&rest))
            .map_err(|error| format!("cannot write the output: {error}"))?;
        out.flush()
            .map_err(|error| format!("cannot write the output: {error}"))?;
    }
    println!();
    if probe && spec_rounds > 0 {
        let mean_step = (spec_rounds + spec_accepted) as f64 / spec_rounds as f64;
        eprintln!(
            "genie: speculative rounds={spec_rounds} accepted={spec_accepted} mean_tokens_per_step={mean_step:.2}"
        );
    }
    eprintln!("genie: generated {emitted} tokens");
    Ok(())
}

/// The prefix cache's flags for `genie serve`.
///
/// The hot prefix cache is ON by default and disabled explicitly with
/// `--no-prefix-cache`. Every tuning knob can be overridden individually;
/// combining `--no-prefix-cache` with any `--prefix-cache-*` flag is rejected.
const DEFAULT_COLD_CACHE_REL_DIR: &str = ".cache/genie/prefix-cache";

fn default_cold_cache_dir(env: &impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    let home = env("HOME")?;
    if home.trim().is_empty() {
        return None;
    }
    Some(PathBuf::from(home).join(DEFAULT_COLD_CACHE_REL_DIR))
}

fn parse_duration_ms(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("duration must not be empty".to_string());
    }
    let split_at = trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trimmed.len());
    let (digits, suffix) = trimmed.split_at(split_at);
    if digits.is_empty() {
        return Err(format!(
            "invalid duration '{raw}' (expected milliseconds or an s/m/h suffix such as 30m or 1h)"
        ));
    }
    let value = digits
        .parse::<u64>()
        .map_err(|_| format!("invalid duration '{raw}'"))?;
    let multiplier: u64 = match suffix.to_ascii_lowercase().as_str() {
        "" | "ms" => 1,
        "s" => 1_000,
        "m" => 60_000,
        "h" => 3_600_000,
        _ => {
            return Err(format!(
                "invalid duration unit '{suffix}' in '{raw}' (expected ms, s, m, or h)"
            ))
        }
    };
    value
        .checked_mul(multiplier)
        .ok_or_else(|| format!("duration '{raw}' overflows u64 milliseconds"))
}

#[derive(Debug, Clone, Default)]
struct PrefixCacheFlags {
    disabled: bool,
    cold_disabled: bool,
    page_size: Option<usize>,
    hot_bytes: Option<u64>,
    ttl_ms: Option<u64>,
    peak_headroom: Option<u64>,
    session_cap: Option<u64>,
    salt: Option<String>,
    cold_dir: Option<PathBuf>,
    default_cold_dir: Option<PathBuf>,
    cold_disk_quota: Option<u64>,
}

impl PrefixCacheFlags {
    /// Whether this configuration will fall back to the default cold-tier path
    /// rather than an operator-specified `--prefix-cache-cold-dir`.
    fn uses_default_cold_dir(&self) -> bool {
        !self.disabled
            && !self.cold_disabled
            && self.cold_dir.is_none()
            && self.default_cold_dir.is_some()
    }

    /// Active cold-tier root directory when prefix cache and cold tier are enabled.
    fn effective_cold_dir(&self) -> Option<&Path> {
        if self.disabled || self.cold_disabled {
            return None;
        }
        self.cold_dir
            .as_deref()
            .or(self.default_cold_dir.as_deref())
            .filter(|p| !p.as_os_str().is_empty())
    }

    /// Build the engine's configuration, or `None` when `--no-prefix-cache` was given.
    ///
    /// When enabled, `recommended_budget_bytes` (derived from remaining UMA headroom)
    /// sizes `hot_bytes` and `peak_headroom` adaptively; if UMA info is unavailable,
    /// falls back to a bounded `[1 GiB, 8 GiB]` default scaled by `context`.
    fn into_config(
        self,
        context: usize,
        recommended_budget_bytes: Option<u64>,
    ) -> Result<Option<engine::PrefixCacheConfig>, String> {
        self.into_config_for_concurrency(context, recommended_budget_bytes, 1)
    }

    /// Build the engine's prefix-cache configuration, scaling the default
    /// admission transient peak headroom for `concurrency` simultaneous lanes
    /// when `--prefix-cache-peak-headroom` is not explicitly set.
    fn into_config_for_concurrency(
        self,
        context: usize,
        recommended_budget_bytes: Option<u64>,
        concurrency: usize,
    ) -> Result<Option<engine::PrefixCacheConfig>, String> {
        if self.disabled {
            let conflicting = [
                (self.cold_disabled, "--no-prefix-cache-cold"),
                (self.page_size.is_some(), "--prefix-cache-page-size"),
                (self.hot_bytes.is_some(), "--prefix-cache-hot-bytes"),
                (self.ttl_ms.is_some(), "--prefix-cache-ttl"),
                (self.peak_headroom.is_some(), "--prefix-cache-peak-headroom"),
                (self.session_cap.is_some(), "--prefix-cache-session-cap"),
                (self.salt.is_some(), "--prefix-cache-salt"),
                (self.cold_dir.is_some(), "--prefix-cache-cold-dir"),
                (self.cold_disk_quota.is_some(), "--prefix-cache-disk-quota"),
            ];
            for (present, flag) in conflicting {
                if present {
                    return Err(format!("{flag} cannot be combined with --no-prefix-cache"));
                }
            }
            return Ok(None);
        }
        if self.cold_disabled {
            if self.cold_dir.is_some() {
                return Err(
                    "--prefix-cache-cold-dir cannot be combined with --no-prefix-cache-cold"
                        .to_string(),
                );
            }
            if self.cold_disk_quota.is_some() {
                return Err(
                    "--prefix-cache-disk-quota cannot be combined with --no-prefix-cache-cold"
                        .to_string(),
                );
            }
        }
        let cold_dir = if self.cold_disabled {
            None
        } else {
            self.cold_dir.or(self.default_cold_dir)
        };
        if self.cold_disk_quota.is_some() && cold_dir.is_none() {
            return Err("--prefix-cache-disk-quota requires --prefix-cache-cold-dir".to_string());
        }
        if let Some(dir) = &cold_dir {
            if dir.as_os_str().is_empty() {
                return Err("--prefix-cache-cold-dir must not be empty".to_string());
            }
        }
        if self.cold_disk_quota == Some(0) {
            return Err("--prefix-cache-disk-quota must be at least 1".to_string());
        }
        let cold_disk_quota = cold_dir.as_ref().map(|_| {
            self.cold_disk_quota
                .unwrap_or(engine::PrefixCacheConfig::DEFAULT_COLD_DISK_QUOTA)
        });
        let default_budget = recommended_budget_bytes.unwrap_or_else(|| {
            let scale = (context.div_ceil(4096) as u64).max(1);
            GIB.saturating_mul(scale).clamp(GIB, 8 * GIB)
        });

        let page_size = self.page_size.unwrap_or(DEFAULT_KV_PAGE_SIZE);
        let hot_bytes = self.hot_bytes.unwrap_or(default_budget);
        let ttl_ms = self.ttl_ms.unwrap_or(DEFAULT_PREFIX_CACHE_TTL_MS);
        let peak_headroom = self
            .peak_headroom
            .unwrap_or_else(|| default_budget.saturating_mul((concurrency as u64).clamp(1, 4)));
        let session_cap = self
            .session_cap
            .unwrap_or_else(|| hot_bytes.saturating_add(peak_headroom));
        let salt = self.salt.unwrap_or_else(|| "genie".to_string());

        if page_size == 0 {
            return Err("--prefix-cache-page-size must be at least 1".to_string());
        }
        if hot_bytes == 0 {
            return Err("--prefix-cache-hot-bytes must be at least 1".to_string());
        }
        if peak_headroom == 0 {
            return Err("--prefix-cache-peak-headroom must be at least 1".to_string());
        }
        if salt.is_empty() {
            return Err("--prefix-cache-salt must not be empty".to_string());
        }
        // The gate carries the retained pages **and** one request's transient
        // bytes at the same time, so both limits are the hot budget plus the
        // headroom above it. Anything less could never admit its own first
        // reservation.
        let total = hot_bytes.saturating_add(peak_headroom);
        let session = hot_bytes.saturating_add(peak_headroom).max(session_cap);

        Ok(Some(engine::PrefixCacheConfig {
            page_size,
            // This model advances its gated-delta state one token per forward
            // and has no chunk loop, so its chunk is one token. It is stated
            // rather than inferred so the number is visible at the call site.
            gdn_chunk: 1,
            hot_bytes,
            ttl_ms,
            admission_total_bytes: total,
            admission_session_bytes: session,
            salt,
            cold_dir,
            cold_disk_quota,
        }))
    }

    /// Take one flag from a command line.
    ///
    /// Returns whether the flag was a prefix-cache flag, so each subcommand's
    /// own match does not have to repeat the list.
    fn take(&mut self, flag: &str, value: Option<&str>) -> Result<bool, String> {
        let duration_ms = |name: &str| -> Result<u64, String> {
            let raw = value.ok_or_else(|| format!("{name} needs a value"))?;
            parse_duration_ms(raw).map_err(|error| format!("{name}: {error}"))
        };
        let byte_size = |name: &str| -> Result<u64, String> {
            let raw = value.ok_or_else(|| format!("{name} needs a value"))?;
            parse_byte_size_u64(raw, true).map_err(|error| format!("{name}: {error}"))
        };
        match flag {
            "--no-prefix-cache" => {
                self.disabled = true;
                Ok(true)
            }
            "--no-prefix-cache-cold" => {
                self.cold_disabled = true;
                Ok(true)
            }
            "--prefix-cache-page-size" => {
                let raw = value.ok_or("--prefix-cache-page-size needs a value")?;
                self.page_size = Some(
                    raw.parse::<usize>()
                        .map_err(|_| "--prefix-cache-page-size needs a number".to_string())?,
                );
                Ok(true)
            }
            "--prefix-cache-hot-bytes" => {
                self.hot_bytes = Some(byte_size("--prefix-cache-hot-bytes")?);
                Ok(true)
            }
            "--prefix-cache-ttl" => {
                self.ttl_ms = Some(duration_ms("--prefix-cache-ttl")?);
                Ok(true)
            }
            "--prefix-cache-peak-headroom" => {
                self.peak_headroom = Some(byte_size("--prefix-cache-peak-headroom")?);
                Ok(true)
            }
            "--prefix-cache-session-cap" => {
                self.session_cap = Some(byte_size("--prefix-cache-session-cap")?);
                Ok(true)
            }
            "--prefix-cache-salt" => {
                self.salt = Some(
                    value
                        .ok_or("--prefix-cache-salt needs a value")?
                        .to_string(),
                );
                Ok(true)
            }
            "--prefix-cache-cold-dir" => {
                let raw = value.ok_or("--prefix-cache-cold-dir needs a value")?;
                if raw.is_empty() {
                    return Err("--prefix-cache-cold-dir must not be empty".to_string());
                }
                self.cold_dir = Some(PathBuf::from(raw));
                Ok(true)
            }
            "--prefix-cache-disk-quota" => {
                let quota = byte_size("--prefix-cache-disk-quota")?;
                if quota == 0 {
                    return Err("--prefix-cache-disk-quota must be at least 1".to_string());
                }
                self.cold_disk_quota = Some(quota);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// How many arguments one prefix-cache flag consumes.
    ///
    /// `--no-prefix-cache` is a switch and takes none; every `--prefix-cache-*`
    /// flag takes the value beside it.
    fn consumes_value(flag: &str) -> bool {
        flag.starts_with("--prefix-cache-")
    }
}

/// Discover a bundled speculative drafter directory containing `config.json` and
/// non-empty `.safetensors` weights (or valid inline `Hy4-flash` `DFly2` weights).
///
/// Precedence:
/// 1. `<model>/speculator/` (Genie convention),
/// 2. `<model>/<speculative_config.model>` when declared in `config.json` as a safe relative subdir,
/// 3. `<model>/dflash2/` (upstream bundled DFlash2 convention),
/// 4. `<model>/dfly/` (or inline `DFly2` weights) for `Hy4-flash` checkpoints.
fn discover_model_speculator(model_dir: &Path) -> Option<PathBuf> {
    if let Some(found) = planner::discover_local_bundled_speculator(model_dir) {
        return Some(found.dir);
    }
    if is_hy4_flash_gguf_model(model_dir) {
        if let Ok(shards) = planner::open_local_gguf_shard_set(model_dir, &[]) {
            if let Ok(cfg) = hy4_flash::Hy4Config::from_gguf(&shards) {
                if let Some((path, _)) = planner::discover_local_hy4_dfly_gguf(model_dir, &[], &cfg)
                {
                    return Some(path);
                }
            }
        }
    } else if is_hy4_flash_model(model_dir) {
        if let hy4_flash::Dfly2Discovery::Found { dir, .. } =
            hy4_flash::discover_dfly2_dir(model_dir)
        {
            return (dir == model_dir || planner::has_valid_drafter_weights(&dir)).then_some(dir);
        }
    }
    if is_deepseek_v4_flash_model(model_dir) {
        match deepseek_v4_flash::DeepSeekV4FlashWeights::open_shard_set(model_dir, &[]) {
            Ok(shards) => match deepseek_v4_flash::DeepSeekV4FlashConfig::from_shard_set(&shards) {
                Ok(cfg) => match blocks::gguf::discover_compatible_dspark(
                    model_dir,
                    cfg.hidden_size,
                    cfg.num_layers,
                ) {
                    Ok(blocks::gguf::DsparkDiscovery::Selected { path, .. }) => return Some(path),
                    Ok(blocks::gguf::DsparkDiscovery::Ambiguous { dir, candidates }) => {
                        metal::log_warn!(
                            metal::log::LogDomain::Speculative,
                            "DSpark auto-discovery skipped: {} compatible candidates in '{}'; pass --speculative <path.gguf>",
                            candidates.len(),
                            dir.display()
                        );
                    }
                    Ok(blocks::gguf::DsparkDiscovery::None) => {}
                    Err(err) => {
                        metal::log_warn!(
                            metal::log::LogDomain::Speculative,
                            "DSpark auto-discovery skipped: {err}"
                        );
                    }
                },
                Err(err) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Speculative,
                        "DSpark auto-discovery skipped (backbone config parse failed): {err}"
                    );
                }
            },
            Err(err) => {
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    "DSpark auto-discovery skipped (backbone shard open failed): {err}"
                );
            }
        }
    }
    None
}

/// Speculative decoding's flags.
///
/// Speculative decoding auto-discovers `<model>/speculator/` unless
/// `--no-speculative` is set, or uses an explicit `--speculative <dir>` or
/// `--speculative-hf <repo>`. `--speculative-auto` hands the decision to the
/// policy instead of running on every request.
#[derive(Debug, Clone, Default)]
struct SpeculativeFlags {
    disabled: bool,
    disable_lookup: bool,
    drafter: Option<PathBuf>,
    drafter_hf: Option<hub::HfRepoSpec>,
    hf_bundled_drafter: Option<PathBuf>,
    automatic: bool,
    min_proposals: Option<usize>,
    max_proposals: Option<usize>,
    lookup_window: Option<usize>,
    confidence: Option<f32>,
}

impl SpeculativeFlags {
    /// Take one flag of the group, reporting whether it was ours.
    fn take(&mut self, flag: &str, value: Option<&str>) -> Result<bool, String> {
        match flag {
            "--no-speculative" => {
                self.disabled = true;
                Ok(true)
            }
            "--no-speculative-lookup" => {
                self.disable_lookup = true;
                Ok(true)
            }
            "--speculative" | "--draft-model" => {
                let path = value.ok_or_else(|| format!("{flag} needs a drafter directory"))?;
                self.drafter = Some(PathBuf::from(path));
                Ok(true)
            }
            "--speculative-hf" => {
                let raw = value.ok_or("--speculative-hf needs a Hugging Face repo spec")?;
                let spec = hub::parse_hf_repo_spec(raw)
                    .map_err(|err| format!("--speculative-hf: {err}"))?;
                self.drafter_hf = Some(spec);
                Ok(true)
            }
            "--speculative-auto" => {
                self.automatic = true;
                Ok(true)
            }
            "--speculative-min-proposals" => {
                self.min_proposals = Some(usize_of(flag, value)?);
                Ok(true)
            }
            "--speculative-max-proposals" => {
                self.max_proposals = Some(usize_of(flag, value)?);
                Ok(true)
            }
            "--speculative-lookup-window" => {
                self.lookup_window = Some(parse_lookup_window_arg(flag, value)?);
                Ok(true)
            }
            "--speculative-confidence" => {
                self.confidence = Some(float_of(flag, value)?);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Whether a flag of this group takes a value.
    fn consumes_value(flag: &str) -> bool {
        flag != "--speculative-auto"
            && flag != "--no-speculative"
            && flag != "--no-speculative-lookup"
            && (flag.starts_with("--speculative-")
                || flag == "--speculative"
                || flag == "--draft-model")
    }

    /// Validate flag conflicts and numeric bounds before performing any network download.
    fn validate_before_download(&self, require_explicit_for_knobs: bool) -> Result<(), String> {
        let has_knobs = self.automatic
            || self.min_proposals.is_some()
            || self.max_proposals.is_some()
            || self.lookup_window.is_some()
            || self.disable_lookup
            || self.confidence.is_some();
        if self.drafter.is_some() && self.drafter_hf.is_some() {
            return Err("--speculative and --speculative-hf cannot be combined".to_string());
        }
        if self.disabled {
            if self.drafter.is_some() || self.drafter_hf.is_some() || has_knobs {
                return Err(
                    "--no-speculative cannot be combined with --speculative, --speculative-hf, \
                     or speculative lookup options"
                        .to_string(),
                );
            }
            return Ok(());
        }
        if self.disable_lookup && self.lookup_window.is_some_and(|w| w > 0) {
            return Err(
                "--no-speculative-lookup cannot be combined with a non-zero \
                 --speculative-lookup-window"
                    .to_string(),
            );
        }
        // Note: `--speculative-lookup-window` and `--no-speculative-lookup` are intentionally
        // deferred until `into_config_for_model` so they work seamlessly with auto-discovered
        // `<model>/speculator/` directories in both `generate` and `serve`.
        if require_explicit_for_knobs
            && self.drafter.is_none()
            && self.drafter_hf.is_none()
            && (self.automatic || self.min_proposals.is_some() || self.max_proposals.is_some())
        {
            return Err(
                "a speculative setting was given without --speculative <drafter directory> \
                 or --speculative-hf <repo>"
                    .to_string(),
            );
        }
        if let Some(minimum) = self.min_proposals {
            if minimum == 0 {
                return Err("--speculative-min-proposals must be at least 1".to_string());
            }
        }
        if let Some(maximum) = self.max_proposals {
            if maximum == 0 {
                return Err("--speculative-max-proposals must be at least 1".to_string());
            }
            let min_floor = self.min_proposals.unwrap_or(1);
            if maximum < min_floor {
                return Err(
                    "--speculative-max-proposals must be at least --speculative-min-proposals"
                        .to_string(),
                );
            }
        }
        Ok(())
    }

    /// Effective online SAM suffix-lookup window for UMA budgeting (`0` when
    /// speculation or suffix lookup is disabled, or no drafter is resolved).
    fn effective_lookup_window(&self, has_drafter: bool) -> usize {
        if self.disabled || self.disable_lookup || !has_drafter {
            return 0;
        }
        self.lookup_window
            .unwrap_or(spec::DEFAULT_LOOKUP_WINDOW_TOKENS)
    }

    /// Resolve the drafter path for `model_dir` along with whether it was
    /// auto-discovered (`fail_open = true`).
    fn resolve_drafter(&self, model_dir: &Path) -> Option<(PathBuf, bool)> {
        if self.disabled {
            return None;
        }
        if let Some(explicit) = &self.drafter {
            return Some((explicit.clone(), false));
        }
        if let Some(bundled) = &self.hf_bundled_drafter {
            return Some((bundled.clone(), true));
        }
        discover_model_speculator(model_dir).map(|path| (path, true))
    }

    /// The engine configuration these flags describe, without model-directory
    /// auto-discovery.
    #[cfg(test)]
    fn into_config(self) -> Result<Option<engine::SpeculativeConfig>, String> {
        self.into_config_for_model(Path::new(""))
    }

    /// Reject external drafter flags on `clover_moe` checkpoints (which use native self-spec).
    fn reject_external_drafter_for_clover(&self) -> Result<(), String> {
        if self.drafter.is_some() || self.drafter_hf.is_some() {
            return Err(CLOVER_EXTERNAL_DRAFTER_ERR.to_string());
        }
        Ok(())
    }

    /// The engine configuration these flags describe, including `<model>/speculator/`
    /// auto-discovery when `--no-speculative` is not set.
    fn into_config_for_model(
        self,
        model_dir: &Path,
    ) -> Result<Option<engine::SpeculativeConfig>, String> {
        self.validate_before_download(false)?;
        if is_clover_model(model_dir) {
            self.reject_external_drafter_for_clover()?;
            return Ok(None);
        }
        if self.disabled {
            return Ok(None);
        }
        if self.drafter_hf.is_some() {
            return Err(
                "internal error: --speculative-hf must be resolved before opening the engine"
                    .to_string(),
            );
        }
        let Some((drafter, fail_open)) = self.resolve_drafter(model_dir) else {
            // `mistral_large5` supports built-in native MoE-MTP and LookupOnly tuning
            // via `--speculative-max-proposals` / `--speculative-lookup-window` without
            // requiring an external `--speculative <dir>` drafter.
            if is_mistral_large5_model(model_dir) && !self.automatic && self.min_proposals.is_none()
            {
                return Ok(None);
            }
            // A knob with no drafter is a mistake rather than a silent default:
            // the caller clearly meant to turn the feature on.
            if self.automatic
                || self.min_proposals.is_some()
                || self.max_proposals.is_some()
                || self.lookup_window.is_some()
            {
                return Err(
                    "a speculative setting was given without --speculative <drafter directory> \
                     or --speculative-hf <repo>"
                        .to_string(),
                );
            }
            return Ok(None);
        };
        let mut config = engine::SpeculativeConfig::new(drafter);
        config.enablement = if self.automatic {
            engine::Enablement::Automatic
        } else {
            engine::Enablement::Forced
        };
        config.min_proposals = self.min_proposals.unwrap_or(1);
        config.max_proposals = self.max_proposals;
        if self.disable_lookup {
            config.suffix_lookup_window = 0;
            config.lookup = engine::LookupWindow::new(0, 0);
        } else if let Some(window) = self.lookup_window {
            config.suffix_lookup_window = window;
            config.lookup = engine::LookupWindow::new(window, window);
        }
        config.confidence_threshold = self.confidence;
        config.fail_open = fail_open;
        Ok(Some(config))
    }
}

/// Parse `--speculative-lookup-window <n|k>` accepting plain token counts (`0`,
/// `65536`) or binary `k`/`m` suffixes (`32k`, `64k`, `1m`).
fn parse_lookup_window_arg(flag: &str, value: Option<&str>) -> Result<usize, String> {
    let raw = value.ok_or_else(|| format!("{flag} needs a value"))?;
    let trimmed = raw.trim();
    if let Ok(n) = trimmed.parse::<usize>() {
        return Ok(n);
    }
    let lower = trimmed.to_ascii_lowercase();
    let (num_str, mult) = if let Some(prefix) = lower.strip_suffix('k') {
        (prefix, 1024usize)
    } else if let Some(prefix) = lower.strip_suffix('m') {
        (prefix, 1024usize * 1024)
    } else {
        return Err(format!("{flag} needs a number (optional k/m suffix)"));
    };
    let count = num_str
        .parse::<usize>()
        .map_err(|_| format!("{flag} needs a number (optional k/m suffix)"))?;
    count
        .checked_mul(mult)
        .ok_or_else(|| format!("{flag} value '{raw}' overflows usize"))
}

fn usize_of(flag: &str, value: Option<&str>) -> Result<usize, String> {
    value
        .ok_or_else(|| format!("{flag} needs a value"))?
        .parse::<usize>()
        .map_err(|_| format!("{flag} needs a number"))
}

fn float_of(flag: &str, value: Option<&str>) -> Result<f32, String> {
    value
        .ok_or_else(|| format!("{flag} needs a value"))?
        .parse::<f32>()
        .map_err(|_| format!("{flag} needs a number"))
}

/// One CLI option and its 1:1 `GENIE_*` environment variable counterpart.
struct EnvFlagSpec {
    flag: &'static str,
    env_var: &'static str,
    is_bool: bool,
}

const GENERATE_ENV_FLAGS: &[EnvFlagSpec] = &[
    EnvFlagSpec {
        flag: "--model",
        env_var: "GENIE_MODEL",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--model-hf",
        env_var: "GENIE_MODEL_HF",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--prompt",
        env_var: "GENIE_PROMPT",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--max-tokens",
        env_var: "GENIE_MAX_TOKENS",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--context",
        env_var: "GENIE_CONTEXT",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--reasoning-effort",
        env_var: "GENIE_REASONING_EFFORT",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--kv-format",
        env_var: "GENIE_KV_FORMAT",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--activation-format",
        env_var: "GENIE_ACTIVATION_FORMAT",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--cached-state-format",
        env_var: "GENIE_CACHED_STATE_FORMAT",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--kv-pool-bytes",
        env_var: "GENIE_KV_POOL_BYTES",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--no-ane-accelerate",
        env_var: "GENIE_NO_ANE_ACCELERATE",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--no-expert-streaming",
        env_var: "GENIE_NO_EXPERT_STREAMING",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--no-async-schedule",
        env_var: "GENIE_NO_ASYNC_SCHEDULE",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--mask-eos-on-ignore-eos",
        env_var: "GENIE_MASK_EOS_ON_IGNORE_EOS",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--speculative",
        env_var: "GENIE_SPECULATIVE",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--speculative-hf",
        env_var: "GENIE_SPECULATIVE_HF",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--no-speculative",
        env_var: "GENIE_NO_SPECULATIVE",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--speculative-auto",
        env_var: "GENIE_SPECULATIVE_AUTO",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--speculative-min-proposals",
        env_var: "GENIE_SPECULATIVE_MIN_PROPOSALS",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--speculative-max-proposals",
        env_var: "GENIE_SPECULATIVE_MAX_PROPOSALS",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--speculative-lookup-window",
        env_var: "GENIE_SPECULATIVE_LOOKUP_WINDOW",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--no-speculative-lookup",
        env_var: "GENIE_NO_SPECULATIVE_LOOKUP",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--speculative-confidence",
        env_var: "GENIE_SPECULATIVE_CONFIDENCE",
        is_bool: false,
    },
];

const SERVE_ENV_FLAGS: &[EnvFlagSpec] = &[
    EnvFlagSpec {
        flag: "--model",
        env_var: "GENIE_MODEL",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--model-hf",
        env_var: "GENIE_MODEL_HF",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--served-model-name",
        env_var: "GENIE_SERVED_MODEL_NAME",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--log-level",
        env_var: "GENIE_LOG_LEVEL",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--host",
        env_var: "GENIE_HOST",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--port",
        env_var: "GENIE_PORT",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--control-socket",
        env_var: registry::CONTROL_SOCKET_ENV,
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--registry",
        env_var: registry::MODEL_REGISTRY_ENV,
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--idle-timeout",
        env_var: registry::IDLE_TIMEOUT_ENV,
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--max-loaded-models",
        env_var: registry::MAX_LOADED_MODELS_ENV,
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--context",
        env_var: "GENIE_CONTEXT",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--kv-format",
        env_var: "GENIE_KV_FORMAT",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--activation-format",
        env_var: "GENIE_ACTIVATION_FORMAT",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--cached-state-format",
        env_var: "GENIE_CACHED_STATE_FORMAT",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--kv-pool-bytes",
        env_var: "GENIE_KV_POOL_BYTES",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--no-ane-accelerate",
        env_var: "GENIE_NO_ANE_ACCELERATE",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--no-expert-streaming",
        env_var: "GENIE_NO_EXPERT_STREAMING",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--no-async-schedule",
        env_var: "GENIE_NO_ASYNC_SCHEDULE",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--mask-eos-on-ignore-eos",
        env_var: "GENIE_MASK_EOS_ON_IGNORE_EOS",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--no-gpu-keepalive",
        env_var: "GENIE_NO_GPU_KEEPALIVE",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--no-private-image-urls",
        env_var: "GENIE_NO_PRIVATE_IMAGE_URLS",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--concurrency",
        env_var: "GENIE_CONCURRENCY",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--max-images",
        env_var: "GENIE_MAX_IMAGES",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--max-audio-bytes",
        env_var: "GENIE_MAX_AUDIO_BYTES",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--no-generation-config",
        env_var: "GENIE_NO_GENERATION_CONFIG",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--temperature",
        env_var: "GENIE_TEMPERATURE",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--top-k",
        env_var: "GENIE_TOP_K",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--top-p",
        env_var: "GENIE_TOP_P",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--min-p",
        env_var: "GENIE_MIN_P",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--repetition-penalty",
        env_var: "GENIE_REPETITION_PENALTY",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--presence-penalty",
        env_var: "GENIE_PRESENCE_PENALTY",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--frequency-penalty",
        env_var: "GENIE_FREQUENCY_PENALTY",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--suffix-repetition-length",
        env_var: "GENIE_SUFFIX_REPETITION_LENGTH",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--banned-tokens",
        env_var: "GENIE_BANNED_TOKENS",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--no-prefix-cache",
        env_var: "GENIE_NO_PREFIX_CACHE",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--no-prefix-cache-cold",
        env_var: "GENIE_NO_PREFIX_CACHE_COLD",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--prefix-cache-page-size",
        env_var: "GENIE_PREFIX_CACHE_PAGE_SIZE",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--prefix-cache-hot-bytes",
        env_var: "GENIE_PREFIX_CACHE_HOT_BYTES",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--prefix-cache-ttl",
        env_var: "GENIE_PREFIX_CACHE_TTL",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--prefix-cache-peak-headroom",
        env_var: "GENIE_PREFIX_CACHE_PEAK_HEADROOM",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--prefix-cache-session-cap",
        env_var: "GENIE_PREFIX_CACHE_SESSION_CAP",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--prefix-cache-salt",
        env_var: "GENIE_PREFIX_CACHE_SALT",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--prefix-cache-cold-dir",
        env_var: "GENIE_PREFIX_CACHE_COLD_DIR",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--prefix-cache-disk-quota",
        env_var: "GENIE_PREFIX_CACHE_DISK_QUOTA",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--speculative",
        env_var: "GENIE_SPECULATIVE",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--speculative-hf",
        env_var: "GENIE_SPECULATIVE_HF",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--no-speculative",
        env_var: "GENIE_NO_SPECULATIVE",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--speculative-auto",
        env_var: "GENIE_SPECULATIVE_AUTO",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--speculative-min-proposals",
        env_var: "GENIE_SPECULATIVE_MIN_PROPOSALS",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--speculative-max-proposals",
        env_var: "GENIE_SPECULATIVE_MAX_PROPOSALS",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--speculative-lookup-window",
        env_var: "GENIE_SPECULATIVE_LOOKUP_WINDOW",
        is_bool: false,
    },
    EnvFlagSpec {
        flag: "--no-speculative-lookup",
        env_var: "GENIE_NO_SPECULATIVE_LOOKUP",
        is_bool: true,
    },
    EnvFlagSpec {
        flag: "--speculative-confidence",
        env_var: "GENIE_SPECULATIVE_CONFIDENCE",
        is_bool: false,
    },
];

fn env_lookup(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn parse_env_bool(env_var: &str, raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "false" | "off" | "no" => Ok(false),
        "1" | "true" | "on" | "yes" => Ok(true),
        _ => Err(format!(
            "{env_var} expects a boolean (1/0, true/false, on/off, yes/no), got '{raw}'"
        )),
    }
}

/// Prepend env-derived arguments before explicit CLI arguments so CLI flags
/// always override environment variables.
///
/// Returns `(combined_args, env_arg_count)` so mutually exclusive flag pairs
/// can distinguish environment values from explicit CLI overrides.
fn prepend_env_args(
    specs: &[EnvFlagSpec],
    env: impl Fn(&str) -> Option<String>,
    cli_args: &[String],
) -> Result<(Vec<String>, usize), String> {
    let mut combined = Vec::with_capacity(cli_args.len());
    for spec in specs {
        let Some(raw) = env(spec.env_var) else {
            continue;
        };
        if spec.is_bool {
            if parse_env_bool(spec.env_var, &raw)? {
                combined.push(spec.flag.to_string());
            }
        } else if !raw.is_empty() {
            combined.push(spec.flag.to_string());
            combined.push(raw);
        }
    }
    let env_arg_count = combined.len();
    combined.extend_from_slice(cli_args);
    Ok((combined, env_arg_count))
}

#[cfg(test)]
fn parse(arguments: &[String]) -> Result<Options, String> {
    parse_with_env(arguments, |_| None)
}

fn parse_with_env(
    arguments: &[String],
    env: impl Fn(&str) -> Option<String>,
) -> Result<Options, String> {
    let (arguments, env_arg_count) = prepend_env_args(GENERATE_ENV_FLAGS, &env, arguments)?;
    let mut model_sources = ExclusiveSource::default();
    let mut speculative_sources = ExclusiveSource::default();
    let mut cli_gguf_shards: Vec<PathBuf> = Vec::new();
    let mut cli_mmproj: Option<PathBuf> = None;
    let mut cli_no_vision = false;
    let mut prompt = None;
    let mut max_tokens = 32usize;
    let mut context: Option<usize> = None;
    let mut reasoning_effort: Option<String> = None;
    let mut kv_format = KvFormat::Bf16;
    let mut kv_format_explicit = false;
    let mut activation_format = engine::ActivationFormat::default();
    let mut activation_format_explicit = false;
    let mut cached_state_format: Option<engine::CachedStateFormat> = None;
    let mut kv_pool_bytes = None;
    let mut disable_ane_accelerate = false;
    let mut disable_expert_streaming = false;
    let mut disable_async_schedule = false;
    let mut mask_eos_on_ignore_eos = false;
    let mut speculative = SpeculativeFlags::default();
    let mut visuals: Vec<VisualInput> = Vec::new();

    let mut index = 0usize;
    while index < arguments.len() {
        let is_cli = index >= env_arg_count;
        let flag = arguments[index].as_str();
        let next = arguments.get(index + 1).map(String::as_str);
        let value = || {
            arguments
                .get(index + 1)
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag {
            "--model" => {
                model_sources.set_local(PathBuf::from(value()?), is_cli);
                index += 2;
                continue;
            }
            "--gguf-shard" | "--ple" => {
                let raw = value()?;
                if raw.trim().is_empty() {
                    return Err(format!("{flag} path must not be empty"));
                }
                cli_gguf_shards.push(PathBuf::from(raw));
                index += 2;
                continue;
            }
            "--mmproj" => {
                let raw = value()?;
                let path = PathBuf::from(raw);
                ensure_non_empty_mmproj_path(&path)?;
                cli_mmproj = Some(path);
                index += 2;
                continue;
            }
            "--no-vision" => {
                cli_no_vision = true;
                index += 1;
                continue;
            }
            "--model-hf" => {
                model_sources.set_hf(value()?, is_cli);
                index += 2;
                continue;
            }
            "--speculative" | "--draft-model" => {
                let path = arguments
                    .get(index + 1)
                    .cloned()
                    .ok_or_else(|| format!("{flag} needs a drafter directory"))?;
                speculative_sources.set_local(PathBuf::from(path), is_cli);
                index += 2;
                continue;
            }
            "--speculative-hf" => {
                let raw = arguments
                    .get(index + 1)
                    .cloned()
                    .ok_or_else(|| "--speculative-hf needs a Hugging Face repo spec".to_string())?;
                speculative_sources.set_hf(raw, is_cli);
                index += 2;
                continue;
            }
            _ => {}
        }
        if speculative.take(flag, next)? {
            index += if SpeculativeFlags::consumes_value(flag) {
                2
            } else {
                1
            };
            continue;
        }
        match flag {
            "--prompt" => {
                prompt = Some(value()?);
                index += 2;
            }
            "--no-ane-accelerate" => {
                disable_ane_accelerate = true;
                index += 1;
            }
            "--no-expert-streaming" => {
                disable_expert_streaming = true;
                index += 1;
            }
            "--no-async-schedule" => {
                disable_async_schedule = true;
                index += 1;
            }
            "--mask-eos-on-ignore-eos" => {
                mask_eos_on_ignore_eos = true;
                index += 1;
            }
            "--max-tokens" => {
                max_tokens = value()?
                    .parse()
                    .map_err(|_| "--max-tokens needs a number".to_string())?;
                index += 2;
            }
            "--context" => {
                context = parse_context_arg(&value()?)?;
                index += 2;
            }
            "--reasoning-effort" => {
                reasoning_effort = Some(parse_cli_reasoning_effort(&value()?)?);
                index += 2;
            }
            "--kv-format" => {
                kv_format = value()?
                    .parse::<KvFormat>()
                    .map_err(|error| format!("--kv-format: {error}"))?;
                kv_format_explicit = true;
                index += 2;
            }
            "--activation-format" => {
                activation_format = value()?
                    .parse::<engine::ActivationFormat>()
                    .map_err(|error| format!("--activation-format: {error}"))?;
                activation_format_explicit = true;
                index += 2;
            }
            "--cached-state-format" => {
                cached_state_format = Some(
                    value()?
                        .parse::<engine::CachedStateFormat>()
                        .map_err(|error| format!("--cached-state-format: {error}"))?,
                );
                index += 2;
            }
            "--kv-pool-bytes" => {
                kv_pool_bytes = Some(
                    parse_byte_size_u64(&value()?, true)
                        .map_err(|error| format!("--kv-pool-bytes: {error}"))?,
                );
                index += 2;
            }
            // Both visual flags repeat, and the order they repeat in is the
            // request's part order. The bounds are checked once over every
            // plan afterwards, so this parser counts nothing of its own.
            "--image" => {
                visuals.push(VisualInput {
                    kind: VisualInputKind::Image,
                    source: PathBuf::from(value()?),
                });
                index += 2;
            }
            "--frames" => {
                visuals.push(VisualInput {
                    kind: VisualInputKind::Frames,
                    source: PathBuf::from(value()?),
                });
                index += 2;
            }
            other => return Err(format!("unknown option '{other}'\n\n{GENERATE_USAGE}")),
        }
    }

    let model = model_sources
        .resolve("--model", "--model-hf", "GENIE_MODEL", "GENIE_MODEL_HF")?
        .ok_or_else(|| format!("either --model or --model-hf is required\n\n{GENERATE_USAGE}"))?;
    match speculative_sources.resolve(
        "--speculative",
        "--speculative-hf",
        "GENIE_SPECULATIVE",
        "GENIE_SPECULATIVE_HF",
    )? {
        Some(ModelSource::LocalDir(path)) => speculative.drafter = Some(path),
        Some(ModelSource::HfRepo(spec)) => speculative.drafter_hf = Some(spec),
        None => {}
    }
    let prompt = prompt.ok_or_else(|| format!("--prompt is required\n\n{GENERATE_USAGE}"))?;
    if max_tokens == 0 {
        return Err("--max-tokens must be at least 1".to_string());
    }
    if context == Some(0) {
        return Err("--context must be at least 1".to_string());
    }
    if kv_pool_bytes == Some(0) {
        return Err("--kv-pool-bytes must be at least 1".to_string());
    }
    let local_clover_dir = match &model {
        ModelSource::LocalDir(dir) if is_clover_model(dir) => Some(dir.as_path()),
        _ => None,
    };
    let is_local_mistral5 =
        matches!(&model, ModelSource::LocalDir(dir) if is_mistral_large5_model(dir));
    // `mistral_large5` supports native MTP / LookupOnly knobs (`max_proposals`,
    // `lookup_window`, `disable_lookup`, `confidence`) without an external drafter,
    // but still rejects drafter-only `--speculative-automatic` / `--speculative-min-proposals`
    // up front before any download.
    let require_explicit_for_knobs = if local_clover_dir.is_some() {
        false
    } else if is_local_mistral5 {
        speculative.automatic || speculative.min_proposals.is_some()
    } else {
        true
    };
    speculative.validate_before_download(require_explicit_for_knobs)?;
    validate_clover_options(local_clover_dir, &speculative, &env)?;
    let extra_gguf_shards = resolve_extra_gguf_shards(cli_gguf_shards, &env)?;
    let (mmproj_path, disable_vision) =
        resolve_vision_mmproj_options(cli_mmproj, cli_no_vision, &env)?;
    let cached_state_format_explicit = cached_state_format.is_some();
    let cached_state_format =
        cached_state_format.unwrap_or_else(|| derive_cached_state_format(kv_format));
    Ok(Options {
        model,
        extra_gguf_shards,
        mmproj_path,
        disable_vision,
        prompt,
        max_tokens,
        context,
        reasoning_effort,
        kv_format,
        kv_format_explicit,
        activation_format,
        activation_format_explicit,
        cached_state_format,
        cached_state_format_explicit,
        kv_pool_bytes,
        disable_ane_accelerate,
        disable_expert_streaming,
        disable_async_schedule,
        mask_eos_on_ignore_eos,
        speculative,
        visuals,
    })
}

/// Which visual a `--image` or `--frames` input asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisualInputKind {
    /// One image file.
    Image,
    /// A directory of frame files, read in order.
    Frames,
}

/// One visual input, in the order the command line gave it.
///
/// The order is the request's part order, so a command line that mixes
/// `--image` and `--frames` plans the sequence it wrote rather than a
/// regrouping of it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct VisualInput {
    kind: VisualInputKind,
    source: PathBuf,
}

/// What one asset's source declared, kept only so the report can name it.
///
/// A plan carries the planned geometry, not the extent the file claimed, and
/// a caller shortens the file it holds rather than the one the plan resized.
/// Reporting both is what lets a caller act on the report.
struct ProbedSource {
    width: u32,
    height: u32,
    /// Frames the directory held; `None` for a single image.
    frames_on_disk: Option<usize>,
}

/// The patch geometry the model directory declares.
///
/// The triple is the checkpoint's own, read from its `vision_config` and never
/// a default this binary invents: a checkpoint with no visual stack is refused
/// here by name instead of being planned as though it had one.
fn patch_geometry(model: &Path) -> Result<PatchGeometry, String> {
    let document = std::fs::read_to_string(model.join("config.json"))
        .map_err(|error| format!("cannot read the model's config: {error}"))?;
    if is_mistral_large5_model(model) {
        let cfg = mistral_large5::MistralLarge5Config::from_dir(model)
            .map_err(|error| format!("cannot use the model's config: {error}"))?;
        let declared = cfg.vision_config.ok_or_else(|| {
            "the model's visual surface refuses: language-model-only checkpoint has no vision_config"
                .to_string()
        })?;
        let edge = |name: &str, value: usize| {
            u32::try_from(value)
                .map_err(|_| format!("the surface's {name} {value} does not fit u32"))
        };
        return PatchGeometry::new(
            edge("patch_size", declared.patch_size)?,
            1,
            edge("spatial_merge_size", declared.spatial_merge_size)?,
        )
        .map_err(|error| format!("the model's patch geometry refuses: {error}"));
    }
    if is_muse_glimmer_model(model) {
        let cfg = muse_glimmer::MuseGlimmerConfig::from_dir(model)
            .map_err(|error| format!("cannot use the model's config: {error}"))?;
        let declared = cfg.vision_config.ok_or_else(|| {
            "the model's visual surface refuses: language-model-only checkpoint has no vision_config"
                .to_string()
        })?;
        let edge = |name: &str, value: usize| {
            u32::try_from(value)
                .map_err(|_| format!("the surface's {name} {value} does not fit u32"))
        };
        return PatchGeometry::new(
            edge("patch_size", declared.patch_size)?,
            edge("patch_temporal", declared.patch_temporal)?,
            edge("merge_size", declared.merge_size)?,
        )
        .map_err(|error| format!("the model's patch geometry refuses: {error}"));
    }
    if is_qwen4_model(model) {
        let cfg = qwen4::Qwen4Config::from_dir(model)
            .map_err(|error| format!("cannot use the model's config: {error}"))?;
        let declared = cfg.vision.ok_or_else(|| {
            "the model's visual surface refuses: language-model-only checkpoint has no vision_config"
                .to_string()
        })?;
        let edge = |name: &str, value: usize| {
            u32::try_from(value)
                .map_err(|_| format!("the surface's {name} {value} does not fit u32"))
        };
        return PatchGeometry::new(
            edge("patch_size", declared.patch_size)?,
            edge("temporal_patch_size", declared.temporal_patch_size)?,
            edge("spatial_merge_size", declared.spatial_merge_size)?,
        )
        .map_err(|error| format!("the model's patch geometry refuses: {error}"));
    }
    if is_hy4_flash_model(model) {
        let cfg = hy4_flash::Hy4Config::from_json(&document)
            .map_err(|error| format!("cannot use the model's config: {error}"))?;
        let declared = cfg.vision.ok_or_else(|| {
            "the model's visual surface refuses: language-model-only checkpoint has no vision_config"
                .to_string()
        })?;
        let edge = |name: &str, value: usize| {
            u32::try_from(value)
                .map_err(|_| format!("the surface's {name} {value} does not fit u32"))
        };
        return PatchGeometry::new(
            edge("patch_size", declared.patch_size)?,
            1,
            edge("spatial_merge_size", declared.spatial_merge_size)?,
        )
        .map_err(|error| format!("the model's patch geometry refuses: {error}"));
    }
    if is_minicpm5_model(model) {
        return Err(
            "the model's visual surface refuses: minicpm5_moe is a text-only checkpoint without vision_config"
                .to_string(),
        );
    }
    if is_clover_model(model) {
        return Err(
            "the model's visual surface refuses: clover_moe is a text-only checkpoint without vision_config"
                .to_string(),
        );
    }
    if is_inkling2_model(model) {
        let cfg = inkling2::Inkling2Config::from_json(&document)
            .map_err(|error| format!("cannot use the model's config: {error}"))?;
        if cfg.vision.is_none() {
            return Err("the model's visual surface refuses: language-model-only checkpoint has no vision_config".to_string());
        }
    }
    let config = qwen3_5::config::Config::from_json(&document)
        .map_err(|error| format!("cannot use the model's config: {error}"))?;
    let surface = config
        .visual()
        .map_err(|error| format!("the model's visual surface refuses: {error}"))?;
    let declared = surface.vision;
    let edge = |name: &str, value: usize| {
        u32::try_from(value).map_err(|_| format!("the surface's {name} {value} does not fit u32"))
    };
    PatchGeometry::new(
        edge("patch_size", declared.patch_size)?,
        edge("temporal_patch_size", declared.temporal_patch_size)?,
        edge("spatial_merge_size", declared.spatial_merge_size)?,
    )
    .map_err(|error| format!("the model's patch geometry refuses: {error}"))
}

/// Return a model-specific [`vision::VisionProcessorConfig`] when the architecture uses
/// non-default resize rules (e.g. Pixtral downscale-only without the 65,536-pixel floor).
fn vision_processor_config(model: &Path) -> Result<Option<vision::VisionProcessorConfig>, String> {
    if is_mistral_large5_model(model) {
        let cfg = mistral_large5::MistralLarge5Config::from_dir(model)
            .map_err(|error| format!("cannot use the model's config: {error}"))?;
        let declared = cfg.vision_config.ok_or_else(|| {
            "the model's visual surface refuses: language-model-only checkpoint has no vision_config"
                .to_string()
        })?;
        return Ok(Some(declared.processor_config()));
    }
    Ok(None)
}

/// Every input's plan, as one report line per asset plus one for the request.
///
/// The request-level bounds are asked once, over every plan, through the one
/// entry point that owns them. A refusal therefore names the whole request
/// rather than the asset that happened to cross a bound first, and nothing is
/// reported for a request the bounds refuse.
#[cfg_attr(not(test), allow(dead_code))]
fn plan_visuals(visuals: &[VisualInput], geometry: PatchGeometry) -> Result<Vec<String>, String> {
    plan_visuals_with_config(visuals, geometry, None)
}

fn plan_visuals_with_config(
    visuals: &[VisualInput],
    geometry: PatchGeometry,
    processor_config: Option<vision::VisionProcessorConfig>,
) -> Result<Vec<String>, String> {
    let mut lines = Vec::with_capacity(visuals.len() + 1);
    let mut plans = Vec::with_capacity(visuals.len());
    for (index, input) in visuals.iter().enumerate() {
        let (source, plan) = plan_one(input, geometry, processor_config)?;
        let merged = plan
            .merged_tokens()
            .ok_or_else(|| named_refusal(input.source.display(), "holds no merged token count"))?;
        lines.push(describe_plan(index + 1, input, &source, &plan, merged));
        plans.push(plan);
    }
    let merged_tokens = vision::plan_request(&plans)
        .map_err(|error| format!("the visual plans are refused: {error}"))?;
    lines.push(request_total(&plans, merged_tokens));
    Ok(lines)
}

/// One input's plan, and the source facts its report line names.
fn plan_one(
    input: &VisualInput,
    geometry: PatchGeometry,
    processor_config: Option<vision::VisionProcessorConfig>,
) -> Result<(ProbedSource, VisualPlan), String> {
    match input.kind {
        VisualInputKind::Image => {
            let dimensions = probe_source(&input.source)?;
            let plan = match processor_config {
                Some(cfg) => {
                    VisualPlan::image_with_config(&cfg, dimensions.width, dimensions.height)
                }
                None => VisualPlan::image(geometry, dimensions.width, dimensions.height),
            }
            .map_err(|error| named_refusal(input.source.display(), error))?;
            Ok((
                ProbedSource {
                    width: dimensions.width,
                    height: dimensions.height,
                    frames_on_disk: None,
                },
                plan,
            ))
        }
        VisualInputKind::Frames => {
            let files = read_frame_directory(input)?;
            let mut head: Option<SourceDimensions> = None;
            for (index, file) in files.iter().enumerate() {
                let dimensions = probe_source(file)?;
                match head {
                    None => head = Some(dimensions),
                    Some(first)
                        if dimensions.width != first.width || dimensions.height != first.height =>
                    {
                        // A sequence is resized as one extent, so a frame of a
                        // different size has no place in this plan. Both sizes
                        // are named because the caller has to know which frame
                        // disagrees before it can shorten its directory.
                        return Err(named_refusal(
                            input.source.display(),
                            format!(
                                "frame {index} is {}x{} but frame 0 is {}x{}; every frame in a \
                                 sequence must share width and height",
                                dimensions.width, dimensions.height, first.width, first.height
                            ),
                        ));
                    }
                    Some(_) => {}
                }
            }
            // An empty directory holds no extent to plan from, so the sampler
            // is never reached; its own refusal is what is reported.
            let Some(first) = head else {
                return Err(named_refusal(input.source.display(), LimitError::NoFrames));
            };
            let plan = VisualPlan::frame_sequence(
                geometry,
                first.width,
                first.height,
                &frame_timestamps(files.len()),
            )
            .map_err(|error| named_refusal(input.source.display(), error))?;
            Ok((
                ProbedSource {
                    width: first.width,
                    height: first.height,
                    frames_on_disk: Some(files.len()),
                },
                plan,
            ))
        }
    }
}

/// One file's source dimensions, admitted through the source caps.
///
/// A plan needs the extent, not the pixels. The probe reads the decoder's own
/// dimensions out of a bounded header window and allocates no pixel buffer, so
/// reporting a plan costs a header read and happens before any source could
/// cost memory.
fn probe_source(path: &Path) -> Result<SourceDimensions, String> {
    let dimensions = probe_file(path).map_err(|error| named_refusal(path.display(), error))?;
    decoded_cost(dimensions).map_err(|error| named_refusal(path.display(), error))?;
    Ok(dimensions)
}

/// The frame files one directory holds, in byte order of file name.
///
/// Only regular files are admitted. A subdirectory or a symlink is refused by
/// name rather than skipped: a frame that quietly vanished between the
/// directory and the plan is exactly the failure this command must not have,
/// and a caller that never saw the refusal has nothing to fix. File names are
/// compared as bytes, so a directory written as zero-padded numbers reads back
/// in the order it was meant to.
fn read_frame_directory(input: &VisualInput) -> Result<Vec<PathBuf>, String> {
    let directory = &input.source;
    let entries = std::fs::read_dir(directory)
        .map_err(|error| named_refusal(directory.display(), format!("cannot be read: {error}")))?;
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| {
            named_refusal(directory.display(), format!("cannot be read: {error}"))
        })?;
        let name = entry.file_name().to_string_lossy().into_owned();
        // `file_type` does not follow a symlink, so a link to a real image is
        // refused here rather than read through.
        let kind = entry
            .file_type()
            .map_err(|error| named_refusal(&name, format!("cannot be examined: {error}")))?;
        if !kind.is_file() {
            return Err(format!(
                "the visual plan for {} is refused: it holds {name}, which is not a regular file",
                directory.display(),
            ));
        }
        files.push(entry.path());
    }
    files.sort_by(|left, right| left.file_name().cmp(&right.file_name()));
    Ok(files)
}

/// The moments a directory's frames are placed at.
///
/// A frame file carries no time of its own, so the frames are placed evenly at
/// the processor's own sampling rate. Spacing them at `SAMPLE_FPS` is what
/// makes the sampler keep every one of them: a plan that named a frame it
/// dropped would leave the caller unable to predict the count it has to
/// shorten its input to, and a rate this binary invented would put a number the
/// caller never chose into the plan.
fn frame_timestamps(count: usize) -> Vec<f64> {
    (0..count).map(|index| index as f64 / SAMPLE_FPS).collect()
}

/// One asset's report line.
///
/// The grid, the resized extent and the merged count are the plan's own
/// arithmetic; the source extent is the header's, because the two are what a
/// caller compares to decide what to resize.
fn describe_plan(
    index: usize,
    input: &VisualInput,
    source: &ProbedSource,
    plan: &VisualPlan,
    merged: u64,
) -> String {
    let grid = plan.grid();
    let resized = plan.resized();
    let source_line = format!("source {}x{}", source.width, source.height);
    let lead = match input.kind {
        VisualInputKind::Image => format!("image {} {}", input.source.display(), source_line),
        VisualInputKind::Frames => format!(
            "frames {} {} on disk, {} sampled {}",
            input.source.display(),
            source.frames_on_disk.unwrap_or(0),
            plan.sampled().len(),
            source_line
        ),
    };
    // Only a sequence can repeat a frame: an image is a single frame the
    // temporal axis duplicates, which is not the same statement.
    let repeated = match input.kind {
        VisualInputKind::Frames if plan.temporal().repeats_last => " (last frame repeated)",
        _ => "",
    };
    format!(
        "visual plan {index}: {lead} planned {}x{} grid t={} h={} w={} merged {merged}{repeated}",
        resized.width, resized.height, grid.t, grid.h, grid.w,
    )
}

/// The request's own line: what every plan adds up to, against the bound.
///
/// The admitted merged count and the bound are both the request check's own
/// figures, so this line reports a total rather than a second opinion about it.
fn request_total(plans: &[VisualPlan], merged_tokens: u64) -> String {
    let mut images = 0u64;
    let mut sequences = 0u64;
    let mut sampled = 0u64;
    for plan in plans {
        match plan.kind() {
            InputKind::Image => images += 1,
            InputKind::FrameSequence => {
                sequences += 1;
                sampled += plan.sampled().len() as u64;
            }
        }
    }
    format!(
        "visual plan request: {}, {}, {merged_tokens} merged tokens, sampled frames {sampled}, \
         limit {MAX_MERGED_TOKENS}",
        counted(images, "image"),
        counted(sequences, "sequence"),
    )
}

/// A count with the noun it needs, so a report never reads "1 images".
fn counted(count: u64, singular: &str) -> String {
    if count == 1 {
        format!("1 {singular}")
    } else {
        format!("{count} {singular}s")
    }
}

/// A refusal wrapped with the input that earned it.
///
/// The limit and the demand are the words of the crate that owns the bound;
/// this only says whose input was refused, so no bound is restated here.
fn named_refusal<E: std::fmt::Display, L: std::fmt::Display>(label: L, error: E) -> String {
    format!("the visual plan for {label} is refused: {error}")
}

/// What a visual command line does once it has reported its plan.
///
/// The plan is real and the bounds were checked, but `generate` runs a bare
/// prompt continuation with no chat template, so the placeholder rows a plan
/// describes cannot be filled here. Visual inference runs through the engine
/// behind `genie serve`; naming that is the difference between a request that
/// says what it did not do and one that quietly drops every visual part.
fn refuse_visual_inference() -> String {
    "the visual plan is reported, but this build does not run visual inference; visual \
     inference runs through genie serve"
        .to_string()
}

/// The parsed `genie serve` command line.
const DEFAULT_SERVED_MODEL_NAME: &str = "genie";

#[derive(Debug)]
struct ServeOptions {
    model: Option<ModelSource>,
    extra_gguf_shards: Vec<PathBuf>,
    mmproj_path: Option<PathBuf>,
    disable_vision: bool,
    served_model_name: String,
    host: String,
    port: u16,
    control_socket: PathBuf,
    registry_path: PathBuf,
    idle_timeout: Option<Duration>,
    idle_timeout_override: Option<Option<Duration>>,
    max_loaded_models: registry::MaxLoadedModels,
    context: Option<usize>,
    kv_format: KvFormat,
    kv_format_explicit: bool,
    activation_format: engine::ActivationFormat,
    activation_format_explicit: bool,
    cached_state_format: engine::CachedStateFormat,
    cached_state_format_explicit: bool,
    kv_pool_bytes: Option<u64>,
    concurrency: usize,
    concurrency_explicit: bool,
    max_images: usize,
    max_audio_bytes: usize,
    log_level: oslog::LogLevel,
    ignore_model_generation_config: bool,
    overrides: engine::SamplingOverrides,
    /// The hot prefix cache's flags (ON by default unless `--no-prefix-cache`).
    prefix_cache: PrefixCacheFlags,
    /// Speculative decoding's flags, off unless `--speculative` / `--speculative-hf`
    /// is present or `<model>/speculator/` is auto-discovered.
    speculative: SpeculativeFlags,
    /// Disable the startup-frozen Neural Engine prefill lane (`--no-ane-accelerate`).
    disable_ane_accelerate: bool,
    /// Disable automatic UMA-aware NVMe streaming for sparse MoE routed experts
    /// (`--no-expert-streaming` / `GENIE_NO_EXPERT_STREAMING=1`).
    disable_expert_streaming: bool,
    /// Disable asynchronous CPU/GPU/ANE pipeline scheduling
    /// (`--no-async-schedule` / `GENIE_NO_ASYNC_SCHEDULE=1`).
    disable_async_schedule: bool,
    /// When `true`, requests with `ignore_eos = true` mask EOS logits to `-inf`
    /// (`--mask-eos-on-ignore-eos` / `GENIE_MASK_EOS_ON_IGNORE_EOS=1`).
    mask_eos_on_ignore_eos: bool,
    /// Keep resident GPU allocations wired across idle gaps (`true` by default;
    /// disabled with `--no-gpu-keepalive` or `GENIE_NO_GPU_KEEPALIVE=1`).
    gpu_keepalive: bool,
    /// Reject remote `http(s)://` image URLs resolving to non-public IP addresses
    /// (`false` by default; enabled with `--no-private-image-urls` or
    /// `GENIE_NO_PRIVATE_IMAGE_URLS=1`).
    block_private_image_urls: bool,
}

/// Environment lookup scoped strictly to cache-directory keys for self-contained
/// attached model specs (`attached-models.json`), preventing daemon-level
/// `GENIE_*` flags (such as `GENIE_NO_PREFIX_CACHE` or `GENIE_CONCURRENCY`) from
/// leaking into independently attached models.
fn isolated_model_env_lookup(key: &str) -> Option<String> {
    match key {
        "HOME" | "XDG_CACHE_HOME" | "GENIE_CACHE_DIR" | "GENIE_PREFIX_CACHE_COLD_DIR" => {
            env_lookup(key)
        }
        _ => None,
    }
}

/// Resolve the control socket path from an explicit CLI flag, an injected `env`
/// closure (for test isolation), or the user's Genie cache root.
fn resolve_control_socket_with(
    explicit: Option<PathBuf>,
    env: &impl Fn(&str) -> Option<String>,
) -> PathBuf {
    if let Some(sock) = explicit {
        return sock;
    }
    if let Some(raw) = env(registry::CONTROL_SOCKET_ENV) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    models::resolve_genie_cache_root_with(env)
        .unwrap_or_else(|| PathBuf::from(".cache/genie"))
        .join("control.sock")
}

/// Read an explicit `--control-socket` flag value and reject empty/whitespace paths.
fn parse_control_socket_arg(arguments: &[String], index: usize) -> Result<PathBuf, String> {
    let raw = arguments
        .get(index + 1)
        .ok_or_else(|| "--control-socket needs a value".to_string())?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("--control-socket must not be empty".to_string());
    }
    Ok(PathBuf::from(trimmed))
}

#[derive(Debug)]
struct PlanOptions {
    model: ModelSource,
    extra_gguf_shards: Vec<PathBuf>,
    mmproj_path: Option<PathBuf>,
    disable_vision: bool,
    drafter: Option<ModelSource>,
    speculative_disabled: bool,
    context: Option<usize>,
    kv_format: Option<KvFormat>,
    activation_format: Option<engine::ActivationFormat>,
    cached_state_format: Option<engine::CachedStateFormat>,
    concurrency: Option<usize>,
    prefix_cache_enabled: bool,
    disable_expert_streaming: bool,
    lookup_window: Option<usize>,
    json: bool,
}

fn parse_plan_cli(arguments: &[String]) -> Result<PlanOptions, String> {
    parse_plan_cli_with_env(arguments, env_lookup)
}

fn parse_plan_cli_with_env(
    arguments: &[String],
    env: impl Fn(&str) -> Option<String>,
) -> Result<PlanOptions, String> {
    let mut model_sources = ExclusiveSource::default();
    let mut drafter_sources = ExclusiveSource::default();
    let mut cli_gguf_shards: Vec<PathBuf> = Vec::new();
    let mut cli_mmproj: Option<PathBuf> = None;
    let mut cli_no_vision = false;
    let mut positional_model: Option<String> = None;
    let mut speculative_disabled = false;
    let mut context: Option<usize> = None;
    let mut kv_format: Option<KvFormat> = None;
    let mut activation_format: Option<engine::ActivationFormat> = None;
    let mut cached_state_format: Option<engine::CachedStateFormat> = None;
    let mut concurrency: Option<usize> = None;
    let mut prefix_cache_enabled = true;
    let mut disable_expert_streaming = match env("GENIE_NO_EXPERT_STREAMING") {
        Some(raw) => parse_env_bool("GENIE_NO_EXPERT_STREAMING", &raw)?,
        None => false,
    };
    let mut lookup_window: Option<usize> = None;
    let mut json = false;

    let mut index = 0usize;
    while index < arguments.len() {
        let flag = arguments[index].as_str();
        let value = || {
            arguments
                .get(index + 1)
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag {
            "--model" => {
                model_sources.set_local(PathBuf::from(value()?), true);
                index += 2;
            }
            "--gguf-shard" | "--ple" => {
                let raw = value()?;
                if raw.trim().is_empty() {
                    return Err(format!("{flag} path must not be empty"));
                }
                cli_gguf_shards.push(PathBuf::from(raw));
                index += 2;
            }
            "--mmproj" => {
                let raw = value()?;
                let path = PathBuf::from(raw);
                ensure_non_empty_mmproj_path(&path)?;
                cli_mmproj = Some(path);
                index += 2;
            }
            "--no-vision" => {
                cli_no_vision = true;
                index += 1;
            }
            "--model-hf" => {
                model_sources.set_hf(value()?, true);
                index += 2;
            }
            "--speculative" | "--draft-model" => {
                drafter_sources.set_local(PathBuf::from(value()?), true);
                index += 2;
            }
            "--speculative-hf" => {
                drafter_sources.set_hf(value()?, true);
                index += 2;
            }
            "--no-speculative" => {
                speculative_disabled = true;
                index += 1;
            }
            "--context" => {
                context = parse_context_arg(&value()?)?;
                index += 2;
            }
            "--kv-format" => {
                kv_format = Some(
                    value()?
                        .parse::<KvFormat>()
                        .map_err(|error| format!("--kv-format: {error}"))?,
                );
                index += 2;
            }
            "--activation-format" => {
                activation_format = Some(
                    value()?
                        .parse::<engine::ActivationFormat>()
                        .map_err(|error| format!("--activation-format: {error}"))?,
                );
                index += 2;
            }
            "--cached-state-format" => {
                cached_state_format = Some(
                    value()?
                        .parse::<engine::CachedStateFormat>()
                        .map_err(|error| format!("--cached-state-format: {error}"))?,
                );
                index += 2;
            }
            "--concurrency" => {
                let parsed = value()?
                    .parse::<usize>()
                    .map_err(|_| "--concurrency needs a number".to_string())?;
                if parsed == 0 {
                    return Err("--concurrency must be at least 1 (got 0)".to_string());
                }
                concurrency = Some(parsed);
                index += 2;
            }
            "--no-prefix-cache" => {
                prefix_cache_enabled = false;
                index += 1;
            }
            "--no-expert-streaming" => {
                disable_expert_streaming = true;
                index += 1;
            }
            "--speculative-lookup-window" => {
                lookup_window = Some(parse_lookup_window_arg(
                    flag,
                    arguments.get(index + 1).map(String::as_str),
                )?);
                index += 2;
            }
            "--no-speculative-lookup" => {
                lookup_window = Some(0);
                index += 1;
            }
            "--json" => {
                json = true;
                index += 1;
            }
            other if !other.starts_with('-') && positional_model.is_none() => {
                positional_model = Some(other.to_string());
                index += 1;
            }
            other => return Err(format!("unknown option '{other}'\n\n{PLAN_USAGE}")),
        }
    }

    if let Some(pos) = positional_model {
        let path = PathBuf::from(&pos);
        if path.is_dir() || is_gguf_file_path(&path) {
            model_sources.set_local(path, true);
        } else if pos.contains('/') {
            model_sources.set_hf(pos, true);
        } else {
            return Err(format!(
                "'{pos}' is neither an existing local directory / .gguf shard nor a Hugging Face repo (`owner/repo`)"
            ));
        }
    }

    let Some(model) =
        model_sources.resolve("--model", "--model-hf", "GENIE_MODEL", "GENIE_MODEL_HF")?
    else {
        return Err(format!(
            "either --model <dir> or --model-hf <owner/repo> is required\n\n{PLAN_USAGE}"
        ));
    };

    let drafter = drafter_sources.resolve(
        "--speculative",
        "--speculative-hf",
        "GENIE_SPECULATIVE",
        "GENIE_SPECULATIVE_HF",
    )?;
    if speculative_disabled && drafter.is_some() {
        return Err(
            "--no-speculative cannot be combined with --speculative or --speculative-hf"
                .to_string(),
        );
    }
    if context == Some(0) {
        return Err("--context must be at least 1".to_string());
    }

    let extra_gguf_shards = resolve_extra_gguf_shards(cli_gguf_shards, &env)?;
    let (mmproj_path, disable_vision) =
        resolve_vision_mmproj_options(cli_mmproj, cli_no_vision, &env)?;

    Ok(PlanOptions {
        model,
        extra_gguf_shards,
        mmproj_path,
        disable_vision,
        drafter,
        speculative_disabled,
        context,
        kv_format,
        activation_format,
        cached_state_format,
        concurrency,
        prefix_cache_enabled,
        disable_expert_streaming,
        lookup_window,
        json,
    })
}

fn format_plan_source_flags(options: &PlanOptions) -> String {
    let mut source_parts = vec![match &options.model {
        ModelSource::LocalDir(dir) => format!("--model {}", dir.display()),
        ModelSource::HfRepo(spec) => format!("--model-hf {spec}"),
    }];
    for shard in &options.extra_gguf_shards {
        source_parts.push(format!("--gguf-shard {}", shard.display()));
    }
    if let Some(ref mmproj) = options.mmproj_path {
        source_parts.push(format!("--mmproj {}", mmproj.display()));
    } else if options.disable_vision {
        source_parts.push("--no-vision".to_string());
    }
    match &options.drafter {
        Some(ModelSource::LocalDir(dir)) => {
            source_parts.push(format!("--speculative {}", dir.display()))
        }
        Some(ModelSource::HfRepo(spec)) => source_parts.push(format!("--speculative-hf {spec}")),
        None if options.speculative_disabled => source_parts.push("--no-speculative".to_string()),
        None => {}
    }
    if options.disable_expert_streaming {
        source_parts.push("--no-expert-streaming".to_string());
    }
    source_parts.join(" ")
}

fn plan_command(arguments: &[String]) -> Result<(), String> {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        print!("{PLAN_USAGE}");
        return Ok(());
    }
    let options = parse_plan_cli(arguments)?;
    let drafter_hf = match &options.drafter {
        Some(ModelSource::HfRepo(spec)) => Some(spec),
        _ => None,
    };
    reject_speculative_hf_for_hf_gguf_spec(options.model.hf_spec(), drafter_hf)?;
    let expert_residency = resolve_expert_residency_policy(
        options.disable_expert_streaming,
        env_lookup(EXPERT_CACHE_BYTES_ENV).as_deref(),
    )?;

    let host = planner::HostProfile::probe_current();
    let skip_bundled_drafter = options.speculative_disabled || options.drafter.is_some();
    let (profile, resolved_is_gguf) = match &options.model {
        ModelSource::LocalDir(path) => {
            validate_local_model_path_and_shards(path, &options.extra_gguf_shards)?;
            validate_mmproj_path(options.mmproj_path.as_deref())?;
            let profile = planner::ModelProfile::from_local_path_with_gguf_options(
                path,
                planner::GgufAuxOptions {
                    extra_gguf_shards: &options.extra_gguf_shards,
                    mmproj_path: options.mmproj_path.as_deref(),
                    disable_vision: options.disable_vision,
                    skip_bundled_drafter,
                },
            )?;
            (profile, false)
        }
        ModelSource::HfRepo(spec) => {
            validate_extra_gguf_shards(&options.extra_gguf_shards)?;
            validate_mmproj_path(options.mmproj_path.as_deref())?;
            planner::ModelProfile::from_hf_spec_with_gguf_options_classified(
                spec,
                planner::GgufAuxOptions {
                    extra_gguf_shards: &options.extra_gguf_shards,
                    mmproj_path: options.mmproj_path.as_deref(),
                    disable_vision: options.disable_vision,
                    skip_bundled_drafter,
                },
            )?
        }
    };

    if options.kv_format == Some(KvFormat::HqK4V3) && !profile.supports_hqk4v3_kv() {
        return Err(profile.hqk4v3_unsupported_message());
    }

    let drafter_context_hint = options
        .context
        .unwrap_or_else(|| profile.default_target_context());
    if let ModelSource::LocalDir(local_model) = &options.model {
        if let Some(ModelSource::HfRepo(spec)) = &options.drafter {
            reject_speculative_hf_for_gguf_model(local_model, Some(spec))?;
        }
    } else if resolved_is_gguf {
        if let Some(ModelSource::HfRepo(spec)) = &options.drafter {
            reject_speculative_hf_for_gguf_architecture(profile.architecture, spec)?;
        }
    }
    let external_drafter_bytes = match &options.drafter {
        Some(ModelSource::LocalDir(drafter)) => {
            validate_local_drafter_path(drafter)?;
            planner::estimate_local_drafter_bytes(drafter, drafter_context_hint)
        }
        Some(ModelSource::HfRepo(spec)) => {
            if let Some(cached) = hub::resolve_cached_hf_snapshot(spec) {
                planner::estimate_local_drafter_bytes(&cached, drafter_context_hint)
            } else {
                hub::fetch_remote_repo_weight_bytes_blocking(spec).map_err(|err| err.to_string())?
            }
        }
        None => 0,
    };

    let has_drafter = !options.speculative_disabled
        && (external_drafter_bytes > 0 || profile.bundled_speculator_bytes > 0);
    let lookup_window_tokens = options.lookup_window.unwrap_or(if has_drafter {
        spec::DEFAULT_LOOKUP_WINDOW_TOKENS
    } else {
        0
    });

    let mut constraints = planner::PlannerConstraints {
        context: options.context,
        kv_format: options.kv_format,
        activation_format: options.activation_format,
        cached_state_format: options.cached_state_format,
        concurrency: options.concurrency,
        prefix_cache_enabled: options.prefix_cache_enabled,
        speculative_disabled: options.speculative_disabled,
        external_drafter_bytes,
        lookup_window_tokens,
        expert_residency,
        mode: planner::PlannerMode::Serve,
        ..planner::PlannerConstraints::default()
    };
    constraints.live_genie_ceiling_bytes = host.live_genie_ceiling_bytes_for_streaming(
        host.should_reserve_streaming_ubc(&profile, &constraints, planner::EvictableBytes::ZERO),
    );
    if options.prefix_cache_enabled {
        let local_hotset_target = match &options.model {
            ModelSource::LocalDir(dir) => Some((dir.clone(), options.extra_gguf_shards.clone())),
            ModelSource::HfRepo(spec) => hub::resolve_cached_hf_model(spec).map(|resolved| {
                let (merged_shards, _) = planner::merge_resolved_hf_aux(
                    &resolved,
                    &options.extra_gguf_shards,
                    options.mmproj_path.as_deref(),
                    options.disable_vision,
                );
                (resolved.primary_path, merged_shards)
            }),
        };
        if let Some((dir, extra_shards)) = local_hotset_target {
            let cold_dir = default_cold_dir_from_env_fn(&env_lookup)?;
            constraints.apply_local_expert_hotset(
                &host,
                &dir,
                &extra_shards,
                &profile,
                cold_dir.as_deref(),
            );
        }
    }
    let plan = planner::plan_runtime(&host, &profile, &constraints);
    let cli_source_flags = format_plan_source_flags(&options);
    if options.json {
        println!("{}", planner::format_plan_json(&plan));
    } else {
        print!("{}", planner::format_plan_report(&plan, &cli_source_flags));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EvalPplOptions {
    model: ModelSource,
    extra_gguf_shards: Vec<PathBuf>,
    corpus: PathBuf,
    max_tokens: Option<usize>,
    kv_format: KvFormat,
    activation_format: ActivationFormat,
}

fn parse_eval_ppl_cli(arguments: &[String]) -> Result<EvalPplOptions, String> {
    parse_eval_ppl_cli_with_env(arguments, env_lookup)
}

fn parse_eval_ppl_cli_with_env(
    arguments: &[String],
    env: impl Fn(&str) -> Option<String>,
) -> Result<EvalPplOptions, String> {
    let mut model_sources = ExclusiveSource::default();
    let mut cli_gguf_shards: Vec<PathBuf> = Vec::new();
    let mut positional_model: Option<String> = None;
    let mut corpus: Option<PathBuf> = None;
    let mut max_tokens: Option<usize> = None;
    let mut kv_format = KvFormat::Bf16;
    let mut activation_format = ActivationFormat::Auto;

    let mut index = 0usize;
    while index < arguments.len() {
        let flag = arguments[index].as_str();
        let value = || {
            arguments
                .get(index + 1)
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag {
            "--model" => {
                model_sources.set_local(PathBuf::from(value()?), true);
                index += 2;
            }
            "--gguf-shard" | "--ple" => {
                let raw = value()?;
                if raw.trim().is_empty() {
                    return Err(format!("{flag} path must not be empty"));
                }
                cli_gguf_shards.push(PathBuf::from(raw));
                index += 2;
            }
            "--model-hf" => {
                model_sources.set_hf(value()?, true);
                index += 2;
            }
            "--corpus" => {
                corpus = Some(PathBuf::from(value()?));
                index += 2;
            }
            "--max-tokens" => {
                let raw = value()?;
                let n = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-tokens '{raw}'"))?;
                if n < 2 {
                    return Err("--max-tokens must be at least 2".to_string());
                }
                max_tokens = Some(n);
                index += 2;
            }
            "--kv-format" => {
                kv_format = value()?
                    .parse::<KvFormat>()
                    .map_err(|error| format!("--kv-format: {error}"))?;
                index += 2;
            }
            "--activation-format" => {
                activation_format = value()?
                    .parse::<ActivationFormat>()
                    .map_err(|error| format!("--activation-format: {error}"))?;
                index += 2;
            }
            other if !other.starts_with('-') && positional_model.is_none() => {
                positional_model = Some(other.to_string());
                index += 1;
            }
            other => return Err(format!("unknown option '{other}'\n\n{EVAL_PPL_USAGE}")),
        }
    }

    if let Some(pos) = positional_model {
        let path = PathBuf::from(&pos);
        if path.is_dir() || is_gguf_file_path(&path) {
            model_sources.set_local(path, true);
        } else if pos.contains('/') {
            model_sources.set_hf(pos, true);
        } else {
            return Err(format!(
                "'{pos}' is neither an existing local directory / .gguf shard nor a Hugging Face repo (`owner/repo`)"
            ));
        }
    }

    let Some(model) =
        model_sources.resolve("--model", "--model-hf", "GENIE_MODEL", "GENIE_MODEL_HF")?
    else {
        return Err(format!(
            "a model directory, .gguf shard, or Hugging Face repo is required\n\n{EVAL_PPL_USAGE}"
        ));
    };

    let Some(corpus) = corpus else {
        return Err(format!("--corpus <path> is required\n\n{EVAL_PPL_USAGE}"));
    };
    let extra_gguf_shards = resolve_extra_gguf_shards(cli_gguf_shards, &env)?;

    Ok(EvalPplOptions {
        model,
        extra_gguf_shards,
        corpus,
        max_tokens,
        kv_format,
        activation_format,
    })
}

#[derive(Debug, Clone, Copy)]
struct EvalPplReport {
    total_nll: f64,
    token_count: usize,
    mean_nll: f64,
    perplexity: f64,
}

impl From<muse_glimmer::PerplexityReport> for EvalPplReport {
    fn from(report: muse_glimmer::PerplexityReport) -> Self {
        let muse_glimmer::PerplexityReport {
            total_nll,
            token_count,
            mean_nll,
            perplexity,
        } = report;
        Self {
            total_nll,
            token_count,
            mean_nll,
            perplexity,
        }
    }
}

impl From<qwen4::PerplexityReport> for EvalPplReport {
    fn from(report: qwen4::PerplexityReport) -> Self {
        let qwen4::PerplexityReport {
            total_nll,
            token_count,
            mean_nll,
            perplexity,
        } = report;
        Self {
            total_nll,
            token_count,
            mean_nll,
            perplexity,
        }
    }
}

impl From<deepseek_v4_flash::PerplexityReport> for EvalPplReport {
    fn from(report: deepseek_v4_flash::PerplexityReport) -> Self {
        let deepseek_v4_flash::PerplexityReport {
            total_nll,
            token_count,
            mean_nll,
            perplexity,
        } = report;
        Self {
            total_nll,
            token_count,
            mean_nll,
            perplexity,
        }
    }
}

fn format_eval_ppl_json(report: &EvalPplReport) -> Result<String, String> {
    if !report.perplexity.is_finite()
        || report.perplexity <= 0.0
        || !report.mean_nll.is_finite()
        || !report.total_nll.is_finite()
    {
        return Err(format!(
            "eval-ppl produced invalid non-finite metrics: perplexity={}, mean_nll={}, total_nll={}",
            report.perplexity, report.mean_nll, report.total_nll
        ));
    }
    Ok(serde_json::json!({
        "perplexity": report.perplexity,
        "token_count": report.token_count,
        "mean_nll": report.mean_nll,
    })
    .to_string())
}

fn load_eval_ppl_corpus_tokens<F>(
    corpus_path: &Path,
    max_tokens: Option<usize>,
    encode: F,
) -> Result<Vec<u32>, String>
where
    F: FnOnce(&str) -> Result<Vec<u32>, String>,
{
    let corpus_text = std::fs::read_to_string(corpus_path)
        .map_err(|err| format!("cannot read corpus '{}': {err}", corpus_path.display()))?;
    let mut tokens = encode(&corpus_text)?;
    if let Some(limit) = max_tokens {
        tokens.truncate(limit);
    }
    if tokens.len() < 2 {
        return Err(format!(
            "corpus '{}' tokenized to {} tokens; at least 2 tokens are required for perplexity",
            corpus_path.display(),
            tokens.len()
        ));
    }
    Ok(tokens)
}

fn run_muse_glimmer_eval_ppl(
    model_dir: &Path,
    corpus_path: &Path,
    max_tokens: Option<usize>,
    kv_format: KvFormat,
    activation_format: ActivationFormat,
) -> Result<EvalPplReport, String> {
    if muse_glimmer::is_muse_glimmer_gguf_path(model_dir) {
        let weights = muse_glimmer::MuseGlimmerGgufWeights::open(model_dir)
            .map_err(|err| format!("cannot open muse-glimmer GGUF weights: {err}"))?;
        let tokenizer = muse_glimmer::MuseGlimmerTokenizer::from_gguf_shard_set(weights.shards())
            .map_err(|err| format!("cannot load muse-glimmer GGUF tokenizer: {err}"))?;
        let mut tokens = load_eval_ppl_corpus_tokens(corpus_path, max_tokens, |text| {
            tokenizer
                .encode(text)
                .map_err(|err| format!("cannot tokenize corpus: {err}"))
        })?;
        let max_pos = weights.config().text_config.max_position_embeddings;
        let max_context = tokens.len().min(max_pos).max(64);
        if tokens.len() > max_context {
            eprintln!(
                "genie: warning: corpus tokenized to {} tokens (exceeds max_position_embeddings {}); \
                 truncating evaluation to the first {} tokens",
                tokens.len(),
                max_pos,
                max_context,
            );
            tokens.truncate(max_context);
        }
        let max_batch_tokens = muse_glimmer::DEFAULT_MAX_BATCH_TOKENS
            .min(tokens.len())
            .max(16);
        let model = muse_glimmer::MuseGlimmerModel::open_gguf(
            model_dir,
            muse_glimmer::MuseGlimmerRuntimeOptions {
                max_context,
                max_batch_tokens,
                kv_format,
                activation_format,
                load_vision: false,
                ..Default::default()
            },
        )
        .map_err(|err| format!("cannot open muse-glimmer GGUF model: {err}"))?;
        return model
            .eval_ppl(&tokens, max_batch_tokens)
            .map(EvalPplReport::from)
            .map_err(|err| format!("eval-ppl failed: {err}"));
    }

    let tokenizer = muse_glimmer::MuseGlimmerTokenizer::open_dir(model_dir)
        .map_err(|err| format!("cannot load muse_glimmer tokenizer: {err}"))?;
    let mut tokens = load_eval_ppl_corpus_tokens(corpus_path, max_tokens, |text| {
        tokenizer
            .encode(text)
            .map_err(|err| format!("cannot tokenize corpus: {err}"))
    })?;
    let cfg = muse_glimmer::MuseGlimmerConfig::from_dir(model_dir)
        .map_err(|err| format!("cannot load muse_glimmer config: {err}"))?;
    let max_context = tokens
        .len()
        .min(cfg.text_config.max_position_embeddings)
        .max(64);
    if tokens.len() > max_context {
        eprintln!(
            "genie: warning: corpus tokenized to {} tokens (exceeds max_position_embeddings {}); \
             truncating evaluation to the first {} tokens",
            tokens.len(),
            cfg.text_config.max_position_embeddings,
            max_context,
        );
        tokens.truncate(max_context);
    }
    let max_batch_tokens = muse_glimmer::DEFAULT_MAX_BATCH_TOKENS
        .min(tokens.len())
        .max(16);
    let model = muse_glimmer::MuseGlimmerModel::open(
        model_dir,
        muse_glimmer::MuseGlimmerRuntimeOptions {
            max_context,
            max_batch_tokens,
            kv_format,
            activation_format,
            load_vision: false,
            ..Default::default()
        },
    )
    .map_err(|err| format!("cannot open muse_glimmer model: {err}"))?;
    model
        .eval_ppl(&tokens, max_batch_tokens)
        .map(EvalPplReport::from)
        .map_err(|err| format!("eval-ppl failed: {err}"))
}

fn run_qwen4_eval_ppl(
    model_dir: &Path,
    extra_gguf_shards: &[PathBuf],
    corpus_path: &Path,
    max_tokens: Option<usize>,
    kv_format: KvFormat,
    activation_format: ActivationFormat,
) -> Result<EvalPplReport, String> {
    if is_qwen4_gguf_model(model_dir) {
        let weights = qwen4::Qwen4GgufWeights::open_with_auxiliary(model_dir, extra_gguf_shards)
            .map_err(|err| format!("cannot open qwen4exp GGUF weights: {err}"))?;
        let tokenizer = qwen4::Qwen4Tokenizer::from_gguf_shard_set(weights.shards())
            .map_err(|err| format!("cannot load qwen4exp GGUF tokenizer: {err}"))?;
        let mut tokens = load_eval_ppl_corpus_tokens(corpus_path, max_tokens, |text| {
            tokenizer
                .encode(text)
                .map_err(|err| format!("cannot tokenize corpus: {err}"))
        })?;
        let max_pos = weights.config().text.max_position_embeddings;
        let max_context = tokens.len().min(max_pos);
        if tokens.len() > max_context {
            eprintln!(
                "genie: warning: corpus tokenized to {} tokens (exceeds max_position_embeddings {}); \
                 truncating evaluation to the first {} tokens",
                tokens.len(),
                max_pos,
                max_context,
            );
            tokens.truncate(max_context);
        }
        let chunk_tokens = qwen4::DEFAULT_EVAL_PPL_CHUNK_TOKENS
            .min(tokens.len().saturating_sub(1))
            .max(1);
        let mut model = qwen4::Qwen4Model::open_gguf_with_auxiliary(
            model_dir,
            extra_gguf_shards,
            None,
            qwen4::Qwen4RuntimeOptions::default()
                .with_kv_format(kv_format)
                .with_activation_format(activation_format)
                .with_load_vision(false),
        )
        .map_err(|err| format!("cannot open qwen4exp GGUF model: {err}"))?;
        return model
            .eval_ppl(&tokens, chunk_tokens)
            .map(EvalPplReport::from)
            .map_err(|err| format!("eval-ppl failed: {err}"));
    }

    let tokenizer = qwen4::Qwen4Tokenizer::open_dir(model_dir)
        .map_err(|err| format!("cannot load qwen4 tokenizer: {err}"))?;
    let mut tokens = load_eval_ppl_corpus_tokens(corpus_path, max_tokens, |text| {
        tokenizer
            .encode(text)
            .map_err(|err| format!("cannot tokenize corpus: {err}"))
    })?;
    let cfg = qwen4::Qwen4Config::from_dir(model_dir)
        .map_err(|err| format!("cannot load qwen4 config: {err}"))?;
    let max_context = tokens.len().min(cfg.text.max_position_embeddings);
    if tokens.len() > max_context {
        eprintln!(
            "genie: warning: corpus tokenized to {} tokens (exceeds max_position_embeddings {}); \
             truncating evaluation to the first {} tokens",
            tokens.len(),
            cfg.text.max_position_embeddings,
            max_context,
        );
        tokens.truncate(max_context);
    }
    let chunk_tokens = qwen4::DEFAULT_EVAL_PPL_CHUNK_TOKENS
        .min(tokens.len().saturating_sub(1))
        .max(1);
    let mut model = qwen4::Qwen4Model::open(
        model_dir,
        qwen4::Qwen4RuntimeOptions::default()
            .with_kv_format(kv_format)
            .with_activation_format(activation_format)
            .with_load_vision(false),
    )
    .map_err(|err| format!("cannot open qwen4 model: {err}"))?;
    model
        .eval_ppl(&tokens, chunk_tokens)
        .map(EvalPplReport::from)
        .map_err(|err| format!("eval-ppl failed: {err}"))
}

fn run_deepseek_v4_flash_eval_ppl(
    model_path: &Path,
    extra_gguf_shards: &[PathBuf],
    corpus_path: &Path,
    max_tokens: Option<usize>,
) -> Result<EvalPplReport, String> {
    let model = deepseek_v4_flash::DeepSeekV4FlashModel::open(
        model_path,
        deepseek_v4_flash::DeepSeekV4OpenOptions {
            extra_gguf_shards: extra_gguf_shards.to_vec(),
            ..Default::default()
        },
    )
    .map_err(|err| format!("cannot open deepseek41 model: {err}"))?;
    let mut tokens = load_eval_ppl_corpus_tokens(corpus_path, max_tokens, |text| {
        model
            .tokenizer()
            .encode_with_options(
                text,
                blocks::EncodeOptions {
                    add_bos: true,
                    add_eos: false,
                    parse_special: false,
                },
            )
            .map_err(|err| format!("cannot tokenize corpus: {err}"))
    })?;
    let max_context = tokens.len().min(model.config().max_context_length);
    if tokens.len() > max_context {
        eprintln!(
            "genie: warning: corpus tokenized to {} tokens (exceeds context_length {}); \
             truncating evaluation to the first {} tokens",
            tokens.len(),
            model.config().max_context_length,
            max_context,
        );
        tokens.truncate(max_context);
    }
    let chunk_tokens = deepseek_v4_flash::DEFAULT_EVAL_PPL_CHUNK_TOKENS
        .min(tokens.len().saturating_sub(1))
        .max(1);
    model
        .eval_ppl(&tokens, chunk_tokens)
        .map(EvalPplReport::from)
        .map_err(|err| format!("eval-ppl failed: {err}"))
}

fn run_mistral_large5_eval_ppl(
    model_dir: &Path,
    corpus_path: &Path,
    max_tokens: Option<usize>,
    kv_format: KvFormat,
) -> Result<EvalPplReport, String> {
    if mistral_large5::is_mistral_large5_gguf_path(model_dir) {
        let weights = mistral_large5::MistralLarge5GgufWeights::open(model_dir)
            .map_err(|err| format!("cannot open nemochonk GGUF weights: {err}"))?;
        let tokenizer =
            mistral_large5::MistralLarge5GgufTokenizer::from_gguf(weights.shards.primary())
                .map_err(|err| format!("cannot load nemochonk GGUF tokenizer: {err}"))?;
        let mut tokens = load_eval_ppl_corpus_tokens(corpus_path, max_tokens, |text| {
            tokenizer
                .encode(text, false)
                .map_err(|err| format!("cannot tokenize corpus: {err}"))
        })?;
        let max_pos = weights.config.text_config.max_position_embeddings;
        let max_context = tokens.len().min(max_pos).max(64);
        if tokens.len() > max_context {
            eprintln!(
                "genie: warning: corpus tokenized to {} tokens (exceeds max_position_embeddings {}); \
                 truncating evaluation to the first {} tokens",
                tokens.len(),
                max_pos,
                max_context,
            );
            tokens.truncate(max_context);
        }
        let max_batch_tokens = mistral_large5::DEFAULT_MAX_BATCH_TOKENS
            .min(tokens.len())
            .max(16);
        let expert_residency = resolve_expert_residency_policy(
            false,
            std::env::var(EXPERT_CACHE_BYTES_ENV).ok().as_deref(),
        )?;
        let mut model = mistral_large5::MistralLarge5Model::open_gguf(
            model_dir,
            mistral_large5::MistralLarge5RuntimeOptions {
                max_context,
                max_batch_tokens,
                kv_format,
                expert_residency,
                include_vision_kernels: false,
                ..Default::default()
            },
        )
        .map_err(|err| format!("cannot open nemochonk GGUF model: {err}"))?;
        let report = model
            .eval_nll(&tokens)
            .map_err(|err| format!("eval-ppl failed: {err}"))?;
        return Ok(EvalPplReport {
            token_count: report.token_count,
            total_nll: report.total_nll,
            mean_nll: report.mean_nll,
            perplexity: report.perplexity,
        });
    }

    let tok_raw = std::fs::read_to_string(model_dir.join("tokenizer.json"))
        .map_err(|err| format!("cannot read mistral_large5 tokenizer.json: {err}"))?;
    let tokenizer = Tokenizer::from_json(&tok_raw)
        .map_err(|err| format!("cannot parse mistral_large5 tokenizer: {err}"))?;
    let mut tokens = load_eval_ppl_corpus_tokens(corpus_path, max_tokens, |text| {
        tokenizer
            .encode(text)
            .map_err(|err| format!("cannot tokenize corpus: {err}"))
    })?;
    let cfg = mistral_large5::MistralLarge5Config::from_dir(model_dir)
        .map_err(|err| format!("cannot load mistral_large5 config: {err}"))?;
    let max_context = tokens
        .len()
        .min(cfg.text_config.max_position_embeddings)
        .max(64);
    if tokens.len() > max_context {
        eprintln!(
            "genie: warning: corpus tokenized to {} tokens (exceeds max_position_embeddings {}); \
             truncating evaluation to the first {} tokens",
            tokens.len(),
            cfg.text_config.max_position_embeddings,
            max_context,
        );
        tokens.truncate(max_context);
    }
    let max_batch_tokens = mistral_large5::DEFAULT_MAX_BATCH_TOKENS
        .min(tokens.len())
        .max(16);
    let expert_residency = resolve_expert_residency_policy(
        false,
        std::env::var(EXPERT_CACHE_BYTES_ENV).ok().as_deref(),
    )?;
    let mut model = mistral_large5::MistralLarge5Model::open(
        model_dir,
        mistral_large5::MistralLarge5RuntimeOptions {
            max_context,
            max_batch_tokens,
            kv_format,
            expert_residency,
            include_vision_kernels: false,
            ..Default::default()
        },
    )
    .map_err(|err| format!("cannot open mistral_large5 model: {err}"))?;
    let report = model
        .eval_nll(&tokens)
        .map_err(|err| format!("eval-ppl failed: {err}"))?;
    Ok(EvalPplReport {
        token_count: report.token_count,
        total_nll: report.total_nll,
        mean_nll: report.mean_nll,
        perplexity: report.perplexity,
    })
}

fn run_eval_ppl_on_dir(
    model_dir: &Path,
    extra_gguf_shards: &[PathBuf],
    corpus_path: &Path,
    max_tokens: Option<usize>,
    kv_format: KvFormat,
    activation_format: ActivationFormat,
) -> Result<EvalPplReport, String> {
    if is_muse_glimmer_model(model_dir) {
        return run_muse_glimmer_eval_ppl(
            model_dir,
            corpus_path,
            max_tokens,
            kv_format,
            activation_format,
        );
    }
    if is_qwen4_model(model_dir) {
        return run_qwen4_eval_ppl(
            model_dir,
            extra_gguf_shards,
            corpus_path,
            max_tokens,
            kv_format,
            activation_format,
        );
    }
    if engine::is_deepseek_v4_flash_path(model_dir) {
        return run_deepseek_v4_flash_eval_ppl(
            model_dir,
            extra_gguf_shards,
            corpus_path,
            max_tokens,
        );
    }
    if is_mistral_large5_model(model_dir) {
        return run_mistral_large5_eval_ppl(model_dir, corpus_path, max_tokens, kv_format);
    }
    Err(format!(
        "eval-ppl supports muse_glimmer, qwen4_moe, qwen4_moe_text, qwen4exp, deepseek41, and mistral_large5 checkpoints; '{}' is not a supported model",
        model_dir.display()
    ))
}

fn eval_ppl_command(arguments: &[String]) -> Result<(), String> {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        print!("{EVAL_PPL_USAGE}");
        return Ok(());
    }
    let mut options = parse_eval_ppl_cli(arguments)?;
    let (downloaded_model, _) =
        hub::download_hf_model_specs_blocking(options.model.hf_spec(), None)
            .map_err(|e| e.to_string())?;
    let model_dir = match (&options.model, downloaded_model) {
        (ModelSource::LocalDir(path), _) => path.clone(),
        (ModelSource::HfRepo(_), Some(resolved)) => {
            let (merged_shards, _) =
                planner::merge_resolved_hf_aux(&resolved, &options.extra_gguf_shards, None, true);
            options.extra_gguf_shards = merged_shards;
            resolved.primary_path
        }
        (ModelSource::HfRepo(_), None) => unreachable!("HF model spec must resolve to a path"),
    };
    validate_local_model_path_and_shards(&model_dir, &options.extra_gguf_shards)?;
    let report = run_eval_ppl_on_dir(
        &model_dir,
        &options.extra_gguf_shards,
        &options.corpus,
        options.max_tokens,
        options.kv_format,
        options.activation_format,
    )?;
    let line = format_eval_ppl_json(&report)?;
    println!("{line}");
    Ok(())
}

fn serve_command(arguments: &[String]) -> Result<(), String> {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        print!("{SERVE_USAGE}");
        return Ok(());
    }
    let supervision = oslog::resolve_serve_log_supervision(env_lookup);
    if supervision != oslog::ServeLogSupervision::None {
        let log_level = oslog::resolve_serve_log_level(arguments, env_lookup)?;
        return oslog::run_oslog_supervised_serve(arguments, log_level, supervision);
    }
    let options = parse_serve_with_env(arguments, env_lookup)?;
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let startup_model_args = materialize_per_model_arguments(arguments, &cwd, env_lookup)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("cannot start the async runtime: {error}"))?;
    runtime.block_on(serve_async(options, startup_model_args))
}

fn is_server_only_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--host"
            | "--port"
            | "--control-socket"
            | "--registry"
            | "--log-level"
            | "--served-model-name"
            | "--max-loaded-models"
            | "--max-audio-bytes"
    )
}

/// Materialize effective per-model `GENIE_*` environment flags alongside explicit
/// CLI arguments, strip server-level transport/control flags, and absolutize local
/// path flags so attached specs in `attached-models.json` are self-contained.
fn materialize_per_model_arguments(
    arguments: &[String],
    cwd: &Path,
    env: impl Fn(&str) -> Option<String>,
) -> Result<Vec<String>, String> {
    let (mut with_env, _) = prepend_env_args(SERVE_ENV_FLAGS, &env, arguments)?;
    let cli_has_gguf_shards = arguments
        .iter()
        .any(|arg| matches!(arg.as_str(), "--gguf-shard" | "--ple"));
    if !cli_has_gguf_shards {
        let env_shards = resolve_extra_gguf_shards(Vec::new(), &env)?;
        for shard in env_shards {
            with_env.push("--gguf-shard".to_string());
            with_env.push(shard.to_string_lossy().into_owned());
        }
    }
    let cli_has_mmproj = arguments.iter().any(|arg| arg == "--mmproj");
    let cli_has_no_vision = arguments.iter().any(|arg| arg == "--no-vision");
    if !cli_has_mmproj && !cli_has_no_vision {
        let (env_mmproj, env_no_vision) = resolve_vision_mmproj_options(None, false, &env)?;
        if let Some(mmproj) = env_mmproj {
            with_env.push("--mmproj".to_string());
            with_env.push(mmproj.to_string_lossy().into_owned());
        } else if env_no_vision {
            with_env.push("--no-vision".to_string());
        }
    } else if let Some(raw) = env(NO_VISION_ENV) {
        let _ = parse_env_bool(NO_VISION_ENV, &raw)?;
    }
    let normalized = launchd::normalize_serve_args(&with_env, cwd);
    let mut out = Vec::with_capacity(normalized.len());
    let mut i = 0usize;
    while i < normalized.len() {
        let arg = normalized[i].as_str();
        if is_server_only_flag(arg) {
            i += 2;
        } else if matches!(arg, "--preload" | "--replace") {
            i += 1;
        } else {
            out.push(normalized[i].clone());
            i += 1;
        }
    }
    Ok(out)
}

/// Shared error message when external `--speculative` flags are passed with a `clover_moe` model.
const CLOVER_EXTERNAL_DRAFTER_ERR: &str = "clover_moe uses built-in self-speculative decoding and does not accept an external --speculative drafter";

/// Validate Clover-specific speculative flags and `GENIE_CLOVER_*` environment variables upfront.
fn validate_clover_options(
    local_clover_dir: Option<&Path>,
    speculative: &SpeculativeFlags,
    env: &impl Fn(&str) -> Option<String>,
) -> Result<(), String> {
    if let Some(dir) = local_clover_dir {
        speculative.reject_external_drafter_for_clover()?;
        let cfg = clover::CloverMoeConfig::from_dir(dir)
            .map_err(|err| format!("cannot use the model's config: {err}"))?;
        let open_opts = engine::EngineOpenOptions::default()
            .with_disable_speculative(speculative.disabled)
            .with_speculative_max_proposals(speculative.max_proposals);
        engine::CloverEngineConfig::resolve_with_env(&cfg, &open_opts, env)
            .map_err(|err| err.to_string())?;
    } else {
        engine::CloverEngineConfig::validate_env_syntax(env).map_err(|err| err.to_string())?;
    }
    Ok(())
}

/// Shared pre-download validation for `genie start`, `genie attach`, and
/// `RealModelLoader::validate`.
fn validate_model_serve_options(
    options: &ServeOptions,
    env: &impl Fn(&str) -> Option<String>,
    require_model: bool,
) -> Result<(), String> {
    if require_model && options.model.is_none() {
        return Err("either --model or --model-hf is required".to_string());
    }
    if let Some(ModelSource::LocalDir(ref path)) = options.model {
        validate_local_model_path_and_shards(path, &options.extra_gguf_shards)?;
        validate_mmproj_for_local_model(
            path,
            &options.extra_gguf_shards,
            options.mmproj_path.as_deref(),
        )?;
    } else {
        validate_extra_gguf_shards(&options.extra_gguf_shards)?;
        validate_mmproj_path(options.mmproj_path.as_deref())?;
    }
    options.speculative.validate_before_download(false)?;
    let local_clover_dir = match &options.model {
        Some(ModelSource::LocalDir(dir)) if is_clover_model(dir) => Some(dir.as_path()),
        _ => None,
    };
    validate_clover_options(local_clover_dir, &options.speculative, env)?;
    if let Some(ModelSource::LocalDir(local_model)) = &options.model {
        reject_speculative_hf_for_gguf_model(local_model, options.speculative.drafter_hf.as_ref())?;
    }
    reject_speculative_hf_for_hf_gguf_spec(
        options.model.as_ref().and_then(ModelSource::hf_spec),
        options.speculative.drafter_hf.as_ref(),
    )?;
    if let Some(ref drafter) = options.speculative.drafter {
        validate_local_drafter_path(drafter)?;
    }
    let _ = resolve_expert_residency_policy(
        options.disable_expert_streaming,
        env(EXPERT_CACHE_BYTES_ENV).as_deref(),
    )?;
    let _ = options
        .prefix_cache
        .clone()
        .into_config(options.context.unwrap_or(1024), None)?;
    Ok(())
}

fn validate_start_arguments(
    arguments: &[String],
    env: impl Fn(&str) -> Option<String>,
) -> Result<ServeOptions, String> {
    let options = parse_serve_with_env(arguments, &env)?;
    validate_model_serve_options(&options, &env, false)?;
    Ok(options)
}

fn split_start_only_flags(arguments: &[String]) -> (Vec<String>, bool) {
    let mut disable_completion = false;
    let mut forwarded = Vec::with_capacity(arguments.len());
    for arg in arguments {
        if arg == "--no-completion" {
            disable_completion = true;
        } else {
            forwarded.push(arg.clone());
        }
    }
    (forwarded, disable_completion)
}

fn start_command(arguments: &[String]) -> Result<(), String> {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        print!("{START_USAGE}");
        return Ok(());
    }
    let (serve_arguments, disable_completion) = split_start_only_flags(arguments);
    let options = validate_start_arguments(&serve_arguments, env_lookup)?;
    let has_hf_source = matches!(options.model, Some(ModelSource::HfRepo(_)))
        || options.speculative.drafter_hf.is_some();
    let cwd = std::env::current_dir()
        .map_err(|err| format!("failed to resolve current directory: {err}"))?;
    let exe = std::env::current_exe()
        .map_err(|err| format!("failed to resolve genie binary path: {err}"))?;
    let paths = launchd::LaunchdPaths::current_user(launchd::DEFAULT_LAUNCHD_LABEL)?;
    let env_vars = launchd::collect_launchd_env(std::env::vars(), &cwd, &paths.home_dir);

    let outcome = launchd::start_service(
        &launchd::SystemLaunchctl,
        &paths,
        launchd::DEFAULT_LAUNCHD_LABEL,
        &exe,
        &serve_arguments,
        &cwd,
        env_vars,
    )?;

    let pid_text = outcome
        .pid
        .map(|p| format!(", pid={p}"))
        .unwrap_or_default();
    let model_text = if outcome.model == "-" {
        "(empty — attach via `genie attach`)".to_string()
    } else {
        outcome.model.clone()
    };
    let control_display = launchd::absolutize_path(&options.control_socket.to_string_lossy(), &cwd);
    println!(
        "genie: started launchd service {} (state={}{pid_text})",
        outcome.label, outcome.state
    );
    println!(
        "genie: endpoint: {} (model: {})",
        outcome.endpoint, model_text
    );
    println!("genie: control: {control_display}");
    println!(
        "genie: plist: {} (autostart: enabled)",
        outcome.plist_path.display()
    );
    println!(
        "genie: logs: `genie logs -f` (Apple Unified Logging: {}; file: {})",
        oslog::OSLOG_SUBSYSTEM,
        outcome.stderr_log_path.display()
    );
    if has_hf_source {
        println!(
            "genie: uncached Hugging Face weights download in the background; follow with `genie logs -f`"
        );
    }
    if !disable_completion {
        if let Some(completion::CompletionInstallOutcome::Installed { shell, rc_path }) =
            completion::maybe_auto_install_completion()
        {
            let rc_display = status::display_path_tilde(&rc_path);
            println!(
                "genie: shell completion: installed for {} in {} (run `source {}` or open a new terminal)",
                shell.as_str(),
                rc_display,
                rc_display
            );
        }
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedAttachCli {
    served_model_name: String,
    model_arguments: Vec<String>,
    preload: bool,
    replace: bool,
    control_socket: PathBuf,
    agents: agent_config::AgentSelection,
    model_source: Option<ModelSource>,
}

fn parse_attach_cli(
    arguments: &[String],
    cwd: &Path,
    env: impl Fn(&str) -> Option<String>,
) -> Result<ParsedAttachCli, String> {
    let mut served_model_name: Option<String> = None;
    let mut preload = false;
    let mut replace = false;
    let mut control_socket: Option<PathBuf> = None;
    let mut agents = agent_config::AgentSelection::default();
    let mut forwarded = Vec::with_capacity(arguments.len());

    let mut i = 0usize;
    while i < arguments.len() {
        match arguments[i].as_str() {
            "--served-model-name" => {
                let raw = arguments
                    .get(i + 1)
                    .ok_or_else(|| "--served-model-name needs a value".to_string())?;
                served_model_name = Some(raw.clone());
                i += 2;
            }
            "--preload" => {
                preload = true;
                i += 1;
            }
            "--replace" => {
                replace = true;
                i += 1;
            }
            "--agent" => {
                let raw = arguments
                    .get(i + 1)
                    .ok_or_else(|| "--agent needs a value".to_string())?;
                agents.parse_arg(raw)?;
                i += 2;
            }
            other if other.starts_with("--agent=") => {
                let raw = &other["--agent=".len()..];
                agents.parse_arg(raw)?;
                i += 1;
            }
            "--control-socket" => {
                control_socket = Some(parse_control_socket_arg(arguments, i)?);
                i += 2;
            }
            "--host"
            | "--port"
            | "--registry"
            | "--log-level"
            | "--max-loaded-models"
            | "--max-audio-bytes" => {
                return Err(format!(
                    "{} is a server startup flag, not valid for `genie attach`",
                    arguments[i]
                ));
            }
            other => {
                forwarded.push(other.to_string());
                i += 1;
            }
        }
    }

    let name = served_model_name
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "--served-model-name is required".to_string())?;

    let model_arguments = materialize_per_model_arguments(&forwarded, cwd, &env)?;
    let validated = parse_serve_with_env(&model_arguments, |k| {
        matches!(
            k,
            "HOME" | "XDG_CACHE_HOME" | "GENIE_CACHE_DIR" | "GENIE_PREFIX_CACHE_COLD_DIR"
        )
        .then(|| env(k))
        .flatten()
    })?;
    validate_model_serve_options(&validated, &env, true)?;

    let socket = resolve_control_socket_with(control_socket, &env);

    Ok(ParsedAttachCli {
        served_model_name: name,
        model_arguments,
        preload,
        replace,
        control_socket: socket,
        agents,
        model_source: validated.model,
    })
}

fn detect_known_local_model_kind(
    source: Option<&ModelSource>,
) -> Option<server::engine::ModelKind> {
    match source? {
        ModelSource::LocalDir(dir) => detect_model_kind(dir).ok(),
        ModelSource::HfRepo(spec) => hub::resolve_cached_hf_model(spec)
            .and_then(|resolved| detect_model_kind(&resolved.primary_path).ok()),
    }
}

fn validate_attach_agents_pre_rpc(parsed: &ParsedAttachCli) -> Result<(), String> {
    if parsed.agents.is_empty() {
        return Ok(());
    }
    if let Some(known_kind) = detect_known_local_model_kind(parsed.model_source.as_ref()) {
        agent_config::validate_selection_for_model_kind(&parsed.agents, known_kind)?;
    }
    Ok(())
}

fn print_agent_sync_report(report: &agent_config::AgentSyncReport) -> Result<(), String> {
    if let Some(global_error) = &report.global_error {
        return Err(global_error.clone());
    }
    if report.outcomes.is_empty() {
        if let Some(notice) = &report.notice {
            println!("genie: agent sync: {notice}");
        }
        return Ok(());
    }
    for outcome in &report.outcomes {
        let path_display = outcome
            .path
            .as_deref()
            .map(status::display_path_tilde)
            .unwrap_or_default();
        match &outcome.status {
            agent_config::AgentSyncStatus::Updated => {
                println!(
                    "genie: agent {}: updated {path_display}",
                    outcome.agent.as_str()
                );
            }
            agent_config::AgentSyncStatus::Skipped(reason) => {
                println!(
                    "genie: agent {}: skipped ({reason})",
                    outcome.agent.as_str()
                );
            }
            agent_config::AgentSyncStatus::Failed(err) => {
                eprintln!("genie: agent {}: failed: {err}", outcome.agent.as_str());
            }
        }
    }
    if let Some(summary) = report.error_summary() {
        return Err(summary);
    }
    Ok(())
}

fn attach_command(arguments: &[String]) -> Result<(), String> {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        print!("{ATTACH_USAGE}");
        return Ok(());
    }
    let cwd = std::env::current_dir()
        .map_err(|err| format!("failed to resolve current directory: {err}"))?;
    let parsed = parse_attach_cli(arguments, &cwd, env_lookup)
        .map_err(|err| format!("{err}\n\n{ATTACH_USAGE}"))?;

    // Fast-fail before mutating the daemon or starting a `--preload` download
    // when local/cached inspection already knows the model kind is incompatible
    // with the requested `--agent` target(s).
    validate_attach_agents_pre_rpc(&parsed)?;

    let control_socket = parsed.control_socket.clone();
    // Preloading downloads/loads weights and `--replace` may drain active leases,
    // so neither should abort after the short 30s metadata timeout.
    let timeout = if parsed.preload || parsed.replace {
        None
    } else {
        Some(server::control::DEFAULT_CONTROL_TIMEOUT)
    };
    let client = server::control::ControlClient::new(control_socket.clone()).with_timeout(timeout);
    let attach_req = server::control::AttachRequest {
        served_model_name: parsed.served_model_name,
        arguments: parsed.model_arguments,
        preload: parsed.preload,
        replace: parsed.replace,
    };
    let resp = if parsed.preload {
        use std::io::IsTerminal;
        let is_tty = std::io::stderr().is_terminal();
        let mut in_place_active = false;
        let result = client.attach_with_progress(&attach_req, |update| {
            let mut stderr = std::io::stderr().lock();
            if update.in_place && is_tty {
                in_place_active = true;
                let _ = write!(stderr, "\r\x1b[2Kgenie: {}", update.line);
                let _ = stderr.flush();
            } else {
                if in_place_active {
                    let _ = writeln!(stderr);
                    in_place_active = false;
                }
                let _ = writeln!(stderr, "genie: {}", update.line);
                let _ = stderr.flush();
            }
        });
        if in_place_active {
            let mut stderr = std::io::stderr().lock();
            let _ = writeln!(stderr);
            let _ = stderr.flush();
        }
        result?
    } else {
        client.attach(&attach_req)?
    };

    let verb = if resp.replaced {
        "replaced"
    } else {
        "attached"
    };
    let ctx_suffix = resp
        .model
        .context
        .map(|c| format!(", context={c}"))
        .unwrap_or_default();
    println!(
        "genie: {verb} model '{}' (state={}{ctx_suffix}, source={})",
        resp.model.served_model_name, resp.model.state, resp.model.source
    );

    if !parsed.agents.is_empty() {
        if !resp.model.agent_metadata.kind_verified {
            eprintln!(
                "genie: warning: model '{}' is not yet cached locally; agent sync is using \
                 unverified fallback kind and capabilities until `genie attach --preload` or \
                 `genie attach --replace` is run after caching",
                resp.model.served_model_name
            );
        }
        let status_client = server::control::ControlClient::new(control_socket)
            .with_timeout(Some(server::control::DEFAULT_CONTROL_TIMEOUT));
        let status = status_client.status().map_err(|err| {
            format!("model {verb}, but failed to query Genie endpoint for --agent sync: {err}")
        })?;
        let env = agent_config::AgentPathsEnv::from_process();
        let report = agent_config::sync_attach(
            &parsed.agents,
            &env,
            &agent_config::AttachSyncInput {
                served_model_name: resp.model.served_model_name.clone(),
                kind: resp.model.kind,
                context: resp.model.context,
                metadata: resp.model.agent_metadata.clone(),
                endpoint: status.endpoint,
            },
        );
        print_agent_sync_report(&report)?;
    }

    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
struct ParsedDetachCli {
    served_model_name: Option<String>,
    all: bool,
    control_socket: PathBuf,
    agents: agent_config::AgentSelection,
}

fn parse_detach_cli(
    arguments: &[String],
    env: impl Fn(&str) -> Option<String>,
) -> Result<ParsedDetachCli, String> {
    let mut name: Option<String> = None;
    let mut all = false;
    let mut control_socket: Option<PathBuf> = None;
    let mut agents = agent_config::AgentSelection::default();
    let mut i = 0usize;
    while i < arguments.len() {
        match arguments[i].as_str() {
            "--all" => {
                all = true;
                i += 1;
            }
            "--served-model-name" => {
                let raw = arguments
                    .get(i + 1)
                    .ok_or_else(|| "--served-model-name needs a value".to_string())?;
                name = Some(raw.clone());
                i += 2;
            }
            "--agent" => {
                let raw = arguments
                    .get(i + 1)
                    .ok_or_else(|| "--agent needs a value".to_string())?;
                agents.parse_arg(raw)?;
                i += 2;
            }
            other if other.starts_with("--agent=") => {
                let raw = &other["--agent=".len()..];
                agents.parse_arg(raw)?;
                i += 1;
            }
            "--control-socket" => {
                control_socket = Some(parse_control_socket_arg(arguments, i)?);
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}'"));
            }
            positional => {
                if name.is_some() {
                    return Err(format!("unexpected extra argument '{positional}'"));
                }
                name = Some(positional.to_string());
                i += 1;
            }
        }
    }
    let served_model_name = name.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    if all && served_model_name.is_some() {
        return Err("--all cannot be combined with a specific model name".to_string());
    }
    if !all && served_model_name.is_none() {
        return Err("either --served-model-name <name> or --all is required".to_string());
    }
    let socket = resolve_control_socket_with(control_socket, &env);
    Ok(ParsedDetachCli {
        served_model_name,
        all,
        control_socket: socket,
        agents,
    })
}

fn print_detach_response(resp: &server::control::DetachResponse) {
    let detail = if resp.was_loaded {
        "unloaded from Metal memory"
    } else {
        "was sleeping"
    };
    println!(
        "genie: detached model '{}' ({detail})",
        resp.served_model_name
    );
}

fn detach_command(arguments: &[String]) -> Result<(), String> {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        print!("{DETACH_USAGE}");
        return Ok(());
    }
    let parsed = parse_detach_cli(arguments, env_lookup)
        .map_err(|err| format!("{err}\n\n{DETACH_USAGE}"))?;
    let control_socket = parsed.control_socket.clone();
    // Detach may wait for an in-flight download/load or active generation to drain.
    let client = server::control::ControlClient::new(control_socket.clone()).with_timeout(None);
    if parsed.all {
        let status_client = server::control::ControlClient::new(control_socket)
            .with_timeout(Some(server::control::DEFAULT_CONTROL_TIMEOUT));
        let status = status_client.status()?;
        if status.models.is_empty() {
            println!("genie: no models attached");
            if !parsed.agents.is_empty() {
                let env = agent_config::AgentPathsEnv::from_process();
                let report = agent_config::sync_detach(
                    &parsed.agents,
                    &env,
                    &agent_config::DetachSyncInput {
                        scope: agent_config::DetachScope::All,
                        endpoint: status.endpoint,
                        remaining_generation_model_count: 0,
                    },
                );
                print_agent_sync_report(&report)?;
            }
            return Ok(());
        }
        let mut detached_count = 0usize;
        let mut unloaded_count = 0usize;
        let mut detached_names = Vec::new();
        let mut remaining_generation_model_count = 0usize;
        let mut errors = Vec::new();
        for model in status.models {
            match client.detach(&server::control::DetachRequest {
                served_model_name: model.served_model_name.clone(),
            }) {
                Ok(resp) => {
                    detached_count += 1;
                    if resp.was_loaded {
                        unloaded_count += 1;
                    }
                    detached_names.push(resp.served_model_name.clone());
                    print_detach_response(&resp);
                }
                Err(err) if err.contains("is not attached") => {
                    // Already detached concurrently; continue detaching the rest.
                }
                Err(err) => {
                    if model.kind == server::engine::ModelKind::Generation {
                        remaining_generation_model_count += 1;
                    }
                    errors.push(format!("{}: {err}", model.served_model_name));
                }
            }
        }
        println!(
            "genie: detached {detached_count} model{} ({unloaded_count} unloaded from Metal memory)",
            if detached_count == 1 { "" } else { "s" }
        );
        let mut agent_sync_err: Option<String> = None;
        if !parsed.agents.is_empty() {
            let scope = if errors.is_empty() {
                agent_config::DetachScope::All
            } else {
                agent_config::DetachScope::Models(detached_names)
            };
            let should_sync = matches!(&scope, agent_config::DetachScope::All)
                || matches!(&scope, agent_config::DetachScope::Models(names) if !names.is_empty());
            if should_sync {
                let env = agent_config::AgentPathsEnv::from_process();
                let report = agent_config::sync_detach(
                    &parsed.agents,
                    &env,
                    &agent_config::DetachSyncInput {
                        scope,
                        endpoint: status.endpoint,
                        remaining_generation_model_count,
                    },
                );
                if let Err(err) = print_agent_sync_report(&report) {
                    agent_sync_err = Some(err);
                }
            }
        }
        if !errors.is_empty() {
            let mut msg = format!("failed to detach some models: {}", errors.join("; "));
            if let Some(sync_err) = agent_sync_err {
                msg.push_str(&format!("; {sync_err}"));
            }
            return Err(msg);
        }
        if let Some(sync_err) = agent_sync_err {
            return Err(sync_err);
        }
        return Ok(());
    }
    let resp = client.detach(&server::control::DetachRequest {
        served_model_name: parsed
            .served_model_name
            .expect("single detach requires model name"),
    })?;
    print_detach_response(&resp);
    if !parsed.agents.is_empty() {
        let status_client = server::control::ControlClient::new(control_socket)
            .with_timeout(Some(server::control::DEFAULT_CONTROL_TIMEOUT));
        let status = status_client.status().map_err(|err| {
            format!("model detached, but failed to query Genie endpoint for --agent sync: {err}")
        })?;
        let remaining_generation_model_count = status
            .models
            .iter()
            .filter(|m| m.kind == server::engine::ModelKind::Generation)
            .count();
        let env = agent_config::AgentPathsEnv::from_process();
        let report = agent_config::sync_detach(
            &parsed.agents,
            &env,
            &agent_config::DetachSyncInput {
                scope: agent_config::DetachScope::Models(vec![resp.served_model_name]),
                endpoint: status.endpoint,
                remaining_generation_model_count,
            },
        );
        print_agent_sync_report(&report)?;
    }
    Ok(())
}

fn logs_command(arguments: &[String]) -> Result<(), String> {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        print!("{LOGS_USAGE}");
        return Ok(());
    }
    let options = oslog::parse_logs_args(arguments)?;
    oslog::run_logs(&options)
}

fn stop_command(arguments: &[String]) -> Result<(), String> {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        print!("{STOP_USAGE}");
        return Ok(());
    }
    if let Some(extra) = arguments.first() {
        return Err(format!("unknown option '{extra}'\n\n{STOP_USAGE}"));
    }
    let paths = launchd::LaunchdPaths::current_user(launchd::DEFAULT_LAUNCHD_LABEL)?;
    let outcome = launchd::stop_service(
        &launchd::SystemLaunchctl,
        &paths,
        launchd::DEFAULT_LAUNCHD_LABEL,
    )?;
    let standalone_stopped = status::stop_standalone_serve_processes()?;
    if outcome.was_active || outcome.removed_plist {
        println!("genie: stopped launchd service {}", outcome.label);
    }
    if standalone_stopped > 0 {
        println!(
            "genie: stopped {standalone_stopped} standalone `genie serve` process{}",
            if standalone_stopped == 1 { "" } else { "es" }
        );
    }
    if !outcome.was_active && !outcome.removed_plist && standalone_stopped == 0 {
        println!("genie: no service running");
    }
    Ok(())
}

fn ps_command(arguments: &[String]) -> Result<(), String> {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        print!("{PS_USAGE}");
        return Ok(());
    }
    let options =
        status::parse_status_args(arguments).map_err(|err| format!("{err}\n\n{PS_USAGE}"))?;
    status::run_status(&options)
}

fn completion_command(arguments: &[String]) -> Result<(), String> {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        print!("{COMPLETION_USAGE}");
        return Ok(());
    }
    match completion::parse_completion_args(arguments)
        .map_err(|err| format!("{err}\n\n{COMPLETION_USAGE}"))?
    {
        completion::CompletionAction::Print(shell) => {
            print!("{}", completion::generate_completion_script(shell));
            Ok(())
        }
        completion::CompletionAction::Install(explicit_shell) => {
            match completion::install_completion(explicit_shell)? {
                completion::CompletionInstallOutcome::Installed { shell, rc_path } => {
                    let rc_display = status::display_path_tilde(&rc_path);
                    println!(
                        "genie: installed {} completion in {} (run `source {}` or open a new terminal)",
                        shell.as_str(),
                        rc_display,
                        rc_display
                    );
                }
                completion::CompletionInstallOutcome::AlreadyConfigured { shell, rc_path } => {
                    println!(
                        "genie: {} completion is already configured in {}",
                        shell.as_str(),
                        status::display_path_tilde(&rc_path)
                    );
                }
            }
            Ok(())
        }
        completion::CompletionAction::Uninstall(explicit_shell) => {
            match completion::uninstall_completion(explicit_shell)? {
                completion::CompletionUninstallOutcome::Removed { shell, rc_path } => {
                    println!(
                        "genie: removed {} completion from {}",
                        shell.as_str(),
                        status::display_path_tilde(&rc_path)
                    );
                }
                completion::CompletionUninstallOutcome::ManualConfigFound { shell, rc_path } => {
                    println!(
                        "genie: found unmanaged {} completion line in {}; remove it manually",
                        shell.as_str(),
                        status::display_path_tilde(&rc_path)
                    );
                }
                completion::CompletionUninstallOutcome::NotConfigured { shell, rc_path } => {
                    println!(
                        "genie: {} completion is not configured in {}",
                        shell.as_str(),
                        status::display_path_tilde(&rc_path)
                    );
                }
            }
            Ok(())
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedModelPullCli {
    model: hub::HfRepoSpec,
    drafter: Option<hub::HfRepoSpec>,
}

fn parse_model_pull_cli_with_env(
    arguments: &[String],
    env: impl Fn(&str) -> Option<String>,
) -> Result<ParsedModelPullCli, String> {
    let mut model_raw: Option<String> = None;
    let mut drafter_raw: Option<String> = None;
    let mut i = 0usize;
    while i < arguments.len() {
        match arguments[i].as_str() {
            "--model-hf" => {
                let raw = arguments
                    .get(i + 1)
                    .ok_or_else(|| "--model-hf needs a value".to_string())?;
                model_raw = Some(raw.clone());
                i += 2;
            }
            "--speculative-hf" => {
                let raw = arguments
                    .get(i + 1)
                    .ok_or_else(|| "--speculative-hf needs a value".to_string())?;
                drafter_raw = Some(raw.clone());
                i += 2;
            }
            other => {
                return Err(format!("unknown option '{other}'"));
            }
        }
    }

    let model = match model_raw {
        Some(raw) => hub::parse_hf_repo_spec(&raw).map_err(|err| format!("--model-hf: {err}"))?,
        None => match env("GENIE_MODEL_HF").filter(|v| !v.trim().is_empty()) {
            Some(raw) => {
                hub::parse_hf_repo_spec(&raw).map_err(|err| format!("GENIE_MODEL_HF: {err}"))?
            }
            None => {
                return Err(
                    "--model-hf <owner/repo[:variant][/subdir][@rev]> is required".to_string(),
                );
            }
        },
    };

    let drafter = match drafter_raw {
        Some(raw) => {
            Some(hub::parse_hf_repo_spec(&raw).map_err(|err| format!("--speculative-hf: {err}"))?)
        }
        None => match env("GENIE_SPECULATIVE_HF").filter(|v| !v.trim().is_empty()) {
            Some(raw) => Some(
                hub::parse_hf_repo_spec(&raw)
                    .map_err(|err| format!("GENIE_SPECULATIVE_HF: {err}"))?,
            ),
            None => None,
        },
    };

    Ok(ParsedModelPullCli { model, drafter })
}

fn spawn_cancel_signal_watcher(
    cancel: Arc<std::sync::atomic::AtomicBool>,
) -> Option<(
    tokio::sync::oneshot::Sender<()>,
    std::thread::JoinHandle<()>,
)> {
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    let spawned = std::thread::Builder::new()
        .name("genie-pull-signal".to_string())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(err) => {
                    let mut stderr = std::io::stderr().lock();
                    let _ = writeln!(
                        stderr,
                        "genie: warning: could not start signal watcher ({err}); Ctrl-C will interrupt the download"
                    );
                    return;
                }
            };
            rt.block_on(async move {
                #[cfg(unix)]
                {
                    let mut sigterm =
                        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                            .ok();
                    let wait_term = async {
                        if let Some(ref mut s) = sigterm {
                            let _ = s.recv().await;
                        } else {
                            std::future::pending::<()>().await;
                        }
                    };
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {
                            cancel.store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                        _ = wait_term => {
                            cancel.store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                        _ = done_rx => {}
                    }
                }
                #[cfg(not(unix))]
                {
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {
                            cancel.store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                        _ = done_rx => {}
                    }
                }
            });
        });
    match spawned {
        Ok(handle) => Some((done_tx, handle)),
        Err(err) => {
            let mut stderr = std::io::stderr().lock();
            let _ = writeln!(
                stderr,
                "genie: warning: could not spawn signal watcher ({err}); Ctrl-C will interrupt the download"
            );
            None
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedModelRmCli {
    names: Vec<String>,
    all: bool,
    yes: bool,
    explicit_control_socket: Option<PathBuf>,
}

fn parse_model_rm_cli(arguments: &[String]) -> Result<ParsedModelRmCli, String> {
    let mut names = Vec::new();
    let mut all = false;
    let mut yes = false;
    let mut explicit_control_socket: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < arguments.len() {
        match arguments[i].as_str() {
            "--all" => {
                all = true;
                i += 1;
            }
            "-y" | "--yes" => {
                yes = true;
                i += 1;
            }
            "--control-socket" => {
                explicit_control_socket = Some(parse_control_socket_arg(arguments, i)?);
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}'"));
            }
            positional => {
                let trimmed = positional.trim();
                if trimmed.is_empty() {
                    return Err("model name must not be empty".to_string());
                }
                if !names.iter().any(|n| n == trimmed) {
                    names.push(trimmed.to_string());
                }
                i += 1;
            }
        }
    }
    if all && !names.is_empty() {
        return Err("--all cannot be combined with specific model names".to_string());
    }
    if !all && names.is_empty() {
        return Err("either at least one model name or --all is required".to_string());
    }
    Ok(ParsedModelRmCli {
        names,
        all,
        yes,
        explicit_control_socket,
    })
}

fn source_matches_local_target(
    source: &str,
    target: &models::LocalModelEntry,
    hf_hub: Option<&Path>,
) -> bool {
    if let Some(raw_spec) = source.strip_prefix("hf:") {
        if let Ok(spec) = hub::parse_hf_repo_spec(raw_spec) {
            return spec.repo_id() == target.name;
        }
        let hf_prefix = format!("hf:{}", target.name);
        return source == hf_prefix
            || source.starts_with(&format!("{hf_prefix}/"))
            || source.starts_with(&format!("{hf_prefix}@"))
            || source.starts_with(&format!("{hf_prefix}:"));
    }
    let delete_root = match target.source {
        models::ModelCacheSource::HfCache => hf_hub
            .map(|hub| hub.join(format!("models--{}", target.name.replace('/', "--"))))
            .unwrap_or_else(|| target.path.clone()),
        models::ModelCacheSource::GenieCache => target.path.clone(),
    };
    let canon_root = std::fs::canonicalize(&delete_root).unwrap_or(delete_root);
    let source_path = Path::new(source);
    let canon_source =
        std::fs::canonicalize(source_path).unwrap_or_else(|_| source_path.to_path_buf());
    canon_source == canon_root || canon_source.starts_with(&canon_root)
}

fn persisted_spec_references_target(
    spec: &registry::PersistedModelSpec,
    target: &models::LocalModelEntry,
    hf_hub: Option<&Path>,
) -> bool {
    let mut i = 0usize;
    while i < spec.arguments.len() {
        match spec.arguments[i].as_str() {
            "--model-hf" | "--speculative-hf" => {
                if let Some(val) = spec.arguments.get(i + 1) {
                    if source_matches_local_target(&format!("hf:{val}"), target, hf_hub) {
                        return true;
                    }
                }
                i += 2;
            }
            "--model" | "--speculative" | "--draft-model" | "--gguf-shard" | "--ple"
            | "--mmproj" => {
                if let Some(val) = spec.arguments.get(i + 1) {
                    if source_matches_local_target(val, target, hf_hub) {
                        return true;
                    }
                }
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }
    false
}

fn model_command(arguments: &[String]) -> Result<(), String> {
    let Some(sub) = arguments.first() else {
        println!("{}", models::run_list());
        return Ok(());
    };
    if sub == "--help" || sub == "-h" {
        print!("{MODEL_USAGE}");
        return Ok(());
    }
    let rest = &arguments[1..];
    match sub.as_str() {
        "ls" | "list" => {
            if rest.iter().any(|a| a == "--help" || a == "-h") {
                print!("{MODEL_LS_USAGE}");
                return Ok(());
            }
            if let Some(extra) = rest.first() {
                return Err(format!("unknown option '{extra}'\n\n{MODEL_LS_USAGE}"));
            }
            println!("{}", models::run_list());
            Ok(())
        }
        "pull" => {
            if rest.iter().any(|a| a == "--help" || a == "-h") {
                print!("{MODEL_PULL_USAGE}");
                return Ok(());
            }
            let parsed = parse_model_pull_cli_with_env(rest, env_lookup)
                .map_err(|err| format!("{err}\n\n{MODEL_PULL_USAGE}"))?;
            let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let signal_watcher = spawn_cancel_signal_watcher(Arc::clone(&cancel));
            let download_res = hub::download_hf_model_specs_cancelable(
                Some(&parsed.model),
                parsed.drafter.as_ref(),
                &cancel,
            );
            if let Some((done_tx, handle)) = signal_watcher {
                let _ = done_tx.send(());
                let _ = handle.join();
            }
            let (model_resolved, drafter_resolved) = download_res.map_err(|err| err.to_string())?;
            if let Some(resolved) = model_resolved {
                println!(
                    "{}",
                    models::format_pulled_resolved_model_summary(
                        &parsed.model.to_string(),
                        &resolved
                    )
                );
            }
            if let (Some(spec), Some(resolved)) = (&parsed.drafter, drafter_resolved) {
                println!(
                    "{}",
                    models::format_pulled_resolved_model_summary(&spec.to_string(), &resolved)
                );
            }
            Ok(())
        }
        "rm" | "remove" => {
            if rest.iter().any(|a| a == "--help" || a == "-h") {
                print!("{MODEL_RM_USAGE}");
                return Ok(());
            }
            let parsed =
                parse_model_rm_cli(rest).map_err(|err| format!("{err}\n\n{MODEL_RM_USAGE}"))?;

            let hf_hub = hub::resolve_hf_hub_cache_dir();
            let genie_models = models::resolve_genie_cache_root().map(|root| root.join("models"));
            let discovered =
                models::list_local_models_in(hf_hub.as_deref(), genie_models.as_deref());

            // Resolve every requested model up front before modifying disk.
            // Collect all matching entries if a name exists in both HF and Genie caches.
            let targets: Vec<&models::LocalModelEntry> = if parsed.all {
                if discovered.is_empty() {
                    println!("genie: no local models to remove");
                    return Ok(());
                }
                discovered.iter().collect()
            } else {
                let mut selected = Vec::with_capacity(parsed.names.len());
                for name in &parsed.names {
                    let matches: Vec<&models::LocalModelEntry> =
                        discovered.iter().filter(|e| e.name == *name).collect();
                    if matches.is_empty() {
                        return Err(format!(
                            "local model '{name}' not found (run `genie model ls` to view cached models)"
                        ));
                    }
                    selected.extend(matches);
                }
                selected
            };

            // Fail-closed guard against removing any model or drafter currently
            // attached to a live Genie service or persisted in attached-models.json.
            let (discovered_sock, has_live_service, plist_registry) =
                status::discover_active_control_socket(parsed.explicit_control_socket.as_deref());
            let must_probe = parsed.explicit_control_socket.is_some()
                || has_live_service
                || discovered_sock.exists();
            if must_probe {
                match server::control::ControlClient::new(discovered_sock.clone())
                    .with_timeout(Some(Duration::from_secs(3)))
                    .status()
                {
                    Ok(ctrl) => {
                        for target in &targets {
                            if let Some(attached) = ctrl.models.iter().find(|m| {
                                source_matches_local_target(&m.source, target, hf_hub.as_deref())
                            }) {
                                return Err(format!(
                                    "model '{}' is currently attached as '{}' (state={}); run `genie detach --served-model-name {}` first",
                                    target.name,
                                    attached.served_model_name,
                                    attached.state,
                                    attached.served_model_name,
                                ));
                            }
                        }
                    }
                    Err(err) => {
                        if parsed.explicit_control_socket.is_some() || has_live_service {
                            return Err(format!(
                                "refusing to remove models because Genie control socket '{}' could not be probed ({err}); verify the running service or detach attached models first",
                                discovered_sock.display()
                            ));
                        }
                    }
                }
            }

            let mut registry_paths = vec![registry::default_registry_path()];
            if let Some(plist_reg) = plist_registry {
                if !registry_paths.contains(&plist_reg) {
                    registry_paths.push(plist_reg);
                }
            }
            for reg_path in &registry_paths {
                if reg_path.is_file() {
                    let specs = registry::load_persisted_registry(reg_path)?;
                    for target in &targets {
                        if let Some(spec) = specs.iter().find(|s| {
                            persisted_spec_references_target(s, target, hf_hub.as_deref())
                        }) {
                            return Err(format!(
                                "model '{}' is referenced by attached spec '{}' in '{}'; run `genie detach --served-model-name {}` first",
                                target.name,
                                spec.served_model_name,
                                reg_path.display(),
                                spec.served_model_name,
                            ));
                        }
                    }
                }
            }

            if !parsed.yes {
                use std::io::IsTerminal;
                if !std::io::stdin().is_terminal() {
                    return Err(
                        "refusing to remove models without interactive confirmation (pass -y/--yes in non-interactive mode)"
                            .to_string(),
                    );
                }
                let stdin = std::io::stdin();
                let mut reader = stdin.lock();
                let mut stderr = std::io::stderr().lock();
                let confirmed = models::confirm_model_removal(&targets, &mut reader, &mut stderr)?;
                if !confirmed {
                    println!("genie: canceled");
                    return Ok(());
                }
            }

            let report = models::remove_local_models_in(
                hf_hub.as_deref(),
                genie_models.as_deref(),
                &targets,
            )?;
            for target in &targets {
                println!(
                    "genie: removed model '{}' ({})",
                    target.name,
                    hub::format_bytes(target.size_bytes)
                );
            }
            if report.removed_orphan_blobs > 0 {
                println!(
                    "genie: pruned {} unreferenced shared blob{} (total reclaimed: {})",
                    report.removed_orphan_blobs,
                    if report.removed_orphan_blobs == 1 {
                        ""
                    } else {
                        "s"
                    },
                    hub::format_bytes(report.reclaimed_bytes)
                );
            } else if targets.len() > 1 {
                println!(
                    "genie: removed {} models (total reclaimed: {})",
                    report.removed_models,
                    hub::format_bytes(report.reclaimed_bytes)
                );
            }
            Ok(())
        }
        other if other.starts_with('-') => {
            Err(format!("unknown option '{other}'\n\n{MODEL_USAGE}"))
        }
        model_query => {
            if rest.iter().any(|a| a == "--help" || a == "-h") {
                print!("{MODEL_USAGE}");
                return Ok(());
            }
            if let Some(extra) = rest.first() {
                let detail = if extra.starts_with('-') {
                    format!("unknown option '{extra}'")
                } else {
                    format!("unexpected argument '{extra}' (only one model name is supported)")
                };
                return Err(format!("{detail}\n\n{MODEL_USAGE}"));
            }
            match models::run_show_tree(model_query) {
                Ok(rendered) => {
                    println!("{rendered}");
                    Ok(())
                }
                Err(models::ModelLookupError::NotFound) => Err(format!(
                    "unknown `genie model` subcommand or local model '{model_query}' (run `genie model` to list cached models)\n\n{MODEL_USAGE}"
                )),
                Err(models::ModelLookupError::Ambiguous(matches)) => Err(format!(
                    "local model '{model_query}' is ambiguous (matches: {}); specify the full model name from `genie model`",
                    matches.join(", ")
                )),
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CacheLsCli {
    watch: bool,
    interval: Duration,
    cold_dir: Option<PathBuf>,
}

impl Default for CacheLsCli {
    fn default() -> Self {
        Self {
            watch: false,
            interval: status::DEFAULT_WATCH_INTERVAL,
            cold_dir: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct CacheRmCli {
    targets: Vec<String>,
    all: bool,
    yes: bool,
    cold_dir: Option<PathBuf>,
    explicit_control_socket: Option<PathBuf>,
}

fn parse_cache_ls_cli(arguments: &[String]) -> Result<CacheLsCli, String> {
    let mut parsed = CacheLsCli::default();
    let mut i = 0usize;
    while i < arguments.len() {
        match arguments[i].as_str() {
            "--watch" | "-w" => {
                parsed.watch = true;
                i += 1;
            }
            "--interval" | "-n" => {
                let raw = arguments.get(i + 1).ok_or_else(|| {
                    format!("{} requires a duration (e.g. 500ms, 1s, 2s)", arguments[i])
                })?;
                parsed.interval = status::parse_watch_interval(raw)?;
                i += 2;
            }
            "--prefix-cache-cold-dir" => {
                let raw = arguments
                    .get(i + 1)
                    .ok_or_else(|| "--prefix-cache-cold-dir requires a path".to_string())?;
                if raw.trim().is_empty() {
                    return Err("--prefix-cache-cold-dir must not be empty".to_string());
                }
                parsed.cold_dir = Some(PathBuf::from(raw.trim()));
                i += 2;
            }
            other => {
                return Err(format!("unknown option '{other}'"));
            }
        }
    }
    Ok(parsed)
}

fn parse_cache_rm_cli(arguments: &[String]) -> Result<CacheRmCli, String> {
    let mut parsed = CacheRmCli::default();
    let mut i = 0usize;
    while i < arguments.len() {
        match arguments[i].as_str() {
            "--all" => {
                parsed.all = true;
                i += 1;
            }
            "-y" | "--yes" => {
                parsed.yes = true;
                i += 1;
            }
            "--prefix-cache-cold-dir" => {
                let raw = arguments
                    .get(i + 1)
                    .ok_or_else(|| "--prefix-cache-cold-dir requires a path".to_string())?;
                if raw.trim().is_empty() {
                    return Err("--prefix-cache-cold-dir must not be empty".to_string());
                }
                parsed.cold_dir = Some(PathBuf::from(raw.trim()));
                i += 2;
            }
            "--control-socket" => {
                let raw = arguments
                    .get(i + 1)
                    .ok_or_else(|| "--control-socket requires a path".to_string())?;
                if raw.trim().is_empty() {
                    return Err("--control-socket must not be empty".to_string());
                }
                parsed.explicit_control_socket = Some(PathBuf::from(raw.trim()));
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}'"));
            }
            target => {
                if target.trim().is_empty() {
                    return Err("cache selector must not be empty".to_string());
                }
                parsed.targets.push(target.trim().to_string());
                i += 1;
            }
        }
    }
    if parsed.all && !parsed.targets.is_empty() {
        return Err("`--all` cannot be combined with explicit cache IDs".to_string());
    }
    if !parsed.all && parsed.targets.is_empty() {
        return Err("specify at least one cache ID (or pass `--all`)".to_string());
    }
    Ok(parsed)
}

/// Resolve the cold prefix-cache directory for `genie cache ls/rm`:
/// explicit `--prefix-cache-cold-dir` > `GENIE_PREFIX_CACHE_COLD_DIR` >
/// active LaunchAgent plist `--prefix-cache-cold-dir` > default `~/.cache/genie/prefix-cache`.
fn resolve_cache_cold_dir(explicit: Option<&Path>) -> (PathBuf, PathBuf) {
    let plist_cold_dir = launchd::LaunchdPaths::current_user(launchd::DEFAULT_LAUNCHD_LABEL)
        .ok()
        .filter(|paths| paths.plist_path.is_file())
        .and_then(|paths| std::fs::read_to_string(&paths.plist_path).ok())
        .map(|xml| launchd::parse_plist_summary(&xml))
        .and_then(|summary| status::extract_cold_cache_settings(&summary).0);
    let default_cold = status::default_cold_cache_dir();
    let active_service_cold = plist_cold_dir
        .clone()
        .unwrap_or_else(|| default_cold.clone());

    let selected = explicit
        .map(Path::to_path_buf)
        .or_else(|| {
            env_lookup("GENIE_PREFIX_CACHE_COLD_DIR")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
        .or(plist_cold_dir)
        .unwrap_or(default_cold);
    (selected, active_service_cold)
}

fn run_cache_ls_args(arguments: &[String]) -> Result<(), String> {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        print!("{CACHE_LS_USAGE}");
        return Ok(());
    }
    let parsed =
        parse_cache_ls_cli(arguments).map_err(|err| format!("{err}\n\n{CACHE_LS_USAGE}"))?;
    let (cold_root, _) = resolve_cache_cold_dir(parsed.cold_dir.as_deref());
    models::run_cache_list(&cold_root, parsed.watch, parsed.interval)
}

fn cache_command(arguments: &[String]) -> Result<(), String> {
    let Some(sub) = arguments.first() else {
        return run_cache_ls_args(&[]);
    };
    if sub == "--help" || sub == "-h" {
        print!("{CACHE_USAGE}");
        return Ok(());
    }
    let rest = &arguments[1..];
    match sub.as_str() {
        "ls" | "list" => run_cache_ls_args(rest),
        "rm" | "remove" => {
            if rest.iter().any(|a| a == "--help" || a == "-h") {
                print!("{CACHE_RM_USAGE}");
                return Ok(());
            }
            let parsed =
                parse_cache_rm_cli(rest).map_err(|err| format!("{err}\n\n{CACHE_RM_USAGE}"))?;
            let (cold_root, active_service_cold) =
                resolve_cache_cold_dir(parsed.cold_dir.as_deref());
            let discovered = models::list_prefix_caches_in(&cold_root);

            let targets: Vec<&models::LocalCacheEntry> = if parsed.all {
                if discovered.is_empty() {
                    println!(
                        "genie: no prefix caches to remove in {}",
                        status::display_path_tilde(&cold_root)
                    );
                    return Ok(());
                }
                discovered.iter().collect()
            } else {
                models::resolve_cache_targets(&discovered, &parsed.targets)?
            };

            // Refuse removing caches under the live service's cold root while any
            // model is actively loaded/loading/unloading so open ColdTier handles
            // are never unlinked underneath a running engine.
            let touches_service_cold = cold_root == active_service_cold
                || std::fs::canonicalize(&cold_root)
                    .ok()
                    .zip(std::fs::canonicalize(&active_service_cold).ok())
                    .is_some_and(|(a, b)| a == b);
            if touches_service_cold || parsed.explicit_control_socket.is_some() {
                let (discovered_sock, has_live_service, _) = status::discover_active_control_socket(
                    parsed.explicit_control_socket.as_deref(),
                );
                let must_probe = parsed.explicit_control_socket.is_some()
                    || has_live_service
                    || discovered_sock.exists();
                if must_probe {
                    match server::control::ControlClient::new(discovered_sock.clone())
                        .with_timeout(Some(Duration::from_secs(3)))
                        .status()
                    {
                        Ok(ctrl) => {
                            let active_models: Vec<String> = ctrl
                                .models
                                .iter()
                                .filter(|m| {
                                    matches!(m.state.as_str(), "loaded" | "loading" | "unloading")
                                })
                                .map(|m| format!("{} ({})", m.served_model_name, m.state))
                                .collect();
                            if !active_models.is_empty() {
                                return Err(format!(
                                    "refusing to remove prefix cache while model(s) {} are active; run `genie stop` or `genie detach` first",
                                    active_models.join(", ")
                                ));
                            }
                        }
                        Err(err) => {
                            if parsed.explicit_control_socket.is_some() || has_live_service {
                                return Err(format!(
                                    "refusing to remove prefix cache because Genie control socket '{}' could not be probed ({err}); stop the running service first",
                                    discovered_sock.display()
                                ));
                            }
                        }
                    }
                }
            }

            if !parsed.yes {
                use std::io::IsTerminal;
                if !std::io::stdin().is_terminal() {
                    return Err(
                        "refusing to delete prefix cache without confirmation on a non-interactive terminal (pass `-y`/`--yes` to confirm)"
                            .to_string(),
                    );
                }
                let stdin = std::io::stdin();
                let mut reader = stdin.lock();
                let stdout = std::io::stdout();
                let mut writer = stdout.lock();
                if !models::confirm_cache_removal(&targets, &mut reader, &mut writer)? {
                    println!("genie: canceled");
                    return Ok(());
                }
            }

            let report = models::remove_prefix_caches_in(&cold_root, &targets, parsed.all)?;
            for target in &targets {
                println!(
                    "genie: removed prefix cache {} (model={}, reclaimed {})",
                    target.short_id,
                    target.model,
                    hub::format_bytes(target.size_bytes)
                );
            }
            if targets.len() > 1 {
                println!(
                    "genie: removed {} prefix caches (total reclaimed: {})",
                    report.removed_caches,
                    hub::format_bytes(report.reclaimed_bytes)
                );
            }
            Ok(())
        }
        other if other.starts_with('-') => run_cache_ls_args(arguments),
        other => Err(format!(
            "unknown `genie cache` subcommand '{other}'\n\n{CACHE_USAGE}"
        )),
    }
}

fn detect_model_kind(directory: &Path) -> Result<server::engine::ModelKind, String> {
    if is_deepseek_v4_flash_model(directory) || is_gguf_file_path(directory) {
        return Ok(server::engine::ModelKind::Generation);
    }
    if tinyasr::is_tinyasr_directory(directory)
        || cohere_asr_v2::is_cohere_asr_v2_directory(directory)
    {
        return Ok(server::engine::ModelKind::Transcription);
    }
    match joint_schema::detect_joint_head(directory).map_err(|err| {
        format!(
            "invalid Clef decision head in '{}': {err}",
            directory.display()
        )
    })? {
        joint_schema::JointHeadDetection::Absent => Ok(server::engine::ModelKind::Generation),
        joint_schema::JointHeadDetection::Incomplete(reason) => {
            Err(format!("incomplete Clef decision checkpoint: {reason}"))
        }
        joint_schema::JointHeadDetection::Present(head_cfg) => {
            let config_path = directory.join("config.json");
            let raw = std::fs::read_to_string(&config_path)
                .map_err(|err| format!("cannot read '{}': {err}", config_path.display()))?;
            let parsed: serde_json::Value = serde_json::from_str(&raw)
                .map_err(|err| format!("invalid JSON in '{}': {err}", config_path.display()))?;
            head_cfg
                .validate_against_backbone_config(&parsed)
                .map_err(|err| format!("invalid Clef decision checkpoint: {err}"))?;
            Ok(server::engine::ModelKind::Decision)
        }
    }
}

fn guard_generate_model_dir(model_dir: &Path) -> Result<(), String> {
    match detect_model_kind(model_dir)? {
        server::engine::ModelKind::Decision => Err(format!(
            "'{}' is a non-autoregressive Decision model (JointSchemaHead); \
             `genie generate` only supports text generation models. \
             Start the server with `genie serve --model {}` (or `genie attach`) \
             and send requests to `POST /v1/systemone`.",
            model_dir.display(),
            model_dir.display()
        )),
        server::engine::ModelKind::Transcription => Err(format!(
            "'{}' is a speech Transcription/ASR model (cohere_asr_v2); \
             `genie generate` only supports text generation models. \
             Use `genie transcribe --model {} <audio-path>` for CLI transcription, \
             or start the server with `genie serve --model {}` and call `POST /v1/audio/transcriptions`.",
            model_dir.display(),
            model_dir.display(),
            model_dir.display()
        )),
        server::engine::ModelKind::Generation => Ok(()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CliTimestamps {
    None,
    Word,
    Segment,
}

#[derive(Debug)]
struct CliTranscribeOptions {
    model: ModelSource,
    audio_path: PathBuf,
    language: Option<String>,
    transcript_mode: engine::TranscriptMode,
    response_format: server::audio::AudioResponseFormat,
    timestamps: CliTimestamps,
    timestamp_resolution: engine::TimestampResolution,
    align_text: Option<String>,
}

fn parse_cli_response_format(raw: &str) -> Result<server::audio::AudioResponseFormat, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "json" => Ok(server::audio::AudioResponseFormat::Json),
        "text" => Ok(server::audio::AudioResponseFormat::Text),
        "verbose_json" => Ok(server::audio::AudioResponseFormat::VerboseJson),
        "srt" => Ok(server::audio::AudioResponseFormat::Srt),
        "vtt" => Ok(server::audio::AudioResponseFormat::Vtt),
        _ => Err(format!(
            "unsupported --response-format '{raw}'; expected one of: json, text, verbose_json, srt, vtt"
        )),
    }
}

fn parse_transcribe_cli(arguments: &[String]) -> Result<CliTranscribeOptions, String> {
    let mut model_sources = ExclusiveSource::default();
    let mut audio_path: Option<PathBuf> = None;
    let mut language_raw: Option<String> = None;
    let mut transcript_mode_raw: Option<String> = None;
    let mut response_format_explicit: Option<server::audio::AudioResponseFormat> = None;
    let mut timestamps = CliTimestamps::None;
    let mut saw_timestamps = false;
    let mut timestamp_resolution_raw: Option<String> = None;
    let mut align_text: Option<String> = None;

    let mut index = 0usize;
    while index < arguments.len() {
        let flag = arguments[index].as_str();
        let value = || {
            arguments
                .get(index + 1)
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag {
            "--model" => {
                model_sources.set_local(PathBuf::from(value()?), true);
                index += 2;
            }
            "--model-hf" => {
                model_sources.set_hf(value()?, true);
                index += 2;
            }
            "--language" => {
                language_raw = Some(value()?);
                index += 2;
            }
            "--transcript-mode" => {
                transcript_mode_raw = Some(value()?);
                index += 2;
            }
            "--response-format" => {
                response_format_explicit = Some(parse_cli_response_format(&value()?)?);
                index += 2;
            }
            "--timestamps" => {
                let raw = value()?;
                saw_timestamps = true;
                timestamps = match raw.trim().to_ascii_lowercase().as_str() {
                    "none" => CliTimestamps::None,
                    "word" => CliTimestamps::Word,
                    "segment" => CliTimestamps::Segment,
                    _ => {
                        return Err(format!(
                            "unsupported --timestamps '{raw}'; expected one of: none, word, segment"
                        ));
                    }
                };
                index += 2;
            }
            "--timestamp-resolution" => {
                timestamp_resolution_raw = Some(value()?);
                index += 2;
            }
            "--align" => {
                let text = value()?;
                if text.trim().is_empty() {
                    return Err("--align text must not be empty".to_string());
                }
                align_text = Some(text);
                index += 2;
            }
            other if !other.starts_with('-') => {
                if audio_path.is_some() {
                    return Err(format!(
                        "unexpected extra positional argument '{other}'\n\n{TRANSCRIBE_USAGE}"
                    ));
                }
                audio_path = Some(PathBuf::from(other));
                index += 1;
            }
            other => return Err(format!("unknown option '{other}'\n\n{TRANSCRIBE_USAGE}")),
        }
    }

    let model = model_sources
        .resolve("--model", "--model-hf", "GENIE_MODEL", "GENIE_MODEL_HF")?
        .ok_or_else(|| {
            format!(
                "either --model <directory> or --model-hf <owner/repo> is required\n\n{TRANSCRIBE_USAGE}"
            )
        })?;
    let audio_path =
        audio_path.ok_or_else(|| format!("<audio-path> is required\n\n{TRANSCRIBE_USAGE}"))?;

    let language =
        server::audio::parse_language(language_raw.as_deref()).map_err(|err| err.message)?;
    let server_mode = server::audio::parse_transcript_mode(transcript_mode_raw.as_deref())
        .map_err(|err| err.message)?;
    let transcript_mode = adapter::map_transcript_mode(server_mode);
    let server_res = server::audio::parse_timestamp_resolution(timestamp_resolution_raw.as_deref())
        .map_err(|err| err.message)?;
    let timestamp_resolution = adapter::map_timestamp_resolution(server_res);

    if align_text.is_some() {
        if response_format_explicit.is_some() {
            return Err(
                "--response-format cannot be combined with --align (alignment always outputs JSON)"
                    .to_string(),
            );
        }
        if saw_timestamps {
            return Err("--timestamps cannot be combined with --align".to_string());
        }
        if transcript_mode_raw.is_some() {
            return Err("--transcript-mode cannot be combined with --align".to_string());
        }
    }

    let response_format = match response_format_explicit {
        Some(fmt) => {
            if timestamps != CliTimestamps::None
                && fmt != server::audio::AudioResponseFormat::VerboseJson
            {
                return Err(
                    "--timestamps requires --response-format verbose_json (or omit --response-format)"
                        .to_string(),
                );
            }
            fmt
        }
        None => match timestamps {
            CliTimestamps::None => server::audio::AudioResponseFormat::Text,
            CliTimestamps::Word | CliTimestamps::Segment => {
                server::audio::AudioResponseFormat::VerboseJson
            }
        },
    };

    Ok(CliTranscribeOptions {
        model,
        audio_path,
        language,
        transcript_mode,
        response_format,
        timestamps,
        timestamp_resolution,
        align_text,
    })
}

fn transcribe_command(arguments: &[String]) -> Result<(), String> {
    if arguments.iter().any(|a| a == "--help" || a == "-h") {
        print!("{TRANSCRIBE_USAGE}");
        return Ok(());
    }
    let options = parse_transcribe_cli(arguments)?;
    let audio_bytes = std::fs::read(&options.audio_path).map_err(|err| {
        format!(
            "cannot read audio file '{}': {err}",
            options.audio_path.display()
        )
    })?;
    let filename = options
        .audio_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned());

    let (downloaded_model, _) = hub::download_hf_specs_blocking(options.model.hf_spec(), None)
        .map_err(|err| err.to_string())?;
    let model_dir = match (&options.model, downloaded_model) {
        (ModelSource::LocalDir(path), _) => path.clone(),
        (ModelSource::HfRepo(_), Some(path)) => path,
        (ModelSource::HfRepo(_), None) => unreachable!("HF model spec must resolve to a path"),
    };
    if tinyasr::is_tinyasr_directory(&model_dir) {
        let rendered = transcribe_tinyasr(&options, &model_dir, audio_bytes, filename)?;
        let mut stdout = std::io::stdout().lock();
        stdout
            .write_all(rendered.as_bytes())
            .map_err(|err| format!("failed to write stdout: {err}"))?;
        return Ok(());
    }
    if !cohere_asr_v2::is_cohere_asr_v2_directory(&model_dir) {
        return Err(format!(
            "'{}' is not a cohere_asr_v2 ASR model directory",
            model_dir.display()
        ));
    }

    let asr = engine::AsrEngine::open(
        &model_dir,
        engine::AsrEngineConfig {
            queue_capacity: 4,
            max_concurrency: 1,
            ..engine::AsrEngineConfig::default()
        },
    )
    .map_err(|err| err.to_string())?;
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));

    let rendered = if let Some(text) = options.align_text {
        let result = asr
            .align(
                engine::AsrAlignRequest {
                    audio: audio_bytes,
                    filename,
                    text,
                    language: options.language,
                    timestamp_resolution: options.timestamp_resolution,
                    dither: asr.default_dither(),
                },
                cancel,
            )
            .map_err(|err| err.to_string());
        asr.shutdown();
        let aligned = adapter::map_alignment_result(result?);
        format!("{}\n", server::audio::format_alignment_response(&aligned))
    } else {
        let (include_timestamps, include_segments, verbose_granularities) = match options.timestamps
        {
            CliTimestamps::Word => (
                true,
                false,
                vec![server::engine::TimestampGranularity::Word],
            ),
            CliTimestamps::Segment => (
                false,
                true,
                vec![server::engine::TimestampGranularity::Segment],
            ),
            CliTimestamps::None => match options.response_format {
                server::audio::AudioResponseFormat::VerboseJson => (
                    false,
                    true,
                    vec![server::engine::TimestampGranularity::Segment],
                ),
                server::audio::AudioResponseFormat::Srt
                | server::audio::AudioResponseFormat::Vtt => (false, true, Vec::new()),
                server::audio::AudioResponseFormat::Json
                | server::audio::AudioResponseFormat::Text => (false, false, Vec::new()),
            },
        };
        let result = asr
            .transcribe(
                engine::AsrTranscribeRequest {
                    audio: audio_bytes,
                    filename,
                    language: options.language,
                    transcript_mode: options.transcript_mode,
                    temperature: 0.0,
                    seed: 0,
                    include_timestamps,
                    include_segments,
                    timestamp_resolution: options.timestamp_resolution,
                    dither: asr.default_dither(),
                },
                cancel,
            )
            .map_err(|err| err.to_string());
        asr.shutdown();
        let response = adapter::map_transcription_result(result?);
        let body = server::audio::format_transcription_response(
            &response,
            options.response_format,
            &verbose_granularities,
        );
        if body.ends_with('\n') {
            body
        } else {
            format!("{body}\n")
        }
    };

    let mut stdout = std::io::stdout().lock();
    stdout
        .write_all(rendered.as_bytes())
        .map_err(|err| format!("failed to write stdout: {err}"))?;
    Ok(())
}

fn transcribe_tinyasr(
    options: &CliTranscribeOptions,
    model_dir: &Path,
    audio_bytes: Vec<u8>,
    filename: Option<String>,
) -> Result<String, String> {
    if options.align_text.is_some()
        || options.timestamps != CliTimestamps::None
        || options.transcript_mode != engine::TranscriptMode::Verbatim
    {
        return Err(
            "TinyASR currently supports only verbatim transcription without timestamps or alignment"
                .to_owned(),
        );
    }
    let config = tinyasr::TinyAsrConfig::from_dir(model_dir).map_err(|err| err.to_string())?;
    let tokenizer =
        tinyasr::TinyAsrTokenizer::from_dir(model_dir, &config).map_err(|err| err.to_string())?;
    let weights = tinyasr::TinyAsrWeights::open(model_dir).map_err(|err| err.to_string())?;
    let decoded = audio::decode_audio_owned_with_hint(
        audio_bytes,
        filename.as_deref(),
        &audio::DecodeOptions::default(),
    )
    .map_err(|err| err.to_string())?;
    let extractor = tinyasr::TinyAsrFeatureExtractor::new();
    let features = extractor
        .extract(&decoded.samples)
        .map_err(|err| err.to_string())?;
    let language = tiny_asr_language(&config, options.language.as_deref())?;
    let text = tinyasr::transcribe_pcm(
        &decoded.samples,
        &features,
        &extractor,
        &weights,
        &config,
        language,
        tokenizer.pieces(),
    )
    .map_err(|err| err.to_string())?;
    match options.response_format {
        server::audio::AudioResponseFormat::Text => Ok(format!("{text}\n")),
        server::audio::AudioResponseFormat::Json => {
            Ok(format!("{}\n", serde_json::json!({ "text": text })))
        }
        _ => Err("TinyASR currently supports only text and JSON responses".to_owned()),
    }
}

fn tiny_asr_language(
    config: &tinyasr::TinyAsrConfig,
    requested: Option<&str>,
) -> Result<usize, String> {
    let count = config.language_count().map_err(|err| err.to_string())?;
    if let Some(requested) = requested {
        for index in 0..count {
            if config
                .text_config
                .get(&format!("lang.{index}"))
                .map(String::as_str)
                == Some(requested)
            {
                return Ok(index);
            }
        }
        return Err(format!(
            "language '{requested}' is not available in this TinyASR pack"
        ));
    }
    for index in 0..count {
        if config
            .text_config
            .get(&format!("lang.{index}"))
            .map(String::as_str)
            == Some("en")
        {
            return Ok(index);
        }
    }
    Ok(0)
}

fn detect_model_output_format(directory: &Path) -> server::parsers::OutputFormat {
    adapter::detect_output_format(directory)
}

fn format_model_source_label(source: &ModelSource) -> String {
    match source {
        ModelSource::LocalDir(path) => path.display().to_string(),
        ModelSource::HfRepo(spec) => format!("hf:{spec}"),
    }
}

fn resolve_qwen4_gguf_primary_file(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return qwen4::is_qwen4_gguf_backbone_header(path).then(|| path.to_path_buf());
    }
    if let Ok(discovered) = blocks::gguf::discover_gguf_shards(path) {
        if let Some(first) = discovered.backbone_shards.first() {
            if qwen4::is_qwen4_gguf_backbone_header(first) {
                return Some(first.clone());
            }
        }
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|candidate| {
            is_gguf_file_path(candidate) && qwen4::is_qwen4_gguf_backbone_header(candidate)
        })
        .collect();
    entries.sort();
    entries.into_iter().next()
}

fn read_local_config_context_hint(directory: &Path) -> Option<usize> {
    if is_deepseek_v4_flash_model(directory) {
        let shards =
            deepseek_v4_flash::DeepSeekV4FlashWeights::open_shard_set(directory, &[]).ok()?;
        let cfg = deepseek_v4_flash::DeepSeekV4FlashConfig::from_shard_set(&shards).ok()?;
        if cfg.max_context_length > 0 {
            return Some(cfg.max_context_length.clamp(
                planner::PLANNER_CONTEXT_ALIGN,
                planner::DEFAULT_TARGET_CONTEXT,
            ));
        }
    }
    if is_qwen4_gguf_model(directory) {
        let primary = resolve_qwen4_gguf_primary_file(directory)?;
        let file = blocks::gguf::GgufFile::open(&primary).ok()?;
        let cfg = qwen4::Qwen4Config::from_gguf_file(&file).ok()?;
        if cfg.text.max_position_embeddings > 0 {
            return Some(cfg.text.max_position_embeddings.clamp(
                planner::PLANNER_CONTEXT_ALIGN,
                planner::DEFAULT_TARGET_CONTEXT,
            ));
        }
    }
    if is_hy4_flash_gguf_model(directory) {
        let shards = planner::open_local_gguf_shard_set(directory, &[]).ok()?;
        let cfg = hy4_flash::Hy4Config::from_gguf(&shards).ok()?;
        if cfg.text.max_position_embeddings > 0 {
            return Some(cfg.text.max_position_embeddings.clamp(
                planner::PLANNER_CONTEXT_ALIGN,
                planner::DEFAULT_TARGET_CONTEXT,
            ));
        }
    }
    if mistral_large5::is_mistral_large5_gguf_path(directory) {
        let shards = planner::open_local_gguf_shard_set(directory, &[]).ok()?;
        let cfg = mistral_large5::MistralLarge5Config::from_gguf_shard_set(&shards).ok()?;
        if cfg.text_config.max_position_embeddings > 0 {
            return Some(cfg.text_config.max_position_embeddings.clamp(
                planner::PLANNER_CONTEXT_ALIGN,
                planner::DEFAULT_TARGET_CONTEXT,
            ));
        }
    }
    if muse_glimmer::is_muse_glimmer_gguf_path(directory) {
        let shards = planner::open_local_gguf_shard_set(directory, &[]).ok()?;
        let cfg = muse_glimmer::MuseGlimmerConfig::from_gguf_shard_set(&shards).ok()?;
        if cfg.text_config.max_position_embeddings > 0 {
            return Some(cfg.text_config.max_position_embeddings.clamp(
                planner::PLANNER_CONTEXT_ALIGN,
                planner::DEFAULT_TARGET_CONTEXT,
            ));
        }
    }
    let raw = std::fs::read_to_string(directory.join("config.json")).ok()?;
    let value: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let max_pos = value
        .get("max_position_embeddings")
        .and_then(serde_json::Value::as_u64)
        .or_else(|| {
            value
                .get("text_config")
                .and_then(|tc| {
                    tc.get("max_position_embeddings")
                        .or_else(|| tc.get("model_max_length"))
                })
                .and_then(serde_json::Value::as_u64)
        })
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)?;
    Some(max_pos.clamp(
        planner::PLANNER_CONTEXT_ALIGN,
        planner::DEFAULT_TARGET_CONTEXT,
    ))
}

type HfSnapshotCacheKey = (String, Option<String>, Option<String>, Option<String>, bool);

/// Production [`registry::ModelLoader`] backed by Hugging Face downloads and
/// Metal [`adapter::ResidentEngine`].
#[derive(Default)]
struct RealModelLoader {
    /// Cached resolved local HF models keyed by
    /// `(repo_id, variant, subdir, revision, want_bundled_drafter)`. Verified as
    /// a non-empty directory (SafeTensors) or intact GGUF shard set on disk
    /// before reuse so repeated wakes skip redundant `hf-hub` checks while
    /// deleted caches automatically re-resolve, concurrent multi-variant GGUF
    /// attaches never collide, and `--no-speculative` attaches never shadow a
    /// later speculative attach that needs the bundled drafter.
    resolved_hf_snapshots:
        std::sync::Mutex<std::collections::HashMap<HfSnapshotCacheKey, hub::ResolvedHfModel>>,
}

impl RealModelLoader {
    fn hf_cache_key(spec: &hub::HfRepoSpec, want_bundled_drafter: bool) -> HfSnapshotCacheKey {
        (
            spec.repo_id().to_string(),
            spec.variant().map(|v| v.to_ascii_lowercase()),
            spec.subdir().map(str::to_string),
            spec.revision().map(str::to_string),
            want_bundled_drafter,
        )
    }

    fn lookup_cached_snapshot(
        &self,
        spec: &hub::HfRepoSpec,
        want_bundled_drafter: bool,
    ) -> Option<hub::ResolvedHfModel> {
        let key = Self::hf_cache_key(spec, want_bundled_drafter);
        let mut cache = self
            .resolved_hf_snapshots
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let cached = cache.get(&key)?.clone();
        let primary_valid = if cached.primary_path.is_dir() {
            std::fs::read_dir(&cached.primary_path)
                .ok()
                .and_then(|mut entries| entries.next())
                .is_some()
        } else {
            cached.primary_path.is_file()
        };
        let aux_valid = cached.ple_path.as_deref().is_none_or(Path::is_file)
            && cached.mmproj_path.as_deref().is_none_or(Path::is_file)
            && cached.drafter_path.as_deref().is_none_or(Path::is_file);
        let shards_valid = if primary_valid && aux_valid && is_gguf_file_path(&cached.primary_path)
        {
            let aux_slice: Vec<PathBuf> = cached.ple_path.iter().cloned().collect();
            blocks::gguf::discover_gguf_shards_with_auxiliary(&cached.primary_path, &aux_slice)
                .is_ok()
        } else {
            true
        };
        if primary_valid && aux_valid && shards_valid {
            Some(cached)
        } else {
            cache.remove(&key);
            None
        }
    }

    fn remember_snapshot(
        &self,
        spec: &hub::HfRepoSpec,
        want_bundled_drafter: bool,
        resolved: &hub::ResolvedHfModel,
    ) {
        let key = Self::hf_cache_key(spec, want_bundled_drafter);
        let mut cache = self
            .resolved_hf_snapshots
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cache.insert(key, resolved.clone());
    }
}

struct ServePlanInputs<'a> {
    dir: &'a Path,
    extra_gguf_shards: &'a [PathBuf],
    profile: &'a planner::ModelProfile,
    context: Option<usize>,
    kv_format: Option<engine::KvFormat>,
    activation_format: Option<engine::ActivationFormat>,
    cached_state_format: Option<engine::CachedStateFormat>,
    concurrency: Option<usize>,
    prefix_cache_enabled: bool,
    cold_dir: Option<&'a Path>,
    speculative_disabled: bool,
    external_drafter_bytes: u64,
    lookup_window_tokens: usize,
    expert_residency: blocks::ExpertResidencyPolicy,
    evictable_bytes: planner::EvictableBytes,
}

fn plan_runtime_for_serve_dir(
    inputs: &ServePlanInputs<'_>,
) -> (planner::HostProfile, planner::RuntimePlan) {
    let host = planner::HostProfile::probe_current();
    let mut constraints = planner::PlannerConstraints {
        context: inputs.context,
        kv_format: inputs.kv_format,
        activation_format: inputs.activation_format,
        cached_state_format: inputs.cached_state_format,
        concurrency: inputs.concurrency,
        prefix_cache_enabled: inputs.prefix_cache_enabled,
        speculative_disabled: inputs.speculative_disabled,
        external_drafter_bytes: inputs.external_drafter_bytes,
        lookup_window_tokens: inputs.lookup_window_tokens,
        expert_residency: inputs.expert_residency,
        mode: planner::PlannerMode::Serve,
        hotset_profile: None,
        hotset_knee_bandwidths: None,
        live_genie_ceiling_bytes: None,
    };
    constraints.live_genie_ceiling_bytes = host.live_genie_ceiling_bytes_with_held(
        inputs.evictable_bytes,
        host.should_reserve_streaming_ubc(inputs.profile, &constraints, inputs.evictable_bytes),
    );
    constraints.apply_local_expert_hotset(
        &host,
        inputs.dir,
        inputs.extra_gguf_shards,
        inputs.profile,
        inputs.cold_dir,
    );
    let plan = planner::plan_runtime(&host, inputs.profile, &constraints);
    (host, plan)
}

fn sampling_f32_to_json_number(value: f32) -> Option<serde_json::Number> {
    if !value.is_finite() {
        return None;
    }
    let normalized = if value == 0.0 { 0.0 } else { value };
    serde_json::from_str::<serde_json::Number>(&format!("{normalized}")).ok()
}

fn read_generation_config_sampling_numbers(
    model_path: &Path,
) -> (Option<serde_json::Number>, Option<serde_json::Number>) {
    let dir = if model_path.is_dir() {
        model_path
    } else if let Some(parent) = model_path.parent() {
        parent
    } else {
        return (None, None);
    };
    let path = dir.join("generation_config.json");
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return (None, None);
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return (None, None);
    };
    let temperature = value
        .get("temperature")
        .and_then(serde_json::Value::as_number)
        .filter(|n| n.as_f64().is_some_and(|v| v.is_finite() && v >= 0.0))
        .cloned();
    let top_p = value
        .get("top_p")
        .and_then(serde_json::Value::as_number)
        .filter(|n| {
            n.as_f64()
                .is_some_and(|v| v.is_finite() && v > 0.0 && v <= 1.0)
        })
        .cloned();
    (temperature, top_p)
}

fn resolve_model_agent_metadata(
    model_path: Option<&Path>,
    profile: Option<&planner::ModelProfile>,
    kind_verified: bool,
    overrides: &engine::SamplingOverrides,
    ignore_model_generation_config: bool,
) -> server::control::ModelAgentMetadata {
    let (cfg_temp, cfg_top_p) = if ignore_model_generation_config {
        (None, None)
    } else {
        model_path
            .map(read_generation_config_sampling_numbers)
            .unwrap_or((None, None))
    };
    let default_temperature = overrides
        .temperature
        .and_then(sampling_f32_to_json_number)
        .or(cfg_temp);
    let default_top_p = overrides
        .top_p
        .and_then(sampling_f32_to_json_number)
        .or(cfg_top_p);
    server::control::ModelAgentMetadata {
        supports_vision: profile.is_some_and(|p| p.supports_vision),
        supports_video: profile.is_some_and(|p| p.supports_video),
        kind_verified,
        default_temperature,
        default_top_p,
    }
}

impl registry::ModelLoader for RealModelLoader {
    fn validate(
        &self,
        served_model_name: &str,
        arguments: &[String],
    ) -> Result<registry::ValidatedModelSpec, String> {
        self.validate_with_evictable_bytes(served_model_name, arguments, 0)
    }

    fn validate_with_evictable_bytes(
        &self,
        _served_model_name: &str,
        arguments: &[String],
        evictable_uma_bytes: u64,
    ) -> Result<registry::ValidatedModelSpec, String> {
        let options = parse_serve_with_env(arguments, isolated_model_env_lookup)?;
        validate_model_serve_options(&options, &env_lookup, true)?;
        let model = options.model.as_ref().expect("validated model exists");

        let plan_for_local_dir = |dir: &Path,
                                  extra_gguf_shards: &[PathBuf],
                                  mmproj_path: Option<&Path>|
         -> Option<(usize, usize, planner::ModelProfile)> {
            let profile = planner::ModelProfile::from_local_path_with_gguf_options(
                dir,
                planner::GgufAuxOptions {
                    extra_gguf_shards,
                    mmproj_path,
                    disable_vision: options.disable_vision,
                    skip_bundled_drafter: options.speculative.disabled
                        || options.speculative.drafter.is_some()
                        || options.speculative.drafter_hf.is_some(),
                },
            )
            .ok()?;
            let resolved_drafter = options.speculative.resolve_drafter(dir);
            let external_drafter_bytes = match resolved_drafter.as_ref() {
                Some((path, false)) => planner::estimate_local_drafter_bytes(
                    path,
                    options
                        .context
                        .unwrap_or_else(|| profile.default_target_context()),
                ),
                _ => 0,
            };
            let lookup_window_tokens = options
                .speculative
                .effective_lookup_window(resolved_drafter.is_some());
            let expert_residency = resolve_expert_residency_policy(
                options.disable_expert_streaming,
                env_lookup(EXPERT_CACHE_BYTES_ENV).as_deref(),
            )
            .unwrap_or(inkling2::ExpertResidencyPolicy::Auto);
            // Sleeping registration (`genie attach` without `--preload`) does not keep
            // other evictable models wired alongside it; credit only the bounded
            // intersection of live process footprint and tracked evictable models so
            // attach order never shrinks planned `default_context` and persistent daemon
            // heap is never over-credited.
            let evictable_bytes = planner::EvictableBytes::bounded(
                metal::os::process_phys_footprint_bytes().unwrap_or(0),
                evictable_uma_bytes,
            );
            let (_host, plan) = plan_runtime_for_serve_dir(&ServePlanInputs {
                dir,
                extra_gguf_shards,
                profile: &profile,
                context: options.context,
                kv_format: options.kv_format_explicit.then_some(options.kv_format),
                activation_format: options
                    .activation_format_explicit
                    .then_some(options.activation_format),
                cached_state_format: options
                    .cached_state_format_explicit
                    .then_some(options.cached_state_format),
                concurrency: options.concurrency_explicit.then_some(options.concurrency),
                prefix_cache_enabled: !options.prefix_cache.disabled,
                cold_dir: options.prefix_cache.effective_cold_dir(),
                speculative_disabled: options.speculative.disabled,
                external_drafter_bytes,
                lookup_window_tokens,
                expert_residency,
                evictable_bytes,
            });
            Some((plan.context, plan.concurrency, profile))
        };

        let (kind, output_format, default_context, max_concurrency, agent_metadata) = match model {
            ModelSource::LocalDir(dir) => {
                let kind = detect_model_kind(dir)?;
                let planned = plan_for_local_dir(
                    dir,
                    &options.extra_gguf_shards,
                    options.mmproj_path.as_deref(),
                );
                let agent_metadata = resolve_model_agent_metadata(
                    Some(dir),
                    planned.as_ref().map(|(_, _, p)| p),
                    true,
                    &options.overrides,
                    options.ignore_model_generation_config,
                );
                (
                    Some(kind),
                    detect_model_output_format(dir),
                    options
                        .context
                        .or_else(|| planned.as_ref().map(|(ctx, _, _)| *ctx))
                        .or_else(|| read_local_config_context_hint(dir))
                        .or(Some(planner::DEFAULT_TARGET_CONTEXT)),
                    if options.concurrency_explicit {
                        options.concurrency
                    } else {
                        planned.as_ref().map_or(options.concurrency, |(_, c, _)| *c)
                    },
                    agent_metadata,
                )
            }
            ModelSource::HfRepo(spec) => {
                if let Some(resolved) = hub::resolve_cached_hf_model(spec) {
                    let (merged_shards, merged_mmproj) = planner::merge_resolved_hf_aux(
                        &resolved,
                        &options.extra_gguf_shards,
                        options.mmproj_path.as_deref(),
                        options.disable_vision,
                    );
                    let cached_path = &resolved.primary_path;
                    let kind = detect_model_kind(cached_path)?;
                    let planned =
                        plan_for_local_dir(cached_path, &merged_shards, merged_mmproj.as_deref());
                    let agent_metadata = resolve_model_agent_metadata(
                        Some(cached_path),
                        planned.as_ref().map(|(_, _, p)| p),
                        true,
                        &options.overrides,
                        options.ignore_model_generation_config,
                    );
                    (
                        Some(kind),
                        detect_model_output_format(cached_path),
                        options
                            .context
                            .or_else(|| planned.as_ref().map(|(ctx, _, _)| *ctx))
                            .or_else(|| read_local_config_context_hint(cached_path))
                            .or(Some(planner::DEFAULT_TARGET_CONTEXT)),
                        if options.concurrency_explicit {
                            options.concurrency
                        } else {
                            planned.as_ref().map_or(options.concurrency, |(_, c, _)| *c)
                        },
                        agent_metadata,
                    )
                } else {
                    let agent_metadata = resolve_model_agent_metadata(
                        None,
                        None,
                        false,
                        &options.overrides,
                        options.ignore_model_generation_config,
                    );
                    (
                        None,
                        server::parsers::OutputFormat::QwenXml,
                        options.context.or(Some(planner::DEFAULT_TARGET_CONTEXT)),
                        options.concurrency,
                        agent_metadata,
                    )
                }
            }
        };
        Ok(registry::ValidatedModelSpec {
            source_label: format_model_source_label(model),
            kind,
            default_context,
            max_concurrency,
            max_images: options.max_images,
            output_format,
            idle_timeout_override: options.idle_timeout_override,
            agent_metadata,
        })
    }

    fn prepare(
        &self,
        served_model_name: &str,
        arguments: &[String],
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<registry::PreparedModel, String> {
        self.prepare_with_progress(served_model_name, arguments, cancel, None)
    }

    fn prepare_with_progress(
        &self,
        served_model_name: &str,
        arguments: &[String],
        cancel: &std::sync::atomic::AtomicBool,
        on_progress: Option<server::control::AttachProgressCallback>,
    ) -> Result<registry::PreparedModel, String> {
        self.prepare_with_progress_and_evictable_bytes(
            served_model_name,
            arguments,
            cancel,
            on_progress,
            0,
        )
    }

    fn prepare_with_progress_and_evictable_bytes(
        &self,
        served_model_name: &str,
        arguments: &[String],
        cancel: &std::sync::atomic::AtomicBool,
        on_progress: Option<server::control::AttachProgressCallback>,
        evictable_uma_bytes: u64,
    ) -> Result<registry::PreparedModel, String> {
        let mut options = parse_serve_with_env(arguments, isolated_model_env_lookup)?;
        let Some(model_source) = options.model.clone() else {
            return Err("either --model or --model-hf is required".to_string());
        };
        options.speculative.validate_before_download(false)?;
        let expert_residency = resolve_expert_residency_policy(
            options.disable_expert_streaming,
            env_lookup(EXPERT_CACHE_BYTES_ENV).as_deref(),
        )?;

        let skip_bundled_drafter = options.speculative.disabled
            || options.speculative.drafter.is_some()
            || options.speculative.drafter_hf.is_some();
        let want_bundled_drafter = !skip_bundled_drafter;

        let cached_model_dir = model_source
            .hf_spec()
            .and_then(|spec| self.lookup_cached_snapshot(spec, want_bundled_drafter));
        let cached_drafter_dir = options
            .speculative
            .drafter_hf
            .as_ref()
            .and_then(|spec| self.lookup_cached_snapshot(spec, false));

        if cached_model_dir.is_some() {
            if let (Some(spec), Some(cb)) = (model_source.hf_spec(), on_progress.as_ref()) {
                cb(server::control::AttachProgressUpdate {
                    line: format!("using cached Hugging Face snapshot for {spec}"),
                    in_place: false,
                });
            }
        }

        let model_to_fetch = if cached_model_dir.is_some() {
            None
        } else {
            model_source.hf_spec()
        };
        let drafter_to_fetch = if cached_drafter_dir.is_some() {
            None
        } else {
            options.speculative.drafter_hf.as_ref()
        };

        let (downloaded_model, downloaded_drafter) =
            if model_to_fetch.is_some() || drafter_to_fetch.is_some() {
                let download_options = hub::HfDownloadOptions {
                    log_model: Some(served_model_name.to_string()),
                    on_progress: on_progress.as_ref().map(|cb| {
                        let cb = Arc::clone(cb);
                        let forward: hub::DownloadProgressCallback =
                            Arc::new(move |line: &str, in_place: bool| {
                                cb(server::control::AttachProgressUpdate {
                                    line: line.to_string(),
                                    in_place,
                                });
                            });
                        forward
                    }),
                    skip_bundled_drafter,
                };
                hub::download_hf_model_specs_cancelable_with_options(
                    model_to_fetch,
                    drafter_to_fetch,
                    cancel,
                    &download_options,
                )
                .map_err(|err| err.to_string())?
            } else {
                (None, None)
            };
        if let (Some(spec), Some(ref resolved)) = (model_to_fetch, &downloaded_model) {
            self.remember_snapshot(spec, want_bundled_drafter, resolved);
        }
        if let (Some(spec), Some(ref resolved)) = (drafter_to_fetch, &downloaded_drafter) {
            self.remember_snapshot(spec, false, resolved);
        }

        let resolved_hf_model = cached_model_dir.or(downloaded_model);
        let resolved_hf_drafter = cached_drafter_dir.or(downloaded_drafter);

        let model_dir = match (&model_source, resolved_hf_model) {
            (ModelSource::LocalDir(path), _) => path.clone(),
            (ModelSource::HfRepo(_), Some(resolved)) => {
                let (merged_shards, merged_mmproj) = planner::merge_resolved_hf_aux(
                    &resolved,
                    &options.extra_gguf_shards,
                    options.mmproj_path.as_deref(),
                    options.disable_vision,
                );
                options.extra_gguf_shards = merged_shards;
                options.mmproj_path = merged_mmproj;
                options.speculative.hf_bundled_drafter = planner::merge_resolved_hf_drafter(
                    &resolved,
                    options.speculative.drafter.as_deref(),
                    options.speculative.drafter_hf.as_ref(),
                    options.speculative.disabled,
                );
                resolved.primary_path
            }
            (ModelSource::HfRepo(_), None) => unreachable!("HF model spec must resolve to a path"),
        };
        validate_local_model_path_and_shards(&model_dir, &options.extra_gguf_shards)?;
        validate_mmproj_for_local_model(
            &model_dir,
            &options.extra_gguf_shards,
            options.mmproj_path.as_deref(),
        )?;
        reject_speculative_hf_for_gguf_model(&model_dir, options.speculative.drafter_hf.as_ref())?;
        if let Some(drafter) = resolved_hf_drafter {
            options.speculative.drafter = Some(drafter.primary_path);
            options.speculative.drafter_hf = None;
        }

        let resolved_drafter = options.speculative.resolve_drafter(&model_dir);
        let profile = planner::ModelProfile::from_local_path_with_gguf_options(
            &model_dir,
            planner::GgufAuxOptions {
                extra_gguf_shards: &options.extra_gguf_shards,
                mmproj_path: options.mmproj_path.as_deref(),
                disable_vision: options.disable_vision,
                skip_bundled_drafter,
            },
        )?;
        let external_drafter_bytes = match resolved_drafter.as_ref() {
            Some((path, false)) => planner::estimate_local_drafter_bytes(
                path,
                options
                    .context
                    .unwrap_or_else(|| profile.default_target_context()),
            ),
            _ => 0,
        };
        let lookup_window_tokens = options
            .speculative
            .effective_lookup_window(resolved_drafter.is_some());
        let speculative_disabled = options.speculative.disabled;
        let prefix_cache_enabled = !options.prefix_cache.disabled;
        // Pre-eviction planning for `ModelManager::reserve_loading_slot`: credit only
        // the bounded intersection of live process footprint and tracked evictable
        // models so an evictable resident model does not shrink our estimated target
        // context or UMA requirement before eviction runs, while persistent daemon heap
        // is never over-credited.
        let pre_evict_bytes = planner::EvictableBytes::bounded(
            metal::os::process_phys_footprint_bytes().unwrap_or(0),
            evictable_uma_bytes,
        );
        let (_pre_host, pre_plan) = plan_runtime_for_serve_dir(&ServePlanInputs {
            dir: &model_dir,
            extra_gguf_shards: &options.extra_gguf_shards,
            profile: &profile,
            context: options.context,
            kv_format: options.kv_format_explicit.then_some(options.kv_format),
            activation_format: options
                .activation_format_explicit
                .then_some(options.activation_format),
            cached_state_format: options
                .cached_state_format_explicit
                .then_some(options.cached_state_format),
            concurrency: options.concurrency_explicit.then_some(options.concurrency),
            prefix_cache_enabled,
            cold_dir: options.prefix_cache.effective_cold_dir(),
            speculative_disabled,
            external_drafter_bytes,
            lookup_window_tokens,
            expert_residency,
            evictable_bytes: pre_evict_bytes,
        });
        let pre_context = pre_plan.context;
        let pre_estimated_uma_bytes = pre_plan.estimated_peak_uma_bytes;
        let kind = detect_model_kind(&model_dir)?;
        let output_format = detect_model_output_format(&model_dir);
        let pre_max_concurrency = if options.concurrency_explicit {
            options.concurrency
        } else {
            pre_plan.concurrency
        };
        let max_images = options.max_images;

        let disable_speculative = speculative_disabled
            || matches!(
                kind,
                server::engine::ModelKind::Decision | server::engine::ModelKind::Transcription
            );
        let cold_dir_optional = options.prefix_cache.uses_default_cold_dir();
        let speculative_max_proposals = options.speculative.max_proposals;
        let speculative_lookup_window = if options.speculative.disable_lookup {
            Some(0)
        } else {
            options.speculative.lookup_window
        };
        // Validate speculative drafter path before Step 4 evicts any live victim.
        let speculative_config = if matches!(
            kind,
            server::engine::ModelKind::Decision | server::engine::ModelKind::Transcription
        ) {
            None
        } else {
            options.speculative.into_config_for_model(&model_dir)?
        };
        let explicit_context = options.context;
        let explicit_kv_format = options.kv_format_explicit.then_some(options.kv_format);
        let explicit_activation_format = options
            .activation_format_explicit
            .then_some(options.activation_format);
        let explicit_cached_state_format = options
            .cached_state_format_explicit
            .then_some(options.cached_state_format);
        let explicit_concurrency = options.concurrency_explicit.then_some(options.concurrency);
        let prefix_cache_flags = options.prefix_cache;
        let ignore_model_generation_config = options.ignore_model_generation_config;
        let overrides = options.overrides;
        let disable_ane_accelerate = options.disable_ane_accelerate;
        let kv_pool_bytes = options.kv_pool_bytes;
        let gpu_keepalive = options.gpu_keepalive;
        let extra_gguf_shards = options.extra_gguf_shards;
        let mmproj_path = options.mmproj_path;
        let disable_vision = options.disable_vision;
        let disable_async_schedule = options.disable_async_schedule;
        let mask_eos_on_ignore_eos = options.mask_eos_on_ignore_eos;
        let agent_metadata = resolve_model_agent_metadata(
            Some(&model_dir),
            Some(&profile),
            true,
            &overrides,
            ignore_model_generation_config,
        );

        Ok(registry::PreparedModel {
            kind,
            estimated_uma_bytes: pre_estimated_uma_bytes,
            context: pre_context,
            max_concurrency: pre_max_concurrency,
            max_images,
            output_format,
            agent_metadata: agent_metadata.clone(),
            opener: Box::new(move || {
                // Re-plan after `ModelManager::reserve_loading_slot` finishes victim eviction.
                // Every evicted victim's Metal buffers have already been shut down and unwired,
                // while any remaining co-resident models and persistent daemon heap stay resident,
                // so pass `EvictableBytes::ZERO` to plan strictly against real post-eviction host
                // headroom.
                let (host, plan) = plan_runtime_for_serve_dir(&ServePlanInputs {
                    dir: &model_dir,
                    extra_gguf_shards: &extra_gguf_shards,
                    profile: &profile,
                    context: explicit_context,
                    kv_format: explicit_kv_format,
                    activation_format: explicit_activation_format,
                    cached_state_format: explicit_cached_state_format,
                    concurrency: explicit_concurrency,
                    prefix_cache_enabled,
                    cold_dir: prefix_cache_flags.effective_cold_dir(),
                    speculative_disabled,
                    external_drafter_bytes,
                    lookup_window_tokens,
                    expert_residency,
                    evictable_bytes: planner::EvictableBytes::ZERO,
                });
                let kv_format = explicit_kv_format.unwrap_or(plan.kv_format);
                let activation_format =
                    explicit_activation_format.unwrap_or(plan.activation_format);
                let cached_state_format =
                    explicit_cached_state_format.unwrap_or(plan.cached_state_format);
                let max_concurrency = explicit_concurrency.unwrap_or(plan.concurrency);
                metal::log_info!(
                    metal::log::LogDomain::Engine,
                    "runtime plan: context={} kv={} act={} state={} concurrency={} peak_uma={:.2}G safe_budget={:.2}G os_headroom={:.2}G",
                    plan.context,
                    plan.kv_format,
                    plan.activation_format,
                    plan.cached_state_format,
                    plan.concurrency,
                    plan.estimated_peak_uma_bytes as f64 / GIB as f64,
                    host.safe_budget_bytes() as f64 / GIB as f64,
                    plan.remaining_system_uma_bytes as f64 / GIB as f64,
                );
                if let Some(warning) = &plan.warning {
                    metal::log_warn!(metal::log::LogDomain::Engine, "{warning}");
                }
                let context = plan.context;
                let recommended_prefix_budget = Some(plan.prefix_cache_budget_bytes);
                let estimated_uma_bytes = plan.estimated_peak_uma_bytes;
                let auto_expert_pool_cap_bytes = plan.auto_expert_pool_cap_bytes;

                let prefix_cache_config = if kind == server::engine::ModelKind::Transcription {
                    None
                } else {
                    prefix_cache_flags.into_config_for_concurrency(
                        context,
                        recommended_prefix_budget,
                        max_concurrency,
                    )?
                };
                let engine_config = engine::EngineConfig {
                    context,
                    queue_capacity: serve_queue_capacity(max_concurrency),
                    max_concurrency,
                    ignore_model_generation_config,
                    overrides,
                    prefix_cache: prefix_cache_config,
                    speculative: speculative_config,
                    disable_ane_accelerate,
                    kv_format,
                    activation_format,
                    kv_pool_bytes,
                    gpu_keepalive,
                    max_images,
                    extra_gguf_shards,
                    mmproj_path,
                    disable_vision,
                };
                let open_options = engine::EngineOpenOptions::default()
                    .with_cached_state_format(cached_state_format)
                    .with_disable_speculative(disable_speculative)
                    .with_expert_residency(expert_residency)
                    .with_auto_expert_pool_cap_bytes(auto_expert_pool_cap_bytes)
                    .with_cold_dir_optional(cold_dir_optional)
                    .with_disable_async_schedule(disable_async_schedule)
                    .with_mask_eos_on_ignore_eos(mask_eos_on_ignore_eos)
                    .with_speculative_max_proposals(speculative_max_proposals)
                    .with_speculative_lookup_window(speculative_lookup_window);

                match kind {
                    server::engine::ModelKind::Decision => {
                        let resident = adapter::ResidentDecisionEngine::open_with_options(
                            &model_dir,
                            engine_config,
                            open_options,
                        )?;
                        let actual_uma_bytes =
                            resident.planned_uma_bytes().unwrap_or(estimated_uma_bytes);
                        let resident = Arc::new(resident);
                        let shutdown_handle = Arc::clone(&resident);
                        Ok(registry::LoadedModelHandle {
                            runtime: server::engine::ModelRuntime::Decision(resident),
                            shutdown: Box::new(move || shutdown_handle.shutdown()),
                            context,
                            max_concurrency,
                            max_images,
                            output_format,
                            estimated_uma_bytes: actual_uma_bytes,
                            agent_metadata,
                        })
                    }
                    server::engine::ModelKind::Transcription => {
                        let asr_config = engine::AsrEngineConfig {
                            queue_capacity: serve_queue_capacity(max_concurrency),
                            max_concurrency,
                            ..engine::AsrEngineConfig::default()
                        };
                        let resident = adapter::ResidentAudioEngine::open(&model_dir, asr_config)?;
                        let resident = Arc::new(resident);
                        let shutdown_handle = Arc::clone(&resident);
                        Ok(registry::LoadedModelHandle {
                            runtime: server::engine::ModelRuntime::Transcription(resident),
                            shutdown: Box::new(move || shutdown_handle.shutdown()),
                            context,
                            max_concurrency,
                            max_images,
                            output_format,
                            estimated_uma_bytes,
                            agent_metadata,
                        })
                    }
                    server::engine::ModelKind::Generation => {
                        let resident = adapter::ResidentEngine::open_with_options(
                            &model_dir,
                            engine_config,
                            engine::DecodeMlp::default(),
                            open_options,
                        )?;
                        let actual_uma_bytes =
                            resident.planned_uma_bytes().unwrap_or(estimated_uma_bytes);
                        let resident = Arc::new(resident);
                        let shutdown_handle = Arc::clone(&resident);
                        Ok(registry::LoadedModelHandle {
                            runtime: server::engine::ModelRuntime::Generation(resident),
                            shutdown: Box::new(move || shutdown_handle.shutdown()),
                            context,
                            max_concurrency,
                            max_images,
                            output_format,
                            estimated_uma_bytes: actual_uma_bytes,
                            agent_metadata,
                        })
                    }
                }
            }),
        })
    }
}

fn host_uma_budget_bytes() -> (Option<u64>, Option<u64>) {
    let host = planner::HostProfile::probe_current();
    let total = (host.total_uma_bytes > 0).then_some(host.total_uma_bytes);
    let safe_budget = host.safe_budget_bytes();
    let budget = (safe_budget > 0).then_some(safe_budget);
    (total, budget)
}

async fn serve_async(options: ServeOptions, startup_model_args: Vec<String>) -> Result<(), String> {
    oslog::apply_process_log_level(options.log_level);
    let (uma_total_bytes, uma_budget_bytes) = host_uma_budget_bytes();
    let endpoint = format!("http://{}:{}", options.host, options.port);
    let manager = registry::ModelManager::new(
        Arc::new(RealModelLoader::default()),
        registry::ModelManagerConfig {
            endpoint: endpoint.clone(),
            registry_path: Some(options.registry_path.clone()),
            uma_total_bytes,
            uma_budget_bytes,
            max_loaded_models: options.max_loaded_models,
            default_idle_timeout: options.idle_timeout,
            max_epoch_duration: registry::DEFAULT_MAX_EPOCH_WINDOW,
            idle_switch_grace: registry::DEFAULT_IDLE_SWITCH_GRACE,
        },
    )?;
    let shared_manager = Arc::new(registry::SharedModelManager(Arc::clone(&manager)));

    // Bind the local UDS control socket up front so another running Genie instance
    // fails fast before any heavy weight download or Metal load runs.
    let bound_control = server::control::bind_control_socket(
        &options.control_socket,
        Arc::clone(&shared_manager) as Arc<dyn server::control::ControlHandler>,
    )?;

    // Backward-compatible single-model boot: if `--model` or `--model-hf` was
    // supplied on the CLI/env, attach (replacing any prior entry of the same name)
    // and preload it immediately so startup behavior is unchanged.
    if options.model.is_some() {
        let model_id = options.served_model_name.clone();
        let mgr_preload = Arc::clone(&manager);
        let attach_result = tokio::task::spawn_blocking(move || {
            mgr_preload.attach_model(server::control::AttachRequest {
                served_model_name: model_id,
                arguments: startup_model_args,
                preload: true,
                replace: true,
            })
        })
        .await
        .map_err(|err| format!("startup model preload task failed: {err}"))?;
        if let Err(err) = attach_result {
            let _ = std::fs::remove_file(bound_control.path());
            return Err(err.message);
        }
    }

    let token = CancellationToken::new();
    let shutdown_token = token.clone();
    tokio::spawn(async move {
        let terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate());
        let mut terminate = match terminate {
            Ok(signal) => signal,
            Err(error) => {
                metal::log_error!(
                    metal::log::LogDomain::Server,
                    "cannot watch SIGTERM: {error}"
                );
                shutdown_token.cancel();
                return;
            }
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {},
            _ = terminate.recv() => {},
        }
        shutdown_token.cancel();
    });

    let control_token = token.clone();
    let control_task = tokio::spawn(async move {
        server::control::serve_control_socket(bound_control, control_token).await;
    });

    let reaper_manager = Arc::clone(&manager);
    let reaper_token = token.clone();
    let reaper_task = tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(5));
        interval.tick().await;
        loop {
            tokio::select! {
                _ = reaper_token.cancelled() => break,
                _ = interval.tick() => {
                    let mgr = Arc::clone(&reaper_manager);
                    let _ = tokio::task::spawn_blocking(move || {
                        mgr.reap_idle_models(std::time::Instant::now());
                    })
                    .await;
                }
            }
        }
    });

    let status = server::control::ControlHandler::status(shared_manager.as_ref());
    let loaded_count = status.models.iter().filter(|m| m.state == "loaded").count();
    metal::log_info!(
        metal::log::LogDomain::Server,
        "listening on {}:{} ({} attached, {} loaded, control={}, log_level={})",
        options.host,
        options.port,
        status.models.len(),
        loaded_count,
        options.control_socket.display(),
        options.log_level.as_str()
    );

    let shutdown_manager = Arc::clone(&manager);
    let serve_result = finish_serve_and_shutdown(
        server::serve::serve_router(
            shared_manager as Arc<dyn server::engine::ModelRouter>,
            &server::serve::RouterServeConfig {
                host: options.host,
                port: options.port,
                max_body_bytes: server::Limits::default().max_body_bytes,
                max_audio_body_bytes: options.max_audio_bytes,
                block_private_image_urls: options.block_private_image_urls,
            },
            token.clone(),
        ),
        move || shutdown_manager.shutdown_all(),
    )
    .await;

    token.cancel();
    let _ = control_task.await;
    let _ = reaper_task.await;
    serve_result
}

/// Await the HTTP server future and always run `shutdown_fn` on a blocking
/// thread before returning so `"genie-engine"` joins cleanly, `ColdTier`
/// flushes pending writes and removes `v1/TRIAL`, and streamed MoE residents
/// persist `expert-hotset.json` reliably on both `Ok` and `Err` exits.
async fn finish_serve_and_shutdown<F, Fut>(serve_fut: Fut, shutdown_fn: F) -> Result<(), String>
where
    Fut: std::future::Future<Output = Result<(), String>>,
    F: FnOnce() + Send + 'static,
{
    let serve_result = serve_fut.await;
    let _ = tokio::task::spawn_blocking(shutdown_fn).await;
    serve_result
}

#[cfg(test)]
fn parse_serve(arguments: &[String]) -> Result<ServeOptions, String> {
    parse_serve_with_env(arguments, |_| None)
}

fn parse_serve_with_env(
    arguments: &[String],
    env: impl Fn(&str) -> Option<String>,
) -> Result<ServeOptions, String> {
    let (arguments, env_arg_count) = prepend_env_args(SERVE_ENV_FLAGS, &env, arguments)?;
    let mut model_sources = ExclusiveSource::default();
    let mut speculative_sources = ExclusiveSource::default();
    let mut cli_gguf_shards: Vec<PathBuf> = Vec::new();
    let mut cli_mmproj: Option<PathBuf> = None;
    let mut cli_no_vision = false;
    let mut served_model_name = DEFAULT_SERVED_MODEL_NAME.to_string();
    let mut host = "0.0.0.0".to_string();
    let mut port = 8000u16;
    let mut control_socket: Option<PathBuf> = None;
    let mut registry_path: Option<PathBuf> = None;
    let mut idle_timeout_override: Option<Option<Duration>> = None;
    let mut max_loaded_models = registry::MaxLoadedModels::default();
    let mut context: Option<usize> = None;
    let mut kv_format = KvFormat::Bf16;
    let mut kv_format_explicit = false;
    let mut activation_format = engine::ActivationFormat::default();
    let mut activation_format_explicit = false;
    let mut cached_state_format: Option<engine::CachedStateFormat> = None;
    let mut cached_state_format_explicit = false;
    let mut kv_pool_bytes = None;
    let mut concurrency = engine::GROUP_LIMIT;
    let mut concurrency_explicit = false;
    let mut max_images = engine::DEFAULT_MAX_IMAGES;
    let mut max_audio_bytes = server::DEFAULT_AUDIO_MAX_BODY_BYTES;
    let mut log_level = oslog::LogLevel::Info;
    let mut ignore_model_generation_config = false;
    let mut prefix_cache = PrefixCacheFlags {
        default_cold_dir: default_cold_cache_dir(&env),
        ..PrefixCacheFlags::default()
    };
    let mut speculative = SpeculativeFlags::default();
    let mut disable_ane_accelerate = false;
    let mut disable_expert_streaming = false;
    let mut disable_async_schedule = false;
    let mut mask_eos_on_ignore_eos = false;
    let mut gpu_keepalive = true;
    let mut block_private_image_urls = false;
    let mut overrides = engine::SamplingOverrides::default();

    let mut index = 0usize;
    while index < arguments.len() {
        let is_cli = index >= env_arg_count;
        let flag = arguments[index].as_str();
        let value = || {
            arguments
                .get(index + 1)
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        let float = |name: &str| -> Result<f32, String> {
            value()?
                .parse::<f32>()
                .map_err(|_| format!("{name} needs a number"))
        };
        let integer = |name: &str| -> Result<usize, String> {
            value()?
                .parse::<usize>()
                .map_err(|_| format!("{name} needs a number"))
        };
        match flag {
            "--model" => {
                model_sources.set_local(PathBuf::from(value()?), is_cli);
                index += 2;
                continue;
            }
            "--gguf-shard" | "--ple" => {
                let raw = value()?;
                if raw.trim().is_empty() {
                    return Err(format!("{flag} path must not be empty"));
                }
                cli_gguf_shards.push(PathBuf::from(raw));
                index += 2;
                continue;
            }
            "--mmproj" => {
                let raw = value()?;
                let path = PathBuf::from(raw);
                ensure_non_empty_mmproj_path(&path)?;
                cli_mmproj = Some(path);
                index += 2;
                continue;
            }
            "--no-vision" => {
                cli_no_vision = true;
                index += 1;
                continue;
            }
            "--model-hf" => {
                model_sources.set_hf(value()?, is_cli);
                index += 2;
                continue;
            }
            "--speculative" | "--draft-model" => {
                let path = arguments
                    .get(index + 1)
                    .cloned()
                    .ok_or_else(|| format!("{flag} needs a drafter directory"))?;
                speculative_sources.set_local(PathBuf::from(path), is_cli);
                index += 2;
                continue;
            }
            "--speculative-hf" => {
                let raw = arguments
                    .get(index + 1)
                    .cloned()
                    .ok_or_else(|| "--speculative-hf needs a Hugging Face repo spec".to_string())?;
                speculative_sources.set_hf(raw, is_cli);
                index += 2;
                continue;
            }
            _ => {}
        }
        // The prefix-cache group is taken first, so neither subcommand has to
        // repeat the list of flags that belong to it.
        if prefix_cache.take(flag, arguments.get(index + 1).map(String::as_str))? {
            index += if PrefixCacheFlags::consumes_value(flag) {
                2
            } else {
                1
            };
            continue;
        }
        // Speculative decoding's flags are taken the same way, so a flag whose
        // meaning is "off unless this is given" stays off by default rather than
        // by a line of code nobody looks at twice.
        if speculative.take(flag, arguments.get(index + 1).map(String::as_str))? {
            index += if SpeculativeFlags::consumes_value(flag) {
                2
            } else {
                1
            };
            continue;
        }
        match flag {
            "--no-ane-accelerate" => {
                disable_ane_accelerate = true;
                index += 1;
            }
            "--no-expert-streaming" => {
                disable_expert_streaming = true;
                index += 1;
            }
            "--no-async-schedule" => {
                disable_async_schedule = true;
                index += 1;
            }
            "--mask-eos-on-ignore-eos" => {
                mask_eos_on_ignore_eos = true;
                index += 1;
            }
            "--no-gpu-keepalive" => {
                gpu_keepalive = false;
                index += 1;
            }
            "--no-private-image-urls" => {
                block_private_image_urls = true;
                index += 1;
            }
            "--served-model-name" => {
                served_model_name = value()?;
                index += 2;
            }
            "--host" => {
                host = value()?;
                index += 2;
            }
            "--port" => {
                port = value()?
                    .parse()
                    .map_err(|_| "--port needs a number".to_string())?;
                index += 2;
            }
            "--control-socket" => {
                let raw = value()?;
                if raw.trim().is_empty() {
                    return Err("--control-socket must not be empty".to_string());
                }
                control_socket = Some(PathBuf::from(raw));
                index += 2;
            }
            "--registry" => {
                let raw = value()?;
                if raw.trim().is_empty() {
                    return Err("--registry must not be empty".to_string());
                }
                registry_path = Some(PathBuf::from(raw));
                index += 2;
            }
            "--idle-timeout" => {
                let raw = value()?;
                idle_timeout_override = Some(registry::parse_idle_timeout(&raw)?);
                index += 2;
            }
            "--max-loaded-models" => {
                let raw = value()?;
                max_loaded_models = registry::parse_max_loaded_models(&raw)?;
                index += 2;
            }
            "--log-level" => {
                log_level = oslog::LogLevel::parse(&value()?)?;
                index += 2;
            }
            "--context" => {
                context = parse_context_arg(&value()?)?;
                index += 2;
            }
            "--kv-format" => {
                kv_format = value()?
                    .parse::<KvFormat>()
                    .map_err(|error| format!("--kv-format: {error}"))?;
                kv_format_explicit = true;
                index += 2;
            }
            "--activation-format" => {
                activation_format = value()?
                    .parse::<engine::ActivationFormat>()
                    .map_err(|error| format!("--activation-format: {error}"))?;
                activation_format_explicit = true;
                index += 2;
            }
            "--cached-state-format" => {
                cached_state_format = Some(
                    value()?
                        .parse::<engine::CachedStateFormat>()
                        .map_err(|error| format!("--cached-state-format: {error}"))?,
                );
                cached_state_format_explicit = true;
                index += 2;
            }
            "--kv-pool-bytes" => {
                kv_pool_bytes = Some(
                    parse_byte_size_u64(&value()?, true)
                        .map_err(|error| format!("--kv-pool-bytes: {error}"))?,
                );
                index += 2;
            }
            "--concurrency" => {
                concurrency = integer("--concurrency")?;
                concurrency_explicit = true;
                index += 2;
            }
            "--max-images" => {
                max_images = integer("--max-images")?;
                index += 2;
            }
            "--max-audio-bytes" => {
                max_audio_bytes = parse_byte_size(&value()?)
                    .map_err(|error| format!("--max-audio-bytes: {error}"))?;
                index += 2;
            }
            "--no-generation-config" => {
                ignore_model_generation_config = true;
                index += 1;
            }
            "--temperature" => {
                overrides.temperature = Some(float("--temperature")?);
                index += 2;
            }
            "--top-k" => {
                overrides.top_k = Some(
                    value()?
                        .parse::<i32>()
                        .map_err(|_| "--top-k needs a number".to_string())?,
                );
                index += 2;
            }
            "--top-p" => {
                overrides.top_p = Some(float("--top-p")?);
                index += 2;
            }
            "--min-p" => {
                overrides.min_p = Some(float("--min-p")?);
                index += 2;
            }
            "--repetition-penalty" => {
                overrides.repetition_penalty = Some(float("--repetition-penalty")?);
                index += 2;
            }
            "--presence-penalty" => {
                overrides.presence_penalty = Some(float("--presence-penalty")?);
                index += 2;
            }
            "--frequency-penalty" => {
                overrides.frequency_penalty = Some(float("--frequency-penalty")?);
                index += 2;
            }
            "--suffix-repetition-length" => {
                overrides.suffix_repetition_length = Some(integer("--suffix-repetition-length")?);
                index += 2;
            }
            "--banned-tokens" => {
                let raw = value()?;
                let mut tokens = Vec::new();
                for piece in raw.split(',') {
                    let piece = piece.trim();
                    if piece.is_empty() {
                        continue;
                    }
                    let token: u32 = piece.parse().map_err(|_| {
                        "--banned-tokens needs comma-separated token identifiers".to_string()
                    })?;
                    tokens.push(token);
                }
                overrides.banned_tokens = Some(tokens);
                index += 2;
            }
            other => return Err(format!("unknown option '{other}'\n\n{SERVE_USAGE}")),
        }
    }

    let model = model_sources.resolve("--model", "--model-hf", "GENIE_MODEL", "GENIE_MODEL_HF")?;
    let cache_root = models::resolve_genie_cache_root_with(&env)
        .unwrap_or_else(|| PathBuf::from(".cache/genie"));
    let control_socket = control_socket.unwrap_or_else(|| cache_root.join("control.sock"));
    let registry_path = registry_path.unwrap_or_else(|| cache_root.join("attached-models.json"));
    let idle_timeout = idle_timeout_override.unwrap_or(Some(registry::DEFAULT_IDLE_TIMEOUT));
    match speculative_sources.resolve(
        "--speculative",
        "--speculative-hf",
        "GENIE_SPECULATIVE",
        "GENIE_SPECULATIVE_HF",
    )? {
        Some(ModelSource::LocalDir(path)) => speculative.drafter = Some(path),
        Some(ModelSource::HfRepo(spec)) => speculative.drafter_hf = Some(spec),
        None => {}
    }
    if speculative.disabled && speculative.drafter_hf.is_some() {
        return Err("--no-speculative cannot be combined with --speculative-hf".to_string());
    }
    if context == Some(0) {
        return Err("--context must be at least 1".to_string());
    }
    if kv_pool_bytes == Some(0) {
        return Err("--kv-pool-bytes must be at least 1".to_string());
    }
    if served_model_name.trim().is_empty() {
        return Err("--served-model-name must not be empty".to_string());
    }
    if concurrency == 0 {
        return Err("--concurrency must be at least 1 (got 0)".to_string());
    }
    if max_images == 0 {
        return Err("--max-images must be at least 1 (got 0)".to_string());
    }
    let extra_gguf_shards = resolve_extra_gguf_shards(cli_gguf_shards, &env)?;
    let (mmproj_path, disable_vision) =
        resolve_vision_mmproj_options(cli_mmproj, cli_no_vision, &env)?;
    let cached_state_format =
        cached_state_format.unwrap_or_else(|| derive_cached_state_format(kv_format));
    Ok(ServeOptions {
        prefix_cache,
        speculative,
        disable_ane_accelerate,
        disable_expert_streaming,
        disable_async_schedule,
        mask_eos_on_ignore_eos,
        gpu_keepalive,
        block_private_image_urls,
        model,
        extra_gguf_shards,
        mmproj_path,
        disable_vision,
        served_model_name,
        host,
        port,
        control_socket,
        registry_path,
        idle_timeout,
        idle_timeout_override,
        max_loaded_models,
        context,
        kv_format,
        kv_format_explicit,
        activation_format,
        activation_format_explicit,
        cached_state_format,
        cached_state_format_explicit,
        kv_pool_bytes,
        concurrency,
        concurrency_explicit,
        max_images,
        max_audio_bytes,
        log_level,
        ignore_model_generation_config,
        overrides,
    })
}

#[cfg(test)]
mod tests {
    //! The T9 acceptance contract is the CLI surface for speculative decoding.
    //!
    //! Each test below pins one clause from the spec acceptance paragraph;
    //! a regression that breaks any clause surfaces with the clause's own
    //! wording in the failure message, so the T10 measurement run inherits
    //! a tight CLI contract.
    //!
    //! **First-red → then green.** The current `parse_serve` /
    //! `SpeculativeFlags::into_config` already satisfies every clause; the
    //! tests are written forward-looking so a future refactor that loses
    //! the contract prints the spec acceptance text rather than a generic
    //! string. Q2 (`cargo test -p genie`) starts at zero — these tests are
    //! the first ones to live in this crate.

    use super::*;

    use std::sync::atomic::{AtomicU64, Ordering};

    /// The CRC-32 PNG specifies.
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    /// One PNG chunk: its length, its type, its body and their CRC.
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
    }

    /// An 8-bit truecolour PNG that declares `width` by `height`.
    ///
    /// The header is the whole fixture, because the header is the whole
    /// request: a plan is built from the extent the decoder declares, and the
    /// probe asks for that extent without allocating a pixel buffer. Copied
    /// from `crates/vision/src/decode.rs`, where the same builder is pinned to
    /// pass the probe and the source caps.
    fn png_claiming(width: u32, height: u32) -> Vec<u8> {
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

        let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        chunk(&mut out, b"IHDR", &ihdr);
        chunk(
            &mut out,
            b"IDAT",
            &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
        );
        chunk(&mut out, b"IEND", &[]);
        out
    }

    /// How many temporary directories have been made, so two tests running at
    /// once never share one.
    static DIRECTORIES: AtomicU64 = AtomicU64::new(0);

    /// A directory under the system temp root, removed when it goes out of
    /// scope. std only, after `crates/models/dflash2/tests/support/mod.rs`.
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let unique = DIRECTORIES.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|elapsed| elapsed.subsec_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "genie-visual-{tag}-{}-{nanos}-{unique}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).expect("temp directory");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        /// Write one fixture file and hand back its path.
        fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.path.join(name);
            std::fs::write(&path, bytes).expect("fixture file");
            path
        }

        /// Write `count` identically sized frames, zero padded so the names
        /// read back in the order they were meant to.
        fn frames(&self, count: usize, width: u32, height: u32) {
            for index in 0..count {
                self.write(&format!("{index:03}.png"), &png_claiming(width, height));
            }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// The converted target's own geometry, the fixture the vision crate and
    /// the engine both plan their test inputs under.
    fn tower() -> PatchGeometry {
        PatchGeometry::new(16, 2, 2).expect("target geometry")
    }

    fn image(source: &Path) -> VisualInput {
        VisualInput {
            kind: VisualInputKind::Image,
            source: source.to_path_buf(),
        }
    }

    fn frames(source: &Path) -> VisualInput {
        VisualInput {
            kind: VisualInputKind::Frames,
            source: source.to_path_buf(),
        }
    }

    fn arguments(words: &[&str]) -> Vec<String> {
        words.iter().map(|word| word.to_string()).collect()
    }

    // ------------------------------------------------------------------
    // The command line
    // ------------------------------------------------------------------

    #[test]
    fn parse_keeps_a_text_only_command_line_free_of_visual_inputs_unchanged() {
        let options = parse(&arguments(&["--model", "m", "--prompt", "hello"]))
            .expect("a text command parses");
        assert_eq!(options.model, ModelSource::LocalDir(PathBuf::from("m")));
        assert_eq!(options.prompt, "hello");
        // Default max-tokens stays 32; context defaults to auto (None).
        assert_eq!(options.max_tokens, 32);
        assert_eq!(options.context, None);
        assert!(
            options.visuals.is_empty(),
            "a text-only request plans nothing, so it enters no visual code at all"
        );

        let bounded = parse(&arguments(&[
            "--model",
            "m",
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--context",
            "64",
        ]))
        .expect("a text command with bounds parses");
        assert_eq!(bounded.max_tokens, 4);
        assert_eq!(bounded.context, Some(64));
        assert!(bounded.visuals.is_empty());

        let auto_explicit = parse(&arguments(&[
            "--model",
            "m",
            "--prompt",
            "hello",
            "--context",
            "auto",
        ]))
        .expect("--context auto parses");
        assert_eq!(auto_explicit.context, None);
    }

    #[test]
    fn parse_accumulates_repeated_visual_flags() {
        let options = parse(&arguments(&[
            "--model", "m", "--prompt", "p", "--image", "a.png", "--frames", "seq", "--image",
            "b.png",
        ]))
        .expect("repeated visual flags parse");
        assert_eq!(
            options.visuals,
            vec![
                image(Path::new("a.png")),
                frames(Path::new("seq")),
                image(Path::new("b.png")),
            ],
            "the order the command line wrote is the order it plans"
        );
        assert!(
            parse(&arguments(&["--model", "m", "--prompt", "p", "--image"])).is_err(),
            "--image needs a value"
        );
        assert!(
            parse(&arguments(&["--model", "m", "--prompt", "p", "--frames"])).is_err(),
            "--frames needs a value"
        );
    }

    // ------------------------------------------------------------------
    // The report
    // ------------------------------------------------------------------

    #[test]
    fn plan_reports_a_visual_image_grid_and_tokens() {
        let dir = TempDir::new("image");
        let path = dir.write("cat.png", &png_claiming(64, 64));
        let lines = plan_visuals(&[image(&path)], tower()).expect("the image plans");
        assert_eq!(
            lines,
            vec![
                format!(
                    "visual plan 1: image {} source 64x64 planned 256x256 grid t=1 h=16 w=16 \
                     merged 64",
                    path.display()
                ),
                "visual plan request: 1 image, 0 sequences, 64 merged tokens, sampled frames 0, \
                 limit 8192"
                    .to_string(),
            ],
            "a 64x64 source is planned at 256x256 and contributes 64 merged tokens"
        );
    }

    #[test]
    fn plan_reports_a_visual_frame_sequence_with_padded_groups() {
        let dir = TempDir::new("frames");
        dir.frames(3, 64, 64);
        let lines = plan_visuals(&[frames(dir.path())], tower()).expect("the sequence plans");
        assert_eq!(
            lines[0],
            format!(
                "visual plan 1: frames {} 3 on disk, 3 sampled source 64x64 planned 64x64 grid \
                 t=2 h=4 w=4 merged 8 (last frame repeated)",
                dir.path().display()
            ),
            "three frames placed at the sampler's own rate are all kept, and an odd \
             count pads the last group by repeating the last frame rather than dropping one"
        );
    }

    #[test]
    fn plan_reports_a_visual_nonsquare_extent_in_width_by_height_order() {
        // A source whose planned extent is also non-square, because only then
        // can the two sizes on one line be in the wrong order and show it. A
        // 32 by 769 source plans to 64 by 1280: its area is under the floor
        // that keeps small images legible, so both axes are scaled by the same
        // factor and then each rounded up to a whole patch, which takes 32 up
        // to 64 while 769 reaches 1280.
        let dir = TempDir::new("nonsquare");
        let path = dir.write("tall.png", &png_claiming(32, 769));
        let lines = plan_visuals(&[image(&path)], tower()).expect("the image plans");

        // What the plan resized to, read as width by height.
        let resized = vision::resize::image_size(tower(), 32, 769).expect("the plan resizes");
        assert_eq!(
            (resized.width, resized.height),
            (64, 1280),
            "a 32 by 769 source plans to 64 wide by 1280 high"
        );
        assert_eq!(
            lines[0],
            format!(
                "visual plan 1: image {} source 32x769 planned 64x1280 grid t=1 h=80 w=4 \
                 merged 80",
                path.display(),
            ),
            "source and planned are both width by height, so the extent the caller \
             has to act on is never printed transposed against the file's own"
        );
    }

    #[test]
    fn plan_reports_a_visual_request_total_line() {
        let image_dir = TempDir::new("total-image");
        let image_path = image_dir.write("cat.png", &png_claiming(64, 64));
        let sequence = TempDir::new("total-frames");
        sequence.frames(3, 64, 64);

        let lines = plan_visuals(&[image(&image_path), frames(sequence.path())], tower())
            .expect("the request plans");
        assert_eq!(
            lines.len(),
            3,
            "one line per asset, then one for the request"
        );
        assert_eq!(
            lines[2],
            "visual plan request: 1 image, 1 sequence, 72 merged tokens, sampled frames 3, \
             limit 8192",
            "the request line totals every plan against the bound that admitted it"
        );
    }

    // ------------------------------------------------------------------
    // The refusals
    // ------------------------------------------------------------------

    #[test]
    fn plan_refuses_too_many_visual_images_naming_limit_and_demand() {
        let dir = TempDir::new("many-images");
        let path = dir.write("cat.png", &png_claiming(64, 64));
        let inputs: Vec<VisualInput> = (0..17).map(|_| image(&path)).collect();
        let error = plan_visuals(&inputs, tower()).expect_err("seventeen images are refused");
        assert_eq!(
            error,
            "the visual plans are refused: images per request limit 16 exceeded by demand 17",
            "the refusal names the limit and the demand, so the caller knows what to cut"
        );
    }

    #[test]
    fn plan_refuses_merged_visual_tokens_naming_limit_and_demand() {
        let dir = TempDir::new("merged");
        let path = dir.write("big.png", &png_claiming(1024, 1024));

        // Nine images of 1024 merged tokens each: inside the image count, over
        // the token budget. One image of its own is the anchor for that 1024.
        let single = plan_visuals(&[image(&path)], tower()).expect("one image plans");
        assert!(
            single[0].contains("planned 1024x1024") && single[0].contains("merged 1024"),
            "a 1024x1024 source plans at its own size and contributes 1024 merged tokens: {}",
            single[0]
        );

        let inputs: Vec<VisualInput> = (0..9).map(|_| image(&path)).collect();
        let error = plan_visuals(&inputs, tower()).expect_err("the request is over budget");
        assert_eq!(
            error,
            "the visual plans are refused: merged visual tokens per request limit 8192 exceeded \
             by demand 9216",
            "the token budget is the one this request breaks, and it names the whole total"
        );
    }

    #[test]
    fn plan_refuses_a_visual_frame_directory_over_the_sampled_frame_cap() {
        let dir = TempDir::new("too-many-frames");
        dir.frames(65, 64, 64);
        let error = plan_visuals(&[frames(dir.path())], tower())
            .expect_err("sixty-five frames are refused");
        assert_eq!(
            error,
            format!(
                "the visual plan for {} is refused: sampled frames per request limit 64 \
                 exceeded by demand 65",
                dir.path().display()
            ),
            "the demand is the frame count on disk, which is what the caller can shorten"
        );
    }

    #[test]
    fn plan_refuses_a_visual_frame_directory_that_is_empty() {
        let dir = TempDir::new("empty");
        let error = plan_visuals(&[frames(dir.path())], tower()).expect_err("no frames");
        assert_eq!(
            error,
            format!(
                "the visual plan for {} is refused: a frame sequence needs at least one frame",
                dir.path().display()
            ),
            "an empty directory is the sampler's own refusal, not a plan of nothing"
        );
    }

    #[test]
    fn plan_refuses_an_unreadable_visual_frame_naming_the_file() {
        let dir = TempDir::new("unreadable");
        dir.write("001.png", &png_claiming(64, 64));
        let broken = dir.write("notes.txt", b"not an image at all, just text");
        let error = plan_visuals(&[frames(dir.path())], tower()).expect_err("text is not a frame");
        assert!(
            error.contains(&broken.display().to_string()),
            "the refusal names the file that could not be read: {error}"
        );
        assert!(
            error.contains("no supported image format was recognised"),
            "the refusal names the reason, not just the file: {error}"
        );
    }

    #[test]
    fn plan_refuses_visual_frames_of_mixed_size_naming_both_sizes() {
        let dir = TempDir::new("mixed");
        dir.write("001.png", &png_claiming(64, 64));
        dir.write("002.png", &png_claiming(128, 128));
        let error = plan_visuals(&[frames(dir.path())], tower()).expect_err("sizes disagree");
        assert!(
            error.contains("frame 1 is 128x128") && error.contains("frame 0 is 64x64"),
            "both extents are named, because the caller has to know which frame disagrees: {error}"
        );
    }

    #[test]
    fn plan_refuses_a_visual_frame_directory_holding_a_subdirectory() {
        let dir = TempDir::new("subdirectory");
        dir.write("001.png", &png_claiming(64, 64));
        let nested = dir.path().join("002");
        std::fs::create_dir(&nested).expect("nested directory");

        let error = plan_visuals(&[frames(dir.path())], tower()).expect_err("a nested directory");
        assert!(
            error.contains("002") && error.contains("not a regular file"),
            "an entry that is not a frame is refused by name rather than skipped: {error}"
        );
    }

    #[test]
    fn plan_orders_visual_frames_by_file_name() {
        let dir = TempDir::new("order");
        // Deliberately not zero padded: byte order puts "10" before "2", and
        // the plan must follow the names rather than a numeric reading of them.
        for name in ["2.png", "10.png", "9.png"] {
            dir.write(name, &png_claiming(64, 64));
        }
        let input = frames(dir.path());
        let files = read_frame_directory(&input).expect("the directory reads");
        let names: Vec<String> = files
            .iter()
            .map(|path| {
                path.file_name()
                    .expect("a file name")
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(
            names,
            vec![
                "10.png".to_string(),
                "2.png".to_string(),
                "9.png".to_string()
            ],
            "byte order of file name, not numeric order and not scan order"
        );

        let lines = plan_visuals(&[input], tower()).expect("the sequence plans");
        assert!(
            lines[0].contains("3 on disk, 3 sampled"),
            "every frame the directory holds reaches the plan: {}",
            lines[0]
        );
    }

    #[test]
    fn patch_geometry_reads_the_models_declared_visual_surface() {
        // The converted target's own config.json, which declares the geometry
        // this crate's tests plan under.
        const TARGET: &str = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "language_model_only": false,
          "image_token_id": 248056,
          "video_token_id": 248057,
          "vision_start_token_id": 248053,
          "vision_end_token_id": 248054,
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "attention_bias": false,
            "attn_output_gate": true,
            "rms_norm_eps": 1e-6,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "tie_word_embeddings": false,
            "eos_token_id": 248044,
            "rope_parameters": {
              "rope_type": "default",
              "rope_theta": 10000000.0,
              "partial_rotary_factor": 0.25,
              "mrope_section": [11, 11, 10],
              "mrope_interleaved": true
            }
          },
          "vision_config": {
            "model_type": "qwen3_5_vision",
            "depth": 27,
            "hidden_size": 1152,
            "num_heads": 16,
            "intermediate_size": 4304,
            "out_hidden_size": 5120,
            "in_channels": 3,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": [],
            "rope_parameters": { "rope_theta": 10000.0, "rope_type": "axial" }
          }
        }"#;

        let dir = TempDir::new("geometry");
        std::fs::write(dir.path().join("config.json"), TARGET).expect("the fixture config");
        let geometry = patch_geometry(dir.path()).expect("the visual surface is read");
        assert_eq!(geometry.patch_size(), 16);
        assert_eq!(geometry.temporal_patch_size(), 2);
        assert_eq!(geometry.spatial_merge_size(), 2);
        assert_eq!(
            geometry.factor(),
            32,
            "the granularity both resizers round to"
        );
        assert_eq!(
            geometry.merge_area(),
            4,
            "one token folds this many patches"
        );
        assert_eq!(
            geometry,
            tower(),
            "the checkpoint's own triple is the geometry the tests plan under"
        );
    }

    #[test]
    fn plan_refuses_a_visual_request_on_a_text_only_checkpoint_naming_the_reason() {
        // The same checkpoint with no visual half at all.
        const TEXT_ONLY: &str = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "vocab_size": 248320,
            "max_position_embeddings": 262144
          }
        }"#;

        let dir = TempDir::new("text-only");
        std::fs::write(dir.path().join("config.json"), TEXT_ONLY).expect("the fixture config");
        let error = patch_geometry(dir.path()).expect_err("a text-only checkpoint has no geometry");
        assert!(
            error.contains("config.json has no vision_config"),
            "the refusal names the missing half rather than planning a default: {error}"
        );
    }

    // ------------------------------------------------------------------
    // What happens after the report
    // ------------------------------------------------------------------

    #[test]
    fn a_visual_command_line_names_the_stop_instead_of_degrading() {
        let message = refuse_visual_inference();
        assert!(
            message.contains("does not run visual inference"),
            "the stop says what it did not do: {message}"
        );
        assert!(
            message.contains("genie serve"),
            "the stop names where visual inference actually runs: {message}"
        );
        assert!(
            !message.is_empty(),
            "a visual request must say something rather than fall through to text"
        );
    }

    #[test]
    fn usage_names_the_visual_flags() {
        for expected in [
            "--image",
            "--frames",
            "--frames <directory>",
            "2 fps",
            "reports its plan on standard error before anything is",
            "no inference runs",
        ] {
            assert!(
                GENERATE_USAGE.contains(expected),
                "the generate usage text must document {expected:?}"
            );
        }
        // The four text-only flags keep their documented descriptions.
        for expected in [
            "  --model       a directory holding index.json",
            "  --prompt      the text to continue",
            "  --max-tokens  how many tokens to generate; defaults to 32 and is required",
            "  --context     how many tokens the caches hold, or \"auto\" (default: auto,",
        ] {
            assert!(
                GENERATE_USAGE.contains(expected),
                "the generate usage text must keep {expected:?}"
            );
        }
    }

    /// (T1) **The version surface reports the manifest's version.** The
    /// binary, the artifact's file name and the generated formula read one
    /// string, so the version the binary prints is the version the manifest
    /// declares.
    #[test]
    fn apple8_mlp_flag_is_rejected_as_unknown() {
        let args = vec![
            "--model".to_owned(),
            "test-model".to_owned(),
            "--apple8-mlp".to_owned(),
        ];
        let error = parse_serve(&args).expect_err("--apple8-mlp must be rejected");
        assert!(
            error.contains("unknown option '--apple8-mlp'"),
            "got {error:?}"
        );
        assert!(parse(&args).is_err());
        assert!(!all_usage_text().contains("--apple8-mlp"));
    }

    #[test]
    fn t1_version_report_names_the_manifest_version() {
        let report = version_report();
        let first = report.lines().next().expect("the report has a line");
        let expected_prefix = format!("genie {}", env!("CARGO_PKG_VERSION"));
        if let Some(rest) = first.strip_prefix(&format!("{expected_prefix} (")) {
            let sha = rest
                .strip_suffix(')')
                .expect("git short SHA suffix must end with ')'");
            assert!(
                (7..=40).contains(&sha.len())
                    && sha
                        .chars()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "git short SHA must be lowercase hex, got {sha:?}"
            );
        } else {
            assert_eq!(
                first, expected_prefix,
                "the first line names the version the manifest declares"
            );
        }
    }

    /// (T1) **Every embedded metallib digest is reported.** The report must
    /// enumerate every library in `metal::metallib::EMBEDDED_METALLIBS` in
    /// order, carrying the exact 64-char lowercase SHA-256 of its embedded
    /// bytes.
    #[test]
    fn t1_version_report_carries_the_embedded_metallib_digest() {
        let report = version_report();
        let digest_lines: Vec<&str> = report.lines().skip(1).collect();
        assert_eq!(
            digest_lines.len(),
            metal::metallib::EMBEDDED_METALLIBS.len(),
            "version report must emit one digest line per embedded metallib"
        );
        for (line, lib) in digest_lines
            .iter()
            .zip(metal::metallib::EMBEDDED_METALLIBS.iter())
        {
            let prefix = format!("{} sha256 ", lib.label);
            let digest = line
                .strip_prefix(&prefix)
                .unwrap_or_else(|| panic!("expected line starting with {prefix:?}, got {line:?}"));
            assert_eq!(
                digest,
                metal::identity::sha256_hex(lib.bytes),
                "reported digest for '{}' must match embedded bytes",
                lib.file_name
            );
            assert_eq!(
                digest.len(),
                64,
                "a SHA-256 digest is 64 hexadecimal characters, got {digest:?}"
            );
            assert!(
                digest
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "the digest is lowercase hexadecimal, got {digest:?}"
            );
        }
    }

    /// (T1) **The flag is documented.** A caller who has never seen the CLI
    /// can discover the version surface from the help text alone.
    #[test]
    fn t1_usage_text_documents_the_version_flag() {
        assert!(
            TOP_LEVEL_USAGE.contains("--version"),
            "TOP_LEVEL_USAGE documents the version flag"
        );
    }

    /// (1) **Default disabled: no flag means speculative is off.**
    #[test]
    fn t9_default_speculative_flags_yield_no_config() {
        let flags = SpeculativeFlags::default();
        let config = flags
            .into_config()
            .expect("default is the off path, not an error");
        assert!(
            config.is_none(),
            "no `--speculative` flag means the drafter is not opened"
        );
    }

    /// (2) **`--speculative <dir>` is collected verbatim by the parse layer;
    /// the open-time refusal (which names the path) lives downstream at
    /// `ResidentEngine::open` (out of genie's crate).** This test asserts
    /// that the parse layer does not validate the file system itself, so
    /// a non-existent path is preserved end-to-end and the engine can
    /// refuse it by name.
    #[test]
    fn t9_parse_serve_collects_a_nonexistent_speculative_path_verbatim() {
        let options = parse_serve(&[
            "--model".to_string(),
            "/some/model/dir".to_string(),
            "--speculative".to_string(),
            "/this/path/does/not/exist".to_string(),
        ])
        .expect("parse does not fail; only the engine will");
        let path = options
            .speculative
            .drafter
            .expect("`--speculative <dir>` stores the path verbatim");
        assert_eq!(path, PathBuf::from("/this/path/does/not/exist"));
    }

    /// (2 corollary) `--speculative` with no value at the end of the
    /// argument list is a parse error (the value-or closure fires before
    /// the file system is touched).
    #[test]
    fn t9_dash_dash_speculative_without_a_value_is_a_parse_error() {
        let err = parse_serve(&[
            "--model".to_string(),
            "/some/model/dir".to_string(),
            "--speculative".to_string(),
        ])
        .unwrap_err();
        assert!(
            err.contains("--speculative"),
            "the parse error names the flag: {err}"
        );
    }

    /// (3) **Setting a speculative knob without `--speculative <dir>` is
    /// refused** — a typo is not silently consumed as "off".
    #[test]
    fn t9_speculative_auto_without_a_drafter_is_refused() {
        let flags = SpeculativeFlags {
            automatic: true,
            ..SpeculativeFlags::default()
        };
        let err = flags.into_config().unwrap_err();
        assert!(
            err.contains("--speculative <drafter directory>"),
            "the refusal names the missing drafter argument: {err}"
        );
    }

    /// (3 corollary) `--speculative-min-proposals` without `--speculative`
    /// is refused the same way.
    #[test]
    fn t9_speculative_min_proposals_without_a_drafter_is_refused() {
        let flags = SpeculativeFlags {
            min_proposals: Some(2),
            ..SpeculativeFlags::default()
        };
        let err = flags.into_config().unwrap_err();
        assert!(
            err.contains("--speculative"),
            "the refusal mentions speculative: {err}"
        );
    }

    #[test]
    fn t9_speculative_max_proposals_validation_and_wiring() {
        let without_drafter = SpeculativeFlags {
            max_proposals: Some(4),
            ..SpeculativeFlags::default()
        };
        assert!(without_drafter
            .into_config()
            .unwrap_err()
            .contains("--speculative"));

        let zero = SpeculativeFlags {
            drafter: Some(PathBuf::from("/drafter")),
            max_proposals: Some(0),
            ..SpeculativeFlags::default()
        };
        assert!(zero
            .into_config()
            .unwrap_err()
            .contains("--speculative-max-proposals"));

        let below_min = SpeculativeFlags {
            drafter: Some(PathBuf::from("/drafter")),
            min_proposals: Some(5),
            max_proposals: Some(3),
            ..SpeculativeFlags::default()
        };
        assert!(below_min
            .into_config()
            .unwrap_err()
            .contains("--speculative-max-proposals"));

        let mut valid = SpeculativeFlags::default();
        valid
            .take("--speculative", Some("/drafter"))
            .expect("drafter parses");
        valid
            .take("--speculative-min-proposals", Some("2"))
            .expect("min parses");
        valid
            .take("--speculative-max-proposals", Some("5"))
            .expect("max parses");
        let cfg = valid
            .into_config()
            .expect("valid config")
            .expect("speculative enabled");
        assert_eq!(cfg.min_proposals, 2);
        assert_eq!(cfg.max_proposals, Some(5));
    }

    /// (3 corollary) `--speculative-lookup-window` without `--speculative`
    /// is refused the same way.
    #[test]
    fn t9_speculative_lookup_window_without_a_drafter_is_refused() {
        let flags = SpeculativeFlags {
            lookup_window: Some(8),
            ..SpeculativeFlags::default()
        };
        let err = flags.into_config().unwrap_err();
        assert!(
            err.contains("--speculative"),
            "the refusal mentions speculative: {err}"
        );
    }

    /// (4) **The flags are documented in `--help` text.** A caller who has
    /// never seen the CLI can discover every speculative knob from the
    /// help string alone.
    #[test]
    fn t9_usage_text_documents_every_speculative_flag() {
        for flag in [
            "--speculative",
            "--speculative-auto",
            "--speculative-min-proposals",
            "--speculative-max-proposals",
            "--speculative-lookup-window",
            "--no-speculative-lookup",
            "--speculative-confidence",
        ] {
            assert!(
                SERVE_USAGE.contains(flag),
                "SERVE_USAGE documents the flag '{flag}'"
            );
        }
    }

    /// (extra) A successful opt-in that names every knob still parses into
    /// a config whose `enablement` is `Automatic` when `--speculative-auto`
    /// is set, and whose defaults carry over for the knobs the caller left
    /// alone.
    #[test]
    fn t9_full_opt_in_parses_into_an_automatic_config_with_defaults() {
        let mut flags = SpeculativeFlags::default();
        flags
            .take("--speculative", Some("/path/to/drafter"))
            .expect("flag take succeeds");
        flags
            .take("--speculative-auto", None)
            .expect("flag take succeeds");
        let config = flags
            .into_config()
            .expect("a full opt-in is a valid config")
            .expect("drafter is present");
        assert_eq!(config.enablement, engine::Enablement::Automatic);
        assert_eq!(config.min_proposals, 1, "default proposal floor is 1");
        assert!(
            config.confidence_threshold.is_none(),
            "confidence stays unset when not passed"
        );
    }

    /// The whole flag path, end to end: the command line's `--speculative`
    /// reaches the engine's configuration, and its absence leaves the engine
    /// on the path it took before speculative decoding existed.
    ///
    /// The wiring is nontrivial — a group of flags collected by the parser and
    /// turned into a configuration by a second step — so the pin is on the
    /// result of both steps. A pin on either step alone leaves the join
    /// between them unpinned, and a join that is dropped is exactly the
    /// failure a user sees: the flag is accepted, the path is echoed back,
    /// and the engine never opens a drafter.
    #[test]
    fn t9_speculative_flag_reaches_the_engine_configuration_end_to_end() {
        let with = parse_serve(&[
            "--model".to_string(),
            "/some/model/dir".to_string(),
            "--speculative".to_string(),
            "/this/drafter/dir".to_string(),
        ])
        .expect("the parse succeeds")
        .speculative
        .into_config()
        .expect("a named drafter is not an error")
        .expect("`--speculative <dir>` yields a speculative config");
        assert_eq!(with.drafter, PathBuf::from("/this/drafter/dir"));
        assert_eq!(
            with.enablement,
            engine::Enablement::Forced,
            "a named drafter with no policy flag means the caller wants speculation"
        );

        let without = parse_serve(&["--model".to_string(), "/some/model/dir".to_string()])
            .expect("the parse succeeds")
            .speculative
            .into_config()
            .expect("no drafter is the off path, not an error");
        assert!(
            without.is_none(),
            "no `--speculative` flag means the engine keeps its ordinary configuration"
        );
    }

    /// The prompt's blocks are bounded by the model's own block size.
    ///
    /// The block's row count is a memory decision, not a kernel one: the
    /// logits buffer alone is `rows * vocab_size * 4` bytes. The CLI uses the
    /// model's own limit so that the command line and the server's prefill
    /// read the same weight the same number of times.
    #[test]
    fn a_prompt_block_holds_at_most_the_model_s_block_size() {
        assert_eq!(
            prefill_rows(4096, 0, 2000),
            BLOCK_ROWS_LIMIT,
            "a long prompt is fed in blocks of the model's own size"
        );
        assert_eq!(
            prefill_rows(4096, 0, 10),
            10,
            "a prompt shorter than the block size is fed in one block"
        );
    }

    /// The prompt's blocks are bounded by the room the context has left.
    ///
    /// A context with no room left holds no rows, and the caller reports
    /// that the context is full rather than feeding a block that would pass
    /// it.
    #[test]
    fn a_prompt_block_holds_at_most_the_room_the_context_has_left() {
        assert_eq!(
            prefill_rows(512, 0, 1000),
            512,
            "the context's room bounds the block"
        );
        assert_eq!(
            prefill_rows(512, 500, 1000),
            12,
            "the room left after the first block bounds the second"
        );
        assert_eq!(
            prefill_rows(512, 512, 1000),
            0,
            "a full context holds no rows, and the caller says so"
        );
    }

    #[test]
    fn kv_format_and_pool_flags_parse_and_default_to_bf16() {
        let default_serve = parse_serve(&arguments(&["--model", "m"])).expect("default serve");
        assert_eq!(default_serve.kv_format, KvFormat::Bf16);
        assert_eq!(default_serve.kv_pool_bytes, None);

        let int8_serve = parse_serve(&arguments(&[
            "--model",
            "m",
            "--kv-format",
            "int8",
            "--kv-pool-bytes",
            "268435456",
        ]))
        .expect("int8 serve");
        assert_eq!(int8_serve.kv_format, KvFormat::Int8);
        assert_eq!(int8_serve.kv_pool_bytes, Some(268_435_456));

        let hq_serve = parse_serve(&arguments(&["--model", "m", "--kv-format", "hqk4v3"]))
            .expect("hqk4v3 serve");
        assert_eq!(hq_serve.kv_format, KvFormat::HqK4V3);
        assert_eq!(
            hq_serve.cached_state_format,
            engine::CachedStateFormat::Int8
        );

        let fp32_gen = parse(&arguments(&[
            "--model",
            "m",
            "--prompt",
            "hi",
            "--kv-format",
            "fp32",
            "--activation-format",
            "fp32",
        ]))
        .expect("fp32 generate");
        assert_eq!(fp32_gen.kv_format, KvFormat::Fp32);
        assert_eq!(fp32_gen.activation_format, engine::ActivationFormat::Fp32);

        assert_eq!(
            default_serve.activation_format,
            engine::ActivationFormat::Bf16
        );
        let bf16_serve = parse_serve(&arguments(&["--model", "m", "--activation-format", "bf16"]))
            .expect("bf16 serve");
        assert_eq!(bf16_serve.activation_format, engine::ActivationFormat::Bf16);
        let int8_act_serve =
            parse_serve(&arguments(&["--model", "m", "--activation-format", "int8"]))
                .expect("int8 activation serve");
        assert_eq!(
            int8_act_serve.activation_format,
            engine::ActivationFormat::Int8
        );
        let auto_act_serve =
            parse_serve(&arguments(&["--model", "m", "--activation-format", "auto"]))
                .expect("auto activation serve");
        assert_eq!(
            auto_act_serve.activation_format,
            engine::ActivationFormat::Auto
        );
        let fp32_serve = parse_serve(&arguments(&["--model", "m", "--activation-format", "fp32"]))
            .expect("fp32 serve");
        assert_eq!(fp32_serve.activation_format, engine::ActivationFormat::Fp32);
        assert!(
            parse_serve(&arguments(&["--model", "m", "--activation-format", "fp16"])).is_err(),
            "unsupported activation format must be rejected"
        );

        assert!(
            parse_serve(&arguments(&["--model", "m", "--kv-format", "fp8"])).is_err(),
            "unsupported kv format must be rejected"
        );
        assert!(
            parse_serve(&arguments(&["--model", "m", "--kv-pool-bytes", "0"])).is_err(),
            "zero kv pool bytes must be rejected"
        );
        assert_eq!(
            default_serve.cached_state_format,
            engine::CachedStateFormat::Exact
        );
        let int8_cached_serve = parse_serve(&arguments(&[
            "--model",
            "m",
            "--cached-state-format",
            "int8",
        ]))
        .expect("int8 cached state serve");
        assert_eq!(
            int8_cached_serve.cached_state_format,
            engine::CachedStateFormat::Int8
        );
        assert!(
            parse_serve(&arguments(&[
                "--model",
                "m",
                "--cached-state-format",
                "fp8"
            ]))
            .is_err(),
            "unsupported cached state format must be rejected"
        );
    }

    #[test]
    fn cached_state_format_derives_from_kv_format_and_honors_explicit_override() {
        let int8_derived = parse_serve(&arguments(&["--model", "m", "--kv-format", "int8"]))
            .expect("int8 kv serve");
        assert_eq!(
            int8_derived.cached_state_format,
            engine::CachedStateFormat::Int8
        );

        let fp32_derived = parse_serve(&arguments(&["--model", "m", "--kv-format", "fp32"]))
            .expect("fp32 kv serve");
        assert_eq!(
            fp32_derived.cached_state_format,
            engine::CachedStateFormat::Exact
        );

        let cli_override = parse_serve(&arguments(&[
            "--model",
            "m",
            "--kv-format",
            "int8",
            "--cached-state-format",
            "exact",
        ]))
        .expect("explicit cached state override");
        assert_eq!(
            cli_override.cached_state_format,
            engine::CachedStateFormat::Exact
        );

        let env_override =
            parse_serve_with_env(&arguments(&["--model", "m", "--kv-format", "int8"]), |k| {
                (k == "GENIE_CACHED_STATE_FORMAT").then(|| "exact".to_string())
            })
            .expect("env cached state override");
        assert_eq!(
            env_override.cached_state_format,
            engine::CachedStateFormat::Exact
        );

        let gen_derived = parse(&arguments(&[
            "--model",
            "m",
            "--prompt",
            "hi",
            "--kv-format",
            "int8",
        ]))
        .expect("int8 kv generate");
        assert_eq!(
            gen_derived.cached_state_format,
            engine::CachedStateFormat::Int8
        );

        let gen_override = parse(&arguments(&[
            "--model",
            "m",
            "--prompt",
            "hi",
            "--kv-format",
            "int8",
            "--cached-state-format",
            "exact",
        ]))
        .expect("generate explicit override");
        assert_eq!(
            gen_override.cached_state_format,
            engine::CachedStateFormat::Exact
        );
    }

    #[test]
    fn byte_size_and_context_flags_accept_human_suffixes() {
        let parsed = parse_serve(&arguments(&[
            "--model",
            "m",
            "--context",
            "128k",
            "--kv-pool-bytes",
            "3584m",
            "--prefix-cache-hot-bytes",
            "4G",
            "--prefix-cache-peak-headroom",
            "512m",
            "--prefix-cache-session-cap",
            "4608MiB",
            "--prefix-cache-cold-dir",
            "/tmp/genie-cold",
            "--prefix-cache-disk-quota",
            "8gb",
        ]))
        .expect("human suffix flags parse");
        assert_eq!(parsed.context, Some(131_072));
        assert_eq!(parsed.kv_pool_bytes, Some(3584 * MIB));
        assert_eq!(parsed.prefix_cache.hot_bytes, Some(4 * GIB));
        assert_eq!(parsed.prefix_cache.peak_headroom, Some(512 * MIB));
        assert_eq!(parsed.prefix_cache.session_cap, Some(4608 * MIB));
        assert_eq!(parsed.prefix_cache.cold_disk_quota, Some(8 * GIB));

        let ctx_256k = parse_serve(&arguments(&["--model", "m", "--context", "256K"]))
            .expect("256K context parses");
        assert_eq!(ctx_256k.context, Some(262_144));

        assert!(parse_serve(&arguments(&[
            "--model",
            "m",
            "--prefix-cache-hot-bytes",
            "4x"
        ]))
        .is_err());
        assert!(parse_serve(&arguments(&["--model", "m", "--kv-pool-bytes", "1.5"])).is_err());
        assert!(parse_serve(&arguments(&["--model", "m", "--context", "128g"])).is_err());
    }

    #[test]
    fn prefix_cache_is_on_by_default_and_honors_opt_out_and_overrides() {
        // Default `genie serve` enables prefix cache with 10-minute TTL and adaptive budget.
        let default_cfg = parse_serve(&arguments(&["--model", "m"]))
            .expect("default serve parses")
            .prefix_cache
            .into_config(4096, Some(6 * GIB))
            .expect("default builds valid config")
            .expect("prefix cache enabled by default");
        assert_eq!(default_cfg.page_size, DEFAULT_KV_PAGE_SIZE);
        assert_eq!(default_cfg.hot_bytes, 6 * GIB);
        assert_eq!(default_cfg.ttl_ms, 1_800_000);
        assert_eq!(default_cfg.salt, "genie");
        assert_eq!(default_cfg.admission_total_bytes, 12 * GIB);

        // Multi-concurrency serve scales transient admission peak headroom
        // without changing hot_bytes so simultaneous long-context lanes are not
        // falsely declined by a single-lane default.
        let conc2_cfg = parse_serve(&arguments(&["--model", "m", "--concurrency", "2"]))
            .expect("concurrency 2 serve parses")
            .prefix_cache
            .into_config_for_concurrency(131_072, Some(6 * GIB), 2)
            .expect("concurrency 2 builds valid config")
            .expect("prefix cache enabled");
        assert_eq!(conc2_cfg.hot_bytes, 6 * GIB);
        assert_eq!(conc2_cfg.admission_total_bytes, 18 * GIB);

        // Fallback without UMA headroom clamps default budget to [1 GiB, 8 GiB].
        let fallback_small = parse_serve(&arguments(&["--model", "m"]))
            .expect("parses")
            .prefix_cache
            .into_config(4096, None)
            .expect("builds")
            .expect("enabled");
        assert_eq!(fallback_small.hot_bytes, GIB);

        let fallback_capped = parse_serve(&arguments(&["--model", "m"]))
            .expect("parses")
            .prefix_cache
            .into_config(131_072, None)
            .expect("builds")
            .expect("enabled");
        assert_eq!(fallback_capped.hot_bytes, 8 * GIB);

        // --no-prefix-cache disables the cache cleanly.
        let disabled = parse_serve(&arguments(&["--model", "m", "--no-prefix-cache"]))
            .expect("--no-prefix-cache parses")
            .prefix_cache
            .into_config(4096, None)
            .expect("disabled builds");
        assert!(disabled.is_none());

        // Legacy --prefix-cache is removed and rejected as an unknown option.
        let legacy = parse_serve(&arguments(&["--model", "m", "--prefix-cache"]))
            .expect_err("removed --prefix-cache must fail");
        assert!(legacy.contains("unknown option '--prefix-cache'"));

        // Explicit overrides still work, and invalid zero/empty values fail.
        let custom = parse_serve(&arguments(&[
            "--model",
            "m",
            "--prefix-cache-page-size",
            "16",
            "--prefix-cache-hot-bytes",
            "67108864",
            "--prefix-cache-salt",
            "custom",
        ]))
        .expect("override parses")
        .prefix_cache
        .into_config(512, Some(6 * GIB))
        .expect("override builds")
        .expect("enabled");
        assert_eq!(custom.page_size, 16);
        assert_eq!(custom.hot_bytes, 67_108_864);
        assert_eq!(custom.salt, "custom");

        assert!(parse_serve(&arguments(&[
            "--model",
            "m",
            "--prefix-cache-page-size",
            "0",
        ]))
        .expect("parses")
        .prefix_cache
        .into_config(512, None)
        .is_err());
        assert!(
            parse_serve(&arguments(&["--model", "m", "--prefix-cache-salt", "",]))
                .expect("parses")
                .prefix_cache
                .into_config(512, None)
                .is_err()
        );

        // Cold tier defaults to 8 GiB quota when cold-dir is set without explicit quota.
        let cold_default = parse_serve(&arguments(&[
            "--model",
            "m",
            "--prefix-cache-cold-dir",
            "/tmp/genie-cold",
        ]))
        .expect("cold-dir parses")
        .prefix_cache
        .into_config(4096, None)
        .expect("cold-dir validates")
        .expect("enabled");
        assert_eq!(
            cold_default.cold_dir,
            Some(PathBuf::from("/tmp/genie-cold"))
        );
        assert_eq!(cold_default.cold_disk_quota, Some(8 * 1024 * 1024 * 1024));

        // Explicit disk quota overrides the 8 GiB default.
        let cold_custom = parse_serve(&arguments(&[
            "--model",
            "m",
            "--prefix-cache-cold-dir",
            "/tmp/genie-cold",
            "--prefix-cache-disk-quota",
            "1048576",
        ]))
        .expect("cold-dir + quota parses")
        .prefix_cache
        .into_config(4096, None)
        .expect("cold-dir + quota validates")
        .expect("enabled");
        assert_eq!(cold_custom.cold_disk_quota, Some(1_048_576));

        // Combining --no-prefix-cache with any --prefix-cache-* flag returns a clear error.
        for (flag, val) in [
            ("--prefix-cache-cold-dir", "/tmp/genie-cold"),
            ("--prefix-cache-disk-quota", "1048576"),
            ("--prefix-cache-hot-bytes", "1048576"),
            ("--prefix-cache-page-size", "32"),
            ("--prefix-cache-ttl", "60000"),
            ("--prefix-cache-peak-headroom", "1048576"),
            ("--prefix-cache-session-cap", "2097152"),
            ("--prefix-cache-salt", "custom"),
        ] {
            let err = parse_serve(&arguments(&[
                "--model",
                "m",
                "--no-prefix-cache",
                flag,
                val,
            ]))
            .expect("parses")
            .prefix_cache
            .into_config(4096, None)
            .expect_err("combining --no-prefix-cache with tuning flag must fail");
            assert!(
                err.contains(flag) && err.contains("--no-prefix-cache"),
                "got {err:?}"
            );
        }

        // Reject --prefix-cache-disk-quota without --prefix-cache-cold-dir.
        assert!(parse_serve(&arguments(&[
            "--model",
            "m",
            "--prefix-cache-disk-quota",
            "1048576",
        ]))
        .expect("parses")
        .prefix_cache
        .into_config(4096, None)
        .is_err());

        // Reject empty cold-dir, zero disk quota, and non-numeric disk quota.
        assert!(parse_serve(&arguments(
            &["--model", "m", "--prefix-cache-cold-dir", "",]
        ))
        .is_err());
        assert!(parse_serve(&arguments(&[
            "--model",
            "m",
            "--prefix-cache-cold-dir",
            "/tmp/genie-cold",
            "--prefix-cache-disk-quota",
            "0",
        ]))
        .is_err());
        assert!(parse_serve(&arguments(&[
            "--model",
            "m",
            "--prefix-cache-cold-dir",
            "/tmp/genie-cold",
            "--prefix-cache-disk-quota",
            "not-a-number",
        ]))
        .is_err());

        // When HOME is present, `serve` enables the default SSD cold tier automatically,
        // accepts `--prefix-cache-disk-quota` standalone, and supports `--no-prefix-cache-cold`.
        let home_env = |key: &str| {
            if key == "HOME" {
                Some("/tmp/genie-test-home".to_string())
            } else {
                None
            }
        };
        let serve_default =
            parse_serve_with_env(&arguments(&["--model", "m"]), home_env).expect("serve parses");
        assert!(serve_default.prefix_cache.uses_default_cold_dir());
        let serve_default_cfg = serve_default
            .prefix_cache
            .into_config(4096, None)
            .expect("validates")
            .expect("enabled");
        assert_eq!(
            serve_default_cfg.cold_dir,
            Some(PathBuf::from(
                "/tmp/genie-test-home/.cache/genie/prefix-cache"
            ))
        );
        assert_eq!(
            serve_default_cfg.cold_disk_quota,
            Some(8 * 1024 * 1024 * 1024)
        );

        let serve_quota_only = parse_serve_with_env(
            &arguments(&["--model", "m", "--prefix-cache-disk-quota", "8g"]),
            home_env,
        )
        .expect("quota-only parses");
        assert!(serve_quota_only.prefix_cache.uses_default_cold_dir());
        let serve_quota_cfg = serve_quota_only
            .prefix_cache
            .into_config(4096, None)
            .expect("quota-only validates")
            .expect("enabled");
        assert_eq!(
            serve_quota_cfg.cold_dir,
            Some(PathBuf::from(
                "/tmp/genie-test-home/.cache/genie/prefix-cache"
            ))
        );
        assert_eq!(serve_quota_cfg.cold_disk_quota, Some(8 * GIB));

        let serve_no_cold = parse_serve_with_env(
            &arguments(&["--model", "m", "--no-prefix-cache-cold"]),
            home_env,
        )
        .expect("no-cold parses");
        assert!(!serve_no_cold.prefix_cache.uses_default_cold_dir());
        let serve_no_cold_cfg = serve_no_cold
            .prefix_cache
            .into_config(4096, None)
            .expect("no-cold validates")
            .expect("hot remains enabled");
        assert_eq!(serve_no_cold_cfg.cold_dir, None);
        assert_eq!(serve_no_cold_cfg.cold_disk_quota, None);

        // Combining --no-prefix-cache-cold with cold flags or --no-prefix-cache fails.
        for args in [
            &[
                "--model",
                "m",
                "--no-prefix-cache-cold",
                "--prefix-cache-cold-dir",
                "/tmp/c",
            ][..],
            &[
                "--model",
                "m",
                "--no-prefix-cache-cold",
                "--prefix-cache-disk-quota",
                "8g",
            ][..],
            &[
                "--model",
                "m",
                "--no-prefix-cache",
                "--no-prefix-cache-cold",
            ][..],
        ] {
            assert!(
                parse_serve_with_env(&arguments(args), home_env)
                    .expect("parses")
                    .prefix_cache
                    .into_config(4096, None)
                    .is_err(),
                "expected conflict for {args:?}"
            );
        }

        // Explicit cold-dir overrides default and marks uses_default_cold_dir = false.
        let serve_explicit = parse_serve_with_env(
            &arguments(&["--model", "m", "--prefix-cache-cold-dir", "/tmp/explicit"]),
            home_env,
        )
        .expect("explicit parses");
        assert!(!serve_explicit.prefix_cache.uses_default_cold_dir());

        // Human-readable duration suffixes for --prefix-cache-ttl.
        for (raw, expected_ms) in [
            ("0", 0u64),
            ("500", 500),
            ("500ms", 500),
            ("45s", 45_000),
            ("30m", 1_800_000),
            ("2H", 7_200_000),
        ] {
            let cfg = parse_serve(&arguments(&["--model", "m", "--prefix-cache-ttl", raw]))
                .expect("ttl parses")
                .prefix_cache
                .into_config(4096, None)
                .expect("ttl validates")
                .expect("enabled");
            assert_eq!(cfg.ttl_ms, expected_ms, "raw={raw}");
        }
        for bad in ["", "30d", "1.5m", "-5s", "abc"] {
            assert!(
                parse_serve(&arguments(&["--model", "m", "--prefix-cache-ttl", bad])).is_err(),
                "expected invalid ttl for {bad:?}"
            );
        }
    }

    #[test]
    fn standardized_no_flags_and_concurrency_replace_legacy_flags() {
        let default_gen = parse(&arguments(&["--model", "m", "--prompt", "hi"])).expect("parses");
        assert!(!default_gen.disable_ane_accelerate);
        let disabled_gen = parse(&arguments(&[
            "--model",
            "m",
            "--prompt",
            "hi",
            "--no-ane-accelerate",
        ]))
        .expect("parses");
        assert!(disabled_gen.disable_ane_accelerate);
        for removed in ["--disable-ane-accelerate", "--ane-prefill"] {
            let err = match parse(&arguments(&["--model", "m", "--prompt", "hi", removed])) {
                Err(err) => err,
                Ok(_) => panic!("removed {removed} must fail"),
            };
            assert!(
                err.contains(&format!("unknown option '{removed}'")),
                "got {err:?}"
            );
        }

        let default_serve = parse_serve(&arguments(&["--model", "m"])).expect("parses");
        assert!(!default_serve.disable_ane_accelerate);
        assert!(!default_serve.ignore_model_generation_config);
        assert!(!default_serve.prefix_cache.disabled);
        assert_eq!(default_serve.concurrency, engine::GROUP_LIMIT);
        assert_eq!(default_serve.context, None);

        let opt_outs = parse_serve(&arguments(&[
            "--model",
            "m",
            "--no-ane-accelerate",
            "--no-generation-config",
            "--no-prefix-cache",
            "--concurrency",
            "4",
        ]))
        .expect("parses");
        assert!(opt_outs.disable_ane_accelerate);
        assert!(opt_outs.ignore_model_generation_config);
        assert!(opt_outs.prefix_cache.disabled);
        assert_eq!(opt_outs.concurrency, 4);
        assert_eq!(serve_queue_capacity(1), 16);
        assert_eq!(serve_queue_capacity(4), 16);
        assert_eq!(serve_queue_capacity(8), 32);

        // High explicit --concurrency values (32, 64, ...) are accepted without an artificial cap.
        for high in ["32", "64"] {
            let parsed = parse_serve(&arguments(&["--model", "m", "--concurrency", high]))
                .expect("high concurrency must parse");
            assert_eq!(parsed.concurrency, high.parse::<usize>().unwrap());
        }

        // Zero --concurrency returns a clear error.
        let err = parse_serve(&arguments(&["--model", "m", "--concurrency", "0"]))
            .expect_err("zero concurrency must fail");
        assert!(
            err.contains("--concurrency") && err.contains("at least 1"),
            "got {err:?}"
        );

        // Legacy flags are cleanly removed.
        for (removed, extra) in [
            ("--disable-ane-accelerate", None),
            ("--ane-prefill", None),
            ("--prefix-cache", None),
            ("--queue-capacity", Some("4")),
            ("--generation-config", Some("none")),
        ] {
            let mut args = vec!["--model".to_string(), "m".to_string(), removed.to_string()];
            if let Some(val) = extra {
                args.push(val.to_string());
            }
            let err = parse_serve(&args).expect_err("legacy flag must fail");
            assert!(
                err.contains(&format!("unknown option '{removed}'")),
                "expected unknown option for {removed}, got {err:?}"
            );
        }
        let combined = all_usage_text();
        assert!(!combined.contains("--disable-ane-accelerate"));
        assert!(!combined.contains("--queue-capacity"));
        assert!(!combined.contains("--generation-config"));
    }

    #[test]
    fn env_flag_tables_match_cli_names_mechanically() {
        for spec in GENERATE_ENV_FLAGS.iter().chain(SERVE_ENV_FLAGS.iter()) {
            let expected = format!(
                "GENIE_{}",
                spec.flag
                    .trim_start_matches("--")
                    .replace('-', "_")
                    .to_ascii_uppercase()
            );
            assert_eq!(
                spec.env_var, expected,
                "CLI flag {} must map 1:1 to {}",
                spec.flag, expected
            );
        }
    }

    #[test]
    fn generate_accepts_all_env_vars_and_cli_overrides_env() {
        let env_map: std::collections::HashMap<&str, &str> = [
            ("GENIE_MODEL", "/env/model"),
            ("GENIE_PROMPT", "hello from env"),
            ("GENIE_MAX_TOKENS", "64"),
            ("GENIE_CONTEXT", "2048"),
            ("GENIE_KV_FORMAT", "int8"),
            ("GENIE_KV_POOL_BYTES", "1048576"),
            ("GENIE_NO_ANE_ACCELERATE", "true"),
        ]
        .into_iter()
        .collect();
        let lookup = |name: &str| env_map.get(name).map(|v| (*v).to_string());

        let from_env = parse_with_env(&[], lookup).expect("generate from env parses");
        assert_eq!(
            from_env.model,
            ModelSource::LocalDir(PathBuf::from("/env/model"))
        );
        assert_eq!(from_env.prompt, "hello from env");
        assert_eq!(from_env.max_tokens, 64);
        assert_eq!(from_env.context, Some(2048));
        assert_eq!(from_env.kv_format, KvFormat::Int8);
        assert_eq!(from_env.kv_pool_bytes, Some(1_048_576));
        assert!(from_env.disable_ane_accelerate);

        // Explicit CLI arguments override env values (including `--context auto`).
        let overridden = parse_with_env(
            &arguments(&[
                "--model",
                "/cli/model",
                "--prompt",
                "cli prompt",
                "--max-tokens",
                "12",
                "--context",
                "auto",
                "--kv-format",
                "fp32",
                "--kv-pool-bytes",
                "2097152",
            ]),
            lookup,
        )
        .expect("cli overrides env");
        assert_eq!(
            overridden.model,
            ModelSource::LocalDir(PathBuf::from("/cli/model"))
        );
        assert_eq!(overridden.prompt, "cli prompt");
        assert_eq!(overridden.max_tokens, 12);
        assert_eq!(overridden.context, None);
        assert_eq!(overridden.kv_format, KvFormat::Fp32);
        assert_eq!(overridden.kv_pool_bytes, Some(2_097_152));
        assert!(overridden.disable_ane_accelerate);
    }

    #[test]
    fn serve_accepts_all_env_vars_and_cli_overrides_env() {
        let env_map: std::collections::HashMap<&str, &str> = [
            ("GENIE_MODEL", "/env/model"),
            ("GENIE_HOST", "0.0.0.0"),
            ("GENIE_PORT", "9090"),
            ("GENIE_CONTEXT", "8192"),
            ("GENIE_KV_FORMAT", "int8"),
            ("GENIE_KV_POOL_BYTES", "8388608"),
            ("GENIE_NO_ANE_ACCELERATE", "1"),
            ("GENIE_CONCURRENCY", "6"),
            ("GENIE_NO_GENERATION_CONFIG", "1"),
            ("GENIE_TEMPERATURE", "0.7"),
            ("GENIE_TOP_K", "40"),
            ("GENIE_TOP_P", "0.9"),
            ("GENIE_MIN_P", "0.05"),
            ("GENIE_REPETITION_PENALTY", "1.1"),
            ("GENIE_PRESENCE_PENALTY", "0.2"),
            ("GENIE_FREQUENCY_PENALTY", "0.3"),
            ("GENIE_SUFFIX_REPETITION_LENGTH", "8"),
            ("GENIE_BANNED_TOKENS", "10, 20,30"),
            ("GENIE_NO_PREFIX_CACHE", "0"),
            ("GENIE_PREFIX_CACHE_PAGE_SIZE", "64"),
            ("GENIE_PREFIX_CACHE_HOT_BYTES", "4194304"),
            ("GENIE_PREFIX_CACHE_TTL", "60000"),
            ("GENIE_PREFIX_CACHE_PEAK_HEADROOM", "2097152"),
            ("GENIE_PREFIX_CACHE_SESSION_CAP", "6291456"),
            ("GENIE_PREFIX_CACHE_SALT", "env-salt"),
            ("GENIE_PREFIX_CACHE_COLD_DIR", "/tmp/genie-env-cold"),
            ("GENIE_PREFIX_CACHE_DISK_QUOTA", "16777216"),
            ("GENIE_SPECULATIVE", "/env/drafter"),
            ("GENIE_SPECULATIVE_AUTO", "on"),
            ("GENIE_SPECULATIVE_MIN_PROPOSALS", "2"),
            ("GENIE_SPECULATIVE_MAX_PROPOSALS", "6"),
            ("GENIE_SPECULATIVE_LOOKUP_WINDOW", "12"),
            ("GENIE_SPECULATIVE_CONFIDENCE", "0.4"),
        ]
        .into_iter()
        .collect();
        let lookup = |name: &str| env_map.get(name).map(|v| (*v).to_string());

        let from_env = parse_serve_with_env(&[], lookup).expect("serve from env parses");
        assert_eq!(
            from_env.model,
            Some(ModelSource::LocalDir(PathBuf::from("/env/model")))
        );
        assert_eq!(from_env.host, "0.0.0.0");
        assert_eq!(from_env.port, 9090);
        assert_eq!(from_env.context, Some(8192));
        assert_eq!(from_env.kv_format, KvFormat::Int8);
        assert_eq!(from_env.kv_pool_bytes, Some(8_388_608));
        assert!(from_env.disable_ane_accelerate);
        assert_eq!(from_env.concurrency, 6);
        assert!(from_env.ignore_model_generation_config);
        assert_eq!(from_env.overrides.temperature, Some(0.7));
        assert_eq!(from_env.overrides.top_k, Some(40));
        assert_eq!(from_env.overrides.top_p, Some(0.9));
        assert_eq!(from_env.overrides.min_p, Some(0.05));
        assert_eq!(from_env.overrides.repetition_penalty, Some(1.1));
        assert_eq!(from_env.overrides.presence_penalty, Some(0.2));
        assert_eq!(from_env.overrides.frequency_penalty, Some(0.3));
        assert_eq!(from_env.overrides.suffix_repetition_length, Some(8));
        assert_eq!(from_env.overrides.banned_tokens, Some(vec![10, 20, 30]));

        let pc = from_env
            .prefix_cache
            .into_config(from_env.context.unwrap(), None)
            .expect("prefix cache validates")
            .expect("prefix cache enabled");
        assert_eq!(pc.page_size, 64);
        assert_eq!(pc.hot_bytes, 4_194_304);
        assert_eq!(pc.ttl_ms, 60_000);
        assert_eq!(pc.admission_total_bytes, 4_194_304 + 2_097_152);
        assert_eq!(pc.admission_session_bytes, 6_291_456);
        assert_eq!(pc.salt, "env-salt");
        assert_eq!(pc.cold_dir, Some(PathBuf::from("/tmp/genie-env-cold")));
        assert_eq!(pc.cold_disk_quota, Some(16_777_216));

        let spec = from_env
            .speculative
            .into_config()
            .expect("speculative validates")
            .expect("speculative enabled");
        assert_eq!(spec.drafter, PathBuf::from("/env/drafter"));
        assert_eq!(spec.enablement, engine::Enablement::Automatic);
        assert_eq!(spec.min_proposals, 2);
        assert_eq!(spec.max_proposals, Some(6));
        assert_eq!(spec.lookup, engine::LookupWindow::new(12, 12));
        assert_eq!(spec.confidence_threshold, Some(0.4));

        // Explicit CLI flags override env values.
        let overridden = parse_serve_with_env(
            &arguments(&[
                "--port",
                "8080",
                "--host",
                "127.0.0.1",
                "--concurrency",
                "2",
                "--context",
                "auto",
                "--temperature",
                "0.0",
                "--prefix-cache-salt",
                "cli-salt",
                "--speculative",
                "/cli/drafter",
            ]),
            lookup,
        )
        .expect("cli overrides env");
        assert_eq!(overridden.port, 8080);
        assert_eq!(overridden.host, "127.0.0.1");
        assert_eq!(overridden.concurrency, 2);
        assert_eq!(overridden.context, None);
        assert_eq!(overridden.overrides.temperature, Some(0.0));
        assert_eq!(
            overridden
                .prefix_cache
                .into_config(8192, None)
                .expect("valid")
                .expect("enabled")
                .salt,
            "cli-salt"
        );
        assert_eq!(
            overridden
                .speculative
                .into_config()
                .expect("valid")
                .expect("enabled")
                .drafter,
            PathBuf::from("/cli/drafter")
        );
    }

    #[test]
    fn boolean_env_vars_parse_strictly_and_reject_invalid_values() {
        for truthy in ["1", "true", "TRUE", "on", "Yes", " 1 "] {
            let opts = parse_serve_with_env(&arguments(&["--model", "m"]), |k| {
                (k == "GENIE_NO_PREFIX_CACHE").then(|| truthy.to_string())
            })
            .expect("truthy bool env parses");
            assert!(
                opts.prefix_cache.disabled,
                "{truthy:?} must disable prefix cache"
            );
        }
        for falsy in ["", "0", "false", "FALSE", "off", "No", " 0 "] {
            let opts = parse_serve_with_env(&arguments(&["--model", "m"]), |k| {
                (k == "GENIE_NO_PREFIX_CACHE").then(|| falsy.to_string())
            })
            .expect("falsy bool env parses");
            assert!(
                !opts.prefix_cache.disabled,
                "{falsy:?} must leave prefix cache enabled"
            );
        }
        let err = parse_serve_with_env(&arguments(&["--model", "m"]), |k| {
            (k == "GENIE_NO_PREFIX_CACHE").then(|| "maybe".to_string())
        })
        .expect_err("invalid bool env must be rejected");
        assert!(err.contains("GENIE_NO_PREFIX_CACHE"));
        assert!(err.contains("maybe"));
    }

    #[test]
    fn resolve_auto_context_is_uma_aware_1024_aligned_and_clamped() {
        let mock_host = |uma_gib: u64| planner::HostProfile {
            chip_name: format!("Mock Apple {uma_gib}G"),
            gpu_family_label: "apple10, metal4".to_string(),
            supports_tensor_ops: true,
            total_uma_bytes: uma_gib * GIB,
            working_set_bytes: (uma_gib * 3 / 4) * GIB,
        };
        let qwen27b = planner::ModelProfile {
            source_label: "mock:qwen35-27b".to_string(),
            is_remote: false,
            kind: server::engine::ModelKind::Generation,
            architecture: planner::ModelArchitecture::Qwen35,
            supports_vision: true,
            supports_video: false,
            quant_label: "Q4G64".to_string(),
            max_position_embeddings: 262_144,
            full_attention_layers: 16,
            kv_heads: 4,
            head_dim: 256,
            fixed_kv_bytes_per_token: None,
            extra_kv_bytes_per_token: 0,
            lazy_vision_weight_bytes: 0,
            gdn_layers: 48,
            gdn_conv_bytes_per_layer: 10_240 * 3 * 4,
            gdn_state_bytes_per_layer_bf16: 48 * 128 * 128 * 4 + 10_240 * 3 * 4,
            gdn_state_bytes_per_layer_int8: 48 * 128 * 128 * 4 + 10_240 * 3 * 4,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes: 16 * GIB,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 0,
            disk_backed_label: None,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
            bundled_speculator_bytes: 0,
            bundled_speculator_label: None,
            bundled_speculator_is_native_mtp: false,
            native_mtp_fallback_bytes: 0,
            native_mtp_fallback_label: None,
            total_download_bytes: 16 * GIB,
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
            is_zero_copy_gguf: false,
        };
        let bf16_constraints = |mode: planner::PlannerMode, prefix_cache: bool, conc: usize| {
            planner::PlannerConstraints {
                kv_format: Some(KvFormat::Bf16),
                concurrency: Some(conc),
                prefix_cache_enabled: prefix_cache,
                mode,
                ..planner::PlannerConstraints::default()
            }
        };

        // 192 GiB M2 Ultra -> saturates at 256K default target context and 16 GiB cache budget cap.
        let ultra = planner::plan_runtime(
            &mock_host(192),
            &qwen27b,
            &bf16_constraints(planner::PlannerMode::Serve, true, 8),
        );
        assert_eq!(ultra.context, 262_144);
        assert_eq!(ultra.context % 1024, 0);
        assert_eq!(ultra.kv_bytes_per_token, 65_536);
        assert!(ultra.prefix_cache_budget_bytes >= 16 * GIB);

        // 64 GiB Mac -> substantial 1024-aligned context, adaptive cache budget > 1 GiB.
        let mac64 = planner::plan_runtime(
            &mock_host(64),
            &qwen27b,
            &bf16_constraints(planner::PlannerMode::Serve, true, 8),
        );
        assert_eq!(mac64.context % 1024, 0);
        assert!(
            mac64.context >= 65_536 && mac64.context <= 262_144,
            "64 GiB serve context={}",
            mac64.context
        );
        assert!(mac64.prefix_cache_budget_bytes > GIB);

        // 32 GiB Mac -> disabling cache or switching to generate increases context via smaller pool_factor (3 -> 2 -> 1).
        let mac32_serve_cache = planner::plan_runtime(
            &mock_host(32),
            &qwen27b,
            &bf16_constraints(planner::PlannerMode::Serve, true, 8),
        );
        let mac32_serve_nocache = planner::plan_runtime(
            &mock_host(32),
            &qwen27b,
            &bf16_constraints(planner::PlannerMode::Serve, false, 8),
        );
        let mac32_gen = planner::plan_runtime(
            &mock_host(32),
            &qwen27b,
            &bf16_constraints(planner::PlannerMode::Generate, false, 1),
        );
        assert_eq!(mac32_serve_cache.context % 1024, 0);
        assert_eq!(mac32_serve_nocache.context % 1024, 0);
        assert_eq!(mac32_gen.context % 1024, 0);
        assert!(mac32_serve_cache.context >= 1024);
        assert!(mac32_serve_nocache.context > mac32_serve_cache.context);
        assert!(mac32_gen.context > mac32_serve_nocache.context);

        // INT8 KV halves kv_bytes_per_token and expands auto context vs BF16 on 32 GiB.
        let mut int8_c = bf16_constraints(planner::PlannerMode::Serve, true, 8);
        int8_c.kv_format = Some(KvFormat::Int8);
        let int8_dec = planner::plan_runtime(&mock_host(32), &qwen27b, &int8_c);
        assert_eq!(int8_dec.kv_bytes_per_token, 32_768 + 16 * 4 * 8);
        assert!(int8_dec.context > mac32_serve_cache.context);

        // 24 GiB tight UMA with pinned BF16 c=8 -> clamps safely to 1024 floor.
        let mac24 = planner::plan_runtime(
            &mock_host(24),
            &qwen27b,
            &bf16_constraints(planner::PlannerMode::Serve, true, 8),
        );
        assert_eq!(mac24.context, 1024);

        // Adding a drafter reduces remaining headroom and lowers context on 32 GiB.
        let mut with_drafter = bf16_constraints(planner::PlannerMode::Serve, true, 8);
        with_drafter.external_drafter_bytes = 2 * GIB;
        let drafter_dec = planner::plan_runtime(&mock_host(32), &qwen27b, &with_drafter);
        assert!(drafter_dec.context < mac32_serve_cache.context);

        // Pure linear-attention model (0 full-attention layers) returns max_pos aligned.
        let mut no_full_attn = qwen27b.clone();
        no_full_attn.full_attention_layers = 0;
        no_full_attn.max_position_embeddings = 65_536;
        let no_attn_plan = planner::plan_runtime(
            &mock_host(64),
            &no_full_attn,
            &bf16_constraints(planner::PlannerMode::Serve, true, 1),
        );
        assert_eq!(no_attn_plan.context, 65_536);

        // Tiny model with max_position_embeddings < 1024 clamps to max_position_embeddings.max(1).
        let mut tiny = qwen27b.clone();
        tiny.max_position_embeddings = 512;
        let tiny_plan = planner::plan_runtime(
            &mock_host(64),
            &tiny,
            &bf16_constraints(planner::PlannerMode::Serve, true, 1),
        );
        assert_eq!(tiny_plan.context, 512);
    }

    #[test]
    fn adaptive_prefix_budget_always_holds_one_full_prefix() {
        let host_64 = planner::HostProfile {
            chip_name: "Mock Apple 64G".to_string(),
            gpu_family_label: "apple10, metal4".to_string(),
            supports_tensor_ops: true,
            total_uma_bytes: 64 * GIB,
            working_set_bytes: 48 * GIB,
        };
        let qwen27b_dynamic = planner::ModelProfile {
            source_label: "mock:qwen35-27b-dyn".to_string(),
            is_remote: false,
            kind: server::engine::ModelKind::Generation,
            architecture: planner::ModelArchitecture::Qwen35,
            supports_vision: true,
            supports_video: false,
            quant_label: "Q5G64".to_string(),
            max_position_embeddings: 262_144,
            full_attention_layers: 16,
            kv_heads: 4,
            head_dim: 256,
            fixed_kv_bytes_per_token: None,
            extra_kv_bytes_per_token: 0,
            lazy_vision_weight_bytes: 0,
            gdn_layers: 48,
            gdn_conv_bytes_per_layer: 0,
            gdn_state_bytes_per_layer_bf16: 3_145_728,
            gdn_state_bytes_per_layer_int8: 3_145_728,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes: (19.3 * GIB as f64) as u64,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 0,
            disk_backed_label: None,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
            bundled_speculator_bytes: 0,
            bundled_speculator_label: None,
            bundled_speculator_is_native_mtp: false,
            native_mtp_fallback_bytes: 0,
            native_mtp_fallback_label: None,
            total_download_bytes: (19.3 * GIB as f64) as u64,
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
            is_zero_copy_gguf: false,
        };
        let plan = planner::plan_runtime(
            &host_64,
            &qwen27b_dynamic,
            &planner::PlannerConstraints {
                kv_format: Some(KvFormat::Bf16),
                concurrency: Some(8),
                prefix_cache_enabled: true,
                mode: planner::PlannerMode::Serve,
                ..planner::PlannerConstraints::default()
            },
        );
        let one_prefix_kv = (plan.context.div_ceil(DEFAULT_KV_PAGE_SIZE) as u64)
            * (DEFAULT_KV_PAGE_SIZE as u64)
            * qwen27b_dynamic.kv_bytes_per_token(KvFormat::Bf16);
        assert!(
            plan.prefix_cache_budget_bytes >= one_prefix_kv,
            "auto hot budget ({}) must hold one full-context prefix KV ({one_prefix_kv}) at context={}",
            plan.prefix_cache_budget_bytes,
            plan.context
        );

        // Explicit --context larger than auto context must also raise adaptive budget cleanly,
        // including INT8 KV per-head scale bytes.
        for kv_format in [KvFormat::Bf16, KvFormat::Int8, KvFormat::Fp32] {
            let explicit_ctx = 131_072;
            let explicit_plan = planner::plan_runtime(
                &host_64,
                &qwen27b_dynamic,
                &planner::PlannerConstraints {
                    context: Some(explicit_ctx),
                    kv_format: Some(kv_format),
                    concurrency: Some(8),
                    prefix_cache_enabled: true,
                    mode: planner::PlannerMode::Serve,
                    ..planner::PlannerConstraints::default()
                },
            );
            let min_kv = (explicit_ctx.div_ceil(DEFAULT_KV_PAGE_SIZE) as u64)
                * (DEFAULT_KV_PAGE_SIZE as u64)
                * qwen27b_dynamic.kv_bytes_per_token(kv_format);
            assert!(
                explicit_plan.prefix_cache_budget_bytes >= min_kv,
                "explicit context budget ({}) < one prefix KV ({min_kv}) for {kv_format}",
                explicit_plan.prefix_cache_budget_bytes
            );
        }

        // Serve concurrency >= 2 on 64 GiB UMA (`kv_format = bf16`) uses divisor 2 vs divisor 3 at c=1.
        let mut qwen27b_light = qwen27b_dynamic;
        qwen27b_light.resident_weight_bytes = (15.6 * GIB as f64) as u64;
        let plan_c2 = planner::plan_runtime(
            &host_64,
            &qwen27b_light,
            &planner::PlannerConstraints {
                kv_format: Some(KvFormat::Bf16),
                concurrency: Some(2),
                external_drafter_bytes: (0.9 * GIB as f64) as u64,
                prefix_cache_enabled: true,
                mode: planner::PlannerMode::Serve,
                ..planner::PlannerConstraints::default()
            },
        );
        let plan_c1 = planner::plan_runtime(
            &host_64,
            &qwen27b_light,
            &planner::PlannerConstraints {
                kv_format: Some(KvFormat::Bf16),
                concurrency: Some(1),
                external_drafter_bytes: (0.9 * GIB as f64) as u64,
                prefix_cache_enabled: true,
                mode: planner::PlannerMode::Serve,
                ..planner::PlannerConstraints::default()
            },
        );
        assert!(plan_c2.prefix_cache_budget_bytes >= plan_c1.prefix_cache_budget_bytes);
    }

    #[test]
    fn planner_weight_warning_detects_safe_budget_overflow() {
        let host_64 = planner::HostProfile {
            chip_name: "Mock Apple 64G".to_string(),
            gpu_family_label: "apple10, metal4".to_string(),
            supports_tensor_ops: true,
            total_uma_bytes: 64 * GIB,
            working_set_bytes: 48 * GIB,
        };
        let make_model = |weight_gib: u64| planner::ModelProfile {
            source_label: "mock:dense".to_string(),
            is_remote: false,
            kind: server::engine::ModelKind::Generation,
            architecture: planner::ModelArchitecture::Qwen35,
            supports_vision: true,
            supports_video: false,
            quant_label: "Q4G64".to_string(),
            max_position_embeddings: 131_072,
            full_attention_layers: 16,
            kv_heads: 4,
            head_dim: 256,
            fixed_kv_bytes_per_token: None,
            extra_kv_bytes_per_token: 0,
            lazy_vision_weight_bytes: 0,
            gdn_layers: 48,
            gdn_conv_bytes_per_layer: 0,
            gdn_state_bytes_per_layer_bf16: 3 * MIB,
            gdn_state_bytes_per_layer_int8: 3 * MIB,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes: weight_gib * GIB,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 0,
            disk_backed_label: None,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
            bundled_speculator_bytes: 0,
            bundled_speculator_label: None,
            bundled_speculator_is_native_mtp: false,
            native_mtp_fallback_bytes: 0,
            native_mtp_fallback_label: None,
            total_download_bytes: weight_gib * GIB,
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
            is_zero_copy_gguf: false,
        };
        let gen_constraints = planner::PlannerConstraints {
            concurrency: Some(1),
            prefix_cache_enabled: false,
            mode: planner::PlannerMode::Generate,
            ..planner::PlannerConstraints::default()
        };

        let ok_plan = planner::plan_runtime(&host_64, &make_model(16), &gen_constraints);
        assert!(ok_plan.fits_safe_budget);
        assert_eq!(ok_plan.warning, None);

        let over_plan = planner::plan_runtime(&host_64, &make_model(52), &gen_constraints);
        assert!(!over_plan.fits_safe_budget);
        let warn = over_plan
            .warning
            .expect("must warn when resident weights exceed safe UMA budget");
        assert!(warn.contains("exceed safe UMA budget"));
    }

    #[test]
    fn directory_weight_bytes_sums_safetensors_or_reads_index_total_size() {
        let shard_dir = TempDir::new("weights-shards");
        shard_dir.write("model-00001.safetensors", &[0u8; 100]);
        shard_dir.write("model-00002.safetensors", &[0u8; 250]);
        shard_dir.write("config.json", b"{}");
        assert_eq!(directory_weight_bytes(shard_dir.path()), 350);

        let index_dir = TempDir::new("weights-index");
        index_dir.write("index.json", br#"{"metadata": {"total_size": 987654321}}"#);
        assert_eq!(directory_weight_bytes(index_dir.path()), 987_654_321);
    }

    #[test]
    fn model_speculator_auto_discovers_fails_open_and_honors_no_speculative() {
        let model_dir = TempDir::new("auto-spec");
        model_dir.write("config.json", b"{}");

        // Without `<model>/speculator/config.json`, nothing is auto-discovered.
        let opts = parse_serve(&arguments(&["--model", model_dir.path().to_str().unwrap()]))
            .expect("parses");
        assert!(opts
            .speculative
            .into_config_for_model(model_dir.path())
            .expect("resolves")
            .is_none());

        // Adding `<model>/speculator/config.json` + non-empty weights enables fail-open auto-discovery.
        std::fs::create_dir_all(model_dir.path().join("speculator")).expect("create speculator");
        std::fs::write(model_dir.path().join("speculator/config.json"), b"{}")
            .expect("write speculator config");
        std::fs::write(
            model_dir.path().join("speculator/model.safetensors"),
            b"weights",
        )
        .expect("write speculator weights");
        let opts = parse_serve(&arguments(&["--model", model_dir.path().to_str().unwrap()]))
            .expect("parses");
        let cfg = opts
            .speculative
            .into_config_for_model(model_dir.path())
            .expect("resolves")
            .expect("auto-discovered speculator");
        assert_eq!(cfg.drafter, model_dir.path().join("speculator"));
        assert!(cfg.fail_open, "auto-discovered speculator must fail open");

        // Explicit `--speculative <dir>` overrides auto-discovery and stays fail-fast.
        let opts = parse_serve(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--speculative",
            "/custom/drafter",
        ]))
        .expect("parses");
        let cfg = opts
            .speculative
            .into_config_for_model(model_dir.path())
            .expect("resolves")
            .expect("explicit drafter");
        assert_eq!(cfg.drafter, PathBuf::from("/custom/drafter"));
        assert!(!cfg.fail_open, "explicit --speculative stays fail-fast");

        // `--no-speculative` disables auto-discovery cleanly.
        let opts = parse_serve(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--no-speculative",
        ]))
        .expect("parses");
        assert!(opts
            .speculative
            .into_config_for_model(model_dir.path())
            .expect("resolves")
            .is_none());

        // Combining `--no-speculative` with `--speculative` is rejected.
        let opts = parse_serve(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--no-speculative",
            "--speculative",
            "/custom/drafter",
        ]))
        .expect("parses");
        let err = opts
            .speculative
            .into_config_for_model(model_dir.path())
            .expect_err("conflicting speculative flags must fail");
        assert!(err.contains("--no-speculative"));
    }

    #[test]
    fn speculative_lookup_window_and_no_speculative_lookup_cli_and_autodiscovery() {
        let model_dir = TempDir::new("auto-spec-lookup");
        model_dir.write("config.json", b"{}");
        std::fs::create_dir_all(model_dir.path().join("speculator")).expect("create speculator");
        std::fs::write(model_dir.path().join("speculator/config.json"), b"{}")
            .expect("write speculator config");
        std::fs::write(
            model_dir.path().join("speculator/model.safetensors"),
            b"weights",
        )
        .expect("write speculator weights");

        // Default with auto-discovered `<model>/speculator/`: SAM suffix lookup defaults to 64K
        // while preserving `LookupWindow::default()` (8) for existing acceptance contracts.
        let default_opts =
            parse_serve(&arguments(&["--model", model_dir.path().to_str().unwrap()]))
                .expect("default serve parses");
        let default_cfg = default_opts
            .speculative
            .into_config_for_model(model_dir.path())
            .expect("resolves")
            .expect("auto-discovered");
        assert_eq!(default_cfg.suffix_lookup_window(), 131_072);
        assert_eq!(default_cfg.lookup, engine::LookupWindow::default());

        // `--speculative-lookup-window` accepts `32k`, `64k`, `65536`, and `0` with auto-discovery
        // in both `serve` and `generate`.
        for (raw, expected) in [
            ("32k", 32_768usize),
            ("64k", 65_536),
            ("65536", 65_536),
            ("0", 0),
        ] {
            let serve_opts = parse_serve(&arguments(&[
                "--model",
                model_dir.path().to_str().unwrap(),
                "--speculative-lookup-window",
                raw,
            ]))
            .unwrap_or_else(|e| panic!("serve --speculative-lookup-window {raw} failed: {e}"));
            let cfg = serve_opts
                .speculative
                .into_config_for_model(model_dir.path())
                .expect("resolves")
                .expect("auto-discovered");
            assert_eq!(cfg.suffix_lookup_window(), expected);
            assert_eq!(cfg.lookup, engine::LookupWindow::new(expected, expected));

            let gen_opts = parse(&arguments(&[
                "--model",
                model_dir.path().to_str().unwrap(),
                "--prompt",
                "hello",
                "--speculative-lookup-window",
                raw,
            ]))
            .unwrap_or_else(|e| panic!("generate --speculative-lookup-window {raw} failed: {e}"));
            let gen_cfg = gen_opts
                .speculative
                .into_config_for_model(model_dir.path())
                .expect("resolves")
                .expect("auto-discovered");
            assert_eq!(gen_cfg.suffix_lookup_window(), expected);
        }

        // `--no-speculative-lookup` (CLI + env) disables suffix lookup (`suffix_lookup_window = 0`)
        // with auto-discovered `<model>/speculator/` in both `serve` and `generate`.
        let no_lookup_serve = parse_serve(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--no-speculative-lookup",
        ]))
        .expect("serve --no-speculative-lookup parses");
        let cfg = no_lookup_serve
            .speculative
            .into_config_for_model(model_dir.path())
            .expect("resolves")
            .expect("auto-discovered");
        assert_eq!(cfg.suffix_lookup_window(), 0);
        assert_eq!(cfg.lookup, engine::LookupWindow::new(0, 0));

        let no_lookup_gen = parse(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--prompt",
            "hello",
            "--no-speculative-lookup",
        ]))
        .expect("generate --no-speculative-lookup parses");
        let gen_cfg = no_lookup_gen
            .speculative
            .into_config_for_model(model_dir.path())
            .expect("resolves")
            .expect("auto-discovered");
        assert_eq!(gen_cfg.suffix_lookup_window(), 0);

        let env_disabled = parse_serve_with_env(
            &arguments(&["--model", model_dir.path().to_str().unwrap()]),
            |k| (k == "GENIE_NO_SPECULATIVE_LOOKUP").then(|| "1".to_string()),
        )
        .expect("GENIE_NO_SPECULATIVE_LOOKUP=1 parses");
        let env_cfg = env_disabled
            .speculative
            .into_config_for_model(model_dir.path())
            .expect("resolves")
            .expect("auto-discovered");
        assert_eq!(env_cfg.suffix_lookup_window(), 0);

        let env_window = parse_serve_with_env(
            &arguments(&["--model", model_dir.path().to_str().unwrap()]),
            |k| (k == "GENIE_SPECULATIVE_LOOKUP_WINDOW").then(|| "32k".to_string()),
        )
        .expect("GENIE_SPECULATIVE_LOOKUP_WINDOW=32k parses");
        let env_win_cfg = env_window
            .speculative
            .into_config_for_model(model_dir.path())
            .expect("resolves")
            .expect("auto-discovered");
        assert_eq!(env_win_cfg.suffix_lookup_window(), 32_768);

        // Conflicts: `--no-speculative` with lookup flags, and `--no-speculative-lookup` with
        // non-zero `--speculative-lookup-window`, are cleanly rejected.
        let conflict_a = parse_serve(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--no-speculative",
            "--speculative-lookup-window",
            "32k",
        ]))
        .expect("parses");
        assert!(conflict_a
            .speculative
            .into_config_for_model(model_dir.path())
            .unwrap_err()
            .contains("--no-speculative"));

        let conflict_b = parse_serve(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--no-speculative",
            "--no-speculative-lookup",
        ]))
        .expect("parses");
        assert!(conflict_b
            .speculative
            .into_config_for_model(model_dir.path())
            .unwrap_err()
            .contains("--no-speculative"));

        let conflict_c = parse_serve(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--no-speculative-lookup",
            "--speculative-lookup-window",
            "32k",
        ]))
        .expect("parses");
        assert!(conflict_c
            .speculative
            .into_config_for_model(model_dir.path())
            .unwrap_err()
            .contains("--no-speculative-lookup"));

        // Invalid value is rejected with clear message.
        let bad = parse_serve(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--speculative-lookup-window",
            "not-a-size",
        ]));
        assert!(bad.unwrap_err().contains("--speculative-lookup-window"));
    }

    #[test]
    fn auto_context_budgets_lookup_index_ram_and_recovers_with_no_speculative_lookup() {
        let model_dir = TempDir::new("auto-ctx-lookup-uma");
        model_dir.write("config.json", b"{}");
        std::fs::create_dir_all(model_dir.path().join("speculator")).expect("create speculator");
        std::fs::write(model_dir.path().join("speculator/config.json"), b"{}")
            .expect("write speculator config");
        std::fs::write(
            model_dir.path().join("speculator/model.safetensors"),
            b"weights",
        )
        .expect("write speculator weights");

        // Resolve lookup window from CLI flags for default (64K), explicit 128K, and disabled.
        let default_opts = parse_serve(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--concurrency",
            "64",
        ]))
        .expect("default serve parses");
        let default_window = default_opts.speculative.effective_lookup_window(
            default_opts
                .speculative
                .resolve_drafter(model_dir.path())
                .is_some(),
        );
        assert_eq!(default_window, spec::DEFAULT_LOOKUP_WINDOW_TOKENS);

        let large_opts = parse_serve(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--concurrency",
            "64",
            "--speculative-lookup-window",
            "128k",
        ]))
        .expect("128k serve parses");
        let large_window = large_opts.speculative.effective_lookup_window(
            large_opts
                .speculative
                .resolve_drafter(model_dir.path())
                .is_some(),
        );
        assert_eq!(large_window, 131_072);

        let disabled_opts = parse_serve(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--concurrency",
            "64",
            "--no-speculative-lookup",
        ]))
        .expect("--no-speculative-lookup serve parses");
        let disabled_window = disabled_opts.speculative.effective_lookup_window(
            disabled_opts
                .speculative
                .resolve_drafter(model_dir.path())
                .is_some(),
        );
        assert_eq!(disabled_window, 0);

        // High-concurrency 64 GiB UMA scenario: large `concurrency * lookup_window`
        // reserves substantial SAM RAM (~1.2–2.4 GiB), shrinking auto-context and
        // prefix-cache budget, and disabling lookup (`--no-speculative-lookup`) recovers both.
        let host_64 = planner::HostProfile {
            chip_name: "Mock Apple 64G".to_string(),
            gpu_family_label: "apple10, metal4".to_string(),
            supports_tensor_ops: true,
            total_uma_bytes: 64 * GIB,
            working_set_bytes: 48 * GIB,
        };
        let model_20g = planner::ModelProfile {
            source_label: "mock:lookup-test".to_string(),
            is_remote: false,
            kind: server::engine::ModelKind::Generation,
            architecture: planner::ModelArchitecture::Qwen35,
            supports_vision: true,
            supports_video: false,
            quant_label: "Q4G64".to_string(),
            max_position_embeddings: 262_144,
            full_attention_layers: 16,
            kv_heads: 4,
            head_dim: 256,
            fixed_kv_bytes_per_token: None,
            extra_kv_bytes_per_token: 0,
            lazy_vision_weight_bytes: 0,
            gdn_layers: 48,
            gdn_conv_bytes_per_layer: 0,
            gdn_state_bytes_per_layer_bf16: 2 * MIB,
            gdn_state_bytes_per_layer_int8: 2 * MIB,
            self_spec_staging_bytes_per_lane: 0,
            resident_weight_bytes: 20 * GIB,
            joint_head_weight_bytes: 0,
            disk_backed_weight_bytes: 0,
            disk_backed_label: None,
            non_expert_weight_bytes: None,
            routed_expert_weight_bytes: None,
            moe_layer_specs: Vec::new(),
            moe_shared_staging_bytes: 0,
            bundled_speculator_bytes: 0,
            bundled_speculator_label: None,
            bundled_speculator_is_native_mtp: false,
            native_mtp_fallback_bytes: 0,
            native_mtp_fallback_label: None,
            total_download_bytes: 20 * GIB,
            asr_per_chunk_workspace_bytes: 0,
            asr_per_stream_decoder_bytes: 0,
            is_zero_copy_gguf: false,
        };
        let base_c = planner::PlannerConstraints {
            kv_format: Some(KvFormat::Bf16),
            concurrency: Some(64),
            external_drafter_bytes: 2 * GIB,
            prefix_cache_enabled: true,
            mode: planner::PlannerMode::Serve,
            lookup_window_tokens: disabled_window,
            ..planner::PlannerConstraints::default()
        };
        let dec_no_lookup = planner::plan_runtime(&host_64, &model_20g, &base_c);
        let dec_default = planner::plan_runtime(
            &host_64,
            &model_20g,
            &planner::PlannerConstraints {
                lookup_window_tokens: default_window,
                ..base_c.clone()
            },
        );
        let dec_large = planner::plan_runtime(
            &host_64,
            &model_20g,
            &planner::PlannerConstraints {
                lookup_window_tokens: large_window,
                ..base_c.clone()
            },
        );

        assert!(
            dec_default.context < dec_no_lookup.context,
            "64-concurrency 64K LookupIndex RAM must shrink auto-context (default={} vs disabled={})",
            dec_default.context,
            dec_no_lookup.context
        );
        assert!(
            dec_large.context <= dec_default.context,
            "128K LookupIndex window must shrink auto-context at least as much as 64K (128k={} vs 64k={})",
            dec_large.context,
            dec_default.context
        );
        assert!(
            dec_default.prefix_cache_budget_bytes <= dec_no_lookup.prefix_cache_budget_bytes,
            "prefix-cache budget must reflect LookupIndex reservation"
        );

        // Exact recovery when `--no-speculative-lookup` resets `lookup_window_tokens = 0`.
        let dec_recovered = planner::plan_runtime(&host_64, &model_20g, &base_c);
        assert_eq!(dec_recovered.context, dec_no_lookup.context);
        assert_eq!(
            dec_recovered.prefix_cache_budget_bytes,
            dec_no_lookup.prefix_cache_budget_bytes
        );
    }

    #[test]
    fn gpu_keepalive_defaults_on_in_serve_and_honors_flag_and_env() {
        let default_serve = parse_serve(&arguments(&["--model", "m"])).expect("default serve");
        assert!(
            default_serve.gpu_keepalive,
            "genie serve must enable gpu_keepalive by default"
        );

        let disabled_flag = parse_serve(&arguments(&["--model", "m", "--no-gpu-keepalive"]))
            .expect("--no-gpu-keepalive parses");
        assert!(
            !disabled_flag.gpu_keepalive,
            "--no-gpu-keepalive must disable gpu_keepalive"
        );

        let disabled_env = parse_serve_with_env(&arguments(&["--model", "m"]), |k| {
            (k == "GENIE_NO_GPU_KEEPALIVE").then(|| "1".to_string())
        })
        .expect("GENIE_NO_GPU_KEEPALIVE=1 parses");
        assert!(
            !disabled_env.gpu_keepalive,
            "GENIE_NO_GPU_KEEPALIVE=1 must disable gpu_keepalive"
        );

        let enabled_env = parse_serve_with_env(&arguments(&["--model", "m"]), |k| {
            (k == "GENIE_NO_GPU_KEEPALIVE").then(|| "0".to_string())
        })
        .expect("GENIE_NO_GPU_KEEPALIVE=0 parses");
        assert!(
            enabled_env.gpu_keepalive,
            "GENIE_NO_GPU_KEEPALIVE=0 must leave gpu_keepalive enabled"
        );

        assert!(SERVE_USAGE.contains("--no-gpu-keepalive"));
    }

    #[test]
    fn no_private_image_urls_defaults_off_and_honors_flag_and_env() {
        let default_serve = parse_serve(&arguments(&["--model", "m"])).expect("default serve");
        assert!(
            !default_serve.block_private_image_urls,
            "genie serve must allow local/private image URLs by default"
        );

        let blocked_flag = parse_serve(&arguments(&["--model", "m", "--no-private-image-urls"]))
            .expect("--no-private-image-urls parses");
        assert!(
            blocked_flag.block_private_image_urls,
            "--no-private-image-urls must enable private image URL blocking"
        );

        let blocked_env = parse_serve_with_env(&arguments(&["--model", "m"]), |k| {
            (k == "GENIE_NO_PRIVATE_IMAGE_URLS").then(|| "1".to_string())
        })
        .expect("GENIE_NO_PRIVATE_IMAGE_URLS=1 parses");
        assert!(
            blocked_env.block_private_image_urls,
            "GENIE_NO_PRIVATE_IMAGE_URLS=1 must enable private image URL blocking"
        );

        let allowed_env = parse_serve_with_env(&arguments(&["--model", "m"]), |k| {
            (k == "GENIE_NO_PRIVATE_IMAGE_URLS").then(|| "0".to_string())
        })
        .expect("GENIE_NO_PRIVATE_IMAGE_URLS=0 parses");
        assert!(
            !allowed_env.block_private_image_urls,
            "GENIE_NO_PRIVATE_IMAGE_URLS=0 must leave private image URLs allowed"
        );

        assert!(SERVE_USAGE.contains("--no-private-image-urls"));
    }

    #[test]
    fn inkling2_auto_context_and_generate_speculative_flags_parse_cleanly() {
        let model_dir = TempDir::new("inkling2-auto-ctx");
        let cfg = serde_json::json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 200006,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "model_max_length": 1048576,
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "d_rel": 32,
                "rel_extent": 4096,
                "log_scaling_n_floor": 4096,
                "log_scaling_alpha": 0.1,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "local_layer_ids": [0,1,2,3,4, 6,7,8,9,10, 12,13,14,15,16, 18,19,20,21,22],
                "sconv_kernel_size": 4,
                "final_logit_softcapping": 30.0,
                "sliding_window_size": 1024,
                "n_layers_per_attn_res_block": 3,
                "attn_res_normalize_values": true,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "intermediate_size": 1152,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "use_gate_bias": true,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false
                }
            }
        });
        model_dir.write("config.json", cfg.to_string().as_bytes());
        model_dir.write(
            "index.json",
            br#"{"metadata": {"total_size": 11000000000}}"#,
        );
        assert!(is_inkling2_model(model_dir.path()));
        let stops = stop_tokens(model_dir.path());
        assert!(stops.contains(&200006));

        let profile = planner::ModelProfile::from_local_dir(model_dir.path())
            .expect("probes Inkling2 ModelProfile");
        assert_eq!(profile.full_attention_layers, 8);
        assert_eq!(profile.gdn_layers, 40);
        assert_eq!(
            profile.kv_bytes_per_token(KvFormat::Bf16),
            8 * 2 * 8 * 128 * 2
        );
        assert!(
            profile.state_bytes_per_layer(KvFormat::Int8)
                < profile.state_bytes_per_layer(KvFormat::Bf16),
            "Int8 SWA state estimate ({}) must be smaller than Bf16 ({})",
            profile.state_bytes_per_layer(KvFormat::Int8),
            profile.state_bytes_per_layer(KvFormat::Bf16)
        );
        let host_64 = planner::HostProfile {
            chip_name: "Mock Apple 64G".to_string(),
            gpu_family_label: "apple10, metal4".to_string(),
            supports_tensor_ops: true,
            total_uma_bytes: 64 * GIB,
            working_set_bytes: 48 * GIB,
        };
        let plan_bf16 = planner::plan_runtime(
            &host_64,
            &profile,
            &planner::PlannerConstraints {
                kv_format: Some(KvFormat::Bf16),
                concurrency: Some(1),
                ..planner::PlannerConstraints::default()
            },
        );
        assert_eq!(plan_bf16.context % 1024, 0);

        let mut profile_16g = profile;
        profile_16g.resident_weight_bytes = 16 * GIB;
        let plan_int8 = planner::plan_runtime(
            &host_64,
            &profile_16g,
            &planner::PlannerConstraints {
                context: Some(131_072),
                kv_format: Some(KvFormat::Int8),
                concurrency: Some(2),
                external_drafter_bytes: 1536 * MIB,
                ..planner::PlannerConstraints::default()
            },
        );
        assert_eq!(plan_int8.kv_bytes_per_token, 8 * 2 * 8 * 128 + 8 * 8 * 8);
        assert!(
            plan_int8.prefix_cache_budget_bytes >= 5 * GIB,
            "64 GiB UMA Inkling2 Int8 prefix budget should exceed 5 GiB, got {} MiB",
            plan_int8.prefix_cache_budget_bytes / MIB
        );

        // Verify `generate_inkling2`'s KV config helper propagates `kv_format`, `context_limit`,
        // and `--kv-pool-bytes` into `Inkling2KvConfig`.
        let kv_cfg_int8 = build_inkling2_generate_kv_config(
            model_dir.path(),
            KvFormat::Int8,
            65_536,
            Some(2 * GIB),
        )
        .expect("builds Inkling2 generate KV config");
        assert_eq!(kv_cfg_int8.kv_format, KvFormat::Int8);
        assert_eq!(kv_cfg_int8.context_limit, 65_536);
        assert_eq!(kv_cfg_int8.max_concurrency, 1);
        assert!(kv_cfg_int8.global_pages.unwrap() >= 65_536 / DEFAULT_KV_PAGE_SIZE);
        assert!(kv_cfg_int8.local_pages.unwrap() >= 1024 / DEFAULT_KV_PAGE_SIZE + 2);

        let gen_opts = parse(&arguments(&[
            "--model",
            model_dir.path().to_str().unwrap(),
            "--prompt",
            "hello",
            "--speculative",
            "/tmp/dflash2",
        ]))
        .expect("generate --speculative parses");
        let resolved = gen_opts
            .speculative
            .into_config_for_model(model_dir.path())
            .expect("resolves")
            .expect("some drafter");
        assert_eq!(resolved.drafter, PathBuf::from("/tmp/dflash2"));
    }

    #[test]
    fn hy4_auto_context_excludes_nvme_engrams_and_uses_dsa_kv_rate() {
        let model_dir = TempDir::new("hy4-auto-ctx");
        let cfg = r#"{
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "vision_config": {
                "model_type": "hy_v4_flash",
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "out_hidden_size": 128,
                "interpolate_mode": "bilinear",
                "rope_2d_theta": 10000.0,
                "perceive_pre_norm": true,
                "min_image_size": 128,
                "max_image_size": 2048
            },
            "text_config": {
                "model_type": "hy_v4_flash",
                "vocab_size": 32,
                "hidden_size": 128,
                "intermediate_size": 256,
                "moe_intermediate_size": 64,
                "routed_expert_hidden_size": 64,
                "num_hidden_layers": 2,
                "first_k_dense_replace": 1,
                "num_attention_heads": 32,
                "num_key_value_heads": 1,
                "swa_num_attention_heads": 64,
                "head_dim": 128,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "qk_head_dim": 192,
                "v_head_dim": 128,
                "sliding_window": 512,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-5,
                "swa_pattern": [1, 0],
                "layer_types": ["sliding_attention", "deepseek_sparse_attention"],
                "mlp_layer_types": ["dense", "sparse"],
                "rope_parameters": {
                    "deepseek_sparse_attention": {
                        "rope_theta": 1000000.0,
                        "rope_type": "default",
                        "mrope_interleaved": true,
                        "mrope_section": [12, 10, 10]
                    },
                    "sliding_attention": {
                        "rope_theta": 10000.0,
                        "rope_type": "default",
                        "mrope_interleaved": true,
                        "mrope_section": [12, 10, 10]
                    }
                },
                "use_mla": true,
                "use_dsa": true,
                "gated_mla": true,
                "learnable_sink": true,
                "sandwich_norm": true,
                "use_compressed_indexer": true,
                "compressed_indexer_num_attention_heads": 32,
                "compressed_indexer_head_dim": 128,
                "compressed_indexer_compress_ratio": 4,
                "compressed_indexer_candidate_topk": 2048,
                "index_topk": 2048,
                "enable_ihc": true,
                "hc_mult": 4,
                "hc_eps": 1e-6,
                "hc_magnitude": 2.0,
                "n_routed_experts": 2,
                "num_experts_per_tok": 2,
                "n_shared_experts": 1,
                "swiglu_limit": 10.0,
                "routed_scaling_factor": 3.998,
                "norm_topk_prob": true,
                "moe_router_use_sigmoid": true,
                "moe_router_enable_expert_bias": true,
                "eos_token_id": [29, 30]
            }
        }"#;
        model_dir.write("config.json", cfg.as_bytes());

        // Write a tiny valid safetensors shard (`57,344` B GPU weights + `512` B vision)
        // alongside a 4 MiB `engrams/engram_01.safetensors` file that MUST NOT be counted.
        let tensors: &[(&str, &[usize])] = &[
            ("language_model.model.embed_tokens.weight", &[32, 128]),
            ("vision_tower.patch_embed.weight", &[16, 16]),
            (
                "language_model.model.layers.1.mlp.switch_mlp.gate_up_proj.weight",
                &[2, 128, 64],
            ),
            (
                "language_model.model.layers.1.mlp.switch_mlp.down_proj.weight",
                &[2, 64, 64],
            ),
        ];
        let mut header_map = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, shape) in tensors {
            let elems: usize = shape.iter().product();
            let byte_len = elems * 2;
            header_map.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [offset, offset + byte_len],
                }),
            );
            offset += byte_len;
        }
        let header_bytes = serde_json::Value::Object(header_map)
            .to_string()
            .into_bytes();
        let mut st_bytes = Vec::with_capacity(8 + header_bytes.len() + offset);
        st_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&header_bytes);
        st_bytes.resize(8 + header_bytes.len() + offset, 0u8);
        model_dir.write("model.safetensors", &st_bytes);

        std::fs::create_dir_all(model_dir.path().join("engrams")).unwrap();
        std::fs::write(
            model_dir.path().join("engrams/engram_01.safetensors"),
            vec![0u8; 4 * 1024 * 1024],
        )
        .unwrap();

        assert!(is_hy4_flash_model(model_dir.path()));
        let parsed_cfg = hy4_flash::Hy4Config::from_json(cfg).unwrap();
        let stops = stop_tokens(model_dir.path());
        assert!(stops.contains(&29));
        assert!(stops.contains(&30));

        let geom = patch_geometry(model_dir.path()).expect("Hy4 patch geometry");
        assert_eq!(geom.patch_size(), 16);
        assert_eq!(geom.temporal_patch_size(), 1);
        assert_eq!(geom.spatial_merge_size(), 2);

        let profile = planner::ModelProfile::from_local_dir(model_dir.path())
            .expect("probes Hy4 ModelProfile");
        assert_eq!(
            profile.resident_weight_bytes, 57_344,
            "must exclude 4 MiB engrams/*.safetensors and 512 B vision_tower.*"
        );
        assert_eq!(
            profile.kv_bytes_per_token(KvFormat::Int8),
            hy4_flash::hy4_kv_bytes_per_token(&parsed_cfg) as u64
        );
    }

    #[test]
    fn minicpm5_auto_context_stop_tokens_and_vision_refusal() {
        let model_dir = TempDir::new("minicpm5-auto-ctx");
        let cfg = r#"{
            "architectures": ["MiniCPM5MoEForCausalLM"],
            "model_type": "minicpm5_moe",
            "bos_token_id": 0,
            "eos_token_id": [1, 130073],
            "pad_token_id": 1,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "moe_intermediate_size": 512,
            "num_hidden_layers": 28,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "max_position_embeddings": 524288,
            "vocab_size": 130560,
            "n_routed_experts": 160,
            "n_shared_experts": 1,
            "num_experts_per_tok": 16,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "use_gated_attention": true,
            "tie_word_embeddings": false
        }"#;
        model_dir.write("config.json", cfg.as_bytes());
        assert!(is_minicpm5_model(model_dir.path()));

        let stops = stop_tokens(model_dir.path());
        assert!(stops.contains(&1));
        assert!(stops.contains(&130_073));

        let err = patch_geometry(model_dir.path()).unwrap_err();
        assert!(err.contains("text-only"));

        let parsed_cfg = minicpm5::MiniCpm5Config::load(model_dir.path()).unwrap();
        let profile = planner::ModelProfile::from_local_dir(model_dir.path())
            .expect("probes MiniCPM5 ModelProfile");
        assert_eq!(profile.full_attention_layers, 28);
        assert_eq!(profile.kv_heads, 2);
        assert_eq!(profile.head_dim, 128);
        assert_eq!(profile.gdn_layers, 0);
        assert_eq!(
            profile.kv_bytes_per_token(KvFormat::Bf16),
            minicpm5::minicpm5_kv_bytes_per_token(&parsed_cfg, KvFormat::Bf16) as u64
        );
    }

    #[test]
    fn qwen4_model_detection_auto_context_excludes_ple_disk_bytes_and_parses_vision_geometry() {
        let model_dir = TempDir::new("qwen4_auto_ctx");
        let cfg = r#"{
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "eos_token_id": [248044, 248046],
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "indexer_num_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 64,
                "indexer_budget": 1024,
                "indexer_compress_ratio": 4,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "norm_topk_prob": true,
                "hc_count": 4,
                "hc_lowrank": 512,
                "ple_layer_ids": [2],
                "ple_embed_dim": 1024,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 4,
                "ngram_vocab_size_base": 128,
                "make_ngram_vocab_size_divisible_by": 16,
                "split_ngram_parts": 1,
                "seed": 42,
                "output_gate_type": "sigmoid",
                "eos_token_id": [248044, 248046],
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [11, 11, 10],
                    "mrope_interleaved": true
                }
            },
            "vision_config": {
                "model_type": "qwen4_moe_vision",
                "depth": 27,
                "hidden_size": 1152,
                "num_heads": 16,
                "intermediate_size": 4304,
                "out_hidden_size": 2048,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "in_channels": 3,
                "num_position_embeddings": 2304
            }
        }"#;
        model_dir.write("config.json", cfg.as_bytes());

        // Write a safetensors shard containing 16 KiB of GPU weight + 2 MiB of offloaded PLE table.
        let mut header_map = serde_json::Map::new();
        let gpu_bytes = 16 * 1024usize;
        let ple_bytes = 2 * 1024 * 1024usize;
        header_map.insert(
            "model.language_model.embed_tokens.weight".to_string(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": [16, 512],
                "data_offsets": [0, gpu_bytes],
            }),
        );
        header_map.insert(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight".to_string(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": [1024, 1024],
                "data_offsets": [gpu_bytes, gpu_bytes + ple_bytes],
            }),
        );
        let header_bytes = serde_json::Value::Object(header_map)
            .to_string()
            .into_bytes();
        let mut st_bytes = Vec::with_capacity(8 + header_bytes.len() + gpu_bytes + ple_bytes);
        st_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&header_bytes);
        st_bytes.resize(8 + header_bytes.len() + gpu_bytes + ple_bytes, 0u8);
        model_dir.write("model.safetensors", &st_bytes);

        assert!(is_qwen4_model(model_dir.path()));

        let stops = stop_tokens(model_dir.path());
        assert!(stops.contains(&248044));
        assert!(stops.contains(&248046));

        let geom = patch_geometry(model_dir.path()).expect("Qwen4 patch geometry");
        assert_eq!(geom.patch_size(), 16);
        assert_eq!(geom.temporal_patch_size(), 2);
        assert_eq!(geom.spatial_merge_size(), 2);

        let profile = planner::ModelProfile::from_local_dir(model_dir.path())
            .expect("probes Qwen4 ModelProfile");
        assert_eq!(
            profile.resident_weight_bytes, gpu_bytes as u64,
            "Qwen4 UMA planner must exclude offloaded mmap ple_disk_bytes ({ple_bytes} B)"
        );
        assert_eq!(profile.disk_backed_weight_bytes, ple_bytes as u64);
        assert_eq!(profile.full_attention_layers, 1);
        assert_eq!(profile.gdn_layers, 3);
        assert_eq!(profile.kv_heads, 2);
        assert_eq!(profile.head_dim, 256);
    }

    #[test]
    fn hf_flags_parse_validate_mutual_exclusion_and_honor_env_precedence() {
        // Basic serve & generate parsing with --model-hf and --speculative-hf.
        let serve_hf = parse_serve(&arguments(&[
            "--model-hf",
            "gpustack/Qwen3.8-27B-Genie/q5-dynamic@main",
            "--speculative-hf",
            "gpustack/DFlash2-Draft@rev42",
        ]))
        .expect("serve --model-hf and --speculative-hf parse");
        assert_eq!(
            serve_hf.model,
            Some(ModelSource::HfRepo(
                hub::parse_hf_repo_spec("gpustack/Qwen3.8-27B-Genie/q5-dynamic@main").unwrap()
            ))
        );
        assert_eq!(
            serve_hf.speculative.drafter_hf,
            Some(hub::parse_hf_repo_spec("gpustack/DFlash2-Draft@rev42").unwrap())
        );
        assert!(serve_hf.speculative.drafter.is_none());

        let gen_hf = parse(&arguments(&[
            "--model-hf",
            "owner/model/a/b",
            "--prompt",
            "hello",
            "--speculative-hf",
            "owner/drafter",
            "--speculative-auto",
        ]))
        .expect("generate --model-hf and --speculative-hf with knob parse");
        assert_eq!(
            gen_hf.model,
            ModelSource::HfRepo(hub::parse_hf_repo_spec("owner/model/a/b").unwrap())
        );
        assert_eq!(
            gen_hf.speculative.drafter_hf,
            Some(hub::parse_hf_repo_spec("owner/drafter").unwrap())
        );
        assert!(gen_hf.speculative.automatic);

        // Legacy --model-hf-repo is NOT supported.
        let legacy_err = parse_serve(&arguments(&["--model-hf-repo", "owner/repo"]))
            .expect_err("--model-hf-repo must be rejected");
        assert!(
            legacy_err.contains("unknown option '--model-hf-repo'"),
            "got {legacy_err:?}"
        );

        // Empty-boot `serve` succeeds with `model == None`; `generate` still requires one.
        let empty_serve =
            parse_serve(&arguments(&[])).expect("empty-boot serve without model must succeed");
        assert!(empty_serve.model.is_none());
        let missing_gen = parse(&arguments(&["--prompt", "hi"]))
            .expect_err("missing model in generate must fail");
        assert!(
            missing_gen.contains("--model") && missing_gen.contains("--model-hf"),
            "missing generate error must name both flags: {missing_gen}"
        );

        // Mutual exclusion: --model and --model-hf cannot be combined.
        for err in [
            parse_serve(&arguments(&[
                "--model",
                "/local",
                "--model-hf",
                "owner/repo",
            ]))
            .expect_err("serve --model + --model-hf must fail"),
            parse(&arguments(&[
                "--model",
                "/local",
                "--model-hf",
                "owner/repo",
                "--prompt",
                "hi",
            ]))
            .expect_err("generate --model + --model-hf must fail"),
        ] {
            assert!(
                err.contains("--model") && err.contains("--model-hf"),
                "mutual exclusion error must name both flags: {err}"
            );
        }

        // Mutual exclusion: --speculative and --speculative-hf cannot be combined.
        for err in [
            parse_serve(&arguments(&[
                "--model",
                "/local",
                "--speculative",
                "/draft",
                "--speculative-hf",
                "owner/draft",
            ]))
            .expect_err("serve --speculative + --speculative-hf must fail"),
            parse(&arguments(&[
                "--model",
                "/local",
                "--prompt",
                "hi",
                "--speculative",
                "/draft",
                "--speculative-hf",
                "owner/draft",
            ]))
            .expect_err("generate --speculative + --speculative-hf must fail"),
        ] {
            assert!(
                err.contains("--speculative") && err.contains("--speculative-hf"),
                "speculative mutual exclusion error must name both flags: {err}"
            );
        }

        // Mutual exclusion: --no-speculative cannot be combined with --speculative-hf.
        for err in [
            parse_serve(&arguments(&[
                "--model",
                "/local",
                "--no-speculative",
                "--speculative-hf",
                "owner/draft",
            ]))
            .expect_err("serve --no-speculative + --speculative-hf must fail"),
            parse(&arguments(&[
                "--model",
                "/local",
                "--prompt",
                "hi",
                "--no-speculative",
                "--speculative-hf",
                "owner/draft",
            ]))
            .expect_err("generate --no-speculative + --speculative-hf must fail"),
        ] {
            assert!(
                err.contains("--no-speculative") && err.contains("--speculative-hf"),
                "error must name both flags: {err}"
            );
        }

        // Invalid HF repo specs fail immediately at CLI parse time.
        let invalid_spec = parse_serve(&arguments(&["--model-hf", "owner/../escape"]))
            .expect_err("traversal spec must fail at parse time");
        assert!(invalid_spec.contains("--model-hf"), "got {invalid_spec:?}");

        // Env fallback: GENIE_MODEL_HF and GENIE_SPECULATIVE_HF work without CLI flags.
        let hf_env = |name: &str| match name {
            "GENIE_MODEL_HF" => Some("owner/model/q5-dynamic".to_string()),
            "GENIE_SPECULATIVE_HF" => Some("owner/drafter".to_string()),
            "GENIE_PROMPT" => Some("hi".to_string()),
            _ => None,
        };
        let serve_from_env =
            parse_serve_with_env(&[], hf_env).expect("serve reads GENIE_MODEL_HF + SPECULATIVE_HF");
        assert_eq!(
            serve_from_env.model,
            Some(ModelSource::HfRepo(
                hub::parse_hf_repo_spec("owner/model/q5-dynamic").unwrap()
            ))
        );
        assert_eq!(
            serve_from_env.speculative.drafter_hf,
            Some(hub::parse_hf_repo_spec("owner/drafter").unwrap())
        );
        let gen_from_env =
            parse_with_env(&[], hf_env).expect("generate reads GENIE_MODEL_HF + SPECULATIVE_HF");
        assert_eq!(
            gen_from_env.model,
            ModelSource::HfRepo(hub::parse_hf_repo_spec("owner/model/q5-dynamic").unwrap())
        );
        assert_eq!(
            gen_from_env.speculative.drafter_hf,
            Some(hub::parse_hf_repo_spec("owner/drafter").unwrap())
        );

        // CLI --model overrides GENIE_MODEL_HF, and CLI --speculative overrides GENIE_SPECULATIVE_HF.
        let cli_local_overrides = parse_serve_with_env(
            &arguments(&["--model", "/cli/local", "--speculative", "/cli/drafter"]),
            hf_env,
        )
        .expect("CLI local flags override HF env vars");
        assert_eq!(
            cli_local_overrides.model,
            Some(ModelSource::LocalDir(PathBuf::from("/cli/local")))
        );
        assert_eq!(
            cli_local_overrides.speculative.drafter,
            Some(PathBuf::from("/cli/drafter"))
        );
        assert!(cli_local_overrides.speculative.drafter_hf.is_none());

        // CLI --model-hf overrides GENIE_MODEL, and CLI --speculative-hf overrides GENIE_SPECULATIVE.
        let local_env = |name: &str| match name {
            "GENIE_MODEL" => Some("/env/local".to_string()),
            "GENIE_SPECULATIVE" => Some("/env/drafter".to_string()),
            "GENIE_PROMPT" => Some("hi".to_string()),
            _ => None,
        };
        let cli_hf_overrides = parse_with_env(
            &arguments(&[
                "--model-hf",
                "owner/cli-model",
                "--speculative-hf",
                "owner/cli-drafter",
            ]),
            local_env,
        )
        .expect("CLI HF flags override local env vars");
        assert_eq!(
            cli_hf_overrides.model,
            ModelSource::HfRepo(hub::parse_hf_repo_spec("owner/cli-model").unwrap())
        );
        assert!(cli_hf_overrides.speculative.drafter.is_none());
        assert_eq!(
            cli_hf_overrides.speculative.drafter_hf,
            Some(hub::parse_hf_repo_spec("owner/cli-drafter").unwrap())
        );

        // Conflicting env vars without a CLI override return a clear error.
        let both_model_env = |name: &str| match name {
            "GENIE_MODEL" => Some("/env/local".to_string()),
            "GENIE_MODEL_HF" => Some("owner/repo".to_string()),
            _ => None,
        };
        let env_conflict = parse_serve_with_env(&[], both_model_env)
            .expect_err("setting both GENIE_MODEL and GENIE_MODEL_HF must fail");
        assert!(
            env_conflict.contains("GENIE_MODEL") && env_conflict.contains("GENIE_MODEL_HF"),
            "got {env_conflict:?}"
        );

        // SERVE_USAGE and GENERATE_USAGE document --model-hf and --speculative-hf, and omit --model-hf-repo.
        let combined = all_usage_text();
        assert!(SERVE_USAGE.contains("--model-hf"));
        assert!(SERVE_USAGE.contains("--speculative-hf"));
        assert!(GENERATE_USAGE.contains("--model-hf"));
        assert!(GENERATE_USAGE.contains("--speculative-hf"));
        assert!(!combined.contains("--model-hf-repo"));
    }

    #[test]
    fn no_async_schedule_parses_in_generate_and_serve_with_env_precedence() {
        let gen_default =
            parse(&arguments(&["--model", "m", "--prompt", "hi"])).expect("generate default");
        assert!(!gen_default.disable_async_schedule);

        let gen_cli = parse(&arguments(&[
            "--model",
            "m",
            "--prompt",
            "hi",
            "--no-async-schedule",
        ]))
        .expect("generate --no-async-schedule");
        assert!(gen_cli.disable_async_schedule);

        let gen_env = parse_with_env(&arguments(&["--model", "m", "--prompt", "hi"]), |k| {
            (k == "GENIE_NO_ASYNC_SCHEDULE").then(|| "1".to_string())
        })
        .expect("generate GENIE_NO_ASYNC_SCHEDULE=1");
        assert!(gen_env.disable_async_schedule);

        let serve_default = parse_serve(&arguments(&["--model", "m"])).expect("serve default");
        assert!(!serve_default.disable_async_schedule);

        let serve_cli = parse_serve(&arguments(&["--model", "m", "--no-async-schedule"]))
            .expect("serve --no-async-schedule");
        assert!(serve_cli.disable_async_schedule);

        let serve_env = parse_serve_with_env(&arguments(&["--model", "m"]), |k| {
            (k == "GENIE_NO_ASYNC_SCHEDULE").then(|| "true".to_string())
        })
        .expect("serve GENIE_NO_ASYNC_SCHEDULE=true");
        assert!(serve_env.disable_async_schedule);

        // `--mask-eos-on-ignore-eos` / `GENIE_MASK_EOS_ON_IGNORE_EOS` in generate and serve.
        assert!(!gen_default.mask_eos_on_ignore_eos);
        assert!(!serve_default.mask_eos_on_ignore_eos);
        assert!(
            parse(&arguments(&[
                "--model",
                "m",
                "--prompt",
                "hi",
                "--mask-eos-on-ignore-eos"
            ]))
            .expect("generate --mask-eos-on-ignore-eos")
            .mask_eos_on_ignore_eos
        );
        assert!(
            parse_with_env(&arguments(&["--model", "m", "--prompt", "hi"]), |k| {
                (k == "GENIE_MASK_EOS_ON_IGNORE_EOS").then(|| "1".to_string())
            })
            .expect("generate GENIE_MASK_EOS_ON_IGNORE_EOS=1")
            .mask_eos_on_ignore_eos
        );
        assert!(
            parse_serve(&arguments(&["--model", "m", "--mask-eos-on-ignore-eos"]))
                .expect("serve --mask-eos-on-ignore-eos")
                .mask_eos_on_ignore_eos
        );
        assert!(
            parse_serve_with_env(&arguments(&["--model", "m"]), |k| {
                (k == "GENIE_MASK_EOS_ON_IGNORE_EOS").then(|| "true".to_string())
            })
            .expect("serve GENIE_MASK_EOS_ON_IGNORE_EOS=true")
            .mask_eos_on_ignore_eos
        );

        for gated in [
            "background checkpoint assembly",
            "ANE co-prefill",
            "ViT prefetch",
            "Hy4-flash Engram",
            "mid-forward non-blocking splits",
        ] {
            assert_eq!(
                GENERATE_USAGE.matches(gated).count() + SERVE_USAGE.matches(gated).count(),
                2,
                "both generate and serve --no-async-schedule help blocks must list '{gated}'"
            );
        }
    }

    #[test]
    fn finish_serve_and_shutdown_runs_on_ok_and_err_teardown() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build test tokio runtime");

        let ok_calls = Arc::new(AtomicUsize::new(0));
        let ok_calls_worker = Arc::clone(&ok_calls);
        let ok_res = rt.block_on(finish_serve_and_shutdown(async { Ok(()) }, move || {
            ok_calls_worker.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(ok_res, Ok(()));
        assert_eq!(ok_calls.load(Ordering::SeqCst), 1);

        let err_calls = Arc::new(AtomicUsize::new(0));
        let err_calls_worker = Arc::clone(&err_calls);
        let err_res = rt.block_on(finish_serve_and_shutdown(
            async { Err("listener failed".to_string()) },
            move || {
                err_calls_worker.fetch_add(1, Ordering::SeqCst);
            },
        ));
        assert_eq!(err_res, Err("listener failed".to_string()));
        assert_eq!(err_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn no_expert_streaming_parses_in_generate_and_serve_with_env_precedence() {
        let gen_default =
            parse(&arguments(&["--model", "m", "--prompt", "hi"])).expect("generate default");
        assert!(!gen_default.disable_expert_streaming);

        let gen_cli = parse(&arguments(&[
            "--model",
            "m",
            "--prompt",
            "hi",
            "--no-expert-streaming",
        ]))
        .expect("generate --no-expert-streaming");
        assert!(gen_cli.disable_expert_streaming);

        let gen_env = parse_with_env(&arguments(&["--model", "m", "--prompt", "hi"]), |k| {
            (k == "GENIE_NO_EXPERT_STREAMING").then(|| "1".to_string())
        })
        .expect("generate GENIE_NO_EXPERT_STREAMING=1");
        assert!(gen_env.disable_expert_streaming);

        let gen_env_off_cli_on = parse_with_env(
            &arguments(&["--model", "m", "--prompt", "hi", "--no-expert-streaming"]),
            |k| (k == "GENIE_NO_EXPERT_STREAMING").then(|| "0".to_string()),
        )
        .expect("generate CLI overrides falsy env");
        assert!(gen_env_off_cli_on.disable_expert_streaming);

        let serve_default = parse_serve(&arguments(&["--model", "m"])).expect("serve default");
        assert!(!serve_default.disable_expert_streaming);

        let serve_cli = parse_serve(&arguments(&["--model", "m", "--no-expert-streaming"]))
            .expect("serve --no-expert-streaming");
        assert!(serve_cli.disable_expert_streaming);

        let serve_env = parse_serve_with_env(&arguments(&["--model", "m"]), |k| {
            (k == "GENIE_NO_EXPERT_STREAMING").then(|| "true".to_string())
        })
        .expect("serve GENIE_NO_EXPERT_STREAMING=true");
        assert!(serve_env.disable_expert_streaming);

        let serve_env_off_cli_on = parse_serve_with_env(
            &arguments(&["--model", "m", "--no-expert-streaming"]),
            |k| (k == "GENIE_NO_EXPERT_STREAMING").then(|| "false".to_string()),
        )
        .expect("serve CLI overrides falsy env");
        assert!(serve_env_off_cli_on.disable_expert_streaming);

        assert!(SERVE_USAGE.contains("--no-expert-streaming"));
        assert!(GENERATE_USAGE.contains("--no-expert-streaming"));
        assert!(SERVE_USAGE.contains("GENIE_EXPERT_CACHE_BYTES"));
    }

    #[test]
    fn parse_byte_size_handles_units_case_insensitively_and_rejects_bad_inputs() {
        assert_eq!(parse_byte_size("4294967296"), Ok(4_294_967_296));
        assert_eq!(parse_byte_size(" 512b "), Ok(512));
        assert_eq!(parse_byte_size("512B"), Ok(512));
        assert_eq!(parse_byte_size("4K"), Ok(4 * 1024));
        assert_eq!(parse_byte_size("4kb"), Ok(4 * 1024));
        assert_eq!(parse_byte_size("4KiB"), Ok(4 * 1024));
        assert_eq!(parse_byte_size("3500M"), Ok(3500 * 1024 * 1024));
        assert_eq!(parse_byte_size("512mb"), Ok(512 * 1024 * 1024));
        assert_eq!(parse_byte_size("512MiB"), Ok(512 * 1024 * 1024));
        assert_eq!(parse_byte_size("4G"), Ok(4 * 1024 * 1024 * 1024));
        assert_eq!(parse_byte_size("4gb"), Ok(4 * 1024 * 1024 * 1024));
        assert_eq!(parse_byte_size("4GiB"), Ok(4 * 1024 * 1024 * 1024));
        assert_eq!(parse_byte_size("2T"), Ok(2 * 1024 * 1024 * 1024 * 1024));
        assert_eq!(parse_byte_size("2tb"), Ok(2 * 1024 * 1024 * 1024 * 1024));
        assert_eq!(parse_byte_size("2TiB"), Ok(2 * 1024 * 1024 * 1024 * 1024));

        for bad in [
            "",
            "   ",
            "0",
            "0G",
            "-4G",
            "4.5G",
            "G",
            "10PB",
            "abc",
            "16777216T",
            "999999999999999999999999999999",
        ] {
            assert!(
                parse_byte_size(bad).is_err(),
                "expected error for byte size {bad:?}"
            );
        }
    }

    #[test]
    fn resolve_expert_residency_policy_handles_auto_force_cap_and_conflicts() {
        assert_eq!(
            resolve_expert_residency_policy(false, None),
            Ok(inkling2::ExpertResidencyPolicy::Auto)
        );
        assert_eq!(
            resolve_expert_residency_policy(false, Some("   ")),
            Ok(inkling2::ExpertResidencyPolicy::Auto)
        );
        assert_eq!(
            resolve_expert_residency_policy(true, None),
            Ok(inkling2::ExpertResidencyPolicy::ForceResident)
        );
        assert_eq!(
            resolve_expert_residency_policy(true, Some("")),
            Ok(inkling2::ExpertResidencyPolicy::ForceResident)
        );
        assert_eq!(
            resolve_expert_residency_policy(false, Some("4GiB")),
            Ok(inkling2::ExpertResidencyPolicy::CappedBytes(
                4 * GIB as usize
            ))
        );
        let conflict = resolve_expert_residency_policy(true, Some("4G"))
            .expect_err("combining --no-expert-streaming and GENIE_EXPERT_CACHE_BYTES must fail");
        assert!(
            conflict
                .contains("--no-expert-streaming cannot be combined with GENIE_EXPERT_CACHE_BYTES"),
            "got {conflict:?}"
        );
        let invalid = resolve_expert_residency_policy(false, Some("0G"))
            .expect_err("zero cap must be rejected");
        assert!(invalid.contains(EXPERT_CACHE_BYTES_ENV), "got {invalid:?}");
    }

    #[test]
    fn moe_streaming_auto_context_and_uma_warnings_budget_against_effective_residency() {
        let host_64 = planner::HostProfile {
            chip_name: "Mock Apple 64G".to_string(),
            gpu_family_label: "apple10, metal4".to_string(),
            supports_tensor_ops: true,
            total_uma_bytes: 64 * GIB,
            working_set_bytes: 48 * GIB,
        };
        let make_inkling_profile = |non_exp: u64, routed: u64| {
            let num_layers = 24usize;
            let num_experts = 128usize;
            let bpe = (routed / (num_layers * num_experts) as u64).max(1) as usize;
            let exact_routed = (num_layers * num_experts * bpe) as u64;
            planner::ModelProfile {
                source_label: "mock:inkling2".to_string(),
                is_remote: false,
                kind: server::engine::ModelKind::Generation,
                architecture: planner::ModelArchitecture::Inkling2Loop,
                supports_vision: true,
                supports_video: false,
                quant_label: "Q4G64".to_string(),
                max_position_embeddings: 1_048_576,
                full_attention_layers: 8,
                kv_heads: 8,
                head_dim: 128,
                fixed_kv_bytes_per_token: None,
                extra_kv_bytes_per_token: 0,
                lazy_vision_weight_bytes: 0,
                gdn_layers: 40,
                gdn_conv_bytes_per_layer: 0,
                gdn_state_bytes_per_layer_bf16: 2 * MIB,
                gdn_state_bytes_per_layer_int8: 2 * MIB,
                self_spec_staging_bytes_per_lane: 0,
                resident_weight_bytes: non_exp.saturating_add(exact_routed),
                joint_head_weight_bytes: 0,
                disk_backed_weight_bytes: 0,
                disk_backed_label: None,
                non_expert_weight_bytes: Some(non_exp),
                routed_expert_weight_bytes: Some(exact_routed),
                moe_layer_specs: vec![
                    blocks::LayerExpertSpec {
                        num_experts,
                        top_k: 8,
                        bytes_per_expert: bpe,
                        visit_weight: 1,
                    };
                    num_layers
                ],
                moe_shared_staging_bytes: 0,
                bundled_speculator_bytes: 0,
                bundled_speculator_label: None,
                bundled_speculator_is_native_mtp: false,
                native_mtp_fallback_bytes: 0,
                native_mtp_fallback_label: None,
                total_download_bytes: non_exp.saturating_add(exact_routed),
                asr_per_chunk_workspace_bytes: 0,
                asr_per_stream_decoder_bytes: 0,
                is_zero_copy_gguf: false,
            }
        };

        // 1. Model that fits cleanly in UMA (16 GiB Inkling-2-Mini on 64 GiB) opens
        //    in default-lazy Identity-Slot Mode (`expert_streaming_expected = true`, full capacity)
        //    when post-context headroom covers all routed experts (e.g. INT8 KV or Generate).
        let fits_model = make_inkling_profile(3 * GIB, 13 * GIB);
        let fits_plan = planner::plan_runtime(
            &host_64,
            &fits_model,
            &planner::PlannerConstraints {
                kv_format: Some(KvFormat::Int8),
                ..planner::PlannerConstraints::default()
            },
        );
        assert!(fits_plan.expert_streaming_expected);
        assert!(fits_plan.expert_identity_full_capacity);
        assert!(fits_plan.fits_safe_budget);
        assert_eq!(fits_plan.warning, None);

        // 2. Oversized MoE (85 GiB disk, 7.5 GiB non-expert, 77.5 GiB experts) on 64 GiB UMA
        //    under Auto: streams cleanly, does NOT collapse context to 1024, and emits NO warning.
        let oversized = make_inkling_profile(7 * GIB + 512 * MIB, 77 * GIB + 512 * MIB);
        let auto_plan = planner::plan_runtime(
            &host_64,
            &oversized,
            &planner::PlannerConstraints::default(),
        );
        assert!(auto_plan.expert_streaming_expected);
        assert!(!auto_plan.expert_identity_full_capacity);
        assert!(
            auto_plan.context > 1024,
            "oversized streamed MoE must not collapse context to 1024, got {}",
            auto_plan.context
        );
        assert_eq!(
            auto_plan.warning, None,
            "oversized streamed MoE under Auto must not emit false OOM warning"
        );

        // 3. Same oversized MoE under ForceResident (--no-expert-streaming) MUST emit UMA warning.
        let forced_plan = planner::plan_runtime(
            &host_64,
            &oversized,
            &planner::PlannerConstraints {
                expert_residency: blocks::ExpertResidencyPolicy::ForceResident,
                ..planner::PlannerConstraints::default()
            },
        );
        assert!(!forced_plan.expert_streaming_expected);
        assert!(!forced_plan.fits_safe_budget);
        assert!(
            forced_plan
                .warning
                .as_deref()
                .is_some_and(|w| w.contains("exceed safe UMA budget")),
            "ForceResident on oversized MoE must emit UMA warning"
        );

        // 4. CappedBytes(4 GiB) on 16 GiB model budgets 3 GiB trunk + 4 GiB pool.
        let capped_plan = planner::plan_runtime(
            &host_64,
            &fits_model,
            &planner::PlannerConstraints {
                expert_residency: blocks::ExpertResidencyPolicy::CappedBytes(4 * GIB as usize),
                ..planner::PlannerConstraints::default()
            },
        );
        assert!(capped_plan.expert_streaming_expected);
        assert_eq!(capped_plan.expert_pool_budget_bytes, Some(4 * GIB));

        // 5. Impossible model where non-expert trunk alone exceeds UMA STILL emits UMA warning
        // under both Auto and CappedBytes.
        let impossible = make_inkling_profile(52 * GIB, 38 * GIB);
        for policy in [
            blocks::ExpertResidencyPolicy::Auto,
            blocks::ExpertResidencyPolicy::CappedBytes(4 * GIB as usize),
        ] {
            let plan = planner::plan_runtime(
                &host_64,
                &impossible,
                &planner::PlannerConstraints {
                    expert_residency: policy,
                    mode: planner::PlannerMode::Generate,
                    concurrency: Some(1),
                    prefix_cache_enabled: false,
                    ..planner::PlannerConstraints::default()
                },
            );
            assert!(!plan.fits_safe_budget);
            assert!(
                plan.warning.is_some(),
                "non-expert trunk exceeding safe UMA must emit UMA warning for {policy:?}"
            );
        }
    }

    #[test]
    fn discover_model_speculator_probes_hy4_dfly_and_honors_no_speculative() {
        let dir = std::env::temp_dir().join(format!("genie-hy4-dfly-cli-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("dfly")).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type": "hy_v4_flash", "text_config": {"model_type": "hy_v4_flash"}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("dfly/config.json"),
            r#"{"model_type": "hy_v4_flash_dfly"}"#,
        )
        .unwrap();
        std::fs::write(dir.join("dfly/model.safetensors"), b"weights").unwrap();

        let found = discover_model_speculator(&dir).expect("should auto-discover dfly/");
        assert_eq!(found, dir.join("dfly"));

        // `speculative_config.model` custom subdir takes precedence over default `dfly/`.
        std::fs::create_dir_all(dir.join("custom_draft")).unwrap();
        std::fs::write(
            dir.join("custom_draft/config.json"),
            r#"{"model_type": "hy_v4_flash_dfly"}"#,
        )
        .unwrap();
        std::fs::write(dir.join("custom_draft/model.safetensors"), b"weights").unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type": "hy_v4_flash", "speculative_config": {"model": "custom_draft"}}"#,
        )
        .unwrap();
        assert_eq!(
            discover_model_speculator(&dir),
            Some(dir.join("custom_draft"))
        );

        // Genie `<model>/speculator/` convention takes highest precedence.
        std::fs::create_dir_all(dir.join("speculator")).unwrap();
        std::fs::write(
            dir.join("speculator/config.json"),
            r#"{"model_type": "hy_v4_flash_dfly"}"#,
        )
        .unwrap();
        std::fs::write(dir.join("speculator/model.safetensors"), b"weights").unwrap();
        assert_eq!(
            discover_model_speculator(&dir),
            Some(dir.join("speculator"))
        );

        let flags_default = SpeculativeFlags::default();
        let cfg = flags_default
            .into_config_for_model(&dir)
            .unwrap()
            .expect("fail-open speculator config");
        assert_eq!(cfg.drafter, dir.join("speculator"));
        assert!(cfg.fail_open);

        let flags_off = SpeculativeFlags {
            disabled: true,
            ..Default::default()
        };
        assert!(flags_off.into_config_for_model(&dir).unwrap().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn draft_model_flag_alias_and_qwen4_bundled_speculator_discovery() {
        assert!(SERVE_USAGE.contains("--draft-model"));

        let serve_opts = parse_serve(&arguments(&[
            "--model",
            "/tmp/qwen4",
            "--draft-model",
            "/tmp/qwen4-dflash2",
        ]))
        .expect("serve --draft-model parses");
        assert_eq!(
            serve_opts.speculative.drafter.as_deref(),
            Some(std::path::Path::new("/tmp/qwen4-dflash2"))
        );

        let gen_opts = parse(&arguments(&[
            "--model",
            "/tmp/qwen4",
            "--draft-model",
            "/tmp/qwen4-dflash2",
            "--prompt",
            "hi",
        ]))
        .expect("generate --draft-model parses");
        assert_eq!(
            gen_opts.speculative.drafter.as_deref(),
            Some(std::path::Path::new("/tmp/qwen4-dflash2"))
        );

        // GGUF DSpark drafter file validation accepts valid `.gguf` and safetensors dirs,
        // rejects non-dflash `.gguf` files, and rejects `--speculative-hf` on GGUF models.
        let tmp = TempDir::new("dspark-cli-val");
        let valid_dir = tmp.path().join("safetensors_drafter");
        std::fs::create_dir_all(&valid_dir).unwrap();
        assert!(validate_local_drafter_path(&valid_dir).is_ok());

        let bad_file = tmp.path().join("not-a-drafter.txt");
        std::fs::write(&bad_file, b"hello").unwrap();
        assert!(validate_local_drafter_path(&bad_file).is_err());

        let bad_gguf = tmp.path().join("corrupt.gguf");
        std::fs::write(&bad_gguf, b"not-gguf").unwrap();
        assert!(validate_local_drafter_path(&bad_gguf).is_err());

        let fake_model_gguf = tmp.path().join("generic-model-00001-of-00005.gguf");
        std::fs::write(&fake_model_gguf, b"placeholder").unwrap();
        let hf_spec = hub::parse_hf_repo_spec("org/dspark-gguf").unwrap();
        let hf_err = reject_speculative_hf_for_gguf_model(&fake_model_gguf, Some(&hf_spec))
            .expect_err("--speculative-hf must reject GGUF model targets");
        assert!(hf_err.contains("--speculative <path/to/drafter.gguf>"));

        // Combining --draft-model + --no-speculative is rejected at config resolution,
        // and combining --draft-model + --speculative-hf is rejected at parse time.
        let conflicting_serve = parse_serve(&arguments(&[
            "--model",
            "/tmp/qwen4",
            "--draft-model",
            "/tmp/qwen4-dflash2",
            "--no-speculative",
        ]))
        .expect(
            "serve defers local --draft-model + --no-speculative check to into_config_for_model",
        );
        assert!(conflicting_serve
            .speculative
            .into_config_for_model(std::path::Path::new("/tmp/qwen4"))
            .is_err());
        assert!(parse_serve(&arguments(&[
            "--model",
            "/tmp/qwen4",
            "--draft-model",
            "/tmp/qwen4-dflash2",
            "--speculative-hf",
            "RadixArk/Qwen4-35B-A3B-Dflash2",
        ]))
        .is_err());

        // Bundled `<qwen4_dir>/speculator/` auto-discovers with fail_open=true and respects --no-speculative.
        let dir = std::env::temp_dir().join(format!("genie-qwen4-spec-cli-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("speculator")).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("speculator/config.json"),
            r#"{"architectures": ["DFlash2DraftModel"], "model_type": "qwen3"}"#,
        )
        .unwrap();
        std::fs::write(dir.join("speculator/model.safetensors"), b"weights").unwrap();

        let auto_cfg = SpeculativeFlags::default()
            .into_config_for_model(&dir)
            .unwrap()
            .expect("auto-discover qwen4 speculator/");
        assert_eq!(auto_cfg.drafter, dir.join("speculator"));
        assert!(auto_cfg.fail_open);

        let explicit_cfg = serve_opts
            .speculative
            .into_config_for_model(&dir)
            .unwrap()
            .expect("explicit --draft-model overrides bundled speculator/");
        assert_eq!(
            explicit_cfg.drafter,
            std::path::PathBuf::from("/tmp/qwen4-dflash2")
        );
        assert!(!explicit_cfg.fail_open);

        let off_cfg = SpeculativeFlags {
            disabled: true,
            ..Default::default()
        }
        .into_config_for_model(&dir)
        .unwrap();
        assert!(off_cfg.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dflash2_bundled_speculator_discovery_precedence_traversal_empty_fallthrough_and_budget() {
        assert!(SERVE_USAGE.contains("<model>/speculator/"));
        assert!(SERVE_USAGE.contains("<model>/dflash2/"));
        assert!(PLAN_USAGE.contains("<model>/speculator/"));
        assert!(PLAN_USAGE.contains("<model>/dflash2/"));

        let root = TempDir::new("dflash2-unified");
        let outside = root.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("config.json"), b"{}").unwrap();
        std::fs::write(outside.join("model.safetensors"), b"weights").unwrap();

        let dir = root.path().join("cyber-frost");
        std::fs::create_dir_all(dir.join("dflash2")).unwrap();
        std::fs::create_dir_all(dir.join("speculator")).unwrap();
        std::fs::write(dir.join("model.safetensors"), vec![0u8; 4096]).unwrap();

        let qwen4_cfg = |spec_model: Option<&str>| {
            let mut val = serde_json::json!({
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen4_moe",
                    "hidden_size": 2048,
                    "intermediate_size": 512,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "vocab_size": 248320,
                    "max_position_embeddings": 1048576,
                    "rms_norm_eps": 1e-6,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "qwen_sparse_attention"],
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 32,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 4,
                    "num_experts": 16,
                    "num_experts_per_tok": 4,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512
                }
            });
            if let Some(m) = spec_model {
                val["speculative_config"] = serde_json::json!({ "model": m });
            }
            val.to_string()
        };

        // Empty/weightless `speculator/` (config.json only, no weights) + unsafe `../outside`
        // must fall through to valid `dflash2/` (754 MiB).
        std::fs::write(dir.join("config.json"), qwen4_cfg(Some("../outside"))).unwrap();
        std::fs::write(dir.join("speculator/config.json"), b"{}").unwrap();
        std::fs::write(
            dir.join("dflash2/config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"model_type":"qwen3"}"#,
        )
        .unwrap();
        let dflash_weights = std::fs::File::create(dir.join("dflash2/model.safetensors")).unwrap();
        dflash_weights.set_len(754 * MIB).unwrap();

        assert_eq!(discover_model_speculator(&dir), Some(dir.join("dflash2")));

        // `ModelProfile::from_local_dir` and `RealModelLoader` budget the 754 MiB `dflash2/` drafter.
        let profile = planner::ModelProfile::from_local_dir(&dir)
            .expect("ModelProfile probes bundled dflash2/");
        assert_eq!(profile.bundled_speculator_bytes, 754 * MIB);

        let loader = RealModelLoader::default();
        let validated = <RealModelLoader as registry::ModelLoader>::validate(
            &loader,
            "cyber-frost",
            &arguments(&["--model", dir.to_str().unwrap()]),
        )
        .expect("RealModelLoader::validate accepts bundled dflash2/");
        assert!(validated.default_context.unwrap() > 0);

        // `generate` and `serve` auto-discover `dflash2/` fail-open, and honor `--no-speculative` & `--draft-model`.
        let gen_opts = parse(&arguments(&[
            "--model",
            dir.to_str().unwrap(),
            "--prompt",
            "hi",
        ]))
        .unwrap();
        let gen_cfg = gen_opts
            .speculative
            .into_config_for_model(&dir)
            .unwrap()
            .expect("generate auto-discovers dflash2/");
        assert_eq!(gen_cfg.drafter, dir.join("dflash2"));
        assert!(gen_cfg.fail_open);

        let no_spec_opts = parse_serve(&arguments(&[
            "--model",
            dir.to_str().unwrap(),
            "--no-speculative",
        ]))
        .unwrap();
        assert!(no_spec_opts
            .speculative
            .into_config_for_model(&dir)
            .unwrap()
            .is_none());

        let draft_opts = parse_serve(&arguments(&[
            "--model",
            dir.to_str().unwrap(),
            "--draft-model",
            "/tmp/explicit-dflash2",
        ]))
        .unwrap();
        let draft_cfg = draft_opts
            .speculative
            .into_config_for_model(&dir)
            .unwrap()
            .expect("explicit --draft-model overrides dflash2/");
        assert_eq!(draft_cfg.drafter, PathBuf::from("/tmp/explicit-dflash2"));
        assert!(!draft_cfg.fail_open);

        // 0-byte `.safetensors` in `speculator/` also falls through to `dflash2/`.
        std::fs::write(dir.join("speculator/model.safetensors"), b"").unwrap();
        assert_eq!(discover_model_speculator(&dir), Some(dir.join("dflash2")));

        // Absolute path in `speculative_config.model` is rejected too.
        std::fs::write(
            dir.join("config.json"),
            qwen4_cfg(Some(outside.to_str().unwrap())),
        )
        .unwrap();
        assert_eq!(discover_model_speculator(&dir), Some(dir.join("dflash2")));

        // Valid relative `speculative_config.model` beats `dflash2/`.
        std::fs::create_dir_all(dir.join("custom_draft")).unwrap();
        std::fs::write(dir.join("custom_draft/config.json"), b"{}").unwrap();
        std::fs::write(dir.join("custom_draft/model.safetensors"), b"weights").unwrap();
        std::fs::write(dir.join("config.json"), qwen4_cfg(Some("custom_draft"))).unwrap();
        assert_eq!(
            discover_model_speculator(&dir),
            Some(dir.join("custom_draft"))
        );

        // Non-empty `speculator/` beats both `speculative_config.model` and `dflash2/`.
        std::fs::write(dir.join("speculator/model.safetensors"), b"weights").unwrap();
        assert_eq!(
            discover_model_speculator(&dir),
            Some(dir.join("speculator"))
        );
    }

    fn all_usage_text() -> String {
        [
            TOP_LEVEL_USAGE,
            PLAN_USAGE,
            GENERATE_USAGE,
            SERVE_USAGE,
            START_USAGE,
            STOP_USAGE,
            PS_USAGE,
            LOGS_USAGE,
            MODEL_USAGE,
            MODEL_LS_USAGE,
            MODEL_RM_USAGE,
            CACHE_USAGE,
            CACHE_LS_USAGE,
            CACHE_RM_USAGE,
            ATTACH_USAGE,
            DETACH_USAGE,
        ]
        .join("\n")
    }

    #[test]
    fn top_level_help_lists_only_subcommands_and_subcommand_help_is_scoped() {
        for sub in [
            "plan",
            "generate",
            "transcribe",
            "serve",
            "start",
            "attach",
            "detach",
            "stop",
            "ps",
            "logs",
            "model",
            "cache",
        ] {
            assert!(
                TOP_LEVEL_USAGE.contains(sub),
                "TOP_LEVEL_USAGE must list subcommand '{sub}'"
            );
            assert!(
                subcommand_usage(sub).is_some(),
                "subcommand_usage must return dedicated help for '{sub}'"
            );
        }
        assert_eq!(subcommand_usage("status"), None);
        assert_eq!(subcommand_usage("list"), None);
        assert_eq!(subcommand_usage("ls"), None);
        assert_eq!(subcommand_usage("purge"), None);
        assert!(
            !TOP_LEVEL_USAGE.contains("--prefix-cache-hot-bytes"),
            "TOP_LEVEL_USAGE must stay compact and omit subcommand flags"
        );
        assert!(
            !TOP_LEVEL_USAGE.contains("--max-tokens"),
            "TOP_LEVEL_USAGE must omit generate-only flags"
        );
        assert!(PS_USAGE.contains("--watch"));
        assert!(MODEL_USAGE.contains("genie model"));
        assert!(MODEL_USAGE.contains("pull"));
        assert!(MODEL_USAGE.contains("<name>"));
        assert!(MODEL_LS_USAGE.contains("genie model [ls]"));
        assert!(MODEL_PULL_USAGE.contains("genie model pull"));
        assert!(MODEL_RM_USAGE.contains("genie model rm"));
        assert!(CACHE_USAGE.contains("genie cache"));
        assert!(CACHE_LS_USAGE.contains("genie cache [ls]"));
        assert!(CACHE_RM_USAGE.contains("genie cache rm"));

        // `genie model pull` argument validation (matches attach/serve `--model-hf` contract).
        let pull_ok = parse_model_pull_cli_with_env(
            &arguments(&[
                "--model-hf",
                "gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic",
            ]),
            |_| None,
        )
        .unwrap();
        assert_eq!(
            pull_ok.model.to_string(),
            "gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic"
        );
        assert!(pull_ok.drafter.is_none());

        let pull_with_drafter = parse_model_pull_cli_with_env(
            &arguments(&[
                "--model-hf",
                "owner/model/q4@main",
                "--speculative-hf",
                "owner/drafter@rev1",
            ]),
            |_| None,
        )
        .unwrap();
        assert_eq!(pull_with_drafter.model.to_string(), "owner/model/q4@main");
        assert_eq!(
            pull_with_drafter.drafter.unwrap().to_string(),
            "owner/drafter@rev1"
        );

        let pull_from_env = parse_model_pull_cli_with_env(&[], |k| match k {
            "GENIE_MODEL_HF" => Some("owner/env-model".to_string()),
            "GENIE_SPECULATIVE_HF" => Some("owner/env-drafter".to_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(pull_from_env.model.to_string(), "owner/env-model");
        assert_eq!(
            pull_from_env.drafter.unwrap().to_string(),
            "owner/env-drafter"
        );

        // Missing `--model-hf`, positional args without `--model-hf`, unknown flags, and invalid specs fail.
        assert!(parse_model_pull_cli_with_env(&[], |_| None).is_err());
        assert!(parse_model_pull_cli_with_env(
            &arguments(&["gpustack/Swift-Qwen4-35B-A3B-MLX-4bit-dynamic"]),
            |_| None
        )
        .is_err());
        assert!(parse_model_pull_cli_with_env(&arguments(&["--model-hf"]), |_| None).is_err());
        assert!(
            parse_model_pull_cli_with_env(&arguments(&["--model-hf", "not-a-repo"]), |_| None)
                .is_err()
        );
        assert!(parse_model_pull_cli_with_env(
            &arguments(&["--model-hf", "owner/repo", "--bogus"]),
            |_| None
        )
        .is_err());

        // `genie model rm` argument validation.
        let rm_ok = parse_model_rm_cli(&arguments(&["owner/model-a", "-y"])).unwrap();
        assert_eq!(rm_ok.names, vec!["owner/model-a"]);
        assert!(!rm_ok.all);
        assert!(rm_ok.yes);
        let rm_all = parse_model_rm_cli(&arguments(&["--all"])).unwrap();
        assert!(rm_all.all);
        assert!(rm_all.names.is_empty());
        assert!(!rm_all.yes);
        assert!(parse_model_rm_cli(&arguments(&["--all", "owner/model-a"])).is_err());
        assert!(parse_model_rm_cli(&arguments(&["--all", ""])).is_err());
        assert!(parse_model_rm_cli(&arguments(&["--control-socket", "  ", "--all"])).is_err());
        assert!(parse_model_rm_cli(&[]).is_err());
        assert!(parse_model_rm_cli(&arguments(&["--bogus"])).is_err());
        assert!(parse_model_rm_cli(&arguments(&["--force", "owner/model-a"])).is_err());
        assert!(run(&["model".to_string()]).is_ok());
        assert!(run(&["model".to_string(), "--help".to_string()]).is_ok());
        assert!(run(&["model".to_string(), "ls".to_string(), "--help".to_string()]).is_ok());
        assert!(run(&["model".to_string(), "--bogus".to_string()]).is_err());
        assert!(run(&[
            "model".to_string(),
            "definitely-nonexistent-model-xyz".to_string()
        ])
        .is_err());
        let extra_pos_err =
            run(&["model".to_string(), "foo".to_string(), "bar".to_string()]).unwrap_err();
        assert!(
            extra_pos_err.contains("unexpected argument 'bar'"),
            "unexpected error: {extra_pos_err}"
        );
        let extra_opt_err = run(&[
            "model".to_string(),
            "foo".to_string(),
            "--unknown".to_string(),
        ])
        .unwrap_err();
        assert!(
            extra_opt_err.contains("unknown option '--unknown'"),
            "unexpected error: {extra_opt_err}"
        );
        assert!(run(&[
            "model".to_string(),
            "pull".to_string(),
            "--help".to_string()
        ])
        .is_ok());
        assert!(run(&["model".to_string(), "rm".to_string(), "--help".to_string()]).is_ok());
        assert!(run(&["cache".to_string()]).is_ok());
        assert!(run(&["cache".to_string(), "--help".to_string()]).is_ok());
        assert!(run(&["cache".to_string(), "ls".to_string(), "--help".to_string()]).is_ok());
        assert!(run(&["cache".to_string(), "--bogus".to_string()]).is_err());
        assert!(run(&["cache".to_string(), "rm".to_string(), "--help".to_string()]).is_ok());
    }

    #[test]
    fn parse_cache_cli_handles_ls_rm_all_yes_and_rejects_invalid() {
        assert_eq!(parse_cache_ls_cli(&[]).unwrap(), CacheLsCli::default());
        assert_eq!(
            parse_cache_ls_cli(&arguments(&[
                "-w",
                "--interval",
                "500ms",
                "--prefix-cache-cold-dir",
                "/tmp/custom-cold",
            ]))
            .unwrap(),
            CacheLsCli {
                watch: true,
                interval: Duration::from_millis(500),
                cold_dir: Some(PathBuf::from("/tmp/custom-cold")),
            }
        );
        assert!(parse_cache_ls_cli(&arguments(&["--interval", "50ms"])).is_err());
        assert!(parse_cache_ls_cli(&arguments(&["--interval"])).is_err());
        assert!(parse_cache_ls_cli(&arguments(&["--unknown"])).is_err());
        assert!(parse_cache_ls_cli(&arguments(&["--prefix-cache-cold-dir"])).is_err());

        let rm_one = parse_cache_rm_cli(&arguments(&["55f5d8360430", "-y"])).unwrap();
        assert_eq!(rm_one.targets, vec!["55f5d8360430"]);
        assert!(!rm_one.all);
        assert!(rm_one.yes);

        let rm_all = parse_cache_rm_cli(&arguments(&[
            "--all",
            "--yes",
            "--prefix-cache-cold-dir",
            "/tmp/custom-cold",
        ]))
        .unwrap();
        assert!(rm_all.all);
        assert!(rm_all.yes);
        assert!(rm_all.targets.is_empty());
        assert_eq!(rm_all.cold_dir, Some(PathBuf::from("/tmp/custom-cold")));

        assert!(parse_cache_rm_cli(&[]).is_err());
        assert!(parse_cache_rm_cli(&arguments(&["--all", "55f5d8360430"])).is_err());
        assert!(parse_cache_rm_cli(&arguments(&["--unknown"])).is_err());
        assert!(
            parse_cache_rm_cli(&arguments(&["--prefix-cache-cold-dir", "  ", "--all"])).is_err()
        );
        assert!(parse_cache_rm_cli(&arguments(&["--control-socket", "", "--all"])).is_err());
    }

    #[test]
    fn start_stop_ps_usage_and_argument_validation() {
        assert!(START_USAGE.contains("genie start"));
        assert!(PS_USAGE.contains("genie ps"));
        assert!(STOP_USAGE.contains("genie stop"));

        // Default serve/start host is `0.0.0.0` and served model name is `"genie"`.
        let default_host = parse_serve(&arguments(&["--model", "/tmp/model"])).unwrap();
        assert_eq!(default_host.host, "0.0.0.0");
        assert_eq!(default_host.served_model_name, "genie");

        // `--served-model-name` honors CLI override, `GENIE_SERVED_MODEL_NAME`, and rejects blanks.
        let from_env = parse_serve_with_env(&arguments(&["--model", "/tmp/model"]), |k| match k {
            "GENIE_SERVED_MODEL_NAME" => Some("my-qwen".to_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(from_env.served_model_name, "my-qwen");

        let cli_over_env = parse_serve_with_env(
            &arguments(&["--model", "/tmp/model", "--served-model-name", "coder"]),
            |k| match k {
                "GENIE_SERVED_MODEL_NAME" => Some("my-qwen".to_string()),
                _ => None,
            },
        )
        .unwrap();
        assert_eq!(cli_over_env.served_model_name, "coder");

        assert!(parse_serve(&arguments(&[
            "--model",
            "/tmp/model",
            "--served-model-name",
            "   "
        ]))
        .is_err());

        // `start` shares `serve`'s exact CLI validation contract.
        let ok = validate_start_arguments(
            &[
                "--model-hf".to_string(),
                "gpustack/Qwen3.8-27B-Coder390/q5-dynamic".to_string(),
                "--host".to_string(),
                "0.0.0.0".to_string(),
                "--port".to_string(),
                "9000".to_string(),
                "--concurrency".to_string(),
                "4".to_string(),
            ],
            |_| None,
        )
        .expect("valid serve args pass start validation");
        assert_eq!(ok.host, "0.0.0.0");
        assert_eq!(ok.port, 9000);
        assert_eq!(ok.concurrency, 4);

        // Empty boot (`genie start` / `genie serve` with no `--model`/`--model-hf`) succeeds.
        let empty = validate_start_arguments(&[], |_| None).expect("empty start succeeds");
        assert!(empty.model.is_none());
        assert!(validate_start_arguments(&["--bogus-flag".to_string()], |_| None).is_err());
        assert!(validate_start_arguments(
            &[
                "--model".to_string(),
                "/nonexistent/genie/model/dir".to_string(),
            ],
            |_| None,
        )
        .is_err());

        // `attach` and `detach` CLI parsing and validation.
        let cwd = PathBuf::from("/tmp");
        let attached = parse_attach_cli(
            &arguments(&[
                "--served-model-name",
                "qwen4",
                "--model-hf",
                "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                "--preload",
                "--replace",
                "--idle-timeout",
                "5m",
            ]),
            &cwd,
            |_| None,
        )
        .expect("valid attach args parse");
        assert_eq!(attached.served_model_name, "qwen4");
        assert!(attached.preload);
        assert!(attached.replace);
        assert!(attached.model_arguments.contains(&"--model-hf".to_string()));
        assert!(parse_attach_cli(
            &arguments(&["--model-hf", "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic"]),
            &cwd,
            |_| None,
        )
        .is_err());
        assert!(
            parse_attach_cli(&arguments(&["--served-model-name", "qwen4"]), &cwd, |_| {
                None
            })
            .is_err()
        );
        // Server-only flags like `--log-level` and empty `--control-socket` are rejected on attach.
        assert!(parse_attach_cli(
            &arguments(&[
                "--served-model-name",
                "qwen4",
                "--model-hf",
                "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                "--log-level",
                "debug",
            ]),
            &cwd,
            |_| None,
        )
        .is_err());
        assert!(parse_attach_cli(
            &arguments(&[
                "--served-model-name",
                "qwen4",
                "--model-hf",
                "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                "--control-socket",
                "   ",
            ]),
            &cwd,
            |_| None,
        )
        .is_err());
        // Client-side per-model `GENIE_*` env flags materialize into self-contained `model_arguments`.
        let from_env =
            parse_attach_cli(
                &arguments(&["--served-model-name", "qwen4"]),
                &cwd,
                |k| match k {
                    "GENIE_MODEL_HF" => Some("gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic".to_string()),
                    "GENIE_KV_FORMAT" => Some("int8".to_string()),
                    _ => None,
                },
            )
            .expect("env-backed attach materializes per-model args");
        assert!(from_env.model_arguments.contains(&"--model-hf".to_string()));
        assert!(from_env
            .model_arguments
            .contains(&"--kv-format".to_string()));

        let detached_flag =
            parse_detach_cli(&arguments(&["--served-model-name", "qwen4"]), |_| None).unwrap();
        assert_eq!(detached_flag.served_model_name.as_deref(), Some("qwen4"));
        assert!(!detached_flag.all);
        let detached_pos = parse_detach_cli(&arguments(&["qwen4"]), |_| None).unwrap();
        assert_eq!(detached_pos.served_model_name.as_deref(), Some("qwen4"));
        let detached_all = parse_detach_cli(&arguments(&["--all"]), |_| None).unwrap();
        assert!(detached_all.all);
        assert!(detached_all.served_model_name.is_none());
        assert!(parse_detach_cli(&arguments(&["--all", "qwen4"]), |_| None).is_err());
        assert!(parse_detach_cli(&[], |_| None).is_err());

        // `stop`, `ps`, `attach`, and `detach` accept `--help`.
        assert!(run(&["plan".to_string(), "--help".to_string()]).is_ok());
        assert!(run(&["stop".to_string(), "--help".to_string()]).is_ok());
        assert!(run(&["ps".to_string(), "--help".to_string()]).is_ok());
        assert!(run(&["start".to_string(), "--help".to_string()]).is_ok());
        assert!(run(&["attach".to_string(), "--help".to_string()]).is_ok());
        assert!(run(&["detach".to_string(), "--help".to_string()]).is_ok());
        assert!(run(&["stop".to_string(), "--unknown".to_string()]).is_err());
        assert!(run(&["ps".to_string(), "--unknown".to_string()]).is_err());
    }

    #[test]
    fn attach_and_detach_cli_parse_agent_flags_strip_before_model_args_and_fast_fail() {
        let cwd = PathBuf::from("/tmp");

        // Repeatable, comma-separated, `--agent=<val>`, and case-insensitive parsing on attach.
        let attached = parse_attach_cli(
            &arguments(&[
                "--served-model-name",
                "qwen4",
                "--model-hf",
                "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                "--agent",
                "Pi,qwen",
                "--agent=codex,pi",
            ]),
            &cwd,
            |_| None,
        )
        .expect("attach with --agent parses");
        assert_eq!(
            attached.agents.explicit,
            vec![
                agent_config::AgentTarget::Pi,
                agent_config::AgentTarget::Qwen,
                agent_config::AgentTarget::Codex,
            ]
        );
        assert!(!attached.agents.include_installed_all);
        // `--agent` must be stripped before building `AttachRequest.arguments`.
        assert!(
            !attached
                .model_arguments
                .iter()
                .any(|arg| arg == "--agent" || arg.starts_with("--agent=")),
            "--agent leaked into model_arguments: {:?}",
            attached.model_arguments
        );

        // Fast-fail on invalid `--agent` values on attach.
        for bad in [
            vec![
                "--served-model-name",
                "qwen4",
                "--model-hf",
                "org/repo",
                "--agent",
            ],
            vec![
                "--served-model-name",
                "qwen4",
                "--model-hf",
                "org/repo",
                "--agent",
                "",
            ],
            vec![
                "--served-model-name",
                "qwen4",
                "--model-hf",
                "org/repo",
                "--agent=",
            ],
            vec![
                "--served-model-name",
                "qwen4",
                "--model-hf",
                "org/repo",
                "--agent",
                "pi,",
            ],
            vec![
                "--served-model-name",
                "qwen4",
                "--model-hf",
                "org/repo",
                "--agent",
                ",qwen",
            ],
            vec![
                "--served-model-name",
                "qwen4",
                "--model-hf",
                "org/repo",
                "--agent",
                "pi,,qwen",
            ],
            vec![
                "--served-model-name",
                "qwen4",
                "--model-hf",
                "org/repo",
                "--agent",
                "cursor",
            ],
        ] {
            assert!(
                parse_attach_cli(&arguments(&bad), &cwd, |_| None).is_err(),
                "expected attach parse failure for {bad:?}"
            );
        }

        // Detach accepts `--agent <val>` and `--agent=<val>` with model name or `--all`.
        let detached = parse_detach_cli(
            &arguments(&["qwen4", "--agent", "kimi-code", "--agent=Claude-Code,all"]),
            |_| None,
        )
        .expect("detach with --agent parses");
        assert_eq!(detached.served_model_name.as_deref(), Some("qwen4"));
        assert!(detached.agents.include_installed_all);
        assert_eq!(
            detached.agents.explicit,
            vec![
                agent_config::AgentTarget::KimiCode,
                agent_config::AgentTarget::ClaudeCode,
            ]
        );

        // Passing `--agent` on detach without model or `--all` fails with existing validation error.
        let detach_missing = parse_detach_cli(&arguments(&["--agent", "pi"]), |_| None)
            .expect_err("detach --agent without model or --all must fail");
        assert!(detach_missing.contains("--served-model-name"));

        // Invalid `--agent` on detach fails fast.
        assert!(parse_detach_cli(&arguments(&["--all", "--agent", "cursor"]), |_| None).is_err());
        assert!(parse_detach_cli(&arguments(&["--all", "--agent=pi,"]), |_| None).is_err());

        // Help text documents `--agent` and all target names.
        for target in ["pi", "codex", "claude-code", "kimi-code", "qwen", "all"] {
            assert!(ATTACH_USAGE.contains("--agent") && ATTACH_USAGE.contains(target));
            assert!(DETACH_USAGE.contains("--agent") && DETACH_USAGE.contains(target));
        }
    }

    #[test]
    fn attach_pre_rpc_agent_validation_rejects_incompatible_local_model_kinds() {
        let cwd = PathBuf::from("/tmp");

        // 1. Local Transcription (cohere_asr_v2) directory fails fast for any `--agent`.
        let asr_dir = TempDir::new("attach_pre_rpc_asr");
        asr_dir.write(
            "config.json",
            br#"{"model_type":"cohere_asr_v2","architectures":["CohereAsrV2ForConditionalGeneration"]}"#,
        );
        let asr_str = asr_dir.path().to_string_lossy().to_string();
        for target in ["pi", "all", "codex"] {
            let parsed = parse_attach_cli(
                &arguments(&[
                    "--served-model-name",
                    "asr",
                    "--model",
                    &asr_str,
                    "--agent",
                    target,
                ]),
                &cwd,
                |_| None,
            )
            .expect("asr attach parses");
            let err = validate_attach_agents_pre_rpc(&parsed)
                .expect_err("pre-RPC validation must reject transcription model with --agent");
            assert!(err.contains("transcription"));
        }

        // 2. Local Decision (Clef) directory accepts `pi` and `all`, rejects `codex` and `pi,codex`.
        let clef_dir = TempDir::new("attach_pre_rpc_clef");
        clef_dir.write(
            "config.json",
            br#"{"model_type":"qwen3_5","hidden_size":64,"num_hidden_layers":1}"#,
        );
        let head_cfg = joint_schema::JointHeadConfig {
            hidden_size: 64,
            width: 8,
            routing_layers: 1,
            layers: 1,
            heads: 2,
            feedforward: 16,
        };
        clef_dir.write(
            joint_schema::JOINT_HEAD_CONFIG_FILE,
            serde_json::to_string(&head_cfg).unwrap().as_bytes(),
        );
        let mut jh_header = serde_json::Map::new();
        let mut jh_offset = 0usize;
        for (name, shape) in head_cfg.expected_tensors() {
            let elems: usize = shape.iter().product::<usize>().max(1);
            let byte_len = elems * 2;
            jh_header.insert(
                name,
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [jh_offset, jh_offset + byte_len],
                }),
            );
            jh_offset += byte_len;
        }
        let jh_header_bytes = serde_json::Value::Object(jh_header)
            .to_string()
            .into_bytes();
        let mut head_payload = Vec::with_capacity(8 + jh_header_bytes.len() + jh_offset);
        head_payload.extend_from_slice(&(jh_header_bytes.len() as u64).to_le_bytes());
        head_payload.extend_from_slice(&jh_header_bytes);
        head_payload.resize(8 + jh_header_bytes.len() + jh_offset, 0u8);
        clef_dir.write(joint_schema::JOINT_HEAD_WEIGHTS_FILE, &head_payload);
        let clef_str = clef_dir.path().to_string_lossy().to_string();

        for allowed in ["pi", "all", "pi,all"] {
            let parsed = parse_attach_cli(
                &arguments(&[
                    "--served-model-name",
                    "clef",
                    "--model",
                    &clef_str,
                    "--agent",
                    allowed,
                ]),
                &cwd,
                |_| None,
            )
            .expect("clef attach parses");
            validate_attach_agents_pre_rpc(&parsed).unwrap_or_else(|err| {
                panic!("expected '{allowed}' to be accepted for Decision: {err}")
            });
        }
        for rejected in ["codex", "pi,codex", "qwen"] {
            let parsed = parse_attach_cli(
                &arguments(&[
                    "--served-model-name",
                    "clef",
                    "--model",
                    &clef_str,
                    "--agent",
                    rejected,
                ]),
                &cwd,
                |_| None,
            )
            .expect("clef attach parses");
            let err = validate_attach_agents_pre_rpc(&parsed)
                .expect_err("expected non-pi explicit agent to fail pre-RPC for Decision");
            assert!(err.contains("only 'pi'"));
        }
    }

    #[test]
    fn parse_plan_cli_supports_hf_positional_overrides_and_rejects_conflicts() {
        let hf = parse_plan_cli(&arguments(&[
            "--model-hf",
            "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
            "--context",
            "131072",
            "--kv-format",
            "int8",
            "--concurrency",
            "2",
            "--json",
        ]))
        .expect("valid plan CLI");
        assert!(matches!(hf.model, ModelSource::HfRepo(_)));
        assert_eq!(hf.context, Some(131_072));
        assert_eq!(hf.kv_format, Some(KvFormat::Int8));
        assert_eq!(hf.concurrency, Some(2));
        assert!(hf.json);

        let pos = parse_plan_cli(&arguments(&[
            "gpustack/MiniCPM5-15B-A2.5B-MLX-5bit-dynamic",
        ]))
        .expect("positional HF repo");
        assert!(matches!(pos.model, ModelSource::HfRepo(_)));
        assert!(!pos.json);

        assert!(parse_plan_cli(&arguments(&[])).is_err());
        assert!(parse_plan_cli(&arguments(&[
            "--model-hf",
            "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
            "--concurrency",
            "0",
        ]))
        .is_err());
        assert!(parse_plan_cli(&arguments(&[
            "--model-hf",
            "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
            "--no-speculative",
            "--speculative-hf",
            "RadixArk/Qwen4-35B-A3B-Dflash2",
        ]))
        .is_err());
    }

    #[test]
    fn serve_options_tracks_explicit_versus_auto_knobs() {
        let auto = parse_serve(&arguments(&[
            "--model-hf",
            "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
        ]))
        .expect("auto serve flags");
        assert!(!auto.kv_format_explicit);
        assert!(!auto.activation_format_explicit);
        assert!(!auto.cached_state_format_explicit);
        assert!(!auto.concurrency_explicit);

        let explicit = parse_serve_with_env(
            &arguments(&[
                "--model-hf",
                "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                "--kv-format",
                "int8",
                "--concurrency",
                "4",
            ]),
            |k| match k {
                "GENIE_ACTIVATION_FORMAT" => Some("auto".to_string()),
                "GENIE_CACHED_STATE_FORMAT" => Some("exact".to_string()),
                _ => None,
            },
        )
        .expect("explicit CLI + env flags");
        assert!(explicit.kv_format_explicit);
        assert!(explicit.activation_format_explicit);
        assert!(explicit.cached_state_format_explicit);
        assert!(explicit.concurrency_explicit);
        assert_eq!(explicit.kv_format, KvFormat::Int8);
        assert_eq!(explicit.activation_format, engine::ActivationFormat::Auto);
        assert_eq!(
            explicit.cached_state_format,
            engine::CachedStateFormat::Exact
        );
        assert_eq!(explicit.concurrency, 4);
    }

    #[test]
    fn max_images_cli_and_env_parsing_defaults_overrides_and_rejects_invalid() {
        // Default is 16 (`engine::DEFAULT_MAX_IMAGES`).
        let default_opts =
            parse_serve(&arguments(&["--model", "m"])).expect("default serve options parse");
        assert_eq!(default_opts.max_images, engine::DEFAULT_MAX_IMAGES);
        assert_eq!(default_opts.max_images, 16);

        // Explicit CLI `--max-images 32` is accepted.
        let cli_32 = parse_serve(&arguments(&["--model", "m", "--max-images", "32"]))
            .expect("--max-images 32 parses");
        assert_eq!(cli_32.max_images, 32);

        // `GENIE_MAX_IMAGES=24` populates `max_images`, and CLI overrides env.
        let env_24 = parse_serve_with_env(&arguments(&["--model", "m"]), |k| match k {
            "GENIE_MAX_IMAGES" => Some("24".to_string()),
            _ => None,
        })
        .expect("GENIE_MAX_IMAGES=24 parses");
        assert_eq!(env_24.max_images, 24);

        let cli_over_env = parse_serve_with_env(
            &arguments(&["--model", "m", "--max-images", "40"]),
            |k| match k {
                "GENIE_MAX_IMAGES" => Some("24".to_string()),
                _ => None,
            },
        )
        .expect("CLI --max-images overrides GENIE_MAX_IMAGES");
        assert_eq!(cli_over_env.max_images, 40);

        // `0` and non-numeric values are rejected with clear errors naming `--max-images`.
        let err_zero = parse_serve(&arguments(&["--model", "m", "--max-images", "0"]))
            .expect_err("--max-images 0 must fail");
        assert!(
            err_zero.contains("--max-images") && err_zero.contains("at least 1"),
            "unexpected zero error: {err_zero}"
        );

        let err_env_zero = parse_serve_with_env(&arguments(&["--model", "m"]), |k| match k {
            "GENIE_MAX_IMAGES" => Some("0".to_string()),
            _ => None,
        })
        .expect_err("GENIE_MAX_IMAGES=0 must fail");
        assert!(
            err_env_zero.contains("--max-images"),
            "unexpected env zero error: {err_env_zero}"
        );

        let err_nan = parse_serve(&arguments(&["--model", "m", "--max-images", "abc"]))
            .expect_err("--max-images abc must fail");
        assert!(
            err_nan.contains("--max-images") && err_nan.contains("number"),
            "unexpected non-numeric error: {err_nan}"
        );

        let err_env_nan = parse_serve_with_env(&arguments(&["--model", "m"]), |k| match k {
            "GENIE_MAX_IMAGES" => Some("nope".to_string()),
            _ => None,
        })
        .expect_err("GENIE_MAX_IMAGES=nope must fail");
        assert!(
            err_env_nan.contains("--max-images"),
            "unexpected env non-numeric error: {err_env_nan}"
        );

        // `genie attach` accepts and materializes `--max-images 32` cleanly.
        let attach = parse_attach_cli(
            &arguments(&[
                "--served-model-name",
                "clef-2",
                "--model-hf",
                "Cloudflare/clef-2",
                "--max-images",
                "32",
            ]),
            Path::new("/tmp"),
            |_| None,
        )
        .expect("genie attach with --max-images 32 parses");
        let reparsed = parse_serve(&attach.model_arguments).expect("reparse attach args");
        assert_eq!(reparsed.max_images, 32);
    }

    #[test]
    fn qwen4_decision_auto_context_includes_joint_head_and_excludes_ple_and_refuses_generate() {
        let model_dir = TempDir::new("qwen4-clef-autocontext");
        let cfg = r#"{
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "eos_token_id": [248044, 248046],
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "max_position_embeddings": 1048576,
                "rms_norm_eps": 1e-6,
                "full_attention_interval": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "indexer_num_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "hc_count": 4,
                "hc_lowrank": 256,
                "ple_layer_ids": [2],
                "ple_embed_dim": 1024,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 4,
                "ngram_vocab_size_base": 128,
                "make_ngram_vocab_size_divisible_by": 16,
                "split_ngram_parts": 1,
                "seed": 42,
                "output_gate_type": "sigmoid",
                "eos_token_id": [248044, 248046],
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [11, 11, 10],
                    "mrope_interleaved": true
                }
            }
        }"#;
        model_dir.write("config.json", cfg.as_bytes());

        // Write backbone shard with 16 KiB GPU weight + 2 MiB offloaded PLE table.
        let mut header_map = serde_json::Map::new();
        let gpu_bytes = 16 * 1024usize;
        let ple_bytes = 2 * 1024 * 1024usize;
        header_map.insert(
            "model.language_model.embed_tokens.weight".to_string(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": [16, 512],
                "data_offsets": [0, gpu_bytes],
            }),
        );
        header_map.insert(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight".to_string(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": [1024, 1024],
                "data_offsets": [gpu_bytes, gpu_bytes + ple_bytes],
            }),
        );
        let header_bytes = serde_json::Value::Object(header_map)
            .to_string()
            .into_bytes();
        let mut st_bytes = Vec::with_capacity(8 + header_bytes.len() + gpu_bytes + ple_bytes);
        st_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&header_bytes);
        st_bytes.resize(8 + header_bytes.len() + gpu_bytes + ple_bytes, 0u8);
        model_dir.write("model.safetensors", &st_bytes);

        // Attach `joint_head_config.json` (hidden_size=2048) + valid `joint_head.safetensors`.
        let head_cfg = joint_schema::JointHeadConfig {
            hidden_size: 2048,
            width: 16,
            routing_layers: 1,
            layers: 1,
            heads: 2,
            feedforward: 32,
        };
        model_dir.write(
            joint_schema::JOINT_HEAD_CONFIG_FILE,
            serde_json::to_string(&head_cfg).unwrap().as_bytes(),
        );
        let mut jh_header = serde_json::Map::new();
        let mut jh_offset = 0usize;
        for (name, shape) in head_cfg.expected_tensors() {
            let elems: usize = shape.iter().product::<usize>().max(1);
            let byte_len = elems * 2;
            jh_header.insert(
                name,
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [jh_offset, jh_offset + byte_len],
                }),
            );
            jh_offset += byte_len;
        }
        let jh_header_bytes = serde_json::Value::Object(jh_header)
            .to_string()
            .into_bytes();
        let mut head_payload = Vec::with_capacity(8 + jh_header_bytes.len() + jh_offset);
        head_payload.extend_from_slice(&(jh_header_bytes.len() as u64).to_le_bytes());
        head_payload.extend_from_slice(&jh_header_bytes);
        head_payload.resize(8 + jh_header_bytes.len() + jh_offset, 0u8);
        model_dir.write(joint_schema::JOINT_HEAD_WEIGHTS_FILE, &head_payload);

        // 1. Pre-wake `detect_model_kind` identifies Decision and `guard_generate_model_dir` refuses.
        assert_eq!(
            detect_model_kind(model_dir.path()).expect("detect qwen4 decision kind"),
            server::engine::ModelKind::Decision
        );
        let gen_err = guard_generate_model_dir(model_dir.path())
            .expect_err("genie generate must refuse Qwen4 Decision checkpoint");
        assert!(
            gen_err.contains("Decision") && gen_err.contains("/v1/systemone"),
            "unexpected generate refusal: {gen_err}"
        );

        // 2. `ModelProfile::from_local_dir` includes `joint_head.safetensors` while excluding `ple_disk_bytes`.
        let profile = planner::ModelProfile::from_local_dir(model_dir.path())
            .expect("probe Qwen4 decision ModelProfile");
        assert_eq!(
            profile.resident_weight_bytes,
            (gpu_bytes + head_payload.len()) as u64,
            "Qwen4 decision ModelProfile must include joint_head.safetensors and exclude PLE disk bytes"
        );
        assert_eq!(profile.disk_backed_weight_bytes, ple_bytes as u64);
    }

    #[test]
    fn max_audio_bytes_cli_and_env_parsing_defaults_overrides_and_rejects_invalid() {
        let default_opts = parse_serve_with_env(&[], |_| None).expect("default serve parses");
        assert_eq!(
            default_opts.max_audio_bytes,
            server::DEFAULT_AUDIO_MAX_BODY_BYTES
        );
        assert_eq!(default_opts.max_audio_bytes, 100 * 1024 * 1024);

        let cli_200m = parse_serve_with_env(&arguments(&["--max-audio-bytes", "200M"]), |_| None)
            .expect("--max-audio-bytes 200M parses");
        assert_eq!(cli_200m.max_audio_bytes, 200 * 1024 * 1024);

        let env_50m = parse_serve_with_env(&[], |key| match key {
            "GENIE_MAX_AUDIO_BYTES" => Some("50MiB".to_string()),
            _ => None,
        })
        .expect("GENIE_MAX_AUDIO_BYTES=50MiB parses");
        assert_eq!(env_50m.max_audio_bytes, 50 * 1024 * 1024);

        let cli_over_env =
            parse_serve_with_env(&arguments(&["--max-audio-bytes", "64M"]), |key| match key {
                "GENIE_MAX_AUDIO_BYTES" => Some("50MiB".to_string()),
                _ => None,
            })
            .expect("CLI --max-audio-bytes overrides GENIE_MAX_AUDIO_BYTES");
        assert_eq!(cli_over_env.max_audio_bytes, 64 * 1024 * 1024);

        parse_serve_with_env(&[], |key| match key {
            "GENIE_MAX_AUDIO_BYTES" => Some("0".to_string()),
            _ => None,
        })
        .expect_err("GENIE_MAX_AUDIO_BYTES=0 must fail");

        parse_serve_with_env(&arguments(&["--max-audio-bytes", "nope"]), |_| None)
            .expect_err("--max-audio-bytes nope must fail");

        // `genie attach` must reject `--max-audio-bytes` as a server-startup flag, and
        // `materialize_per_model_arguments` must strip it from persisted model specs.
        let attach_err = parse_attach_cli(
            &arguments(&[
                "--served-model-name",
                "asr",
                "--model-hf",
                "CohereLabs/cohere-transcribe-2.0-nano",
                "--max-audio-bytes",
                "50M",
            ]),
            Path::new("/tmp"),
            |_| None,
        )
        .expect_err("genie attach must reject --max-audio-bytes");
        assert!(
            attach_err.contains("--max-audio-bytes") && attach_err.contains("server startup flag"),
            "unexpected attach refusal: {attach_err}"
        );

        let materialized = materialize_per_model_arguments(
            &arguments(&[
                "--model-hf",
                "CohereLabs/cohere-transcribe-2.0-nano",
                "--max-audio-bytes",
                "50M",
            ]),
            Path::new("/tmp"),
            |_| None,
        )
        .expect("materialize strips --max-audio-bytes");
        assert!(
            !materialized.iter().any(|arg| arg == "--max-audio-bytes"),
            "materialized per-model args must strip --max-audio-bytes: {materialized:?}"
        );
    }

    #[test]
    fn transcribe_cli_parsing_covers_flags_defaults_align_and_rejections() {
        // Defaults without --timestamps -> plain text, verbatim, 10ms, auto language.
        let basic = parse_transcribe_cli(&arguments(&["--model", "/tmp/cohere-asr", "clip.wav"]))
            .expect("basic transcribe parses");
        assert_eq!(
            basic.model,
            ModelSource::LocalDir(PathBuf::from("/tmp/cohere-asr"))
        );
        assert_eq!(basic.audio_path, PathBuf::from("clip.wav"));
        assert_eq!(basic.language, None);
        assert_eq!(basic.transcript_mode, engine::TranscriptMode::Verbatim);
        assert_eq!(
            basic.response_format,
            server::audio::AudioResponseFormat::Text
        );
        assert_eq!(basic.timestamps, CliTimestamps::None);
        assert_eq!(
            basic.timestamp_resolution,
            engine::TimestampResolution::Ms10
        );
        assert_eq!(basic.align_text, None);

        // Relative paths containing `/` on `--model` stay strictly local (never hijacked as HF repo).
        let rel_local =
            parse_transcribe_cli(&arguments(&["--model", "models/cohere-asr", "clip.wav"]))
                .expect("relative local --model path parses");
        assert_eq!(
            rel_local.model,
            ModelSource::LocalDir(PathBuf::from("models/cohere-asr"))
        );

        // --timestamps word without explicit --response-format promotes default to verbose_json.
        let with_ts = parse_transcribe_cli(&arguments(&[
            "--model-hf",
            "CohereLabs/cohere-transcribe-2.0-nano",
            "clip.flac",
            "--language",
            "EN",
            "--transcript-mode",
            "clean",
            "--timestamps",
            "word",
            "--timestamp-resolution",
            "80ms",
        ]))
        .expect("timestamped transcribe parses");
        assert!(matches!(with_ts.model, ModelSource::HfRepo(_)));
        assert_eq!(with_ts.language.as_deref(), Some("en"));
        assert_eq!(with_ts.transcript_mode, engine::TranscriptMode::Clean);
        assert_eq!(
            with_ts.response_format,
            server::audio::AudioResponseFormat::VerboseJson
        );
        assert_eq!(with_ts.timestamps, CliTimestamps::Word);
        assert_eq!(
            with_ts.timestamp_resolution,
            engine::TimestampResolution::Ms80
        );

        // Explicit --response-format srt / vtt / json.
        for (flag_val, expected) in [
            ("json", server::audio::AudioResponseFormat::Json),
            ("srt", server::audio::AudioResponseFormat::Srt),
            ("vtt", server::audio::AudioResponseFormat::Vtt),
        ] {
            let parsed = parse_transcribe_cli(&arguments(&[
                "--model",
                "/tmp/asr",
                "a.mp3",
                "--response-format",
                flag_val,
            ]))
            .expect("explicit response_format parses");
            assert_eq!(parsed.response_format, expected);
        }

        // --align <text> mode.
        let align = parse_transcribe_cli(&arguments(&[
            "--model",
            "/tmp/asr",
            "a.ogg",
            "--align",
            "hello world",
            "--timestamp-resolution",
            "10ms",
            "--language",
            "auto",
        ]))
        .expect("align parses");
        assert_eq!(align.align_text.as_deref(), Some("hello world"));
        assert_eq!(align.language, None);

        // Negative controls: invalid language, invalid timestamps + json conflict, empty align, missing audio.
        parse_transcribe_cli(&arguments(&[
            "--model",
            "/tmp/asr",
            "a.wav",
            "--language",
            "xx",
        ]))
        .expect_err("unsupported language must fail");

        for bad_fmt in ["text", "json", "srt", "vtt"] {
            parse_transcribe_cli(&arguments(&[
                "--model",
                "/tmp/asr",
                "a.wav",
                "--timestamps",
                "word",
                "--response-format",
                bad_fmt,
            ]))
            .expect_err(&format!(
                "--timestamps word with --response-format {bad_fmt} must fail"
            ));
        }

        // Transcription-only flags must be rejected when `--align` is set.
        for conflict in [
            vec!["--response-format", "srt"],
            vec!["--timestamps", "word"],
            vec!["--timestamps", "none"],
            vec!["--transcript-mode", "clean"],
        ] {
            let mut argv = vec!["--model", "/tmp/asr", "a.wav", "--align", "hello world"];
            argv.extend(conflict.iter().copied());
            parse_transcribe_cli(&arguments(&argv))
                .expect_err(&format!("--align with {:?} must fail", conflict));
        }

        parse_transcribe_cli(&arguments(&[
            "--model", "/tmp/asr", "a.wav", "--align", "   ",
        ]))
        .expect_err("blank --align must fail");

        parse_transcribe_cli(&arguments(&["--model", "/tmp/asr"]))
            .expect_err("missing audio path must fail");
    }

    #[test]
    fn generate_refuses_cohere_asr_v2_directory_and_hints_genie_transcribe() {
        let dir = TempDir::new("genie-asr-generate-refusal");
        dir.write(
            "config.json",
            br#"{"model_type":"cohere_asr_v2","architectures":["CohereAsrV2ForConditionalGeneration"]}"#,
        );

        assert_eq!(
            detect_model_kind(dir.path()).expect("detect cohere_asr_v2 kind"),
            server::engine::ModelKind::Transcription
        );
        let err = guard_generate_model_dir(dir.path())
            .expect_err("genie generate must refuse cohere_asr_v2 directory");
        assert!(
            err.contains("genie transcribe"),
            "refusal must hint `genie transcribe`, got: {err}"
        );
        assert!(
            err.contains("/v1/audio/transcriptions"),
            "refusal must mention HTTP endpoint, got: {err}"
        );
    }

    #[test]
    fn parse_eval_ppl_cli_supports_positional_hf_flags_and_validates_bounds() {
        let dir = TempDir::new("eval_ppl_cli");
        let corpus = dir.path().join("corpus.txt");
        std::fs::write(&corpus, "hello world").unwrap();

        let local = parse_eval_ppl_cli(&arguments(&[
            dir.path().to_str().unwrap(),
            "--corpus",
            corpus.to_str().unwrap(),
            "--max-tokens",
            "128",
            "--kv-format",
            "int8",
        ]))
        .expect("positional local dir");
        assert!(matches!(local.model, ModelSource::LocalDir(_)));
        assert_eq!(local.corpus, corpus);
        assert_eq!(local.max_tokens, Some(128));
        assert_eq!(local.kv_format, KvFormat::Int8);

        let hf = parse_eval_ppl_cli(&arguments(&[
            "gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic",
            "--corpus",
            corpus.to_str().unwrap(),
        ]))
        .expect("positional HF repo");
        assert!(matches!(hf.model, ModelSource::HfRepo(_)));
        assert_eq!(hf.max_tokens, None);
        assert_eq!(hf.kv_format, KvFormat::Bf16);

        // Missing --corpus fails cleanly.
        assert!(parse_eval_ppl_cli(&arguments(&[
            "gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic",
        ]))
        .is_err());

        // --max-tokens < 2 fails cleanly.
        assert!(parse_eval_ppl_cli(&arguments(&[
            "gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic",
            "--corpus",
            corpus.to_str().unwrap(),
            "--max-tokens",
            "1",
        ]))
        .is_err());

        // Unsupported model dir fails cleanly in run_eval_ppl_on_dir.
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"qwen3_5"}"#,
        )
        .unwrap();
        let err = run_eval_ppl_on_dir(
            dir.path(),
            &[],
            &corpus,
            None,
            KvFormat::Bf16,
            ActivationFormat::Auto,
        )
        .expect_err("unsupported model must fail cleanly");
        assert!(err.contains("muse_glimmer"), "unexpected error: {err}");
        assert!(err.contains("qwen4_moe"), "unexpected error: {err}");
        assert!(err.contains("qwen4_moe_text"), "unexpected error: {err}");
        assert!(err.contains("deepseek41"), "unexpected error: {err}");

        // JSON formatter matches tools/bench/bench/perplexity.py schema and rejects NaN.
        let report = EvalPplReport::from(muse_glimmer::PerplexityReport {
            total_nll: 10.0,
            token_count: 5,
            mean_nll: 2.0,
            perplexity: 2.0f64.exp(),
        });
        let line = format_eval_ppl_json(&report).expect("valid JSON line");
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("valid JSON");
        assert_eq!(parsed["token_count"], 5);
        assert!((parsed["mean_nll"].as_f64().unwrap() - 2.0).abs() < 1e-12);
        assert!((parsed["perplexity"].as_f64().unwrap() - 2.0f64.exp()).abs() < 1e-12);

        let qwen_report = EvalPplReport::from(qwen4::PerplexityReport {
            total_nll: 10.0,
            token_count: 5,
            mean_nll: 2.0,
            perplexity: 2.0f64.exp(),
        });
        assert_eq!(
            format_eval_ppl_json(&qwen_report).expect("qwen4 JSON line"),
            line
        );

        let dsv4_report = EvalPplReport::from(deepseek_v4_flash::PerplexityReport {
            total_nll: 10.0,
            token_count: 5,
            mean_nll: 2.0,
            perplexity: 2.0f64.exp(),
        });
        assert_eq!(
            format_eval_ppl_json(&dsv4_report).expect("deepseek41 JSON line"),
            line
        );

        let bad_report = EvalPplReport::from(muse_glimmer::PerplexityReport {
            total_nll: f64::NAN,
            token_count: 5,
            mean_nll: 2.0,
            perplexity: 2.0f64.exp(),
        });
        let bad_err = format_eval_ppl_json(&bad_report).expect_err("NaN total_nll must fail");
        assert!(
            bad_err.contains("total_nll="),
            "unexpected error: {bad_err}"
        );
    }

    #[test]
    fn run_eval_ppl_on_dir_dispatches_qwen4_moe_and_qwen4_moe_text() {
        for model_type in ["qwen4_moe", "qwen4_moe_text"] {
            let dir = TempDir::new(&format!("eval_ppl_{model_type}"));
            let corpus = dir.path().join("corpus.txt");
            std::fs::write(&corpus, "hello world").unwrap();
            std::fs::write(
                dir.path().join("config.json"),
                format!(r#"{{"model_type":"{model_type}"}}"#),
            )
            .unwrap();
            let err = run_eval_ppl_on_dir(
                dir.path(),
                &[],
                &corpus,
                None,
                KvFormat::Bf16,
                ActivationFormat::Auto,
            )
            .expect_err("incomplete qwen4 dir should fail at tokenizer load");
            assert!(
                err.contains("qwen4 tokenizer"),
                "expected qwen4 dispatch for {model_type}, got: {err}"
            );
        }
    }

    #[test]
    fn five_cli_surfaces_agree_on_unified_context_first_moe_solver() {
        let model_dir = TempDir::new("unified-solver-5cli");
        let h = 256usize;
        let inter = 128usize;
        let e = 8usize;
        let top_k = 2usize;
        let cfg_json = serde_json::json!({
            "model_type": "qwen4_moe",
            "quantization": { "bits": 4, "group_size": 64 },
            "text_config": {
                "model_type": "qwen4_moe",
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 128,
                "max_position_embeddings": 65536,
                "rms_norm_eps": 1e-6,
                "layer_types": ["linear_attention", "qwen_sparse_attention"],
                "linear_num_key_heads": 4,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 4,
                "num_experts": e,
                "num_experts_per_tok": top_k,
                "moe_intermediate_size": inter,
                "shared_expert_intermediate_size": inter
            }
        })
        .to_string();
        model_dir.write("config.json", cfg_json.as_bytes());

        // Write valid minimal safetensors file so Qwen4Weights::open + build_expert_disk_index succeed.
        let packed_h = h / 8;
        let packed_inter = inter / 8;
        let groups_h = h / 64;
        let groups_inter = inter / 64;
        let mut header_map = serde_json::Map::new();
        let mut offset = 0usize;
        let mut push_t = |name: String, dtype: &str, shape: Vec<usize>, bytes: usize| {
            header_map.insert(
                name,
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes],
                }),
            );
            offset += bytes;
        };
        push_t(
            "model.embed_tokens.weight".into(),
            "BF16",
            vec![128, h],
            128 * h * 2,
        );
        for l in 0..2 {
            push_t(
                format!("model.layers.{l}.mlp.switch_mlp.gate_proj.weight"),
                "U32",
                vec![e, inter, packed_h],
                e * inter * packed_h * 4,
            );
            push_t(
                format!("model.layers.{l}.mlp.switch_mlp.gate_proj.scales"),
                "BF16",
                vec![e, inter, groups_h],
                e * inter * groups_h * 2,
            );
            push_t(
                format!("model.layers.{l}.mlp.switch_mlp.gate_proj.biases"),
                "BF16",
                vec![e, inter, groups_h],
                e * inter * groups_h * 2,
            );
            push_t(
                format!("model.layers.{l}.mlp.switch_mlp.up_proj.weight"),
                "U32",
                vec![e, inter, packed_h],
                e * inter * packed_h * 4,
            );
            push_t(
                format!("model.layers.{l}.mlp.switch_mlp.up_proj.scales"),
                "BF16",
                vec![e, inter, groups_h],
                e * inter * groups_h * 2,
            );
            push_t(
                format!("model.layers.{l}.mlp.switch_mlp.up_proj.biases"),
                "BF16",
                vec![e, inter, groups_h],
                e * inter * groups_h * 2,
            );
            push_t(
                format!("model.layers.{l}.mlp.switch_mlp.down_proj.weight"),
                "U32",
                vec![e, h, packed_inter],
                e * h * packed_inter * 4,
            );
            push_t(
                format!("model.layers.{l}.mlp.switch_mlp.down_proj.scales"),
                "BF16",
                vec![e, h, groups_inter],
                e * h * groups_inter * 2,
            );
            push_t(
                format!("model.layers.{l}.mlp.switch_mlp.down_proj.biases"),
                "BF16",
                vec![e, h, groups_inter],
                e * h * groups_inter * 2,
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut st = Vec::with_capacity(8 + header_bytes.len() + offset);
        st.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        st.extend_from_slice(&header_bytes);
        st.resize(8 + header_bytes.len() + offset, 0u8);
        model_dir.write("model.safetensors", &st);

        let host = planner::HostProfile {
            chip_name: "Mock Apple 64G".to_string(),
            gpu_family_label: "apple10, metal4".to_string(),
            supports_tensor_ops: true,
            total_uma_bytes: 64 * GIB,
            working_set_bytes: 48 * GIB,
        };
        let profile =
            planner::ModelProfile::from_local_dir(model_dir.path()).expect("local profile");
        let dir_str = model_dir.path().to_str().unwrap();

        // 1. `genie plan` constraints (mode=Serve, concurrency=1, no-prefix-cache for exact cross-surface triple).
        let plan_opts = parse_plan_cli(&arguments(&[
            "--model",
            dir_str,
            "--concurrency",
            "1",
            "--no-prefix-cache",
        ]))
        .expect("parse plan");
        let plan_constraints = planner::PlannerConstraints {
            context: plan_opts.context,
            kv_format: plan_opts.kv_format,
            activation_format: plan_opts.activation_format,
            cached_state_format: plan_opts.cached_state_format,
            concurrency: plan_opts.concurrency,
            prefix_cache_enabled: plan_opts.prefix_cache_enabled,
            speculative_disabled: plan_opts.speculative_disabled,
            external_drafter_bytes: 0,
            lookup_window_tokens: 0,
            expert_residency: blocks::ExpertResidencyPolicy::Auto,
            mode: planner::PlannerMode::Serve,
            ..planner::PlannerConstraints::default()
        };
        let p_plan = planner::plan_runtime(&host, &profile, &plan_constraints);

        // 2, 3, 4. `genie serve`, `genie start`, `genie attach` all parse via `parse_serve_with_env`
        //          and construct identical `PlannerConstraints`.
        let serve_opts = parse_serve(&arguments(&[
            "--model",
            dir_str,
            "--concurrency",
            "1",
            "--no-prefix-cache",
        ]))
        .expect("parse serve");
        let serve_constraints = planner::PlannerConstraints {
            context: serve_opts.context,
            kv_format: serve_opts
                .kv_format_explicit
                .then_some(serve_opts.kv_format),
            activation_format: serve_opts
                .activation_format_explicit
                .then_some(serve_opts.activation_format),
            cached_state_format: serve_opts
                .cached_state_format_explicit
                .then_some(serve_opts.cached_state_format),
            concurrency: serve_opts
                .concurrency_explicit
                .then_some(serve_opts.concurrency),
            prefix_cache_enabled: !serve_opts.prefix_cache.disabled,
            speculative_disabled: serve_opts.speculative.disabled,
            external_drafter_bytes: 0,
            lookup_window_tokens: 0,
            expert_residency: blocks::ExpertResidencyPolicy::Auto,
            mode: planner::PlannerMode::Serve,
            ..planner::PlannerConstraints::default()
        };
        let p_serve = planner::plan_runtime(&host, &profile, &serve_constraints);
        let p_start = planner::plan_runtime(&host, &profile, &serve_constraints);
        let p_attach = planner::plan_runtime(&host, &profile, &serve_constraints);

        // 5. `genie generate` constructs constraints via `build_generate_planner_constraints`.
        let gen_opts =
            parse(&arguments(&["--model", dir_str, "--prompt", "hi"])).expect("parse generate");
        let gen_constraints = build_generate_planner_constraints(
            model_dir.path(),
            profile.default_target_context(),
            &gen_opts,
            None,
            0,
            blocks::ExpertResidencyPolicy::Auto,
        );
        let p_generate = planner::plan_runtime(&host, &profile, &gen_constraints);

        for (label, other) in [
            ("serve", &p_serve),
            ("start", &p_start),
            ("attach", &p_attach),
            ("generate", &p_generate),
        ] {
            assert_eq!(p_plan.context, other.context, "{label} context mismatch");
            assert_eq!(
                p_plan.kv_format, other.kv_format,
                "{label} kv_format mismatch"
            );
            assert_eq!(
                p_plan.cached_state_format, other.cached_state_format,
                "{label} cached_state_format mismatch"
            );
            assert_eq!(
                p_plan.concurrency, other.concurrency,
                "{label} concurrency mismatch"
            );
            assert_eq!(
                p_plan.expert_pool_budget_bytes, other.expert_pool_budget_bytes,
                "{label} expert_pool_budget_bytes mismatch"
            );
        }
    }

    #[test]
    fn cli_expert_streaming_flag_invariant_and_no_lazy_rejection() {
        // 1. `--no-expert-streaming` and `GENIE_NO_EXPERT_STREAMING=1` map to ForceResident.
        let serve_flag =
            parse_serve(&arguments(&["--model", "m", "--no-expert-streaming"])).expect("serve");
        assert!(serve_flag.disable_expert_streaming);
        assert_eq!(
            resolve_expert_residency_policy(serve_flag.disable_expert_streaming, None).unwrap(),
            blocks::ExpertResidencyPolicy::ForceResident
        );

        let serve_env = parse_serve_with_env(&arguments(&["--model", "m"]), |k| {
            (k == "GENIE_NO_EXPERT_STREAMING").then(|| "1".to_string())
        })
        .expect("serve env");
        assert!(serve_env.disable_expert_streaming);
        assert_eq!(
            resolve_expert_residency_policy(serve_env.disable_expert_streaming, None).unwrap(),
            blocks::ExpertResidencyPolicy::ForceResident
        );

        let gen_flag = parse(&arguments(&[
            "--model",
            "m",
            "--prompt",
            "hi",
            "--no-expert-streaming",
        ]))
        .expect("generate");
        assert!(gen_flag.disable_expert_streaming);

        let gen_env = parse_with_env(&arguments(&["--model", "m", "--prompt", "hi"]), |k| {
            (k == "GENIE_NO_EXPERT_STREAMING").then(|| "1".to_string())
        })
        .expect("generate env");
        assert!(gen_env.disable_expert_streaming);

        let plan_flag =
            parse_plan_cli(&arguments(&["--model", "m", "--no-expert-streaming"])).expect("plan");
        assert!(plan_flag.disable_expert_streaming);

        let plan_env = parse_plan_cli_with_env(&arguments(&["--model", "m"]), |k| {
            (k == "GENIE_NO_EXPERT_STREAMING").then(|| "1".to_string())
        })
        .expect("plan env GENIE_NO_EXPERT_STREAMING=1");
        assert!(plan_env.disable_expert_streaming);
        assert_eq!(
            resolve_expert_residency_policy(plan_env.disable_expert_streaming, None).unwrap(),
            blocks::ExpertResidencyPolicy::ForceResident
        );
        let plan_env_conflict =
            resolve_expert_residency_policy(plan_env.disable_expert_streaming, Some("4G"))
                .expect_err(
                    "plan GENIE_NO_EXPERT_STREAMING=1 + GENIE_EXPERT_CACHE_BYTES must fail",
                );
        assert!(plan_env_conflict.contains("--no-expert-streaming"));
        assert!(plan_env_conflict.contains("GENIE_EXPERT_CACHE_BYTES"));

        let plan_cli_over_env = parse_plan_cli_with_env(
            &arguments(&["--model", "m", "--no-expert-streaming"]),
            |k| (k == "GENIE_NO_EXPERT_STREAMING").then(|| "0".to_string()),
        )
        .expect("plan CLI --no-expert-streaming overrides GENIE_NO_EXPERT_STREAMING=0");
        assert!(plan_cli_over_env.disable_expert_streaming);
        assert!(
            format_plan_source_flags(&plan_cli_over_env).contains("--no-expert-streaming"),
            "READY COMMANDS source flags must include --no-expert-streaming when disabled"
        );
        let plan_auto = parse_plan_cli_with_env(&arguments(&["--model", "m"]), |_| None)
            .expect("plan default auto");
        assert!(!plan_auto.disable_expert_streaming);
        assert!(
            !format_plan_source_flags(&plan_auto).contains("--no-expert-streaming"),
            "READY COMMANDS source flags must omit --no-expert-streaming under Auto"
        );

        // 2. Combining `--no-expert-streaming` with `GENIE_EXPERT_CACHE_BYTES` fails with conflict.
        let err = resolve_expert_residency_policy(true, Some("4G"))
            .expect_err("--no-expert-streaming + GENIE_EXPERT_CACHE_BYTES must fail");
        assert!(err.contains("--no-expert-streaming"));
        assert!(err.contains("GENIE_EXPERT_CACHE_BYTES"));

        // 3. `--no-lazy` MUST NOT exist and MUST be rejected on plan, serve, and generate!
        let err_serve = parse_serve(&arguments(&["--model", "m", "--no-lazy"]))
            .expect_err("serve must reject --no-lazy");
        assert!(err_serve.contains("--no-lazy"), "got: {err_serve}");

        let err_gen = parse(&arguments(&["--model", "m", "--prompt", "hi", "--no-lazy"]))
            .expect_err("generate must reject --no-lazy");
        assert!(err_gen.contains("--no-lazy"), "got: {err_gen}");

        let err_plan = parse_plan_cli(&arguments(&["--model", "m", "--no-lazy"]))
            .expect_err("plan must reject --no-lazy");
        assert!(err_plan.contains("--no-lazy"), "got: {err_plan}");

        assert!(!SERVE_USAGE.contains("--no-lazy"));
        assert!(!GENERATE_USAGE.contains("--no-lazy"));
        assert!(!PLAN_USAGE.contains("--no-lazy"));
    }

    #[test]
    fn gguf_cli_model_and_shard_flags_across_subcommands() {
        let dir = TempDir::new("cli-gguf-flags");
        let (shard1, _shard2, _) = planner::tests::gguf_test_fixtures::write_split_backbone(
            dir.path(),
            "DeepSeek-V4.1-IQ1_M",
            planner::tests::gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        let ple1 = dir.path().join("Engram-IQ4_NL.gguf");
        let ple2 = dir.path().join("Extra-Shard.gguf");
        planner::tests::gguf_test_fixtures::write_ple_shard(&ple1, 64);
        planner::tests::gguf_test_fixtures::write_ple_shard(&ple2, 64);
        let corpus = dir.path().join("corpus.txt");
        std::fs::write(&corpus, "hello world").unwrap();

        let s1 = shard1.to_string_lossy().into_owned();
        let p1 = ple1.to_string_lossy().into_owned();
        let p2 = ple2.to_string_lossy().into_owned();
        let cp = corpus.to_string_lossy().into_owned();

        // 1. Repeatable `--gguf-shard` and `--ple` alias across generate, serve, plan, eval-ppl.
        let gen = parse_with_env(
            &arguments(&[
                "--model",
                &s1,
                "--gguf-shard",
                &p1,
                "--ple",
                &p2,
                "--prompt",
                "hi",
            ]),
            |_| None,
        )
        .expect("generate parses --model <.gguf>, --gguf-shard, --ple");
        assert_eq!(gen.model, ModelSource::LocalDir(shard1.clone()));
        assert_eq!(gen.extra_gguf_shards, vec![ple1.clone(), ple2.clone()]);

        let srv = parse_serve_with_env(
            &arguments(&["--model", &s1, "--ple", &p1, "--gguf-shard", &p2]),
            |_| None,
        )
        .expect("serve parses --model <.gguf>, --ple, --gguf-shard");
        assert_eq!(srv.model, Some(ModelSource::LocalDir(shard1.clone())));
        assert_eq!(srv.extra_gguf_shards, vec![ple1.clone(), ple2.clone()]);

        let pln = parse_plan_cli_with_env(&arguments(&[&s1, "--ple", &p1]), |_| None)
            .expect("plan accepts positional .gguf and --ple");
        assert_eq!(pln.model, ModelSource::LocalDir(shard1.clone()));
        assert_eq!(pln.extra_gguf_shards, vec![ple1.clone()]);
        assert!(format_plan_source_flags(&pln).contains("--gguf-shard"));

        let ppl =
            parse_eval_ppl_cli_with_env(&arguments(&[&s1, "--ple", &p1, "--corpus", &cp]), |_| {
                None
            })
            .expect("eval-ppl accepts positional .gguf and --ple");
        assert_eq!(ppl.model, ModelSource::LocalDir(shard1.clone()));
        assert_eq!(ppl.extra_gguf_shards, vec![ple1.clone()]);

        // 2. Env fallbacks: GENIE_GGUF_SHARDS (colon/comma separated) and GENIE_PLE.
        let colon_env = format!("{p1}:{p2}");
        let from_colon = parse_serve_with_env(&arguments(&["--model", &s1]), |k| match k {
            "GENIE_GGUF_SHARDS" => Some(colon_env.clone()),
            _ => None,
        })
        .expect("GENIE_GGUF_SHARDS colon-separated");
        assert_eq!(
            from_colon.extra_gguf_shards,
            vec![ple1.clone(), ple2.clone()]
        );

        let comma_env = format!("{p1},{p2}");
        let from_comma = parse_plan_cli_with_env(&arguments(&["--model", &s1]), |k| match k {
            "GENIE_GGUF_SHARDS" => Some(comma_env.clone()),
            _ => None,
        })
        .expect("GENIE_GGUF_SHARDS comma-separated");
        assert_eq!(
            from_comma.extra_gguf_shards,
            vec![ple1.clone(), ple2.clone()]
        );

        let from_ple_env =
            parse_with_env(
                &arguments(&["--model", &s1, "--prompt", "hi"]),
                |k| match k {
                    "GENIE_PLE" => Some(p1.clone()),
                    _ => None,
                },
            )
            .expect("GENIE_PLE fallback");
        assert_eq!(from_ple_env.extra_gguf_shards, vec![ple1.clone()]);

        // 3. Explicit CLI `--ple` overrides `GENIE_GGUF_SHARDS` and `GENIE_PLE`.
        let overridden =
            parse_serve_with_env(&arguments(&["--model", &s1, "--ple", &p2]), |k| match k {
                "GENIE_GGUF_SHARDS" => Some(p1.clone()),
                "GENIE_PLE" => Some(p1.clone()),
                _ => None,
            })
            .expect("CLI --ple overrides env shards");
        assert_eq!(overridden.extra_gguf_shards, vec![ple2.clone()]);
    }

    #[test]
    fn gguf_generate_reasoning_effort_cli_and_request_mapping() {
        for valid in [
            "0", "1", "25", "50", "75", "90", "100", "off", "none", "no_think", "low", "medium",
            "high", "xhigh", "max",
        ] {
            let parsed = parse(&arguments(&[
                "--model",
                "/tmp/m.gguf",
                "--prompt",
                "solve 2+2",
                "--reasoning-effort",
                valid,
            ]))
            .unwrap_or_else(|e| panic!("expected --reasoning-effort {valid} to parse, got {e}"));
            assert_eq!(parsed.reasoning_effort.as_deref(), Some(valid));
        }

        for invalid in ["101", "-1", "50.5", "50.0", "ultra", ""] {
            assert!(
                parse(&arguments(&[
                    "--model",
                    "/tmp/m.gguf",
                    "--prompt",
                    "solve 2+2",
                    "--reasoning-effort",
                    invalid,
                ]))
                .is_err(),
                "expected --reasoning-effort {invalid:?} to be rejected"
            );
        }

        // DeepSeekV4Flash maps aliases and numeric levels cleanly and wraps raw prompt in user turn.
        let mut req_xhigh = engine::GenerationRequest::from_prompt("solve 2+2");
        apply_generate_reasoning_effort(&mut req_xhigh, true, Some("xhigh")).unwrap();
        assert_eq!(req_xhigh.reasoning_effort.as_deref(), Some("90"));
        assert_eq!(req_xhigh.enable_thinking, None);
        assert!(req_xhigh.prompt.is_none());
        assert_eq!(req_xhigh.messages.len(), 1);

        let mut req_max = engine::GenerationRequest::from_prompt("solve 2+2");
        apply_generate_reasoning_effort(&mut req_max, true, Some("max")).unwrap();
        assert_eq!(req_max.reasoning_effort.as_deref(), Some("100"));

        let mut req_off = engine::GenerationRequest::from_prompt("solve 2+2");
        apply_generate_reasoning_effort(&mut req_off, true, Some("off")).unwrap();
        assert_eq!(req_off.enable_thinking, Some(false));
        assert_eq!(req_off.reasoning_effort, None);

        let mut req_zero = engine::GenerationRequest::from_prompt("solve 2+2");
        apply_generate_reasoning_effort(&mut req_zero, true, Some("0")).unwrap();
        assert_eq!(req_zero.enable_thinking, Some(false));
        assert_eq!(req_zero.reasoning_effort, None);

        // Non-DeepSeek models reject numeric reasoning-effort levels (`1..=100`) cleanly,
        // while still accepting `0`/`off`/`none`/`no_think` and named effort aliases.
        let mut req_other_num = engine::GenerationRequest::from_prompt("solve 2+2");
        let err = apply_generate_reasoning_effort(&mut req_other_num, false, Some("50"))
            .expect_err("non-DeepSeek model must reject numeric reasoning effort 50");
        assert!(err.contains("DeepSeek-V4.1"), "unexpected error: {err}");

        let mut req_other_zero = engine::GenerationRequest::from_prompt("solve 2+2");
        apply_generate_reasoning_effort(&mut req_other_zero, false, Some("0")).unwrap();
        assert_eq!(req_other_zero.enable_thinking, Some(false));
        assert_eq!(req_other_zero.reasoning_effort, None);

        let mut req_other_high = engine::GenerationRequest::from_prompt("solve 2+2");
        apply_generate_reasoning_effort(&mut req_other_high, false, Some("high")).unwrap();
        assert_eq!(req_other_high.reasoning_effort.as_deref(), Some("high"));
    }

    #[test]
    fn gguf_attach_canonicalizes_relative_model_and_ple_paths() {
        let root = TempDir::new("attach-gguf-canon");
        let build_dir = root.path().join("IQ1_M");
        let ple_dir = root.path().join("engram");
        std::fs::create_dir_all(&ple_dir).unwrap();

        let (shard1, _shard2, _) = planner::tests::gguf_test_fixtures::write_split_backbone(
            &build_dir,
            "DeepSeek-V4.1-IQ1_M",
            planner::tests::gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        let ple_path = ple_dir.join("Engram-IQ4_NL.gguf");
        planner::tests::gguf_test_fixtures::write_ple_shard(&ple_path, 128);

        let canon_shard1 = std::fs::canonicalize(&shard1)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let canon_ple = std::fs::canonicalize(&ple_path)
            .unwrap()
            .to_string_lossy()
            .into_owned();

        // Pass RELATIVE paths against `root.path()` as cwd.
        let attached = parse_attach_cli(
            &arguments(&[
                "--served-model-name",
                "dsv4-flash",
                "--model",
                "./IQ1_M/DeepSeek-V4.1-IQ1_M-00001-of-00002.gguf",
                "--ple",
                "./engram/Engram-IQ4_NL.gguf",
            ]),
            root.path(),
            |_| None,
        )
        .expect("attach with relative .gguf and --ple parses and validates");

        let model_idx = attached
            .model_arguments
            .iter()
            .position(|a| a == "--model")
            .expect("--model preserved");
        assert_eq!(
            attached.model_arguments[model_idx + 1],
            canon_shard1,
            "--model must be canonicalized to an absolute path for UDS forwarding"
        );
        let ple_idx = attached
            .model_arguments
            .iter()
            .position(|a| a == "--ple")
            .expect("--ple preserved");
        assert_eq!(
            attached.model_arguments[ple_idx + 1],
            canon_ple,
            "--ple must be canonicalized to an absolute path for UDS forwarding"
        );

        // Verify env-supplied relative `GENIE_PLE` is materialized as absolute `--gguf-shard`.
        let attached_env = parse_attach_cli(
            &arguments(&["--served-model-name", "dsv4-env", "--model", "./IQ1_M"]),
            root.path(),
            |k| match k {
                "GENIE_PLE" => Some("./engram/Engram-IQ4_NL.gguf".to_string()),
                _ => None,
            },
        )
        .expect("attach with relative dir + GENIE_PLE materializes and canonicalizes");
        let shard_idx = attached_env
            .model_arguments
            .iter()
            .position(|a| a == "--gguf-shard")
            .expect("GENIE_PLE materialized as --gguf-shard");
        assert_eq!(attached_env.model_arguments[shard_idx + 1], canon_ple);

        // Daemon-side validation works using the canonicalized UDS arguments regardless of cwd.
        use crate::registry::ModelLoader as _;
        let loader = RealModelLoader::default();
        let validated = loader
            .validate(&attached.served_model_name, &attached.model_arguments)
            .expect("RealModelLoader validates canonicalized DeepSeek-V4.1 GGUF attach args");
        assert_eq!(
            validated.output_format,
            server::parsers::OutputFormat::DeepSeekV4
        );
        assert_eq!(validated.kind, Some(server::engine::ModelKind::Generation));
    }

    #[test]
    fn gguf_dir_single_build_auto_resolve_vs_multi_build_fail_fast() {
        let dir = TempDir::new("gguf-dir-validate");
        let iq1 = dir.path().join("DeepSeek-V4.1-IQ1_M.gguf");
        let ple = dir.path().join("Engram-IQ4_NL.gguf");
        planner::tests::gguf_test_fixtures::write_single_backbone(
            &iq1,
            planner::tests::gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        planner::tests::gguf_test_fixtures::write_ple_shard(&ple, 64);

        // Single backbone + sibling PLE in dir resolves cleanly.
        validate_local_model_path_and_shards(dir.path(), &[])
            .expect("single-build dir with sibling PLE validates");
        // Passing the PLE-only shard directly as `--model` is rejected with clear guidance.
        let ple_err = validate_local_model_path_and_shards(&ple, &[])
            .expect_err("PLE-only shard as --model must fail");
        assert!(ple_err.contains("PLE-only"), "got: {ple_err}");
        assert!(ple_err.contains("--ple"), "got: {ple_err}");

        // Adding a second backbone build (`IQ2_XXS`) causes directory validation to fail fast
        // with an actionable candidate list.
        let iq2 = dir.path().join("DeepSeek-V4.1-IQ2_XXS.gguf");
        planner::tests::gguf_test_fixtures::write_single_backbone(
            &iq2,
            planner::tests::gguf_test_fixtures::GGML_TYPE_IQ2_XXS,
        );
        let ambig_err = validate_local_model_path_and_shards(dir.path(), &[])
            .expect_err("multi-build GGUF directory must fail fast");
        assert!(
            ambig_err.contains("DeepSeek-V4.1-IQ1_M.gguf"),
            "got: {ambig_err}"
        );
        assert!(
            ambig_err.contains("DeepSeek-V4.1-IQ2_XXS.gguf"),
            "got: {ambig_err}"
        );
        assert!(ambig_err.contains("--model"), "got: {ambig_err}");

        // Passing either explicit shard file still succeeds.
        validate_local_model_path_and_shards(&iq1, &[]).expect("explicit IQ1_M shard validates");
        validate_local_model_path_and_shards(&iq2, std::slice::from_ref(&ple))
            .expect("explicit IQ2_XXS shard + --ple validates");
    }

    #[test]
    fn gguf_mmproj_and_no_vision_cli_env_conflicts_validation_and_launchd() {
        let root = TempDir::new("gguf-mmproj-cli");
        let build_dir = root.path().join("IQ1_M");
        let (shard1, _shard2, _) = planner::tests::gguf_test_fixtures::write_split_backbone(
            &build_dir,
            "DeepSeek-V4.1-IQ1_M",
            planner::tests::gguf_test_fixtures::GGML_TYPE_IQ1_M,
        );
        let mmproj_bf16 = root.path().join("mmproj-DeepSeek-V4.1-BF16.gguf");
        planner::tests::gguf_test_fixtures::write_mmproj(
            &mmproj_bf16,
            deepseek_v4_flash::VISION_PROJECTOR_TYPE,
            256,
            planner::tests::gguf_test_fixtures::GGML_TYPE_BF16,
            128,
        );
        let mmproj_q8 = root.path().join("mmproj-DeepSeek-V4.1-Q8_0.gguf");
        planner::tests::gguf_test_fixtures::write_mmproj(
            &mmproj_q8,
            deepseek_v4_flash::VISION_PROJECTOR_TYPE,
            256,
            planner::tests::gguf_test_fixtures::GGML_TYPE_Q8_0,
            64,
        );
        let mmproj_wrong_proj = root.path().join("mmproj-Other-BF16.gguf");
        planner::tests::gguf_test_fixtures::write_mmproj(
            &mmproj_wrong_proj,
            "qwen2vl",
            256,
            planner::tests::gguf_test_fixtures::GGML_TYPE_BF16,
            64,
        );

        let s1 = shard1.to_string_lossy().into_owned();
        let m_bf16 = mmproj_bf16.to_string_lossy().into_owned();
        let m_q8 = mmproj_q8.to_string_lossy().into_owned();
        let m_wrong = mmproj_wrong_proj.to_string_lossy().into_owned();

        // 1. CLI `--mmproj` and `--no-vision` across generate, serve, start, attach, plan.
        let gen = parse_with_env(
            &arguments(&["--model", &s1, "--mmproj", &m_bf16, "--prompt", "hi"]),
            |_| None,
        )
        .expect("generate parses --mmproj");
        assert_eq!(gen.mmproj_path.as_deref(), Some(mmproj_bf16.as_path()));
        assert!(!gen.disable_vision);

        let gen_nv = parse_with_env(
            &arguments(&["--model", &s1, "--no-vision", "--prompt", "hi"]),
            |_| None,
        )
        .expect("generate parses --no-vision");
        assert_eq!(gen_nv.mmproj_path, None);
        assert!(gen_nv.disable_vision);

        let srv = parse_serve_with_env(&arguments(&["--model", &s1, "--mmproj", &m_q8]), |_| None)
            .expect("serve parses --mmproj");
        assert_eq!(srv.mmproj_path.as_deref(), Some(mmproj_q8.as_path()));
        assert!(!srv.disable_vision);

        let srv_nv = parse_serve_with_env(&arguments(&["--model", &s1, "--no-vision"]), |_| None)
            .expect("serve parses --no-vision");
        assert_eq!(srv_nv.mmproj_path, None);
        assert!(srv_nv.disable_vision);

        let pln = parse_plan_cli_with_env(&arguments(&[&s1, "--mmproj", &m_bf16]), |_| None)
            .expect("plan parses --mmproj");
        assert_eq!(pln.mmproj_path.as_deref(), Some(mmproj_bf16.as_path()));
        assert!(!pln.disable_vision);
        assert!(format_plan_source_flags(&pln).contains("--mmproj "));

        let pln_nv = parse_plan_cli_with_env(&arguments(&[&s1, "--no-vision"]), |_| None)
            .expect("plan parses --no-vision");
        assert_eq!(pln_nv.mmproj_path, None);
        assert!(pln_nv.disable_vision);
        assert!(format_plan_source_flags(&pln_nv).contains("--no-vision"));

        // `genie start` validation accepts both `--mmproj` and `--no-vision`.
        let start_mm =
            validate_start_arguments(&arguments(&["--model", &s1, "--mmproj", &m_bf16]), |_| None)
                .expect("start validates --mmproj");
        assert_eq!(start_mm.mmproj_path.as_deref(), Some(mmproj_bf16.as_path()));
        let start_nv =
            validate_start_arguments(&arguments(&["--model", &s1, "--no-vision"]), |_| None)
                .expect("start validates --no-vision");
        assert!(start_nv.disable_vision);

        // 2. Env vars: GENIE_MMPROJ and GENIE_NO_VISION (true/yes/on/1 vs false/no/off/0).
        let env_mm = parse_serve_with_env(&arguments(&["--model", &s1]), |k| {
            (k == "GENIE_MMPROJ").then(|| m_q8.clone())
        })
        .expect("GENIE_MMPROJ fallback");
        assert_eq!(env_mm.mmproj_path.as_deref(), Some(mmproj_q8.as_path()));
        assert!(!env_mm.disable_vision);

        for truthy in ["1", "true", "TRUE", "yes", "on"] {
            let parsed = parse_plan_cli_with_env(&arguments(&[&s1]), |k| {
                (k == "GENIE_NO_VISION").then(|| truthy.to_string())
            })
            .expect("truthy GENIE_NO_VISION parses");
            assert!(parsed.disable_vision, "expected true for {truthy}");
        }
        for falsy in ["0", "false", "no", "off", ""] {
            let parsed = parse_plan_cli_with_env(&arguments(&[&s1]), |k| {
                (k == "GENIE_NO_VISION").then(|| falsy.to_string())
            })
            .expect("falsy GENIE_NO_VISION parses");
            assert!(!parsed.disable_vision, "expected false for {falsy}");
        }
        assert!(
            parse_serve_with_env(&arguments(&["--model", &s1]), |k| {
                (k == "GENIE_NO_VISION").then(|| "maybe".to_string())
            })
            .is_err(),
            "invalid GENIE_NO_VISION value must fail"
        );

        // 3. Precedence: CLI overrides env (CLI --mmproj > GENIE_MMPROJ & GENIE_NO_VISION;
        //    CLI --no-vision > GENIE_NO_VISION & GENIE_MMPROJ).
        let cli_beats_env_mm = parse_serve_with_env(
            &arguments(&["--model", &s1, "--mmproj", &m_q8]),
            |k| match k {
                "GENIE_MMPROJ" => Some(m_bf16.clone()),
                "GENIE_NO_VISION" => Some("1".to_string()),
                _ => None,
            },
        )
        .expect("CLI --mmproj overrides GENIE_MMPROJ and GENIE_NO_VISION");
        assert_eq!(
            cli_beats_env_mm.mmproj_path.as_deref(),
            Some(mmproj_q8.as_path())
        );
        assert!(!cli_beats_env_mm.disable_vision);

        let cli_beats_env_nv =
            parse_serve_with_env(&arguments(&["--model", &s1, "--no-vision"]), |k| match k {
                "GENIE_MMPROJ" => Some(m_bf16.clone()),
                "GENIE_NO_VISION" => Some("0".to_string()),
                _ => None,
            })
            .expect("CLI --no-vision overrides GENIE_MMPROJ and GENIE_NO_VISION");
        assert_eq!(cli_beats_env_nv.mmproj_path, None);
        assert!(cli_beats_env_nv.disable_vision);

        // 4. Conflict rejection: CLI --mmproj + --no-vision AND env GENIE_MMPROJ + GENIE_NO_VISION=1.
        for err in [
            parse_with_env(
                &arguments(&[
                    "--model",
                    &s1,
                    "--mmproj",
                    &m_bf16,
                    "--no-vision",
                    "--prompt",
                    "hi",
                ]),
                |_| None,
            )
            .expect_err("generate conflict must fail"),
            parse_serve_with_env(
                &arguments(&["--model", &s1, "--mmproj", &m_bf16, "--no-vision"]),
                |_| None,
            )
            .expect_err("serve conflict must fail"),
            parse_plan_cli_with_env(
                &arguments(&[&s1, "--mmproj", &m_bf16, "--no-vision"]),
                |_| None,
            )
            .expect_err("plan conflict must fail"),
            parse_serve_with_env(&arguments(&["--model", &s1]), |k| match k {
                "GENIE_MMPROJ" => Some(m_bf16.clone()),
                "GENIE_NO_VISION" => Some("1".to_string()),
                _ => None,
            })
            .expect_err("env GENIE_MMPROJ + GENIE_NO_VISION conflict must fail"),
        ] {
            assert!(
                err.contains("--mmproj") && err.contains("--no-vision"),
                "conflict error must name both flags, got: {err}"
            );
        }

        // Empty `--mmproj` rejected at parse time.
        assert!(
            parse_serve_with_env(&arguments(&["--model", &s1, "--mmproj", "   "]), |_| None)
                .is_err()
        );

        // 5. Missing, non-file (directory), and incompatible explicit `--mmproj` rejected.
        let missing = root.path().join("does-not-exist-mmproj.gguf");
        let missing_err = validate_start_arguments(
            &arguments(&["--model", &s1, "--mmproj", &missing.to_string_lossy()]),
            |_| None,
        )
        .expect_err("missing --mmproj must fail");
        assert!(
            missing_err.contains("does not exist") || missing_err.contains("regular file"),
            "got: {missing_err}"
        );

        let dir_err = validate_start_arguments(
            &arguments(&["--model", &s1, "--mmproj", &build_dir.to_string_lossy()]),
            |_| None,
        )
        .expect_err("directory as --mmproj must fail");
        assert!(
            dir_err.contains("regular file") || dir_err.contains("does not exist"),
            "got: {dir_err}"
        );

        let wrong_proj_err =
            validate_start_arguments(&arguments(&["--model", &s1, "--mmproj", &m_wrong]), |_| {
                None
            })
            .expect_err("incompatible projector_type --mmproj must fail");
        assert!(
            wrong_proj_err.contains("incompatible --mmproj")
                && wrong_proj_err.contains("deepseek41v"),
            "got: {wrong_proj_err}"
        );

        // 6. Passing an mmproj file directly to `--model` is rejected with clear guidance.
        let mmproj_as_model_err = validate_local_model_path_and_shards(&mmproj_bf16, &[])
            .expect_err("mmproj passed as --model must fail");
        assert!(
            mmproj_as_model_err.contains("mmproj") && mmproj_as_model_err.contains("--mmproj"),
            "got: {mmproj_as_model_err}"
        );

        // 7. `genie attach` canonicalizes relative `--mmproj` / `GENIE_MMPROJ` and forwards `--no-vision`.
        let canon_mmproj = std::fs::canonicalize(&mmproj_q8)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let attached_cli = parse_attach_cli(
            &arguments(&[
                "--served-model-name",
                "dsv4-vl",
                "--model",
                "./IQ1_M/DeepSeek-V4.1-IQ1_M-00001-of-00002.gguf",
                "--mmproj",
                "./mmproj-DeepSeek-V4.1-Q8_0.gguf",
            ]),
            root.path(),
            |_| None,
        )
        .expect("attach with relative --mmproj succeeds");
        let mm_idx = attached_cli
            .model_arguments
            .iter()
            .position(|a| a == "--mmproj")
            .expect("--mmproj preserved");
        assert_eq!(attached_cli.model_arguments[mm_idx + 1], canon_mmproj);

        let attached_env_mm = parse_attach_cli(
            &arguments(&["--served-model-name", "dsv4-vl-env", "--model", "./IQ1_M"]),
            root.path(),
            |k| (k == "GENIE_MMPROJ").then(|| "./mmproj-DeepSeek-V4.1-Q8_0.gguf".to_string()),
        )
        .expect("attach materializes GENIE_MMPROJ");
        let env_mm_idx = attached_env_mm
            .model_arguments
            .iter()
            .position(|a| a == "--mmproj")
            .expect("GENIE_MMPROJ materialized as --mmproj");
        assert_eq!(
            attached_env_mm.model_arguments[env_mm_idx + 1],
            canon_mmproj
        );

        let attached_env_nv = parse_attach_cli(
            &arguments(&["--served-model-name", "dsv4-text", "--model", "./IQ1_M"]),
            root.path(),
            |k| (k == "GENIE_NO_VISION").then(|| "true".to_string()),
        )
        .expect("attach materializes GENIE_NO_VISION");
        assert!(attached_env_nv
            .model_arguments
            .iter()
            .any(|a| a == "--no-vision"));

        // 8. `launchd` plist/arg forwarding absolutizes `--mmproj` and preserves `--no-vision` & env.
        let normalized_args = launchd::normalize_serve_args(
            &arguments(&[
                "--model",
                "./IQ1_M/DeepSeek-V4.1-IQ1_M-00001-of-00002.gguf",
                "--mmproj",
                "./mmproj-DeepSeek-V4.1-Q8_0.gguf",
            ]),
            root.path(),
        );
        let ld_mm_idx = normalized_args
            .iter()
            .position(|a| a == "--mmproj")
            .expect("launchd keeps --mmproj");
        assert_eq!(normalized_args[ld_mm_idx + 1], canon_mmproj);

        let ld_env = launchd::collect_launchd_env(
            vec![
                (
                    "GENIE_MMPROJ".to_string(),
                    "./mmproj-DeepSeek-V4.1-Q8_0.gguf".to_string(),
                ),
                ("GENIE_NO_VISION".to_string(), "0".to_string()),
            ],
            root.path(),
            root.path(),
        );
        assert_eq!(
            ld_env.get("GENIE_MMPROJ").map(String::as_str),
            Some(canon_mmproj.as_str())
        );
        assert_eq!(ld_env.get("GENIE_NO_VISION").map(String::as_str), Some("0"));

        let ld_paths = launchd::LaunchdPaths::from_home(
            root.path().to_path_buf(),
            launchd::DEFAULT_LAUNCHD_LABEL,
        );
        let mut prog_args = vec!["/usr/local/bin/genie".to_string(), "serve".to_string()];
        prog_args.extend(normalized_args);
        prog_args.push("--no-vision".to_string());
        let plist_xml = launchd::render_launchd_plist(
            launchd::DEFAULT_LAUNCHD_LABEL,
            &prog_args,
            &ld_env,
            &ld_paths,
        );
        let parsed_plist = launchd::parse_plist_summary(&plist_xml);
        assert!(parsed_plist.program_arguments.contains(&canon_mmproj));
        assert!(parsed_plist
            .program_arguments
            .iter()
            .any(|a| a == "--no-vision"));
        assert_eq!(
            parsed_plist
                .environment
                .get("GENIE_MMPROJ")
                .map(String::as_str),
            Some(canon_mmproj.as_str())
        );
        assert_eq!(
            parsed_plist
                .environment
                .get("GENIE_NO_VISION")
                .map(String::as_str),
            Some("0")
        );

        // 9. `genie generate --image` plans cleanly on DeepSeek-V4.1-Flash, while `--frames`
        //    and `--no-vision` are rejected with actionable errors.
        let img_path = root.path().join("sample.png");
        std::fs::write(&img_path, png_claiming(64, 48)).unwrap();

        let lines = plan_deepseek_v4_visuals(
            &shard1,
            &[],
            Some(&mmproj_bf16),
            false,
            &[VisualInput {
                kind: VisualInputKind::Image,
                source: img_path.clone(),
            }],
        )
        .expect("deepseek41v --image planning succeeds");
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("source 64x48"), "line0: {}", lines[0]);
        assert!(lines[1].contains("1 image"), "line1: {}", lines[1]);

        let frames_err = plan_deepseek_v4_visuals(
            &shard1,
            &[],
            Some(&mmproj_bf16),
            false,
            &[VisualInput {
                kind: VisualInputKind::Frames,
                source: build_dir.clone(),
            }],
        )
        .expect_err("deepseek41v must reject --frames");
        assert!(
            frames_err.contains("--frames") && frames_err.contains("static --image"),
            "got: {frames_err}"
        );

        let no_vision_err = plan_deepseek_v4_visuals(
            &shard1,
            &[],
            None,
            true,
            &[VisualInput {
                kind: VisualInputKind::Image,
                source: img_path,
            }],
        )
        .expect_err("deepseek41v must reject --image when --no-vision is set");
        assert!(
            no_vision_err.contains("--no-vision"),
            "got: {no_vision_err}"
        );
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn run_eval_ppl_on_dir_evaluates_synthetic_deepseek41_gguf_with_explicit_ple() {
        use std::io::Write as _;

        struct SynthRng(u64);
        impl SynthRng {
            fn next_u64(&mut self) -> u64 {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                self.0
            }

            fn next_f32(&mut self, scale: f32) -> f32 {
                let unit = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
                (unit * 2.0 - 1.0) * scale
            }
        }

        fn f32_to_f16_bits(value: f32) -> u16 {
            let bits = value.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let abs = bits & 0x7FFF_FFFF;
            if abs > 0x7F80_0000 {
                return sign | 0x7E00;
            }
            if abs >= 0x477F_F000 {
                return sign | 0x7C00;
            }
            if abs < 0x3880_0000 {
                return sign;
            }
            let exp16 = (((abs >> 23) as i32) - 112) as u32;
            let mant23 = abs & 0x007F_FFFF;
            let rem = mant23 & 0x1FFF;
            let mut out = (exp16 << 10) | (mant23 >> 13);
            if rem > 0x1000 || (rem == 0x1000 && (out & 1) != 0) {
                out += 1;
            }
            sign | (out as u16)
        }

        enum SynthKv {
            U16(u16),
            U32(u32),
            I32(i32),
            F32(f32),
            Bool(bool),
            Str(String),
            ArrU32(Vec<u32>),
            ArrI32(Vec<i32>),
            ArrU64(Vec<u64>),
            ArrStr(Vec<String>),
        }

        fn write_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }

        fn write_kv(buf: &mut Vec<u8>, key: &str, val: &SynthKv) {
            write_str(buf, key);
            match val {
                SynthKv::U16(v) => {
                    buf.extend_from_slice(&2u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                SynthKv::U32(v) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                SynthKv::I32(v) => {
                    buf.extend_from_slice(&5u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                SynthKv::F32(v) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                SynthKv::Bool(v) => {
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(u8::from(*v));
                }
                SynthKv::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    write_str(buf, s);
                }
                SynthKv::ArrU32(v) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                SynthKv::ArrI32(v) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&5u32.to_le_bytes());
                    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                SynthKv::ArrU64(v) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&10u32.to_le_bytes());
                    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                SynthKv::ArrStr(v) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for s in v {
                        write_str(buf, s);
                    }
                }
            }
        }

        struct SynthTensor {
            name: String,
            dims: Vec<u64>,
            ggml_type: u32,
            data: Vec<u8>,
        }

        fn write_gguf(path: &Path, kvs: &[(&str, SynthKv)], tensors: &[SynthTensor]) {
            let alignment = 32usize;
            let mut header = Vec::new();
            header.extend_from_slice(b"GGUF");
            header.extend_from_slice(&3u32.to_le_bytes());
            header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            header.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
            for (k, v) in kvs {
                write_kv(&mut header, k, v);
            }
            let mut rel = 0usize;
            let mut offsets = Vec::with_capacity(tensors.len());
            for t in tensors {
                let aligned = rel.div_ceil(alignment) * alignment;
                offsets.push(aligned);
                rel = aligned + t.data.len();
            }
            for (t, &off) in tensors.iter().zip(offsets.iter()) {
                write_str(&mut header, &t.name);
                header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
                for &d in &t.dims {
                    header.extend_from_slice(&d.to_le_bytes());
                }
                header.extend_from_slice(&t.ggml_type.to_le_bytes());
                header.extend_from_slice(&(off as u64).to_le_bytes());
            }
            let data_start = header.len().div_ceil(alignment) * alignment;
            header.resize(data_start, 0);
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(&header).unwrap();
            let mut cursor = 0usize;
            for (t, &off) in tensors.iter().zip(offsets.iter()) {
                if off > cursor {
                    f.write_all(&vec![0u8; off - cursor]).unwrap();
                    cursor = off;
                }
                f.write_all(&t.data).unwrap();
                cursor += t.data.len();
            }
        }

        fn gen_f32(rng: &mut SynthRng, count: usize, scale: f32, bias: f32) -> Vec<u8> {
            let mut out = Vec::with_capacity(count * 4);
            for _ in 0..count {
                out.extend_from_slice(&(rng.next_f32(scale) + bias).to_le_bytes());
            }
            out
        }

        fn gen_q8_0(rng: &mut SynthRng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
            let nblk = rows * (cols / 32);
            let mut out = Vec::with_capacity(nblk * 34);
            let d = f32_to_f16_bits(scale / 64.0).to_le_bytes();
            for _ in 0..nblk {
                out.extend_from_slice(&d);
                for _ in 0..32 {
                    out.push((((rng.next_u64() & 0x7F) as i8).wrapping_sub(64)) as u8);
                }
            }
            out
        }

        fn gen_q5_k(rng: &mut SynthRng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
            let nblk = rows * (cols / 256);
            let mut out = Vec::with_capacity(nblk * 176);
            let d = f32_to_f16_bits(scale / 32.0).to_le_bytes();
            let dmin = f32_to_f16_bits(scale / 64.0).to_le_bytes();
            for _ in 0..nblk {
                out.extend_from_slice(&d);
                out.extend_from_slice(&dmin);
                for _ in 0..12 {
                    out.push(((rng.next_u64() & 0x07) + 1) as u8);
                }
                for _ in 0..160 {
                    out.push((rng.next_u64() & 0xFF) as u8);
                }
            }
            out
        }

        fn gen_iq1_m(
            rng: &mut SynthRng,
            experts: usize,
            rows: usize,
            cols: usize,
            scale: f32,
        ) -> Vec<u8> {
            let nblk = experts * rows * (cols / 256);
            let mut out = Vec::with_capacity(nblk * 56);
            let d = f32_to_f16_bits(scale);
            let sc0 = ((d & 0x000F) << 12) | 0x0249;
            let sc1 = ((d & 0x00F0) << 8) | 0x0249;
            let sc2 = ((d & 0x0F00) << 4) | 0x0249;
            let sc3 = (d & 0xF000) | 0x0249;
            for _ in 0..nblk {
                for _ in 0..48 {
                    out.push((rng.next_u64() & 0xFF) as u8);
                }
                out.extend_from_slice(&sc0.to_le_bytes());
                out.extend_from_slice(&sc1.to_le_bytes());
                out.extend_from_slice(&sc2.to_le_bytes());
                out.extend_from_slice(&sc3.to_le_bytes());
            }
            out
        }

        fn gen_iq2_xxs(
            rng: &mut SynthRng,
            experts: usize,
            rows: usize,
            cols: usize,
            scale: f32,
        ) -> Vec<u8> {
            let nblk = experts * rows * (cols / 256);
            let mut out = Vec::with_capacity(nblk * 66);
            let d = f32_to_f16_bits(scale).to_le_bytes();
            for _ in 0..nblk {
                out.extend_from_slice(&d);
                for _ in 0..64 {
                    out.push((rng.next_u64() & 0xFF) as u8);
                }
            }
            out
        }

        fn gen_iq4_nl(rng: &mut SynthRng, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
            let nblk = rows * (cols / 32);
            let mut out = Vec::with_capacity(nblk * 18);
            let d = f32_to_f16_bits(scale / 64.0).to_le_bytes();
            for _ in 0..nblk {
                out.extend_from_slice(&d);
                for _ in 0..16 {
                    out.push((rng.next_u64() & 0xFF) as u8);
                }
            }
            out
        }

        const GGML_TYPE_F32: u32 = 0;
        const GGML_TYPE_Q8_0: u32 = 8;
        const GGML_TYPE_Q5_K: u32 = 13;
        const GGML_TYPE_IQ2_XXS: u32 = 16;
        const GGML_TYPE_IQ4_NL: u32 = 20;
        const GGML_TYPE_IQ1_M: u32 = 29;

        let model_dir = TempDir::new("eval_ppl_dsv4_model");
        let ple_dir = TempDir::new("eval_ppl_dsv4_ple");
        let mut rng = SynthRng(0xD504_4242_u64 | 1);

        let mut vocab_tokens = Vec::with_capacity(262);
        let mut token_types = Vec::with_capacity(262);
        for special in [
            deepseek_v4_flash::BOS_TOKEN,
            deepseek_v4_flash::EOS_TOKEN,
            deepseek_v4_flash::USER_TOKEN,
            deepseek_v4_flash::ASSISTANT_TOKEN,
            deepseek_v4_flash::THINK_START_TOKEN,
            deepseek_v4_flash::THINK_END_TOKEN,
        ] {
            vocab_tokens.push(special.to_owned());
            token_types.push(3i32);
        }
        for b in 0u8..=255u8 {
            vocab_tokens.push(format!("<0x{b:02X}>"));
            token_types.push(6i32);
        }
        let vocab = vocab_tokens.len();
        let hidden = 256usize;
        let num_layers = 6usize;
        let n_head = 8usize;
        let head_dim = 64usize;
        let rotary_dim = 32usize;
        let q_rank = 256usize;
        let swa = 128usize;
        let o_groups = 4usize;
        let o_rank = 64usize;
        let group_in = (n_head * head_dim) / o_groups;
        let idx_nh = 4usize;
        let idx_hd = 32usize;
        let idx_top_k = 16usize;
        let cand_src = 4i32;
        let cand_topk_blocks = 8usize;
        let cand_bs = 8usize;
        let hc_mult = 4usize;
        let hc_dim = hc_mult * hidden;
        let hc_mix_dim = 24usize;
        let n_exp = 8usize;
        let n_exp_used = 2usize;
        let exp_ff = 256usize;
        let ple_layers: Vec<u32> = vec![1, 4];
        let ple_ngram = 4usize;
        let ple_heads_per_ngram = 8usize;
        let ple_n_heads = (ple_ngram - 1) * ple_heads_per_ngram;
        let ple_head_dim = 256usize;
        let small_primes: [u64; 24] = [
            17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103,
            107, 109, 113,
        ];
        let mut head_offsets = Vec::with_capacity(48);
        let mut head_vocab_sizes = Vec::with_capacity(48);
        let mut total_ple_rows = 0u64;
        for _ in 0..2 {
            for &p in &small_primes {
                head_offsets.push(total_ple_rows);
                head_vocab_sizes.push(p);
                total_ple_rows += p;
            }
        }
        let layer_multipliers: Vec<u64> = vec![101, 211, 307, 401, 503, 601, 701, 809];
        let token_map: Vec<i32> = (0..vocab as i32).collect();

        let mut shard1_tensors = vec![
            SynthTensor {
                name: "token_embd.weight".to_owned(),
                dims: vec![hidden as u64, vocab as u64],
                ggml_type: GGML_TYPE_Q8_0,
                data: gen_q8_0(&mut rng, vocab, hidden, 0.25),
            },
            SynthTensor {
                name: "output_norm.weight".to_owned(),
                dims: vec![hidden as u64],
                ggml_type: GGML_TYPE_F32,
                data: gen_f32(&mut rng, hidden, 0.05, 1.0),
            },
            SynthTensor {
                name: "output.weight".to_owned(),
                dims: vec![hidden as u64, vocab as u64],
                ggml_type: GGML_TYPE_Q5_K,
                data: gen_q5_k(&mut rng, vocab, hidden, 0.15),
            },
        ];
        let mut shard2_tensors = Vec::new();
        let compress_ratios: [u32; 6] = [0, 0, 2, 2, 1, 1];
        let kv_sources: [u32; 2] = [2, 4];
        let idx_sources: [u32; 3] = [2, 4, 5];

        for (i, &ratio) in compress_ratios.iter().enumerate() {
            let dst = if i < 3 {
                &mut shard1_tensors
            } else {
                &mut shard2_tensors
            };
            dst.extend([
                SynthTensor {
                    name: format!("blk.{i}.hc_attn_fn.weight"),
                    dims: vec![hc_dim as u64, hc_mix_dim as u64],
                    ggml_type: GGML_TYPE_Q8_0,
                    data: gen_q8_0(&mut rng, hc_mix_dim, hc_dim, 0.08),
                },
                SynthTensor {
                    name: format!("blk.{i}.hc_attn_base.weight"),
                    dims: vec![hc_mix_dim as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, hc_mix_dim, 0.1, 0.0),
                },
                SynthTensor {
                    name: format!("blk.{i}.hc_attn_scale.weight"),
                    dims: vec![3],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, 3, 0.05, 0.1),
                },
                SynthTensor {
                    name: format!("blk.{i}.hc_ffn_fn.weight"),
                    dims: vec![hc_dim as u64, hc_mix_dim as u64],
                    ggml_type: GGML_TYPE_Q8_0,
                    data: gen_q8_0(&mut rng, hc_mix_dim, hc_dim, 0.08),
                },
                SynthTensor {
                    name: format!("blk.{i}.hc_ffn_base.weight"),
                    dims: vec![hc_mix_dim as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, hc_mix_dim, 0.1, 0.0),
                },
                SynthTensor {
                    name: format!("blk.{i}.hc_ffn_scale.weight"),
                    dims: vec![3],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, 3, 0.05, 0.1),
                },
                SynthTensor {
                    name: format!("blk.{i}.attn_norm.weight"),
                    dims: vec![hidden as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, hidden, 0.05, 1.0),
                },
                SynthTensor {
                    name: format!("blk.{i}.attn_sinks.weight"),
                    dims: vec![n_head as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, n_head, 0.2, 0.0),
                },
                SynthTensor {
                    name: format!("blk.{i}.attn_q_a.weight"),
                    dims: vec![hidden as u64, q_rank as u64],
                    ggml_type: GGML_TYPE_Q5_K,
                    data: gen_q5_k(&mut rng, q_rank, hidden, 0.12),
                },
                SynthTensor {
                    name: format!("blk.{i}.attn_q_a_norm.weight"),
                    dims: vec![q_rank as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, q_rank, 0.05, 1.0),
                },
                SynthTensor {
                    name: format!("blk.{i}.attn_q_b.weight"),
                    dims: vec![q_rank as u64, (n_head * head_dim) as u64],
                    ggml_type: GGML_TYPE_Q8_0,
                    data: gen_q8_0(&mut rng, n_head * head_dim, q_rank, 0.12),
                },
                SynthTensor {
                    name: format!("blk.{i}.attn_kv.weight"),
                    dims: vec![hidden as u64, head_dim as u64],
                    ggml_type: GGML_TYPE_Q8_0,
                    data: gen_q8_0(&mut rng, head_dim, hidden, 0.12),
                },
                SynthTensor {
                    name: format!("blk.{i}.attn_kv_a_norm.weight"),
                    dims: vec![head_dim as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, head_dim, 0.05, 1.0),
                },
                SynthTensor {
                    name: format!("blk.{i}.attn_output_a.weight"),
                    dims: vec![group_in as u64, (o_groups * o_rank) as u64],
                    ggml_type: GGML_TYPE_Q8_0,
                    data: gen_q8_0(&mut rng, o_groups * o_rank, group_in, 0.12),
                },
                SynthTensor {
                    name: format!("blk.{i}.attn_output_b.weight"),
                    dims: vec![(o_groups * o_rank) as u64, hidden as u64],
                    ggml_type: GGML_TYPE_Q5_K,
                    data: gen_q5_k(&mut rng, hidden, o_groups * o_rank, 0.12),
                },
            ]);
            if kv_sources.contains(&(i as u32)) {
                dst.extend([
                    SynthTensor {
                        name: format!("blk.{i}.attn_compressor_kv.weight"),
                        dims: vec![hidden as u64, head_dim as u64],
                        ggml_type: GGML_TYPE_Q8_0,
                        data: gen_q8_0(&mut rng, head_dim, hidden, 0.12),
                    },
                    SynthTensor {
                        name: format!("blk.{i}.attn_compressor_norm.weight"),
                        dims: vec![head_dim as u64],
                        ggml_type: GGML_TYPE_F32,
                        data: gen_f32(&mut rng, head_dim, 0.05, 1.0),
                    },
                    SynthTensor {
                        name: format!("blk.{i}.indexer.attn_k.weight"),
                        dims: vec![head_dim as u64, idx_hd as u64],
                        ggml_type: GGML_TYPE_Q8_0,
                        data: gen_q8_0(&mut rng, idx_hd, head_dim, 0.12),
                    },
                    SynthTensor {
                        name: format!("blk.{i}.indexer.k_norm.weight"),
                        dims: vec![idx_hd as u64],
                        ggml_type: GGML_TYPE_F32,
                        data: gen_f32(&mut rng, idx_hd, 0.05, 1.0),
                    },
                ]);
                if ratio > 1 {
                    dst.push(SynthTensor {
                        name: format!("blk.{i}.attn_compressor_gate.weight"),
                        dims: vec![hidden as u64, head_dim as u64],
                        ggml_type: GGML_TYPE_Q8_0,
                        data: gen_q8_0(&mut rng, head_dim, hidden, 0.12),
                    });
                }
            }
            if idx_sources.contains(&(i as u32)) {
                dst.extend([
                    SynthTensor {
                        name: format!("blk.{i}.indexer.attn_q_b.weight"),
                        dims: vec![q_rank as u64, (idx_nh * idx_hd) as u64],
                        ggml_type: GGML_TYPE_Q8_0,
                        data: gen_q8_0(&mut rng, idx_nh * idx_hd, q_rank, 0.12),
                    },
                    SynthTensor {
                        name: format!("blk.{i}.indexer.proj.weight"),
                        dims: vec![hidden as u64, idx_nh as u64],
                        ggml_type: GGML_TYPE_F32,
                        data: gen_f32(&mut rng, idx_nh * hidden, 0.15, 0.0),
                    },
                ]);
            }
            if ple_layers.contains(&(i as u32)) {
                let concat_w = ple_n_heads * ple_head_dim;
                dst.extend([
                    SynthTensor {
                        name: format!("blk.{i}.engram_kv.weight"),
                        dims: vec![concat_w as u64, ((hc_mult + 1) * hidden) as u64],
                        ggml_type: GGML_TYPE_Q8_0,
                        data: gen_q8_0(&mut rng, (hc_mult + 1) * hidden, concat_w, 0.04),
                    },
                    SynthTensor {
                        name: format!("blk.{i}.engram_gate.weight"),
                        dims: vec![hidden as u64, hc_mult as u64],
                        ggml_type: GGML_TYPE_F32,
                        data: gen_f32(&mut rng, hc_mult * hidden, 0.1, 1.0),
                    },
                ]);
            }
            dst.extend([
                SynthTensor {
                    name: format!("blk.{i}.ffn_norm.weight"),
                    dims: vec![hidden as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, hidden, 0.05, 1.0),
                },
                SynthTensor {
                    name: format!("blk.{i}.ffn_gate_inp.weight"),
                    dims: vec![hidden as u64, n_exp as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, n_exp * hidden, 0.15, 0.0),
                },
                SynthTensor {
                    name: format!("blk.{i}.exp_probs_b.bias"),
                    dims: vec![n_exp as u64],
                    ggml_type: GGML_TYPE_F32,
                    data: gen_f32(&mut rng, n_exp, 0.05, 0.0),
                },
            ]);
            let (exp_ty, g_data, u_data, d_data) = if i % 2 == 0 {
                (
                    GGML_TYPE_IQ1_M,
                    gen_iq1_m(&mut rng, n_exp, exp_ff, hidden, 0.02),
                    gen_iq1_m(&mut rng, n_exp, exp_ff, hidden, 0.02),
                    gen_iq1_m(&mut rng, n_exp, hidden, exp_ff, 0.02),
                )
            } else {
                (
                    GGML_TYPE_IQ2_XXS,
                    gen_iq2_xxs(&mut rng, n_exp, exp_ff, hidden, 0.02),
                    gen_iq2_xxs(&mut rng, n_exp, exp_ff, hidden, 0.02),
                    gen_iq2_xxs(&mut rng, n_exp, hidden, exp_ff, 0.02),
                )
            };
            dst.extend([
                SynthTensor {
                    name: format!("blk.{i}.ffn_gate_exps.weight"),
                    dims: vec![hidden as u64, exp_ff as u64, n_exp as u64],
                    ggml_type: exp_ty,
                    data: g_data,
                },
                SynthTensor {
                    name: format!("blk.{i}.ffn_up_exps.weight"),
                    dims: vec![hidden as u64, exp_ff as u64, n_exp as u64],
                    ggml_type: exp_ty,
                    data: u_data,
                },
                SynthTensor {
                    name: format!("blk.{i}.ffn_down_exps.weight"),
                    dims: vec![exp_ff as u64, hidden as u64, n_exp as u64],
                    ggml_type: exp_ty,
                    data: d_data,
                },
                SynthTensor {
                    name: format!("blk.{i}.ffn_gate_shexp.weight"),
                    dims: vec![hidden as u64, exp_ff as u64],
                    ggml_type: GGML_TYPE_Q8_0,
                    data: gen_q8_0(&mut rng, exp_ff, hidden, 0.1),
                },
                SynthTensor {
                    name: format!("blk.{i}.ffn_up_shexp.weight"),
                    dims: vec![hidden as u64, exp_ff as u64],
                    ggml_type: GGML_TYPE_Q8_0,
                    data: gen_q8_0(&mut rng, exp_ff, hidden, 0.1),
                },
                SynthTensor {
                    name: format!("blk.{i}.ffn_down_shexp.weight"),
                    dims: vec![exp_ff as u64, hidden as u64],
                    ggml_type: GGML_TYPE_Q5_K,
                    data: gen_q5_k(&mut rng, hidden, exp_ff, 0.1),
                },
            ]);
        }

        let total_backbone_tensors = (shard1_tensors.len() + shard2_tensors.len()) as i32;
        let shard1_kvs = vec![
            (
                "general.architecture",
                SynthKv::Str("deepseek41".to_owned()),
            ),
            ("general.alignment", SynthKv::U32(32)),
            ("split.no", SynthKv::U16(0)),
            ("split.count", SynthKv::U16(2)),
            ("split.tensors.count", SynthKv::I32(total_backbone_tensors)),
            ("deepseek41.context_length", SynthKv::U32(512)),
            ("deepseek41.embedding_length", SynthKv::U32(hidden as u32)),
            ("deepseek41.block_count", SynthKv::U32(num_layers as u32)),
            ("deepseek41.feed_forward_length", SynthKv::U32(0)),
            (
                "deepseek41.attention.head_count",
                SynthKv::U32(n_head as u32),
            ),
            ("deepseek41.attention.head_count_kv", SynthKv::U32(1)),
            (
                "deepseek41.attention.key_length",
                SynthKv::U32(head_dim as u32),
            ),
            (
                "deepseek41.attention.value_length",
                SynthKv::U32(head_dim as u32),
            ),
            (
                "deepseek41.attention.layer_norm_rms_epsilon",
                SynthKv::F32(1e-20),
            ),
            (
                "deepseek41.attention.q_lora_rank",
                SynthKv::U32(q_rank as u32),
            ),
            (
                "deepseek41.attention.sliding_window",
                SynthKv::U32(swa as u32),
            ),
            (
                "deepseek41.attention.output_group_count",
                SynthKv::U32(o_groups as u32),
            ),
            (
                "deepseek41.attention.output_lora_rank",
                SynthKv::U32(o_rank as u32),
            ),
            (
                "deepseek41.attention.compress_ratios",
                SynthKv::ArrU32(compress_ratios.to_vec()),
            ),
            (
                "deepseek41.attention.compress_rope_freq_base",
                SynthKv::F32(100_000.0),
            ),
            (
                "deepseek41.attention.kv_source_layers",
                SynthKv::ArrU32(kv_sources.to_vec()),
            ),
            (
                "deepseek41.attention.indexer.head_count",
                SynthKv::U32(idx_nh as u32),
            ),
            (
                "deepseek41.attention.indexer.key_length",
                SynthKv::U32(idx_hd as u32),
            ),
            (
                "deepseek41.attention.indexer.top_k",
                SynthKv::U32(idx_top_k as u32),
            ),
            (
                "deepseek41.attention.indexer.source_layers",
                SynthKv::ArrU32(idx_sources.to_vec()),
            ),
            (
                "deepseek41.attention.indexer.candidate_source_layer",
                SynthKv::I32(cand_src),
            ),
            (
                "deepseek41.attention.indexer.candidate_top_k_blocks",
                SynthKv::U32(cand_topk_blocks as u32),
            ),
            (
                "deepseek41.attention.indexer.candidate_block_size",
                SynthKv::U32(cand_bs as u32),
            ),
            (
                "deepseek41.hyper_connection.count",
                SynthKv::U32(hc_mult as u32),
            ),
            (
                "deepseek41.hyper_connection.sinkhorn_iterations",
                SynthKv::U32(20),
            ),
            ("deepseek41.hyper_connection.epsilon", SynthKv::F32(1e-6)),
            ("deepseek41.hash_layer_count", SynthKv::U32(0)),
            ("deepseek41.expert_count", SynthKv::U32(n_exp as u32)),
            (
                "deepseek41.expert_used_count",
                SynthKv::U32(n_exp_used as u32),
            ),
            (
                "deepseek41.expert_feed_forward_length",
                SynthKv::U32(exp_ff as u32),
            ),
            ("deepseek41.expert_shared_count", SynthKv::U32(1)),
            ("deepseek41.expert_gating_func", SynthKv::U32(4)),
            ("deepseek41.expert_weights_norm", SynthKv::Bool(true)),
            ("deepseek41.expert_weights_scale", SynthKv::F32(1.5)),
            ("deepseek41.expert_group_count", SynthKv::U32(2)),
            ("deepseek41.expert_group_used_count", SynthKv::U32(1)),
            ("deepseek41.swiglu_clamp_exp", SynthKv::F32(10.0)),
            ("deepseek41.swiglu_clamp_shexp", SynthKv::F32(10.0)),
            (
                "deepseek41.rope.dimension_count",
                SynthKv::U32(rotary_dim as u32),
            ),
            ("deepseek41.rope.freq_base", SynthKv::F32(10_000.0)),
            (
                "deepseek41.rope.scaling.type",
                SynthKv::Str("yarn".to_owned()),
            ),
            ("deepseek41.rope.scaling.factor", SynthKv::F32(4.0)),
            (
                "deepseek41.rope.scaling.original_context_length",
                SynthKv::U32(128),
            ),
            ("deepseek41.rope.scaling.finetuned", SynthKv::Bool(true)),
            ("deepseek41.rope.scaling.yarn_ext_factor", SynthKv::F32(1.0)),
            (
                "deepseek41.rope.scaling.yarn_attn_factor",
                SynthKv::F32(1.0),
            ),
            ("deepseek41.rope.scaling.yarn_beta_fast", SynthKv::F32(32.0)),
            ("deepseek41.rope.scaling.yarn_beta_slow", SynthKv::F32(1.0)),
            ("deepseek41.ple.layers", SynthKv::ArrU32(ple_layers)),
            ("deepseek41.ple.ngram_size", SynthKv::U32(ple_ngram as u32)),
            (
                "deepseek41.ple.heads_per_ngram",
                SynthKv::U32(ple_heads_per_ngram as u32),
            ),
            (
                "deepseek41.embedding_length_per_layer_input",
                SynthKv::U32(ple_head_dim as u32),
            ),
            (
                "deepseek41.ple.layer_multipliers",
                SynthKv::ArrU64(layer_multipliers),
            ),
            ("deepseek41.ple.head_offsets", SynthKv::ArrU64(head_offsets)),
            (
                "deepseek41.ple.head_vocab_sizes",
                SynthKv::ArrU64(head_vocab_sizes),
            ),
            ("deepseek41.engram.pad_token_id", SynthKv::U32(0)),
            ("deepseek41.engram.token_map", SynthKv::ArrI32(token_map)),
            ("tokenizer.ggml.model", SynthKv::Str("gpt2".to_owned())),
            ("tokenizer.ggml.pre", SynthKv::Str("deepseek-v3".to_owned())),
            ("tokenizer.ggml.tokens", SynthKv::ArrStr(vocab_tokens)),
            ("tokenizer.ggml.merges", SynthKv::ArrStr(Vec::new())),
            ("tokenizer.ggml.token_type", SynthKv::ArrI32(token_types)),
            ("tokenizer.ggml.bos_token_id", SynthKv::U32(0)),
            ("tokenizer.ggml.eos_token_id", SynthKv::U32(1)),
            ("tokenizer.ggml.add_bos_token", SynthKv::Bool(true)),
            ("tokenizer.ggml.add_eos_token", SynthKv::Bool(false)),
        ];
        let shard2_kvs = vec![
            ("general.alignment", SynthKv::U32(32)),
            ("split.no", SynthKv::U16(1)),
            ("split.count", SynthKv::U16(2)),
            ("split.tensors.count", SynthKv::I32(total_backbone_tensors)),
        ];

        let shard1_path = model_dir.path().join("dsv41-eval-00001-of-00002.gguf");
        let shard2_path = model_dir.path().join("dsv41-eval-00002-of-00002.gguf");
        write_gguf(&shard1_path, &shard1_kvs, &shard1_tensors);
        write_gguf(&shard2_path, &shard2_kvs, &shard2_tensors);

        // Place the PLE Engram shard in a separate directory so explicit
        // `--ple` / `extra_gguf_shards` wiring is exercised end-to-end.
        let ple_path = ple_dir.path().join("custom-engram-iq4nl.gguf");
        let ple_tensor = SynthTensor {
            name: blocks::PLE_TENSOR_NAME.to_owned(),
            dims: vec![ple_head_dim as u64, total_ple_rows],
            ggml_type: GGML_TYPE_IQ4_NL,
            data: gen_iq4_nl(&mut rng, total_ple_rows as usize, ple_head_dim, 0.2),
        };
        write_gguf(
            &ple_path,
            &[("general.alignment", SynthKv::U32(32))],
            &[ple_tensor],
        );

        let corpus_path = model_dir.path().join("corpus.txt");
        std::fs::write(&corpus_path, "The quick brown fox jumps over the lazy dog.").unwrap();

        let report = run_eval_ppl_on_dir(
            &shard1_path,
            std::slice::from_ref(&ple_path),
            &corpus_path,
            Some(24),
            KvFormat::Bf16,
            ActivationFormat::Auto,
        )
        .expect("run_eval_ppl_on_dir must succeed for synthetic deepseek41 GGUF + --ple");

        assert_eq!(report.token_count, 23);
        assert!(report.total_nll.is_finite() && report.total_nll > 0.0);
        assert!(report.mean_nll.is_finite() && report.mean_nll > 0.0);
        assert!(report.perplexity.is_finite() && report.perplexity > 1.0);
        let json_line = format_eval_ppl_json(&report).expect("valid eval-ppl JSON line");
        let parsed: serde_json::Value = serde_json::from_str(&json_line).unwrap();
        assert_eq!(parsed["token_count"], 23);
    }

    #[test]
    fn real_model_loader_hf_cache_key_widens_variant_and_coexists_in_flat_repo() {
        use crate::planner::tests::gguf_test_fixtures;

        let dir = TempDir::new("loader_multi_variant_flat");
        let iq1 = dir.path().join("Model-IQ1_S.gguf");
        let iq2 = dir.path().join("Model-IQ2_XXS.gguf");
        let ple = dir.path().join("Engram-IQ4_NL.gguf");
        let mmproj = dir.path().join("mmproj-BF16.gguf");
        gguf_test_fixtures::write_single_backbone(&iq1, gguf_test_fixtures::GGML_TYPE_IQ1_S);
        gguf_test_fixtures::write_single_backbone(&iq2, gguf_test_fixtures::GGML_TYPE_IQ2_XXS);
        gguf_test_fixtures::write_ple_shard(&ple, 64);
        gguf_test_fixtures::write_mmproj(
            &mmproj,
            deepseek_v4_flash::VISION_PROJECTOR_TYPE,
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
            64,
        );

        let spec_iq1 = hub::parse_hf_repo_spec("owner/flat-gguf:IQ1_S").unwrap();
        let spec_iq1_lower = hub::parse_hf_repo_spec("owner/flat-gguf:iq1_s").unwrap();
        let spec_iq2 = hub::parse_hf_repo_spec("owner/flat-gguf:IQ2_XXS").unwrap();
        assert_ne!(
            RealModelLoader::hf_cache_key(&spec_iq1, true),
            RealModelLoader::hf_cache_key(&spec_iq2, true),
            "different :variant selectors must not collide in RealModelLoader cache"
        );
        assert_eq!(
            RealModelLoader::hf_cache_key(&spec_iq1, true),
            RealModelLoader::hf_cache_key(&spec_iq1_lower, true),
            ":variant cache key must be case-insensitive"
        );

        let loader = RealModelLoader::default();
        let resolved_iq1 = hub::ResolvedHfModel {
            primary_path: iq1.clone(),
            ple_path: Some(ple.clone()),
            mmproj_path: Some(mmproj.clone()),
            drafter_path: None,
        };
        let resolved_iq2 = hub::ResolvedHfModel {
            primary_path: iq2.clone(),
            ple_path: Some(ple.clone()),
            mmproj_path: Some(mmproj.clone()),
            drafter_path: None,
        };
        loader.remember_snapshot(&spec_iq1, true, &resolved_iq1);
        loader.remember_snapshot(&spec_iq2, true, &resolved_iq2);

        // Both Shard-1 `.gguf` file paths coexist in the same flat snapshot without `AmbiguousBackbone`.
        assert_eq!(
            loader.lookup_cached_snapshot(&spec_iq1, true),
            Some(resolved_iq1.clone())
        );
        assert_eq!(
            loader.lookup_cached_snapshot(&spec_iq2, true),
            Some(resolved_iq2)
        );

        // Verify explicit CLI overrides win over auto-resolved `ResolvedHfModel` aux paths.
        let custom_ple = dir.path().join("custom-ple.gguf");
        gguf_test_fixtures::write_ple_shard(&custom_ple, 32);
        let custom_mm = dir.path().join("custom-mmproj.gguf");
        gguf_test_fixtures::write_mmproj(
            &custom_mm,
            deepseek_v4_flash::VISION_PROJECTOR_TYPE,
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
            32,
        );

        let (auto_shards, auto_mm) =
            planner::merge_resolved_hf_aux(&resolved_iq1, &[], None, false);
        assert_eq!(auto_shards, vec![ple.clone()]);
        assert_eq!(auto_mm, Some(mmproj.clone()));

        let (no_vis_shards, no_vis_mm) =
            planner::merge_resolved_hf_aux(&resolved_iq1, &[], None, true);
        assert_eq!(no_vis_shards, vec![ple.clone()]);
        assert_eq!(no_vis_mm, None);

        let (ovr_shards, ovr_mm) = planner::merge_resolved_hf_aux(
            &resolved_iq1,
            std::slice::from_ref(&custom_ple),
            Some(&custom_mm),
            false,
        );
        assert_eq!(ovr_shards, vec![custom_ple]);
        assert_eq!(ovr_mm, Some(custom_mm));

        // Deleting the primary shard invalidates the cached snapshot entry cleanly.
        std::fs::remove_file(&iq1).unwrap();
        assert_eq!(loader.lookup_cached_snapshot(&spec_iq1, true), None);
        assert!(loader.lookup_cached_snapshot(&spec_iq2, true).is_some());
    }

    #[test]
    fn real_model_loader_concurrent_multi_variant_attach_coexists() {
        use crate::planner::tests::gguf_test_fixtures;
        use std::sync::{Arc, Barrier};

        let dir = TempDir::new("loader_concurrent_multi_variant");
        let iq1 = dir.path().join("Model-IQ1_S.gguf");
        let iq2 = dir.path().join("Model-IQ2_XXS.gguf");
        let ple = dir.path().join("Engram-IQ4_NL.gguf");
        gguf_test_fixtures::write_single_backbone(&iq1, gguf_test_fixtures::GGML_TYPE_IQ1_S);
        gguf_test_fixtures::write_single_backbone(&iq2, gguf_test_fixtures::GGML_TYPE_IQ2_XXS);
        gguf_test_fixtures::write_ple_shard(&ple, 64);

        let loader = Arc::new(RealModelLoader::default());
        let barrier = Arc::new(Barrier::new(4));
        let specs = [
            (
                hub::parse_hf_repo_spec("owner/flat-gguf:IQ1_S").unwrap(),
                hub::ResolvedHfModel {
                    primary_path: iq1.clone(),
                    ple_path: Some(ple.clone()),
                    mmproj_path: None,
                    drafter_path: None,
                },
            ),
            (
                hub::parse_hf_repo_spec("owner/flat-gguf:IQ2_XXS").unwrap(),
                hub::ResolvedHfModel {
                    primary_path: iq2.clone(),
                    ple_path: Some(ple.clone()),
                    mmproj_path: None,
                    drafter_path: None,
                },
            ),
        ];

        let handles: Vec<_> = (0..4)
            .map(|tid| {
                let loader = Arc::clone(&loader);
                let barrier = Arc::clone(&barrier);
                let (spec, expected) = specs[tid % 2].clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    for _ in 0..32 {
                        loader.remember_snapshot(&spec, true, &expected);
                        let got = loader.lookup_cached_snapshot(&spec, true);
                        assert_eq!(got.as_ref(), Some(&expected));
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(
            loader.lookup_cached_snapshot(&specs[0].0, true),
            Some(specs[0].1.clone())
        );
        assert_eq!(
            loader.lookup_cached_snapshot(&specs[1].0, true),
            Some(specs[1].1.clone())
        );
    }

    #[test]
    fn qwen4exp_gguf_plan_visuals_refuses_frames() {
        use crate::planner::tests::gguf_test_fixtures;

        let root = TempDir::new("qwen4exp_frames_refusal");
        let variant_dir = root.path().join("IQ1_M");
        std::fs::create_dir_all(&variant_dir).unwrap();
        let (shard1, shard2, _, _) = gguf_test_fixtures::write_qwen4exp_split_ple_backbone(
            &variant_dir,
            "Qwen3.8-Flash-Next-IQ1_M",
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
            gguf_test_fixtures::GGML_TYPE_IQ4_NL,
        );
        let frames_dir = root.path().join("frames");
        std::fs::create_dir_all(&frames_dir).unwrap();

        let err = plan_qwen4_gguf_visuals(
            &shard1,
            std::slice::from_ref(&shard2),
            None,
            false,
            &[VisualInput {
                kind: VisualInputKind::Frames,
                source: frames_dir,
            }],
        )
        .expect_err("qwen4exp GGUF must refuse --frames");
        assert!(
            err.contains("--frames") && err.contains("--image"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn qwen4exp_gguf_preflight_image_context_hint_and_missing_shard2_ple_override() {
        use crate::planner::tests::gguf_test_fixtures;

        let root = TempDir::new("qwen4exp_cli_preflight");
        let variant_dir = root.path().join("IQ1_M");
        std::fs::create_dir_all(&variant_dir).unwrap();
        let (shard1, shard2, _, _) = gguf_test_fixtures::write_qwen4exp_split_ple_backbone(
            &variant_dir,
            "Qwen3.8-Flash-Next-IQ1_M",
            gguf_test_fixtures::GGML_TYPE_IQ1_M,
            gguf_test_fixtures::GGML_TYPE_IQ4_NL,
        );
        let mmproj = root.path().join("mmproj-Qwen3.8-Flash-Next-BF16.gguf");
        gguf_test_fixtures::write_qwen4exp_mmproj(
            &mmproj,
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
            128,
        );
        let bad_mmproj = root.path().join("mmproj-wrong.gguf");
        gguf_test_fixtures::write_mmproj(
            &bad_mmproj,
            deepseek_v4_flash::VISION_PROJECTOR_TYPE,
            256,
            gguf_test_fixtures::GGML_TYPE_BF16,
            64,
        );

        // 1. Context hint reads `qwen4exp.context_length` on both shard file and directory.
        assert_eq!(
            read_local_config_context_hint(&shard1),
            Some(planner::DEFAULT_TARGET_CONTEXT)
        );
        assert_eq!(
            read_local_config_context_hint(&variant_dir),
            Some(planner::DEFAULT_TARGET_CONTEXT)
        );
        assert!(is_qwen4_gguf_model(&shard1));
        assert!(is_qwen4_gguf_model(&variant_dir));

        // 2. `validate_mmproj_for_local_model` accepts `qwen3vl_merger` and rejects mismatched projector.
        validate_mmproj_for_local_model(&shard1, &[], Some(&mmproj))
            .expect("compatible qwen3vl_merger mmproj must validate");
        let mismatch_err = validate_mmproj_for_local_model(&shard1, &[], Some(&bad_mmproj))
            .expect_err("deepseek41v mmproj on qwen4exp must fail");
        assert!(
            mismatch_err.contains("qwen3vl_merger"),
            "got: {mismatch_err}"
        );

        // 3. `genie generate --image` preflight accepts with auto-discovered or explicit mmproj,
        //    and refuses cleanly with `--no-vision` or missing mmproj.
        let img_path = root.path().join("sample.png");
        std::fs::write(&img_path, png_claiming(64, 64)).unwrap();
        let visuals = vec![VisualInput {
            kind: VisualInputKind::Image,
            source: img_path.clone(),
        }];

        let auto_lines = plan_qwen4_gguf_visuals(&shard1, &[], None, false, &visuals)
            .expect("qwen4exp --image preflight succeeds with auto-discovered parent mmproj");
        assert_eq!(auto_lines.len(), 2);
        assert!(auto_lines[0].contains("64x64"), "line0: {}", auto_lines[0]);

        let no_vis_err = plan_qwen4_gguf_visuals(&shard1, &[], None, true, &visuals)
            .expect_err("qwen4exp --image must reject --no-vision");
        assert!(no_vis_err.contains("--no-vision"), "got: {no_vis_err}");

        // Remove parent mmproj -> missing mmproj refusal.
        std::fs::remove_file(&mmproj).unwrap();
        let missing_mm_err = plan_qwen4_gguf_visuals(&shard1, &[], None, false, &visuals)
            .expect_err("qwen4exp --image must reject when no mmproj is present");
        assert!(
            missing_mm_err.contains("qwen3vl_merger") && missing_mm_err.contains("--mmproj"),
            "got: {missing_mm_err}"
        );

        // 4. Removing trailing Shard 2 fails without `--ple`, and passes CLI preflight WITH explicit `--ple`.
        std::fs::remove_file(&shard2).unwrap();
        assert!(
            validate_local_model_path_and_shards(&shard1, &[]).is_err(),
            "missing trailing Shard 2 without --ple must fail preflight"
        );
        let explicit_ple = root.path().join("external-ple.gguf");
        gguf_test_fixtures::write_qwen4exp_ple_shard(&explicit_ple, 32_768);
        validate_local_model_path_and_shards(&shard1, std::slice::from_ref(&explicit_ple))
            .expect("missing trailing Shard 2 with explicit --ple must pass preflight");
    }

    #[test]
    fn model_rm_safety_guard_matches_variant_hf_and_aux_gguf_paths() {
        let root = TempDir::new("genie-rm-variant-guard");
        let hf_hub = root.path().join("hub");
        let repo_id = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF";
        let repo_dir = hf_hub.join(format!("models--{}", repo_id.replace('/', "--")));
        let snap_dir = repo_dir.join("snapshots").join("deadbeef");
        std::fs::create_dir_all(&snap_dir).unwrap();
        let ple_file = snap_dir.join("ple.gguf");
        let mmproj_file = snap_dir.join("mmproj.gguf");
        let shard2_file = snap_dir.join("shard2.gguf");
        std::fs::write(&ple_file, b"ple").unwrap();
        std::fs::write(&mmproj_file, b"mmproj").unwrap();
        std::fs::write(&shard2_file, b"shard2").unwrap();

        let target = models::LocalModelEntry {
            name: repo_id.to_string(),
            path: snap_dir.clone(),
            source: models::ModelCacheSource::HfCache,
            architecture: "qwen4exp+vision".to_string(),
            quantization: "multi-GGUF".to_string(),
            speculator: String::new(),
            size_bytes: 1024,
            complete: true,
        };

        // Live daemon `m.source` checks with `:variant` selectors.
        assert!(source_matches_local_target(
            &format!("hf:{repo_id}:IQ3_XXS"),
            &target,
            Some(&hf_hub),
        ));
        assert!(source_matches_local_target(
            &format!("hf:{repo_id}:IQ3_XXS@main"),
            &target,
            Some(&hf_hub),
        ));
        assert!(source_matches_local_target(
            &format!("hf:{repo_id}:IQ3_XXS/sub"),
            &target,
            Some(&hf_hub),
        ));
        assert!(!source_matches_local_target(
            &format!("hf:{repo_id}-Other:IQ3_XXS"),
            &target,
            Some(&hf_hub),
        ));

        // Persisted `attached-models.json` checks for `:variant` and local `--ple`/`--mmproj`/`--gguf-shard`.
        let make_spec = |args: &[&str]| registry::PersistedModelSpec {
            served_model_name: "qwen4".to_string(),
            arguments: args.iter().map(|s| s.to_string()).collect(),
            created: 0,
            kind: server::engine::ModelKind::Generation,
            kind_verified: true,
        };
        assert!(persisted_spec_references_target(
            &make_spec(&["--model-hf", &format!("{repo_id}:IQ3_XXS")]),
            &target,
            Some(&hf_hub),
        ));
        assert!(persisted_spec_references_target(
            &make_spec(&[
                "--model",
                "/tmp/other.gguf",
                "--ple",
                ple_file.to_str().unwrap()
            ]),
            &target,
            Some(&hf_hub),
        ));
        assert!(persisted_spec_references_target(
            &make_spec(&[
                "--model",
                "/tmp/other.gguf",
                "--mmproj",
                mmproj_file.to_str().unwrap(),
            ]),
            &target,
            Some(&hf_hub),
        ));
        assert!(persisted_spec_references_target(
            &make_spec(&[
                "--model",
                "/tmp/other.gguf",
                "--gguf-shard",
                shard2_file.to_str().unwrap(),
            ]),
            &target,
            Some(&hf_hub),
        ));
        assert!(!persisted_spec_references_target(
            &make_spec(&["--model-hf", "other/repo:IQ3_XXS"]),
            &target,
            Some(&hf_hub),
        ));
    }

    #[test]
    fn speculative_hf_allows_cross_format_dflash2_and_rejects_gguf_drafter_variant() {
        let variant_spec =
            hub::parse_hf_repo_spec("ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS").unwrap();
        let plain_spec = hub::parse_hf_repo_spec("owner/safetensors-model").unwrap();
        let drafter_spec = hub::parse_hf_repo_spec("RadixArk/Qwen4-35B-A3B-Dflash2").unwrap();
        let gguf_drafter_spec = hub::parse_hf_repo_spec("owner/gguf-drafter:Q8_0").unwrap();

        // Cross-format GGUF backbone `:variant` paired with SafeTensors DFlash2 `--speculative-hf`
        // passes upfront validation (architecture compatibility is verified after header resolution).
        reject_speculative_hf_for_hf_gguf_spec(Some(&variant_spec), Some(&drafter_spec)).expect(
            ":variant --model-hf with SafeTensors --speculative-hf must pass upfront check",
        );
        reject_speculative_hf_for_hf_gguf_spec(Some(&plain_spec), Some(&drafter_spec))
            .expect("non-variant --model-hf with --speculative-hf must pass upfront check");

        // Passing a GGUF `:variant` spec to `--speculative-hf` itself is rejected upfront.
        let err =
            reject_speculative_hf_for_hf_gguf_spec(Some(&variant_spec), Some(&gguf_drafter_spec))
                .expect_err("GGUF :variant --speculative-hf must be rejected upfront");
        assert!(err.contains("--speculative-hf"), "got: {err}");

        let serve_args: Vec<String> = vec![
            "--model-hf",
            "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS",
            "--speculative-hf",
            "owner/gguf-drafter:Q8_0",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let serve_opts = parse_serve_with_env(&serve_args, |_| None).unwrap();
        let serve_err = validate_model_serve_options(&serve_opts, &|_| None, false)
            .expect_err("serve/start/attach must reject GGUF :variant --speculative-hf upfront");
        assert!(serve_err.contains("--speculative-hf"), "got: {serve_err}");

        let plan_err = plan_command(&serve_args)
            .expect_err("plan must reject GGUF :variant --speculative-hf upfront");
        assert!(plan_err.contains("--speculative-hf"), "got: {plan_err}");
    }

    #[test]
    fn cli_dfly_drafter_wiring_cross_format_dflash2_and_gguf_output_formats() {
        use crate::planner::tests::gguf_test_fixtures;

        let dir = TempDir::new("cli-dfly-and-hybrid-spec");
        let hy4_path = dir.path().join("Hy4.1-flash-IQ2_S.gguf");
        let dfly_path = dir.path().join("dfly-Hy4.1-flash-BF16.gguf");
        let nemo_path = dir.path().join("NemoChonk-IQ3_XXS.gguf");
        let muse_path = dir.path().join("Muse-Glimmer-IQ3_XXS.gguf");
        let q4_dir = dir.path().join("q4");
        std::fs::create_dir_all(&q4_dir).unwrap();

        let (hy4_bb, _, _) = gguf_test_fixtures::build_hy4_flash_gguf_bytes(
            gguf_test_fixtures::GGML_TYPE_Q1_0,
            gguf_test_fixtures::GGML_TYPE_Q8_0,
        );
        let dfly_bytes =
            gguf_test_fixtures::build_hy4_dfly_bytes(256, gguf_test_fixtures::GGML_TYPE_BF16);
        let (nemo_bb, _, _) = gguf_test_fixtures::build_nemochonk_gguf_bytes(
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            gguf_test_fixtures::GGML_TYPE_Q8_0,
        );
        let (muse_bb, _) = gguf_test_fixtures::build_muse_glimmer_gguf_bytes(
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
        );
        std::fs::write(&hy4_path, &hy4_bb).unwrap();
        std::fs::write(&dfly_path, &dfly_bytes).unwrap();
        std::fs::write(&nemo_path, &nemo_bb).unwrap();
        std::fs::write(&muse_path, &muse_bb).unwrap();
        let (q4_s1, _, _, _) = gguf_test_fixtures::write_qwen4exp_split_ple_backbone(
            &q4_dir,
            "Swift-Qwen4-IQ3_XXS",
            gguf_test_fixtures::GGML_TYPE_IQ3_XXS,
            gguf_test_fixtures::GGML_TYPE_Q2_0,
        );

        // 1. `validate_local_drafter_path` accepts valid `dfly-*.gguf`.
        validate_local_drafter_path(&dfly_path)
            .expect("valid dfly-Hy4.1-flash-BF16.gguf must pass --speculative validation");

        // 2. `validate_local_model_path_and_shards` emits drafter-specific error on `--model dfly-*.gguf`.
        let model_err = validate_local_model_path_and_shards(&dfly_path, &[])
            .expect_err("passing dfly-*.gguf to --model must fail");
        assert!(
            model_err.contains("DFly2.1 speculative drafter")
                && model_err.contains("--speculative"),
            "got: {model_err}"
        );

        // 3. `ResolvedHfModel.drafter_path` wiring respects defaults, `--no-speculative`, and explicit override.
        let resolved = hub::ResolvedHfModel {
            primary_path: hy4_path.clone(),
            ple_path: None,
            mmproj_path: None,
            drafter_path: Some(dfly_path.clone()),
        };
        assert_eq!(
            planner::merge_resolved_hf_drafter(&resolved, None, None, false),
            Some(dfly_path.clone())
        );
        assert_eq!(
            planner::merge_resolved_hf_drafter(&resolved, None, None, true),
            None
        );
        let explicit_dir = dir.path().join("explicit-drafter");
        std::fs::create_dir_all(&explicit_dir).unwrap();
        assert_eq!(
            planner::merge_resolved_hf_drafter(&resolved, Some(&explicit_dir), None, false),
            None
        );

        let mut flags = SpeculativeFlags {
            hf_bundled_drafter: Some(dfly_path.clone()),
            ..Default::default()
        };
        assert_eq!(
            flags.resolve_drafter(&hy4_path),
            Some((dfly_path.clone(), true)),
            "HF bundled drafter must resolve fail-open"
        );
        flags.disabled = true;
        assert_eq!(flags.resolve_drafter(&hy4_path), None);
        flags.disabled = false;
        flags.drafter = Some(explicit_dir.clone());
        assert_eq!(
            flags.resolve_drafter(&hy4_path),
            Some((explicit_dir, false)),
            "explicit --speculative must override HF bundled drafter fail-closed"
        );

        // 4. Cross-format SafeTensors `--speculative-hf` allowed on qwen4exp/nemochonk/muse-glimmer GGUF,
        //    rejected on hy_v4_flash GGUF.
        let dflash_spec = hub::parse_hf_repo_spec("RadixArk/Qwen4-35B-A3B-Dflash2").unwrap();
        reject_speculative_hf_for_gguf_model(&q4_s1, Some(&dflash_spec))
            .expect("qwen4exp GGUF + SafeTensors --speculative-hf must be allowed");
        reject_speculative_hf_for_gguf_model(&nemo_path, Some(&dflash_spec))
            .expect("nemochonk GGUF + SafeTensors --speculative-hf must be allowed");
        reject_speculative_hf_for_gguf_model(&muse_path, Some(&dflash_spec))
            .expect("muse-glimmer GGUF + SafeTensors --speculative-hf must be allowed");
        let hy4_spec_err = reject_speculative_hf_for_gguf_model(&hy4_path, Some(&dflash_spec))
            .expect_err("hy_v4_flash GGUF + SafeTensors --speculative-hf must be rejected");
        assert!(hy4_spec_err.contains("dfly-*.gguf"), "got: {hy4_spec_err}");

        // 5. Output format detection routes all 3 new GGUF architectures accurately.
        assert_eq!(
            adapter::detect_output_format(&hy4_path),
            server::parsers::OutputFormat::Hy4Opensource
        );
        assert_eq!(
            adapter::detect_output_format(&nemo_path),
            server::parsers::OutputFormat::MistralLarge5
        );
        assert_eq!(
            adapter::detect_output_format(&muse_path),
            server::parsers::OutputFormat::MuseGlimmer
        );
    }

    #[test]
    fn hf_snapshot_cache_separates_no_speculative_from_bundled_drafter() {
        use crate::planner::tests::gguf_test_fixtures;

        let root = std::env::temp_dir().join(format!(
            "genie_snapshot_cache_spec_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let (hy4_bb, _, _) = gguf_test_fixtures::build_hy4_flash_gguf_bytes(
            gguf_test_fixtures::GGML_TYPE_Q1_0,
            gguf_test_fixtures::GGML_TYPE_Q8_0,
        );
        let hy4_dfly =
            gguf_test_fixtures::build_hy4_dfly_bytes(256, gguf_test_fixtures::GGML_TYPE_BF16);
        let primary = root.join("Hy4.1-flash-IQ2_S.gguf");
        let dfly = root.join("dfly-Hy4.1-flash-BF16.gguf");
        std::fs::write(&primary, &hy4_bb).unwrap();
        std::fs::write(&dfly, &hy4_dfly).unwrap();

        let loader = RealModelLoader::default();
        let spec = hub::parse_hf_repo_spec("ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF:IQ2_S").unwrap();

        // First attach with `--no-speculative` caches `drafter_path: None` under `want_bundled_drafter = false`.
        loader.remember_snapshot(
            &spec,
            false,
            &hub::ResolvedHfModel {
                primary_path: primary.clone(),
                ple_path: None,
                mmproj_path: None,
                drafter_path: None,
            },
        );
        assert!(loader.lookup_cached_snapshot(&spec, false).is_some());
        assert!(
            loader.lookup_cached_snapshot(&spec, true).is_none(),
            "a --no-speculative snapshot entry must not shadow a subsequent speculative attach"
        );

        // Subsequent speculative attach caches `drafter_path: Some(dfly)` and validates `dfly.is_file()`.
        loader.remember_snapshot(
            &spec,
            true,
            &hub::ResolvedHfModel {
                primary_path: primary.clone(),
                ple_path: None,
                mmproj_path: None,
                drafter_path: Some(dfly.clone()),
            },
        );
        assert_eq!(
            loader
                .lookup_cached_snapshot(&spec, true)
                .and_then(|r| r.drafter_path),
            Some(dfly.clone())
        );

        // Removing the drafter file invalidates the cached speculative snapshot.
        std::fs::remove_file(&dfly).unwrap();
        assert!(loader.lookup_cached_snapshot(&spec, true).is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn real_model_loader_populates_agent_metadata_and_sampling_precedence() {
        assert_eq!(
            sampling_f32_to_json_number(0.9_f32).map(|n| n.to_string()),
            Some("0.9".to_string()),
            "f32 0.9 must serialize as exact 0.9 without f32->f64 drift"
        );
        assert_eq!(
            sampling_f32_to_json_number(0.0_f32).map(|n| n.to_string()),
            Some("0".to_string())
        );
        assert_eq!(
            sampling_f32_to_json_number(-0.0_f32).map(|n| n.to_string()),
            Some("0".to_string())
        );
        assert_eq!(sampling_f32_to_json_number(f32::NAN), None);
        assert_eq!(sampling_f32_to_json_number(f32::INFINITY), None);

        let dir = TempDir::new("real_loader_agent_metadata");
        let cfg = serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe",
                "hidden_size": 256,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 128,
                "max_position_embeddings": 65536,
                "rms_norm_eps": 1e-6,
                "layer_types": ["linear_attention", "qwen_sparse_attention"],
                "linear_num_key_heads": 4,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "linear_conv_kernel_dim": 4,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 128,
                "shared_expert_intermediate_size": 128
            },
            "vision_config": {
                "model_type": "qwen4_moe_vision",
                "depth": 2,
                "hidden_size": 64,
                "num_heads": 4,
                "intermediate_size": 128,
                "out_hidden_size": 256,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "in_channels": 3,
                "num_position_embeddings": 64,
                "deepstack_visual_indexes": []
            }
        });
        std::fs::write(dir.path().join("config.json"), cfg.to_string()).unwrap();
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"temperature": 0.6, "top_p": 0.95}"#,
        )
        .unwrap();

        let loader = RealModelLoader::default();
        let dir_str = dir.path().display().to_string();

        // 1. Default flags inherit generation_config.json and vision capability.
        let v_default = <RealModelLoader as registry::ModelLoader>::validate(
            &loader,
            "qwen4",
            &["--model".to_string(), dir_str.clone()],
        )
        .expect("validate local qwen4 vlm");
        assert!(v_default.agent_metadata.kind_verified);
        assert!(v_default.agent_metadata.supports_vision);
        assert!(!v_default.agent_metadata.supports_video);
        assert_eq!(
            v_default
                .agent_metadata
                .default_temperature
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("0.6")
        );
        assert_eq!(
            v_default
                .agent_metadata
                .default_top_p
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("0.95")
        );

        // 2. Explicit CLI overrides beat generation_config.json with exact JSON decimal representation.
        let v_override = <RealModelLoader as registry::ModelLoader>::validate(
            &loader,
            "qwen4",
            &[
                "--model".to_string(),
                dir_str.clone(),
                "--temperature".to_string(),
                "0.9".to_string(),
                "--no-vision".to_string(),
            ],
        )
        .expect("validate with temperature override and --no-vision");
        assert!(!v_override.agent_metadata.supports_vision);
        assert_eq!(
            v_override
                .agent_metadata
                .default_temperature
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("0.9")
        );
        assert_eq!(
            v_override
                .agent_metadata
                .default_top_p
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("0.95")
        );

        // 3. `--no-generation-config` skips generation_config.json while keeping explicit overrides.
        let v_no_gen = <RealModelLoader as registry::ModelLoader>::validate(
            &loader,
            "qwen4",
            &[
                "--model".to_string(),
                dir_str.clone(),
                "--no-generation-config".to_string(),
            ],
        )
        .expect("validate with --no-generation-config");
        assert_eq!(v_no_gen.agent_metadata.default_temperature, None);
        assert_eq!(v_no_gen.agent_metadata.default_top_p, None);

        let v_no_gen_with_override = <RealModelLoader as registry::ModelLoader>::validate(
            &loader,
            "qwen4",
            &[
                "--model".to_string(),
                dir_str,
                "--no-generation-config".to_string(),
                "--top-p".to_string(),
                "0.85".to_string(),
            ],
        )
        .expect("validate with --no-generation-config and --top-p");
        assert_eq!(
            v_no_gen_with_override.agent_metadata.default_temperature,
            None
        );
        assert_eq!(
            v_no_gen_with_override
                .agent_metadata
                .default_top_p
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("0.85")
        );

        // 4. Uncached remote HF repo reports kind_verified=false, vision/video=false,
        // while preserving explicit CLI sampling overrides.
        let v_remote = <RealModelLoader as registry::ModelLoader>::validate(
            &loader,
            "remote",
            &[
                "--model-hf".to_string(),
                "nonexistent-owner-genie-test/uncached-repo-metadata".to_string(),
                "--temperature".to_string(),
                "0.9".to_string(),
            ],
        )
        .expect("validate uncached remote hf repo");
        assert_eq!(v_remote.kind, None);
        assert!(!v_remote.agent_metadata.kind_verified);
        assert!(!v_remote.agent_metadata.supports_vision);
        assert!(!v_remote.agent_metadata.supports_video);
        assert_eq!(
            v_remote
                .agent_metadata
                .default_temperature
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("0.9")
        );
        assert_eq!(v_remote.agent_metadata.default_top_p, None);
    }

    #[test]
    fn docs_models_md_cli_snippets_parse_cleanly_with_negative_control() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let models_md = manifest_dir.join("../../docs/models.md");
        let content = std::fs::read_to_string(&models_md)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", models_md.display()));

        fn parse_genie_snippet(tokens: &[String], cwd: &Path) -> Result<(), String> {
            assert!(
                tokens.first().map(String::as_str) == Some("genie"),
                "expected genie invocation: {tokens:?}"
            );
            let sub = tokens.get(1).map(String::as_str).unwrap_or("");
            let args = &tokens[2..];
            // Materialize placeholder `./...` local file paths referenced by doc examples
            // inside `cwd` so path-existence checks in `attach` exercise real CLI parsing.
            for tok in args {
                if let Some(rel) = tok.strip_prefix("./") {
                    let target = cwd.join(rel);
                    if let Some(parent) = target.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    if !target.exists() {
                        if rel.contains("mmproj") && rel.ends_with(".gguf") {
                            crate::planner::tests::gguf_test_fixtures::write_mmproj(
                                &target,
                                deepseek_v4_flash::VISION_PROJECTOR_TYPE,
                                256,
                                crate::planner::tests::gguf_test_fixtures::GGML_TYPE_Q8_0,
                                32,
                            );
                        } else if rel.ends_with(".gguf") {
                            // Minimal valid GGUF v3 header (magic + v3 + 0 tensors + 0 kv).
                            let mut hdr = Vec::with_capacity(24);
                            hdr.extend_from_slice(b"GGUF");
                            hdr.extend_from_slice(&3u32.to_le_bytes());
                            hdr.extend_from_slice(&0u64.to_le_bytes());
                            hdr.extend_from_slice(&0u64.to_le_bytes());
                            let _ = std::fs::write(&target, &hdr);
                        } else {
                            let _ = std::fs::write(&target, b"");
                        }
                    }
                }
            }
            match sub {
                "plan" => parse_plan_cli(args).map(|_| ()),
                "serve" => parse_serve_with_env(args, |_| None).map(|_| ()),
                "start" => {
                    let (serve_args, _) = split_start_only_flags(args);
                    validate_start_arguments(&serve_args, |_| None).map(|_| ())
                }
                "attach" => parse_attach_cli(args, cwd, |_| None).map(|_| ()),
                "generate" => parse_with_env(args, |_| None).map(|_| ()),
                "eval-ppl" => parse_eval_ppl_cli(args).map(|_| ()),
                "transcribe" => parse_transcribe_cli(args).map(|_| ()),
                "model" => match args.first().map(String::as_str) {
                    Some("pull") => parse_model_pull_cli_with_env(&args[1..], |_| None).map(|_| ()),
                    Some("ls") => Ok(()),
                    Some("rm") => parse_model_rm_cli(&args[1..]).map(|_| ()),
                    other => Err(format!("unknown model subcommand: {other:?}")),
                },
                other => Err(format!("unrecognized genie subcommand in docs: '{other}'")),
            }
        }

        // Extract shell fenced blocks (`sh` / `bash`) and join `\` line continuations.
        let mut in_sh = false;
        let mut commands: Vec<String> = Vec::new();
        let mut current = String::new();
        for raw_line in content.lines() {
            let trimmed = raw_line.trim();
            if let Some(fence) = trimmed.strip_prefix("```") {
                if in_sh {
                    if !current.trim().is_empty() {
                        commands.push(std::mem::take(&mut current));
                    }
                    in_sh = false;
                } else {
                    let lang = fence.trim();
                    in_sh = lang == "sh" || lang == "bash";
                }
                continue;
            }
            if !in_sh || trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some(prefix) = trimmed.strip_suffix('\\') {
                current.push_str(prefix.trim_end());
                current.push(' ');
            } else {
                current.push_str(trimmed);
                commands.push(std::mem::take(&mut current));
            }
        }

        let tmp_cwd = TempDir::new("docs_models_cli_parse");
        let mut parsed_count = 0usize;
        for cmd in &commands {
            let tokens: Vec<String> = cmd.split_whitespace().map(str::to_string).collect();
            if tokens.first().map(String::as_str) != Some("genie") {
                continue;
            }
            parse_genie_snippet(&tokens, tmp_cwd.path()).unwrap_or_else(|err| {
                panic!("docs/models.md snippet failed CLI parse:\n  {cmd}\n  error: {err}")
            });
            parsed_count += 1;
        }
        assert!(
            parsed_count >= 25,
            "expected at least 25 genie CLI snippets in docs/models.md, parsed {parsed_count}"
        );

        // Negative control: an unknown flag must be rejected by the same validator.
        let bad_tokens: Vec<String> = [
            "genie",
            "serve",
            "--model-hf",
            "org/repo",
            "--nonexistent-docs-validation-flag",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        assert!(
            parse_genie_snippet(&bad_tokens, tmp_cwd.path()).is_err(),
            "CLI snippet validator negative control must reject unknown flags"
        );
    }
}
