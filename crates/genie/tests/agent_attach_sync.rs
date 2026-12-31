#![forbid(unsafe_code)]

//! End-to-end UDS binary integration tests for client-side coding-agent
//! configuration sync (`genie attach --agent` and `genie detach --agent`).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

use serde_json::{json, Value};
use server::control::{
    bind_control_socket, serve_control_socket, AttachRequest, AttachResponse, ControlError,
    ControlHandler, ControlStatusResponse, DetachRequest, DetachResponse, ManagedModelInfo,
    ModelAgentMetadata,
};
use server::engine::ModelKind;
use tokio_util::sync::CancellationToken;
use toml_edit::DocumentMut;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("ga-{prefix}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn genie_bin() -> &'static str {
    env!("CARGO_BIN_EXE_genie")
}

/// Run the compiled `genie` binary with `$HOME` (and optional `$KIMI_CODE_HOME`)
/// strictly isolated to temporary directories.
fn run_genie(home: &Path, kimi_code_home: Option<&str>, args: &[&str]) -> Output {
    let mut cmd = Command::new(genie_bin());
    for (key, _) in std::env::vars() {
        if key.starts_with("GENIE_")
            || matches!(
                key.as_str(),
                "HOME" | "KIMI_CODE_HOME" | "HF_HOME" | "XDG_CACHE_HOME"
            )
        {
            cmd.env_remove(&key);
        }
    }
    cmd.env("HOME", home);
    cmd.env("XDG_CACHE_HOME", home.join(".cache"));
    cmd.env("HF_HOME", home.join(".cache").join("huggingface"));
    if let Some(kimi_home) = kimi_code_home {
        cmd.env("KIMI_CODE_HOME", kimi_home);
    }
    cmd.args(args);
    cmd.output().expect("execute genie binary")
}

#[derive(Clone)]
struct MockModelSpec {
    source: String,
    kind: ModelKind,
    state: String,
    context: Option<usize>,
    agent_metadata: ModelAgentMetadata,
}

struct MockState {
    endpoint: String,
    specs: HashMap<String, MockModelSpec>,
    attached: BTreeMap<String, ManagedModelInfo>,
    attach_requests: Vec<AttachRequest>,
    detach_requests: Vec<DetachRequest>,
    status_calls: usize,
}

impl MockState {
    fn new(endpoint: &str) -> Self {
        Self {
            endpoint: endpoint.to_string(),
            specs: HashMap::new(),
            attached: BTreeMap::new(),
            attach_requests: Vec::new(),
            detach_requests: Vec::new(),
            status_calls: 0,
        }
    }
}

struct MockControlHandler {
    state: Arc<Mutex<MockState>>,
}

impl ControlHandler for MockControlHandler {
    fn status(&self) -> ControlStatusResponse {
        let mut guard = self.state.lock().expect("lock mock state");
        guard.status_calls += 1;
        ControlStatusResponse {
            pid: std::process::id(),
            endpoint: guard.endpoint.clone(),
            uptime_secs: 42,
            uma_total_bytes: None,
            uma_budget_bytes: None,
            models: guard.attached.values().cloned().collect(),
        }
    }

    fn attach(&self, request: AttachRequest) -> Result<AttachResponse, ControlError> {
        let mut guard = self.state.lock().expect("lock mock state");
        guard.attach_requests.push(request.clone());
        let spec = guard
            .specs
            .get(&request.served_model_name)
            .cloned()
            .ok_or_else(|| {
                ControlError::bad_request(format!(
                    "unexpected test model '{}'",
                    request.served_model_name
                ))
            })?;
        let replaced = guard.attached.contains_key(&request.served_model_name);
        if replaced && !request.replace {
            return Err(ControlError::conflict(format!(
                "model '{}' is already attached (pass --replace to overwrite)",
                request.served_model_name
            )));
        }
        let info = ManagedModelInfo {
            served_model_name: request.served_model_name.clone(),
            source: spec.source,
            kind: spec.kind,
            state: spec.state,
            active_requests: 0,
            estimated_uma_bytes: 1024,
            context: spec.context,
            max_concurrency: 2,
            idle_timeout_secs: Some(600),
            last_active_secs_ago: None,
            last_error: None,
            arguments: request.arguments,
            agent_metadata: spec.agent_metadata,
        };
        guard
            .attached
            .insert(request.served_model_name, info.clone());
        Ok(AttachResponse {
            model: info,
            replaced,
        })
    }

    fn detach(&self, request: DetachRequest) -> Result<DetachResponse, ControlError> {
        let mut guard = self.state.lock().expect("lock mock state");
        guard.detach_requests.push(request.clone());
        match guard.attached.remove(&request.served_model_name) {
            Some(removed) => Ok(DetachResponse {
                served_model_name: removed.served_model_name,
                was_loaded: removed.state == "loaded",
            }),
            None => Err(ControlError::not_found(format!(
                "model '{}' is not attached",
                request.served_model_name
            ))),
        }
    }
}

struct MockControlServer {
    sock_path: PathBuf,
    state: Arc<Mutex<MockState>>,
    shutdown: CancellationToken,
    thread: Option<thread::JoinHandle<()>>,
}

impl MockControlServer {
    fn start(sock_path: PathBuf, endpoint: &str) -> Self {
        let state = Arc::new(Mutex::new(MockState::new(endpoint)));
        let handler = Arc::new(MockControlHandler {
            state: Arc::clone(&state),
        });
        let shutdown = CancellationToken::new();
        let shutdown_worker = shutdown.clone();
        let sock_worker = sock_path.clone();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);

        let thread = thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build tokio runtime for mock control server");
            rt.block_on(async move {
                match bind_control_socket(&sock_worker, handler) {
                    Ok(bound) => {
                        let _ = ready_tx.send(Ok(()));
                        serve_control_socket(bound, shutdown_worker).await;
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                    }
                }
            });
        });

        ready_rx
            .recv()
            .expect("receive mock bind signal")
            .expect("bind mock control socket");

        Self {
            sock_path,
            state,
            shutdown,
            thread: Some(thread),
        }
    }

    fn socket(&self) -> &Path {
        &self.sock_path
    }

    fn set_spec(&self, served_model_name: &str, spec: MockModelSpec) {
        self.state
            .lock()
            .expect("lock mock state")
            .specs
            .insert(served_model_name.to_string(), spec);
    }

    fn take_attach_requests(&self) -> Vec<AttachRequest> {
        let mut guard = self.state.lock().expect("lock mock state");
        std::mem::take(&mut guard.attach_requests)
    }

    fn status_calls(&self) -> usize {
        self.state.lock().expect("lock mock state").status_calls
    }
}

impl Drop for MockControlServer {
    fn drop(&mut self) {
        self.shutdown.cancel();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn json_num(raw: &str) -> serde_json::Number {
    serde_json::from_str(raw).expect("valid JSON number")
}

fn write_file_with_parent(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, content).expect("write fixture file");
}

#[test]
fn full_five_agent_attach_replace_and_detach_lifecycle() {
    let home = TempDir::new("lc-h");
    let sock_dir = TempDir::new("lc-s");
    let server = MockControlServer::start(sock_dir.path().join("c.sock"), "http://0.0.0.0:8123");

    // Seed pre-existing user dotfiles with unrelated providers, secrets, comments,
    // `$schema`, and a non-Genie Qwen OpenAI entry sharing `id == "qwen4"`.
    let pi_path = home.path().join(".pi/agent/models.json");
    write_file_with_parent(
        &pi_path,
        &serde_json::to_string_pretty(&json!({
            "$schema": "https://pi.dev/schemas/models.schema.json",
            "customTopLevel": { "keep": true },
            "providers": {
                "openai": {
                    "api": "openai-completions",
                    "baseUrl": "https://api.openai.com/v1",
                    "apiKey": "sk-cloud-secret-keep",
                    "models": [{ "id": "gpt-5" }]
                }
            }
        }))
        .unwrap(),
    );

    let codex_path = home.path().join(".codex/config.toml");
    write_file_with_parent(
        &codex_path,
        "\
# Codex user top comment
approval_policy = \"on-request\"
model = \"gpt-5\"
model_provider = \"openai\"

# Preserve user cloud provider
[model_providers.openai]
name = \"OpenAI\"
base_url = \"https://api.openai.com/v1\"
api_key = \"sk-cloud-secret-keep\"
",
    );

    let claude_path = home.path().join(".claude/settings.json");
    write_file_with_parent(
        &claude_path,
        &serde_json::to_string_pretty(&json!({
            "theme": "dark",
            "env": {
                "CLOUD_SECRET": "sk-cloud-secret-keep"
            }
        }))
        .unwrap(),
    );

    let kimi_path = home.path().join(".kimi-code/config.toml");
    write_file_with_parent(
        &kimi_path,
        "\
# Kimi user top comment
default_model = \"moonshot/k2\"

[providers.moonshot]
type = \"openai\"
base_url = \"https://api.moonshot.ai/v1\"
api_key = \"sk-cloud-secret-keep\"

[models.\"moonshot/k2\"]
provider = \"moonshot\"
model = \"k2\"
",
    );

    let qwen_path = home.path().join(".qwen/settings.json");
    write_file_with_parent(
        &qwen_path,
        &serde_json::to_string_pretty(&json!({
            "security": { "auth": { "selectedType": "openai" } },
            "env": {
                "DASHSCOPE_API_KEY": "sk-cloud-secret-keep"
            },
            "modelProviders": {
                "openai": [
                    {
                        "id": "qwen4",
                        "name": "Cloud Qwen4",
                        "baseUrl": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                        "envKey": "DASHSCOPE_API_KEY"
                    }
                ]
            }
        }))
        .unwrap(),
    );

    // Configure mock model specs.
    server.set_spec(
        "qwen4",
        MockModelSpec {
            source: "hf:gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic".to_string(),
            kind: ModelKind::Generation,
            state: "sleeping".to_string(),
            context: Some(262_144),
            agent_metadata: ModelAgentMetadata {
                supports_vision: true,
                supports_video: false,
                kind_verified: true,
                default_temperature: Some(json_num("0.6")),
                default_top_p: Some(json_num("0.95")),
            },
        },
    );
    server.set_spec(
        "muse",
        MockModelSpec {
            source: "hf:gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic".to_string(),
            kind: ModelKind::Generation,
            state: "sleeping".to_string(),
            context: Some(1_048_576),
            agent_metadata: ModelAgentMetadata {
                supports_vision: true,
                supports_video: true,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
        },
    );
    server.set_spec(
        "minicpm",
        MockModelSpec {
            source: "hf:gpustack/MiniCPM5-15B-A2.5B-MLX-4bit-dynamic".to_string(),
            kind: ModelKind::Generation,
            state: "sleeping".to_string(),
            context: Some(131_072),
            agent_metadata: ModelAgentMetadata {
                supports_vision: false,
                supports_video: false,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
        },
    );

    // 1. Attach Generation VLM across all 5 agents.
    let sock_str = server.socket().to_str().unwrap();
    let out = run_genie(
        home.path(),
        None,
        &[
            "attach",
            "--served-model-name",
            "qwen4",
            "--model-hf",
            "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
            "--agent",
            "pi,codex,claude-code,kimi-code,qwen",
            "--control-socket",
            sock_str,
        ],
    );
    assert!(
        out.status.success(),
        "attach qwen4 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // Verify `--agent` was stripped from `AttachRequest.arguments`.
    let attach_reqs = server.take_attach_requests();
    assert_eq!(attach_reqs.len(), 1);
    assert!(
        !attach_reqs[0]
            .arguments
            .iter()
            .any(|arg| arg.contains("--agent") || arg.contains("claude-code")),
        "--agent must be stripped from AttachRequest.arguments: {:?}",
        attach_reqs[0].arguments
    );

    // Verify Pi.
    let pi_doc: Value = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
    assert_eq!(
        pi_doc["$schema"],
        "https://pi.dev/schemas/models.schema.json"
    );
    assert_eq!(pi_doc["customTopLevel"]["keep"], true);
    assert_eq!(
        pi_doc["providers"]["openai"]["apiKey"],
        "sk-cloud-secret-keep"
    );
    assert_eq!(pi_doc["providers"]["genie"]["api"], "openai-completions");
    assert_eq!(
        pi_doc["providers"]["genie"]["baseUrl"],
        "http://127.0.0.1:8123/v1"
    );
    assert_eq!(pi_doc["providers"]["genie"]["apiKey"], "local");
    let pi_qwen4 = &pi_doc["providers"]["genie"]["models"][0];
    assert_eq!(pi_qwen4["id"], "qwen4");
    assert_eq!(pi_qwen4["name"], "[Genie] qwen4");
    assert_eq!(pi_qwen4["reasoning"], true);
    assert_eq!(pi_qwen4["input"], json!(["text", "image"]));
    assert_eq!(pi_qwen4["contextWindow"], 262_144);
    assert_eq!(pi_qwen4["maxTokens"], 128_000);

    // Verify Codex.
    let codex_raw = fs::read_to_string(&codex_path).unwrap();
    assert!(codex_raw.contains("# Codex user top comment"));
    assert!(codex_raw.contains("# Preserve user cloud provider"));
    let codex_doc: DocumentMut = codex_raw.parse().unwrap();
    assert_eq!(codex_doc["model"].as_str(), Some("qwen4"));
    assert_eq!(codex_doc["model_provider"].as_str(), Some("genie"));
    assert_eq!(
        codex_doc["model_providers"]["genie"]["base_url"].as_str(),
        Some("http://127.0.0.1:8123/v1")
    );
    assert_eq!(
        codex_doc["model_providers"]["genie"]["wire_api"].as_str(),
        Some("responses")
    );
    assert_eq!(
        codex_doc["model_providers"]["openai"]["api_key"].as_str(),
        Some("sk-cloud-secret-keep")
    );

    // Verify Claude Code (bare URL without `/v1`).
    let claude_doc: Value =
        serde_json::from_str(&fs::read_to_string(&claude_path).unwrap()).unwrap();
    assert_eq!(claude_doc["theme"], "dark");
    assert_eq!(claude_doc["env"]["CLOUD_SECRET"], "sk-cloud-secret-keep");
    assert_eq!(
        claude_doc["env"]["ANTHROPIC_BASE_URL"],
        "http://127.0.0.1:8123"
    );
    assert_eq!(claude_doc["env"]["ANTHROPIC_AUTH_TOKEN"], "local");
    assert_eq!(claude_doc["env"]["ANTHROPIC_MODEL"], "qwen4");

    // Verify Kimi Code.
    let kimi_raw = fs::read_to_string(&kimi_path).unwrap();
    assert!(kimi_raw.contains("# Kimi user top comment"));
    let kimi_doc: DocumentMut = kimi_raw.parse().unwrap();
    assert_eq!(
        kimi_doc["providers"]["genie"]["base_url"].as_str(),
        Some("http://127.0.0.1:8123/v1")
    );
    assert_eq!(
        kimi_doc["providers"]["moonshot"]["api_key"].as_str(),
        Some("sk-cloud-secret-keep")
    );
    let kimi_qwen4 = kimi_doc["models"]["genie/qwen4"].as_table().unwrap();
    assert_eq!(kimi_qwen4["display_name"].as_str(), Some("[Genie] qwen4"));
    assert_eq!(kimi_qwen4["max_context_size"].as_integer(), Some(262_144));
    assert_eq!(kimi_qwen4["max_output_size"].as_integer(), Some(128_000));
    let qwen4_caps: Vec<&str> = kimi_qwen4["capabilities"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(qwen4_caps.contains(&"image_in"));
    assert!(!qwen4_caps.contains(&"video_in"));

    // Verify Qwen (exact decimal JSON numbers and preserved same-id cloud entry).
    let qwen_raw = fs::read_to_string(&qwen_path).unwrap();
    assert!(
        qwen_raw.contains("\"temperature\": 0.6"),
        "expected exact 0.6 in:\n{qwen_raw}"
    );
    assert!(
        qwen_raw.contains("\"top_p\": 0.95"),
        "expected exact 0.95 in:\n{qwen_raw}"
    );
    assert!(!qwen_raw.contains("0.6000000"));
    assert!(!qwen_raw.contains("0.949999"));
    let qwen_doc: Value = serde_json::from_str(&qwen_raw).unwrap();
    assert_eq!(qwen_doc["env"]["DASHSCOPE_API_KEY"], "sk-cloud-secret-keep");
    assert_eq!(qwen_doc["env"]["GENIE_API_KEY"], "local");
    let qwen_openai = qwen_doc["modelProviders"]["openai"].as_array().unwrap();
    assert_eq!(qwen_openai.len(), 2);
    assert_eq!(qwen_openai[0]["id"], "qwen4");
    assert_eq!(qwen_openai[0]["envKey"], "DASHSCOPE_API_KEY");
    assert_eq!(
        qwen_openai[0]["baseUrl"],
        "https://dashscope.aliyuncs.com/compatible-mode/v1"
    );
    assert_eq!(qwen_openai[1]["id"], "qwen4");
    assert_eq!(qwen_openai[1]["name"], "[Genie] qwen4");
    assert_eq!(qwen_openai[1]["baseUrl"], "http://127.0.0.1:8123/v1");
    assert_eq!(qwen_openai[1]["envKey"], "GENIE_API_KEY");
    assert_eq!(
        qwen_openai[1]["generationConfig"]["modalities"],
        json!({ "image": true })
    );

    // 2. Attach video-capable Muse-Glimmer across repeatable `--agent` flags.
    let out = run_genie(
        home.path(),
        None,
        &[
            "attach",
            "--served-model-name",
            "muse",
            "--model-hf",
            "gpustack/Muse-Glimmer-1.5-30B-MLX-4bit-dynamic",
            "--agent",
            "kimi-code",
            "--agent",
            "pi",
            "--control-socket",
            sock_str,
        ],
    );
    assert!(
        out.status.success(),
        "attach muse failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let kimi_doc: DocumentMut = fs::read_to_string(&kimi_path).unwrap().parse().unwrap();
    let kimi_muse = kimi_doc["models"]["genie/muse"].as_table().unwrap();
    assert_eq!(kimi_muse["display_name"].as_str(), Some("[Genie] muse"));
    assert_eq!(kimi_muse["max_context_size"].as_integer(), Some(1_048_576));
    assert_eq!(kimi_muse["max_output_size"].as_integer(), Some(128_000));
    let muse_caps: Vec<&str> = kimi_muse["capabilities"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert_eq!(
        muse_caps,
        vec![
            "thinking",
            "always_thinking",
            "image_in",
            "video_in",
            "tool_use",
            "dynamically_loaded_tools",
        ]
    );

    // 3. Attach text-only MiniCPM5 using `--agent=<csv>`.
    let out = run_genie(
        home.path(),
        None,
        &[
            "attach",
            "--served-model-name",
            "minicpm",
            "--model-hf",
            "gpustack/MiniCPM5-15B-A2.5B-MLX-4bit-dynamic",
            "--agent=pi,kimi-code,qwen",
            "--control-socket",
            sock_str,
        ],
    );
    assert!(
        out.status.success(),
        "attach minicpm failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let attach_reqs = server.take_attach_requests();
    assert_eq!(attach_reqs.len(), 2);
    assert!(!attach_reqs[1]
        .arguments
        .iter()
        .any(|arg| arg.starts_with("--agent")));

    let pi_doc: Value = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
    let pi_models = pi_doc["providers"]["genie"]["models"].as_array().unwrap();
    assert_eq!(pi_models.len(), 3);
    assert_eq!(pi_models[2]["id"], "minicpm");
    assert_eq!(pi_models[2]["input"], json!(["text"]));

    let kimi_doc: DocumentMut = fs::read_to_string(&kimi_path).unwrap().parse().unwrap();
    let minicpm_caps: Vec<&str> = kimi_doc["models"]["genie/minicpm"]["capabilities"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(!minicpm_caps.contains(&"image_in"));
    assert!(!minicpm_caps.contains(&"video_in"));

    let qwen_doc: Value = serde_json::from_str(&fs::read_to_string(&qwen_path).unwrap()).unwrap();
    let qwen_minicpm = qwen_doc["modelProviders"]["openai"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["id"] == "minicpm")
        .expect("minicpm in qwen");
    assert!(qwen_minicpm["generationConfig"].get("modalities").is_none());
    assert_eq!(
        qwen_minicpm["generationConfig"]["samplingParams"]["temperature"],
        1
    );
    assert_eq!(
        qwen_minicpm["generationConfig"]["samplingParams"]["top_p"],
        Value::Number(json_num("0.9"))
    );

    // 4. Surgical detach of `qwen4` preserves `muse`/`minicpm` and all user cloud entries.
    let out = run_genie(
        home.path(),
        None,
        &[
            "detach",
            "qwen4",
            "--agent",
            "pi,codex,claude-code,kimi-code,qwen",
            "--control-socket",
            sock_str,
        ],
    );
    assert!(
        out.status.success(),
        "detach qwen4 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let pi_doc: Value = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
    let pi_ids: Vec<&str> = pi_doc["providers"]["genie"]["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(pi_ids, vec!["muse", "minicpm"]);

    let codex_doc: DocumentMut = fs::read_to_string(&codex_path).unwrap().parse().unwrap();
    assert!(codex_doc.get("model").is_none());
    assert!(codex_doc.get("model_provider").is_none());
    assert!(codex_doc["model_providers"].get("genie").is_some());

    let claude_doc: Value =
        serde_json::from_str(&fs::read_to_string(&claude_path).unwrap()).unwrap();
    assert!(claude_doc["env"].get("ANTHROPIC_MODEL").is_none());
    assert_eq!(claude_doc["env"]["CLOUD_SECRET"], "sk-cloud-secret-keep");

    let kimi_doc: DocumentMut = fs::read_to_string(&kimi_path).unwrap().parse().unwrap();
    assert!(!kimi_doc["models"]
        .as_table()
        .unwrap()
        .contains_key("genie/qwen4"));
    assert!(kimi_doc["models"]
        .as_table()
        .unwrap()
        .contains_key("genie/muse"));
    assert!(kimi_doc["models"]
        .as_table()
        .unwrap()
        .contains_key("genie/minicpm"));

    let qwen_doc: Value = serde_json::from_str(&fs::read_to_string(&qwen_path).unwrap()).unwrap();
    let qwen_openai = qwen_doc["modelProviders"]["openai"].as_array().unwrap();
    assert_eq!(qwen_openai.len(), 2);
    assert_eq!(qwen_openai[0]["id"], "qwen4");
    assert_eq!(qwen_openai[0]["envKey"], "DASHSCOPE_API_KEY");
    assert_eq!(qwen_openai[1]["id"], "minicpm");
    assert_eq!(qwen_doc["env"]["GENIE_API_KEY"], "local");

    // 5. `genie detach --all --agent all` removes all remaining Genie entries while
    // preserving every non-Genie entry, secret, `$schema`, and comment.
    let out = run_genie(
        home.path(),
        None,
        &[
            "detach",
            "--all",
            "--agent",
            "all",
            "--control-socket",
            sock_str,
        ],
    );
    assert!(
        out.status.success(),
        "detach --all failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let pi_doc: Value = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
    assert!(pi_doc["providers"].get("genie").is_none());
    assert_eq!(
        pi_doc["providers"]["openai"]["apiKey"],
        "sk-cloud-secret-keep"
    );
    assert_eq!(
        pi_doc["$schema"],
        "https://pi.dev/schemas/models.schema.json"
    );

    let codex_raw = fs::read_to_string(&codex_path).unwrap();
    assert!(codex_raw.contains("# Codex user top comment"));
    assert!(codex_raw.contains("# Preserve user cloud provider"));
    let codex_doc: DocumentMut = codex_raw.parse().unwrap();
    assert_eq!(codex_doc["approval_policy"].as_str(), Some("on-request"));
    assert!(codex_doc["model_providers"].get("genie").is_none());
    assert_eq!(
        codex_doc["model_providers"]["openai"]["api_key"].as_str(),
        Some("sk-cloud-secret-keep")
    );

    let kimi_raw = fs::read_to_string(&kimi_path).unwrap();
    assert!(kimi_raw.contains("# Kimi user top comment"));
    let kimi_doc: DocumentMut = kimi_raw.parse().unwrap();
    assert!(kimi_doc["providers"].get("genie").is_none());
    assert_eq!(kimi_doc["default_model"].as_str(), Some("moonshot/k2"));
    assert!(kimi_doc["models"]
        .as_table()
        .unwrap()
        .contains_key("moonshot/k2"));

    let qwen_doc: Value = serde_json::from_str(&fs::read_to_string(&qwen_path).unwrap()).unwrap();
    assert!(qwen_doc["env"].get("GENIE_API_KEY").is_none());
    assert_eq!(qwen_doc["env"]["DASHSCOPE_API_KEY"], "sk-cloud-secret-keep");
    let qwen_openai = qwen_doc["modelProviders"]["openai"].as_array().unwrap();
    assert_eq!(qwen_openai.len(), 1);
    assert_eq!(qwen_openai[0]["envKey"], "DASHSCOPE_API_KEY");
}

#[test]
fn ipv6_wildcard_and_loopback_endpoints_normalize_across_agents() {
    for (endpoint, expected_base, expected_openai) in [
        (
            "http://:::8123",
            "http://127.0.0.1:8123",
            "http://127.0.0.1:8123/v1",
        ),
        (
            "http://::1:8123",
            "http://[::1]:8123",
            "http://[::1]:8123/v1",
        ),
    ] {
        let home = TempDir::new("v6-h");
        let sock_dir = TempDir::new("v6-s");
        let server = MockControlServer::start(sock_dir.path().join("c.sock"), endpoint);
        server.set_spec(
            "qwen4",
            MockModelSpec {
                source: "hf:gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic".to_string(),
                kind: ModelKind::Generation,
                state: "sleeping".to_string(),
                context: Some(262_144),
                agent_metadata: ModelAgentMetadata {
                    supports_vision: true,
                    supports_video: false,
                    kind_verified: true,
                    default_temperature: None,
                    default_top_p: None,
                },
            },
        );

        let out = run_genie(
            home.path(),
            None,
            &[
                "attach",
                "--served-model-name",
                "qwen4",
                "--model-hf",
                "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
                "--agent",
                "pi,codex,claude-code,kimi-code,qwen",
                "--control-socket",
                server.socket().to_str().unwrap(),
            ],
        );
        assert!(
            out.status.success(),
            "ipv6 attach ({endpoint}) failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        let pi_doc: Value = serde_json::from_str(
            &fs::read_to_string(home.path().join(".pi/agent/models.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(pi_doc["providers"]["genie"]["baseUrl"], expected_openai);

        let codex_doc: DocumentMut = fs::read_to_string(home.path().join(".codex/config.toml"))
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(
            codex_doc["model_providers"]["genie"]["base_url"].as_str(),
            Some(expected_openai)
        );

        let claude_doc: Value = serde_json::from_str(
            &fs::read_to_string(home.path().join(".claude/settings.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(claude_doc["env"]["ANTHROPIC_BASE_URL"], expected_base);

        let kimi_doc: DocumentMut = fs::read_to_string(home.path().join(".kimi-code/config.toml"))
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(
            kimi_doc["providers"]["genie"]["base_url"].as_str(),
            Some(expected_openai)
        );

        let qwen_doc: Value = serde_json::from_str(
            &fs::read_to_string(home.path().join(".qwen/settings.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            qwen_doc["modelProviders"]["openai"][0]["baseUrl"],
            expected_openai
        );
    }
}

#[test]
fn replace_kind_flip_and_model_kind_routing() {
    let home = TempDir::new("kd-h");
    let sock_dir = TempDir::new("kd-s");
    let server = MockControlServer::start(sock_dir.path().join("c.sock"), "http://127.0.0.1:8123");
    let sock_str = server.socket().to_str().unwrap();

    // Fast-fail CLI validation before contacting the socket.
    for bad_args in [
        vec![
            "attach",
            "--served-model-name",
            "x",
            "--model-hf",
            "o/r",
            "--agent",
            "cursor",
            "--control-socket",
            sock_str,
        ],
        vec![
            "attach",
            "--served-model-name",
            "x",
            "--model-hf",
            "o/r",
            "--agent",
            "pi,",
            "--control-socket",
            sock_str,
        ],
        vec![
            "attach",
            "--served-model-name",
            "x",
            "--model-hf",
            "o/r",
            "--agent",
            "",
            "--control-socket",
            sock_str,
        ],
        vec!["detach", "--agent", "pi", "--control-socket", sock_str],
    ] {
        let bad = run_genie(home.path(), None, &bad_args);
        assert!(
            !bad.status.success(),
            "expected invalid CLI args {bad_args:?} to fail"
        );
    }
    assert_eq!(server.status_calls(), 0);
    assert!(server.take_attach_requests().is_empty());

    // 1. Attach Decision model (`clef-2`) to `pi`.
    server.set_spec(
        "clef-2",
        MockModelSpec {
            source: "hf:typesafe/Clef-2".to_string(),
            kind: ModelKind::Decision,
            state: "sleeping".to_string(),
            context: Some(65_536),
            agent_metadata: ModelAgentMetadata {
                supports_vision: true,
                supports_video: false,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
        },
    );
    let out = run_genie(
        home.path(),
        None,
        &[
            "attach",
            "--served-model-name",
            "clef-2",
            "--model-hf",
            "typesafe/Clef-2",
            "--agent",
            "pi",
            "--control-socket",
            sock_str,
        ],
    );
    assert!(
        out.status.success(),
        "attach decision to pi failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let pi_path = home.path().join(".pi/agent/models.json");
    let pi_doc: Value = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
    let entry = &pi_doc["providers"]["genie"]["models"][0];
    assert_eq!(entry["type"], "classifier");
    assert_eq!(entry["api"], "typesafe-system-one");
    assert_eq!(entry["id"], "clef-2");
    assert_eq!(entry["name"], "[Genie] clef-2");
    assert_eq!(entry["input"], json!(["text", "image"]));
    assert_eq!(entry["contextWindow"], 65_536);
    assert_eq!(
        entry["compat"],
        json!({
            "imageInput": "images",
            "sendImageOptInHeader": false
        })
    );
    assert!(entry.get("reasoning").is_none());
    assert!(entry.get("maxTokens").is_none());

    // 2. `--replace` flipping `clef-2` from Decision -> Generation removes classifier fields.
    server.set_spec(
        "clef-2",
        MockModelSpec {
            source: "hf:gpustack/MiniCPM5-15B-A2.5B-MLX-4bit-dynamic".to_string(),
            kind: ModelKind::Generation,
            state: "sleeping".to_string(),
            context: Some(32_768),
            agent_metadata: ModelAgentMetadata {
                supports_vision: false,
                supports_video: false,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
        },
    );
    let out = run_genie(
        home.path(),
        None,
        &[
            "attach",
            "--replace",
            "--served-model-name",
            "clef-2",
            "--model-hf",
            "gpustack/MiniCPM5-15B-A2.5B-MLX-4bit-dynamic",
            "--agent",
            "pi",
            "--control-socket",
            sock_str,
        ],
    );
    assert!(
        out.status.success(),
        "replace Decision -> Generation failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let pi_doc: Value = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
    let flipped_gen = &pi_doc["providers"]["genie"]["models"][0];
    assert!(flipped_gen.get("type").is_none());
    assert!(flipped_gen.get("api").is_none());
    assert!(flipped_gen.get("compat").is_none());
    assert_eq!(flipped_gen["reasoning"], true);
    assert_eq!(flipped_gen["input"], json!(["text"]));
    assert_eq!(flipped_gen["contextWindow"], 32_768);
    assert_eq!(flipped_gen["maxTokens"], 32_768);

    // 3. `--replace` flipping back Generation -> Decision removes generation fields.
    server.set_spec(
        "clef-2",
        MockModelSpec {
            source: "hf:typesafe/Clef-2".to_string(),
            kind: ModelKind::Decision,
            state: "sleeping".to_string(),
            context: Some(65_536),
            agent_metadata: ModelAgentMetadata {
                supports_vision: true,
                supports_video: false,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
        },
    );
    let out = run_genie(
        home.path(),
        None,
        &[
            "attach",
            "--replace",
            "--served-model-name",
            "clef-2",
            "--model-hf",
            "typesafe/Clef-2",
            "--agent",
            "pi",
            "--control-socket",
            sock_str,
        ],
    );
    assert!(out.status.success());
    let pi_doc: Value = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
    let flipped_back = &pi_doc["providers"]["genie"]["models"][0];
    assert_eq!(flipped_back["type"], "classifier");
    assert_eq!(flipped_back["api"], "typesafe-system-one");
    assert!(flipped_back.get("reasoning").is_none());
    assert!(flipped_back.get("maxTokens").is_none());
    assert!(flipped_back.get("compat").is_some());

    // 4. Attach Decision with `--agent all` when `~/.pi/agent` and `~/.codex` exist:
    // `pi` updates, `codex` skips with notice (exit 0), `~/.codex/config.toml` untouched,
    // and uninstalled `~/.qwen` is never created.
    fs::create_dir_all(home.path().join(".codex")).unwrap();
    server.set_spec(
        "clef-all",
        MockModelSpec {
            source: "hf:typesafe/Clef-2".to_string(),
            kind: ModelKind::Decision,
            state: "sleeping".to_string(),
            context: Some(65_536),
            agent_metadata: ModelAgentMetadata {
                supports_vision: true,
                supports_video: false,
                kind_verified: true,
                default_temperature: None,
                default_top_p: None,
            },
        },
    );
    let out = run_genie(
        home.path(),
        None,
        &[
            "attach",
            "--served-model-name",
            "clef-all",
            "--model-hf",
            "typesafe/Clef-2",
            "--agent",
            "all",
            "--control-socket",
            sock_str,
        ],
    );
    assert!(
        out.status.success(),
        "Decision with --agent all failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("codex") && stdout.contains("skipped"),
        "expected codex skip notice on stdout, got:\n{stdout}"
    );
    assert!(!home.path().join(".codex/config.toml").exists());
    assert!(!home.path().join(".qwen").exists());
    let pi_doc: Value = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
    assert!(pi_doc["providers"]["genie"]["models"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["id"] == "clef-all"));

    // 5. Explicit `--agent codex` and `--agent qwen` for Decision exit non-zero and leave dotfiles untouched.
    for (idx, agent) in ["codex", "qwen"].iter().enumerate() {
        let name = format!("clef-explicit-{idx}");
        server.set_spec(
            &name,
            MockModelSpec {
                source: "hf:typesafe/Clef-2".to_string(),
                kind: ModelKind::Decision,
                state: "sleeping".to_string(),
                context: Some(65_536),
                agent_metadata: ModelAgentMetadata {
                    supports_vision: true,
                    supports_video: false,
                    kind_verified: true,
                    default_temperature: None,
                    default_top_p: None,
                },
            },
        );
        let out = run_genie(
            home.path(),
            None,
            &[
                "attach",
                "--served-model-name",
                &name,
                "--model-hf",
                "typesafe/Clef-2",
                "--agent",
                agent,
                "--control-socket",
                sock_str,
            ],
        );
        assert!(
            !out.status.success(),
            "Decision with explicit --agent {agent} must fail"
        );
    }
    assert!(!home.path().join(".codex/config.toml").exists());
    assert!(!home.path().join(".qwen").exists());

    // 6. Transcription model with `--agent pi` and `--agent all` exits non-zero and modifies zero dotfiles.
    let pi_before = fs::read_to_string(&pi_path).unwrap();
    for (idx, agent) in ["pi", "all"].iter().enumerate() {
        let name = format!("asr-{idx}");
        server.set_spec(
            &name,
            MockModelSpec {
                source: "hf:CohereLabs/cohere-transcribe-03-2026".to_string(),
                kind: ModelKind::Transcription,
                state: "sleeping".to_string(),
                context: None,
                agent_metadata: ModelAgentMetadata::default(),
            },
        );
        let out = run_genie(
            home.path(),
            None,
            &[
                "attach",
                "--served-model-name",
                &name,
                "--model-hf",
                "CohereLabs/cohere-transcribe-03-2026",
                "--agent",
                agent,
                "--control-socket",
                sock_str,
            ],
        );
        assert!(
            !out.status.success(),
            "Transcription with --agent {agent} must fail"
        );
    }
    assert_eq!(fs::read_to_string(&pi_path).unwrap(), pi_before);
    assert!(!home.path().join(".codex/config.toml").exists());
    assert!(!home.path().join(".qwen").exists());
}

#[test]
fn empty_daemon_detach_all_uninstalled_guard_and_kimi_code_home() {
    let home = TempDir::new("ed-h");
    let custom_kimi_home = TempDir::new("ck-h");
    let sock_dir = TempDir::new("ed-s");
    let server = MockControlServer::start(sock_dir.path().join("c.sock"), "http://127.0.0.1:8123");

    // Pre-populate stale Genie entries in pi, codex, claude-code, and custom $KIMI_CODE_HOME.
    // Leave `~/.qwen` and `~/.kimi-code` completely absent.
    let pi_path = home.path().join(".pi/agent/models.json");
    write_file_with_parent(
        &pi_path,
        &serde_json::to_string_pretty(&json!({
            "$schema": "https://pi.dev/schemas/models.schema.json",
            "providers": {
                "genie": {
                    "api": "openai-completions",
                    "baseUrl": "http://127.0.0.1:8123/v1",
                    "apiKey": "local",
                    "models": [{ "id": "stale-qwen" }]
                },
                "anthropic": {
                    "apiKey": "sk-ant-keep"
                }
            }
        }))
        .unwrap(),
    );

    let codex_path = home.path().join(".codex/config.toml");
    write_file_with_parent(
        &codex_path,
        "\
model = \"stale-qwen\"
model_provider = \"genie\"

[model_providers.genie]
name = \"Genie\"
base_url = \"http://127.0.0.1:8123/v1\"
wire_api = \"responses\"
requires_openai_auth = true
",
    );

    let claude_path = home.path().join(".claude/settings.json");
    write_file_with_parent(
        &claude_path,
        &serde_json::to_string_pretty(&json!({
            "theme": "light",
            "env": {
                "ANTHROPIC_BASE_URL": "http://localhost:8123/",
                "ANTHROPIC_AUTH_TOKEN": "local",
                "ANTHROPIC_MODEL": "stale-qwen"
            }
        }))
        .unwrap(),
    );

    let kimi_path = custom_kimi_home.path().join("config.toml");
    write_file_with_parent(
        &kimi_path,
        "\
default_model = \"genie/stale-qwen\"

[providers.genie]
api_key = \"local\"
base_url = \"http://127.0.0.1:8123/v1\"
type = \"openai\"

[models.\"genie/stale-qwen\"]
provider = \"genie\"
model = \"stale-qwen\"
",
    );

    let out = run_genie(
        home.path(),
        Some(custom_kimi_home.path().to_str().unwrap()),
        &[
            "detach",
            "--all",
            "--agent",
            "all",
            "--control-socket",
            server.socket().to_str().unwrap(),
        ],
    );
    assert!(
        out.status.success(),
        "empty-daemon detach --all --agent all failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // Verify stale Genie entries were cleaned across all 4 installed agents.
    let pi_doc: Value = serde_json::from_str(&fs::read_to_string(&pi_path).unwrap()).unwrap();
    assert!(pi_doc["providers"].get("genie").is_none());
    assert_eq!(pi_doc["providers"]["anthropic"]["apiKey"], "sk-ant-keep");

    let codex_doc: DocumentMut = fs::read_to_string(&codex_path).unwrap().parse().unwrap();
    assert!(codex_doc.get("model").is_none());
    assert!(codex_doc.get("model_provider").is_none());
    assert!(codex_doc.get("model_providers").is_none());

    let claude_doc: Value =
        serde_json::from_str(&fs::read_to_string(&claude_path).unwrap()).unwrap();
    assert!(claude_doc.get("env").is_none());
    assert_eq!(claude_doc["theme"], "light");

    let kimi_doc: DocumentMut = fs::read_to_string(&kimi_path).unwrap().parse().unwrap();
    assert!(kimi_doc.get("default_model").is_none());
    assert!(kimi_doc.get("providers").is_none());
    assert!(kimi_doc.get("models").is_none());

    // Uninstalled directories must NEVER be created.
    assert!(!home.path().join(".qwen").exists());
    assert!(!home.path().join(".kimi-code").exists());

    // Whitespace-only $KIMI_CODE_HOME must be treated as unset (uses ~/.kimi-code).
    server.set_spec(
        "kimi-fallback",
        MockModelSpec {
            source: "hf:gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic".to_string(),
            kind: ModelKind::Generation,
            state: "sleeping".to_string(),
            context: Some(262_144),
            agent_metadata: ModelAgentMetadata::default(),
        },
    );
    let out = run_genie(
        home.path(),
        Some("   "),
        &[
            "attach",
            "--served-model-name",
            "kimi-fallback",
            "--model-hf",
            "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
            "--agent",
            "kimi-code",
            "--control-socket",
            server.socket().to_str().unwrap(),
        ],
    );
    assert!(out.status.success());
    assert!(home.path().join(".kimi-code/config.toml").is_file());
}

#[test]
fn symlink_permissions_malformed_secret_redaction_and_partial_failure_isolation() {
    let home = TempDir::new("sf-h");
    let dotfiles_dir = TempDir::new("sf-d");
    let sock_dir = TempDir::new("sf-s");
    let server = MockControlServer::start(sock_dir.path().join("c.sock"), "http://127.0.0.1:8123");
    server.set_spec(
        "qwen4",
        MockModelSpec {
            source: "hf:gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic".to_string(),
            kind: ModelKind::Generation,
            state: "sleeping".to_string(),
            context: Some(262_144),
            agent_metadata: ModelAgentMetadata {
                supports_vision: true,
                supports_video: false,
                kind_verified: true,
                default_temperature: Some(json_num("0.6")),
                default_top_p: Some(json_num("0.95")),
            },
        },
    );

    // 1. Symlinked `~/.pi/agent/models.json` -> `dotfiles_dir/pi-models.json` with 0640 mode.
    let real_pi = dotfiles_dir.path().join("pi-models.json");
    fs::write(
        &real_pi,
        r#"{"$schema":"https://pi.dev/schemas/models.schema.json"}"#,
    )
    .unwrap();
    fs::set_permissions(&real_pi, fs::Permissions::from_mode(0o640)).unwrap();
    let pi_link = home.path().join(".pi/agent/models.json");
    fs::create_dir_all(pi_link.parent().unwrap()).unwrap();
    symlink(&real_pi, &pi_link).unwrap();

    // 2. Existing `~/.qwen/settings.json` with 0640 mode.
    let qwen_path = home.path().join(".qwen/settings.json");
    write_file_with_parent(&qwen_path, r#"{"env":{"DASHSCOPE_API_KEY":"keep"}}"#);
    fs::set_permissions(&qwen_path, fs::Permissions::from_mode(0o640)).unwrap();

    // 3. Malformed `~/.codex/config.toml` containing an adjacent secret sentinel.
    let secret = "TOP_SECRET_DO_NOT_LEAK_999";
    let bad_codex = format!("api_key = \"{secret}\"\nbroken = [1, 2\n");
    let codex_path = home.path().join(".codex/config.toml");
    write_file_with_parent(&codex_path, &bad_codex);

    let out = run_genie(
        home.path(),
        None,
        &[
            "attach",
            "--served-model-name",
            "qwen4",
            "--model-hf",
            "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
            "--agent",
            "pi,codex,qwen",
            "--control-socket",
            server.socket().to_str().unwrap(),
        ],
    );
    assert!(
        !out.status.success(),
        "partial failure with malformed codex config must exit non-zero"
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("codex"),
        "expected stderr to name failed agent 'codex', got:\n{stderr}"
    );
    assert!(
        !stdout.contains(secret) && !stderr.contains(secret),
        "secret sentinel leaked in CLI output!\nstdout: {stdout}\nstderr: {stderr}"
    );

    // Malformed codex bytes must remain untouched.
    assert_eq!(fs::read_to_string(&codex_path).unwrap(), bad_codex);

    // Pi symlink must remain a symlink, target updated atomically, mode 0640 preserved.
    assert!(
        fs::symlink_metadata(&pi_link)
            .unwrap()
            .file_type()
            .is_symlink(),
        "pi models.json must remain a symlink"
    );
    let pi_mode = fs::metadata(&real_pi).unwrap().permissions().mode() & 0o777;
    assert_eq!(pi_mode, 0o640);
    let pi_doc: Value = serde_json::from_str(&fs::read_to_string(&real_pi).unwrap()).unwrap();
    assert_eq!(pi_doc["providers"]["genie"]["models"][0]["id"], "qwen4");

    // Qwen mode 0640 preserved across attach and detach.
    let qwen_mode_attach = fs::metadata(&qwen_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(qwen_mode_attach, 0o640);
    let qwen_doc: Value = serde_json::from_str(&fs::read_to_string(&qwen_path).unwrap()).unwrap();
    assert_eq!(qwen_doc["modelProviders"]["openai"][0]["id"], "qwen4");

    let detach_qwen = run_genie(
        home.path(),
        None,
        &[
            "detach",
            "qwen4",
            "--agent",
            "qwen",
            "--control-socket",
            server.socket().to_str().unwrap(),
        ],
    );
    assert!(detach_qwen.status.success());
    let qwen_mode_detach = fs::metadata(&qwen_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(qwen_mode_detach, 0o640);

    // Newly created `~/.claude/settings.json` gets `0600`.
    let out_claude = run_genie(
        home.path(),
        None,
        &[
            "attach",
            "--replace",
            "--served-model-name",
            "qwen4",
            "--model-hf",
            "gpustack/Qwen4-35B-A3B-MLX-4bit-dynamic",
            "--agent",
            "claude-code",
            "--control-socket",
            server.socket().to_str().unwrap(),
        ],
    );
    assert!(
        out_claude.status.success(),
        "attach claude-code failed: {}",
        String::from_utf8_lossy(&out_claude.stderr)
    );
    let claude_path = home.path().join(".claude/settings.json");
    let claude_mode = fs::metadata(&claude_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(claude_mode, 0o600);
}

#[test]
fn uncached_unverified_warning_and_legacy_managed_model_info_compat() {
    // Part A: Uncached sleeping HF model (`kind_verified: false`) prints warning
    // and applies conservative fallbacks.
    let home = TempDir::new("uv-h");
    let sock_dir = TempDir::new("uv-s");
    let server = MockControlServer::start(sock_dir.path().join("c.sock"), "http://127.0.0.1:8123");
    server.set_spec(
        "uncached-hf",
        MockModelSpec {
            source: "hf:gpustack/UncachedModel".to_string(),
            kind: ModelKind::Generation,
            state: "sleeping".to_string(),
            context: Some(262_144),
            agent_metadata: ModelAgentMetadata {
                supports_vision: false,
                supports_video: false,
                kind_verified: false,
                default_temperature: None,
                default_top_p: None,
            },
        },
    );

    let out = run_genie(
        home.path(),
        None,
        &[
            "attach",
            "--served-model-name",
            "uncached-hf",
            "--model-hf",
            "gpustack/UncachedModel",
            "--agent",
            "pi,kimi-code,qwen",
            "--control-socket",
            server.socket().to_str().unwrap(),
        ],
    );
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("not yet cached locally") && stderr.contains("unverified"),
        "expected unverified fallback warning on stderr, got:\n{stderr}"
    );

    let pi_doc: Value = serde_json::from_str(
        &fs::read_to_string(home.path().join(".pi/agent/models.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        pi_doc["providers"]["genie"]["models"][0]["input"],
        json!(["text"])
    );
    assert_eq!(
        pi_doc["providers"]["genie"]["models"][0]["contextWindow"],
        262_144
    );

    let qwen_doc: Value =
        serde_json::from_str(&fs::read_to_string(home.path().join(".qwen/settings.json")).unwrap())
            .unwrap();
    let qwen_entry = &qwen_doc["modelProviders"]["openai"][0];
    assert!(qwen_entry["generationConfig"].get("modalities").is_none());
    assert_eq!(
        qwen_entry["generationConfig"]["samplingParams"]["temperature"],
        1
    );
    assert_eq!(
        qwen_entry["generationConfig"]["samplingParams"]["top_p"],
        Value::Number(json_num("0.9"))
    );

    // Part B: Raw legacy UDS daemon omitting `agent_metadata`, `kind`, and `arguments`
    // from `ManagedModelInfo` on the wire works end-to-end with the compiled `genie` binary.
    let legacy_home = TempDir::new("lg-h");
    let legacy_sock_dir = TempDir::new("lg-s");
    let legacy_sock = legacy_sock_dir.path().join("l.sock");
    let listener = UnixListener::bind(&legacy_sock).expect("bind legacy UDS listener");

    let server_thread = thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept legacy client");
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
            let mut request_line = String::new();
            reader
                .read_line(&mut request_line)
                .expect("read request line");
            let mut content_length = 0usize;
            loop {
                let mut hdr = String::new();
                reader.read_line(&mut hdr).expect("read header");
                if hdr == "\r\n" || hdr == "\n" || hdr.is_empty() {
                    break;
                }
                if let Some((k, v)) = hdr.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("content-length") {
                        content_length = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            if content_length > 0 {
                let mut discard = vec![0u8; content_length];
                reader.read_exact(&mut discard).expect("read request body");
            }

            let legacy_model = json!({
                "served_model_name": "legacy-model",
                "source": "hf:org/legacy",
                "state": "sleeping",
                "active_requests": 0,
                "estimated_uma_bytes": 0,
                "context": 32768,
                "max_concurrency": 1,
                "idle_timeout_secs": 600,
                "last_active_secs_ago": null,
                "last_error": null
            });

            let body = if request_line.starts_with("POST /v1/admin/models/attach ") {
                json!({
                    "model": legacy_model,
                    "replaced": false
                })
                .to_string()
            } else if request_line.starts_with("GET /v1/admin/status ") {
                json!({
                    "pid": 999,
                    "endpoint": "http://0.0.0.0:8234",
                    "uptime_secs": 5,
                    "uma_total_bytes": null,
                    "uma_budget_bytes": null,
                    "models": [legacy_model]
                })
                .to_string()
            } else {
                panic!("unexpected legacy UDS request: {request_line}");
            };

            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(resp.as_bytes())
                .expect("write legacy response");
        }
    });

    let out = run_genie(
        legacy_home.path(),
        None,
        &[
            "attach",
            "--served-model-name",
            "legacy-model",
            "--model-hf",
            "org/legacy",
            "--agent",
            "pi,qwen",
            "--control-socket",
            legacy_sock.to_str().unwrap(),
        ],
    );
    server_thread.join().expect("join legacy server thread");
    assert!(
        out.status.success(),
        "legacy attach failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let legacy_stderr = String::from_utf8_lossy(&out.stderr);
    assert!(legacy_stderr.contains("unverified"));

    let pi_doc: Value = serde_json::from_str(
        &fs::read_to_string(legacy_home.path().join(".pi/agent/models.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        pi_doc["providers"]["genie"]["baseUrl"],
        "http://127.0.0.1:8234/v1"
    );
    assert_eq!(
        pi_doc["providers"]["genie"]["models"][0]["contextWindow"],
        32_768
    );
    assert_eq!(
        pi_doc["providers"]["genie"]["models"][0]["maxTokens"],
        32_768
    );
    assert_eq!(
        pi_doc["providers"]["genie"]["models"][0]["input"],
        json!(["text"])
    );

    let qwen_doc: Value = serde_json::from_str(
        &fs::read_to_string(legacy_home.path().join(".qwen/settings.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        qwen_doc["modelProviders"]["openai"][0]["generationConfig"]["contextWindowSize"],
        32_768
    );
}
