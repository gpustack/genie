//! End-to-end binary integration tests for Clef / SystemOne `ModelKind::Decision`
//! dynamic lifecycle, pre-wake kind routing, planner budgeting, and CLI guards.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use joint_schema::{
    f32_to_bf16_rne, JointHeadConfig, JOINT_HEAD_CONFIG_FILE, JOINT_HEAD_WEIGHTS_FILE,
};
use serde_json::{json, Value};
use server::control::ControlClient;
use server::engine::ModelKind;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "genie-cli-clef-{prefix}-{}-{id}",
            std::process::id()
        ));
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

struct ChildGuard {
    child: Child,
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn genie_bin() -> &'static str {
    env!("CARGO_BIN_EXE_genie")
}

fn fixture_q4_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/qwen3_5/tests/data/fixture-q4")
}

struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((self.0 >> 40) as f32) / ((1u32 << 24) as f32);
        (bits * 2.0 - 1.0) * scale
    }
}

fn write_bytelevel_tokenizer(dir: &Path) {
    let mut vocab = serde_json::Map::new();
    let mut extra = 0u32;
    for b in 0u16..=255 {
        let byte = b as u8;
        let ch = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
            char::from(byte)
        } else {
            let c = char::from_u32(256 + extra).expect("valid unicode scalar");
            extra += 1;
            c
        };
        vocab.insert(ch.to_string(), json!(b));
    }
    let doc = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 260, "content": "<image>", "special": true, "normalized": false},
            {"id": 261, "content": "<video>", "special": true, "normalized": false},
            {"id": 262, "content": "<vision_start>", "special": true, "normalized": false},
            {"id": 263, "content": "<vision_end>", "special": true, "normalized": false},
            {"id": 264, "content": "<|im_start|>", "special": true, "normalized": false},
            {"id": 265, "content": "<|im_end|>", "special": true, "normalized": false}
        ],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                    },
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": true,
                    "use_regex": false
                }
            ]
        },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": []
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&doc).expect("serialize tokenizer"),
    )
    .expect("write tokenizer.json");
}

fn write_synthetic_joint_head(dir: &Path, config: &JointHeadConfig, seed: u64) {
    fs::write(
        dir.join(JOINT_HEAD_CONFIG_FILE),
        serde_json::to_string_pretty(config).expect("serialize config"),
    )
    .expect("write joint_head_config.json");

    let mut rng = DetRng::new(seed);
    let mut payload = Vec::<u8>::new();
    let mut header_map = serde_json::Map::new();
    for (name, shape) in config.expected_tensors() {
        let count: usize = shape.iter().product::<usize>().max(1);
        let start = payload.len() as u64;
        let is_norm = name.ends_with("norm.weight")
            || name.ends_with("norm1.weight")
            || name.ends_with("norm2.weight")
            || name.ends_with("norm3.weight");
        for _ in 0..count {
            let val = if is_norm {
                1.0 + rng.next_f32(0.05)
            } else {
                rng.next_f32(0.05)
            };
            payload.extend_from_slice(&f32_to_bf16_rne(val).to_le_bytes());
        }
        let end = payload.len() as u64;
        header_map.insert(
            name,
            json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }

    let header_bytes = serde_json::to_vec(&Value::Object(header_map)).expect("header json");
    let header_len = header_bytes.len() as u64;
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&header_len.to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    fs::write(dir.join(JOINT_HEAD_WEIGHTS_FILE), file_bytes).expect("write joint_head.safetensors");
}

fn build_synthetic_clef_dir(tag: &str) -> TempDir {
    let dir = TempDir::new(tag);
    let src = fixture_q4_dir();
    for entry in fs::read_dir(&src).expect("read fixture-q4") {
        let entry = entry.expect("dir entry");
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "chat_template.jinja"
            || name_str == "generation_config.json"
            || name_str == "tokenizer.json"
        {
            continue;
        }
        if entry.path().is_file() {
            fs::copy(entry.path(), dir.path().join(&name)).expect("copy fixture file");
        }
    }
    write_bytelevel_tokenizer(dir.path());
    write_synthetic_joint_head(
        dir.path(),
        &JointHeadConfig {
            hidden_size: 128,
            width: 64,
            routing_layers: 2,
            layers: 2,
            heads: 4,
            feedforward: 128,
        },
        7777,
    );
    dir
}

fn free_loopback_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

fn http_json(port: u16, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect to genie serve");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .expect("set read timeout");
    let req = match body {
        Some(payload) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
        ),
    };
    stream
        .write_all(req.as_bytes())
        .expect("write HTTP request");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read HTTP response");
    let (head, resp_body) = raw
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("malformed HTTP response: {raw:?}"));
    let status_line = head.lines().next().expect("status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("numeric status code");
    (status, resp_body.to_string())
}

fn wait_for_server_ready(port: u16, sock: &Path, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if sock.exists() && TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return;
        }
        thread::sleep(Duration::from_millis(50));
    }
    panic!(
        "genie serve on port {port} / socket {} did not become ready within {:?}",
        sock.display(),
        timeout
    );
}

#[test]
fn clef_cli_plan_and_generate_guards_and_incomplete_refusal() {
    let clef_dir = build_synthetic_clef_dir("cli-guards");

    // 1. `genie plan --json` budgets `joint_head.safetensors` and sets zero drafter reserve.
    let plan_json_out = Command::new(genie_bin())
        .args([
            "plan",
            "--model",
            clef_dir.path().to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run genie plan --json");
    assert!(
        plan_json_out.status.success(),
        "genie plan --json failed: {}",
        String::from_utf8_lossy(&plan_json_out.stderr)
    );
    let plan_doc: Value =
        serde_json::from_slice(&plan_json_out.stdout).expect("parse genie plan json");
    let expected_joint_bytes = fs::metadata(clef_dir.path().join(JOINT_HEAD_WEIGHTS_FILE))
        .expect("joint_head size")
        .len();
    assert_eq!(plan_doc["model"]["kind"], "decision");
    assert_eq!(
        plan_doc["model"]["joint_head_weight_bytes"],
        expected_joint_bytes
    );
    assert_eq!(plan_doc["model"]["drafter_weight_bytes"], 0);
    assert!(plan_doc["model"]["resident_weight_bytes"].as_u64().unwrap() >= expected_joint_bytes);

    // 2. Human-readable `genie plan` shows `decision` and `joint_head`.
    let plan_text_out = Command::new(genie_bin())
        .args(["plan", "--model", clef_dir.path().to_str().unwrap()])
        .output()
        .expect("run genie plan");
    assert!(plan_text_out.status.success());
    let plan_text = String::from_utf8_lossy(&plan_text_out.stdout);
    assert!(plan_text.contains("decision"), "plan report:\n{plan_text}");
    assert!(
        plan_text.contains("joint_head"),
        "plan report:\n{plan_text}"
    );

    // 3. `genie generate` refuses Decision checkpoints with actionable guidance.
    let gen_out = Command::new(genie_bin())
        .args([
            "generate",
            "--model",
            clef_dir.path().to_str().unwrap(),
            "--prompt",
            "hello",
        ])
        .output()
        .expect("run genie generate");
    assert!(
        !gen_out.status.success(),
        "genie generate must refuse Decision checkpoints"
    );
    let gen_err = String::from_utf8_lossy(&gen_out.stderr);
    assert!(
        gen_err.contains("Decision") && gen_err.contains("/v1/systemone"),
        "expected actionable Decision error pointing to /v1/systemone, got: {gen_err}"
    );

    // 4. Incomplete Clef directory (missing `joint_head.safetensors`) must be refused
    //    by BOTH `genie plan` and `genie generate` (never silently fall back to Generation).
    fs::remove_file(clef_dir.path().join(JOINT_HEAD_WEIGHTS_FILE)).unwrap();
    let inc_plan = Command::new(genie_bin())
        .args(["plan", "--model", clef_dir.path().to_str().unwrap()])
        .output()
        .expect("run genie plan on incomplete");
    assert!(!inc_plan.status.success());
    let inc_plan_err = String::from_utf8_lossy(&inc_plan.stderr);
    assert!(
        inc_plan_err.contains("incomplete"),
        "expected incomplete error from genie plan, got: {inc_plan_err}"
    );

    let inc_gen = Command::new(genie_bin())
        .args([
            "generate",
            "--model",
            clef_dir.path().to_str().unwrap(),
            "--prompt",
            "hello",
        ])
        .output()
        .expect("run genie generate on incomplete");
    assert!(!inc_gen.status.success());
    let inc_gen_err = String::from_utf8_lossy(&inc_gen.stderr);
    assert!(
        inc_gen_err.contains("incomplete"),
        "expected incomplete error from genie generate, got: {inc_gen_err}"
    );
}

#[test]
fn clef_dynamic_attach_sleep_prewake_guard_wake_and_detach() {
    let clef_dir = build_synthetic_clef_dir("lifecycle");
    let runtime_dir = TempDir::new("runtime");
    let sock_path = runtime_dir.path().join("control.sock");
    let reg_path = runtime_dir.path().join("attached-models.json");
    let port = free_loopback_port();

    // 1. Empty-boot `genie serve` with 2s idle timeout so we verify real idle-sleep transition.
    let child = Command::new(genie_bin())
        .args([
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--control-socket",
            sock_path.to_str().unwrap(),
            "--registry",
            reg_path.to_str().unwrap(),
            "--idle-timeout",
            "2s",
            "--no-prefix-cache-cold",
            "--no-ane-accelerate",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn empty-boot genie serve");
    let _server_guard = ChildGuard { child };
    wait_for_server_ready(port, &sock_path, Duration::from_secs(15));

    // 2. Dynamically attach the Decision checkpoint (sleeping, NOT preloaded).
    let attach_out = Command::new(genie_bin())
        .args([
            "attach",
            "--control-socket",
            sock_path.to_str().unwrap(),
            "--served-model-name",
            "clef-test",
            "--model",
            clef_dir.path().to_str().unwrap(),
            "--context",
            "2048",
            "--no-prefix-cache-cold",
            "--no-ane-accelerate",
        ])
        .output()
        .expect("run genie attach");
    assert!(
        attach_out.status.success(),
        "genie attach failed: {}",
        String::from_utf8_lossy(&attach_out.stderr)
    );

    // 3. Verify `GET /v1/models` advertises `"kind": "decision"`, `"capabilities": ["systemone"]`.
    let (models_status, models_body) = http_json(port, "GET", "/v1/models", None);
    assert_eq!(models_status, 200, "GET /v1/models: {models_body}");
    let models_json: Value = serde_json::from_str(&models_body).expect("parse /v1/models");
    let data = models_json["data"].as_array().expect("models data array");
    assert_eq!(data.len(), 1);
    assert_eq!(data[0]["id"], "clef-test");
    assert_eq!(data[0]["kind"], "decision");
    assert_eq!(data[0]["capabilities"], json!(["systemone"]));

    // Confirm sleeping state via control socket before any inference request.
    let ctrl = ControlClient::new(sock_path.clone());
    let status_before = ctrl.status().expect("control status before");
    assert_eq!(status_before.models.len(), 1);
    assert_eq!(status_before.models[0].state, "sleeping");
    assert_eq!(status_before.models[0].kind, ModelKind::Decision);

    // 4. Send `/v1/chat/completions` to sleeping Decision model -> MUST return 400 WITHOUT waking!
    let chat_payload = json!({
        "model": "clef-test",
        "messages": [{"role": "user", "content": "Hello"}]
    })
    .to_string();
    let (chat_status, chat_body) =
        http_json(port, "POST", "/v1/chat/completions", Some(&chat_payload));
    assert_eq!(
        chat_status, 400,
        "chat completions on Decision model must fail with 400, got {chat_status}: {chat_body}"
    );
    let status_after_chat = ctrl.status().expect("control status after chat");
    assert_eq!(
        status_after_chat.models[0].state, "sleeping",
        "mismatched /v1/chat/completions MUST NOT wake a sleeping Decision model"
    );

    // 5. Send valid `POST /v1/systemone` -> wakes on demand and returns 200 with calibrated answers!
    let sys_payload = json!({
        "model": "clef-test",
        "state": {"alert": "CPU temperature 98C", "host": "node-1"},
        "questions": {
            "is_critical": {
                "type": "noul",
                "instructions": "Is this alert critical?"
            },
            "action": {
                "type": "choice",
                "instructions": "Choose action",
                "criteria": {
                    "page": "Page on-call",
                    "ignore": "Ignore alert"
                }
            },
            "severity": {
                "type": "score",
                "instructions": "Severity level",
                "criteria": ["low", "medium", "high"]
            }
        }
    })
    .to_string();
    let (sys_status, sys_body) = http_json(port, "POST", "/v1/systemone", Some(&sys_payload));
    assert_eq!(
        sys_status, 200,
        "POST /v1/systemone should wake Decision model and return 200, got {sys_status}: {sys_body}"
    );
    let sys_json: Value = serde_json::from_str(&sys_body).expect("parse systemone response");
    assert_eq!(sys_json["model"], "clef-test");
    assert_eq!(sys_json["usage"]["output_tokens"], 0);
    assert!(sys_json["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(sys_json["answers"]["is_critical"]["type"], "noul");
    assert_eq!(sys_json["answers"]["action"]["type"], "choice");
    assert_eq!(sys_json["answers"]["severity"]["type"], "score");

    let status_awake = ctrl.status().expect("control status awake");
    assert_eq!(status_awake.models[0].state, "loaded");
    assert_eq!(status_awake.models[0].kind, ModelKind::Decision);
    assert_eq!(status_awake.models[0].active_requests, 0);

    // 6. Wait for idle-timeout reaper (idle_timeout=2s, reaper interval=5s) -> returns to sleeping.
    let sleep_deadline = Instant::now() + Duration::from_secs(12);
    let mut slept = false;
    while Instant::now() < sleep_deadline {
        let st = ctrl.status().expect("poll status for sleep");
        if st.models[0].state == "sleeping" {
            assert_eq!(st.models[0].kind, ModelKind::Decision);
            slept = true;
            break;
        }
        thread::sleep(Duration::from_millis(250));
    }
    assert!(
        slept,
        "Decision model did not return to sleeping after idle timeout"
    );

    // 7. Mismatched `/v1/chat/completions` while sleeping again still returns 400 without waking.
    let (chat_status_2, _) = http_json(port, "POST", "/v1/chat/completions", Some(&chat_payload));
    assert_eq!(chat_status_2, 400);
    assert_eq!(ctrl.status().unwrap().models[0].state, "sleeping");

    // 8. Clean `genie detach` removes the Decision model cleanly.
    let detach_out = Command::new(genie_bin())
        .args([
            "detach",
            "--control-socket",
            sock_path.to_str().unwrap(),
            "--served-model-name",
            "clef-test",
        ])
        .output()
        .expect("run genie detach");
    assert!(
        detach_out.status.success(),
        "genie detach failed: {}",
        String::from_utf8_lossy(&detach_out.stderr)
    );
    let (models_after_status, models_after_body) = http_json(port, "GET", "/v1/models", None);
    assert_eq!(models_after_status, 200);
    let after_json: Value = serde_json::from_str(&models_after_body).unwrap();
    assert_eq!(after_json["data"].as_array().unwrap().len(), 0);
}
