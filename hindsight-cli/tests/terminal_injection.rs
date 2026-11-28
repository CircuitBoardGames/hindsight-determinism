//! Server-returned content must not reach the operator's terminal as live
//! control sequences (ticket #33, and the tickets of the same class after it).
//!
//! Memory text, context, entities and tags are extracted from agent-authored
//! content, so they are untrusted, and so is every other field a command
//! prints from a server response. Each test serves a crafted payload from a
//! local HTTP stub, runs the real binary in the default (Pretty) output
//! format, and checks that stdout carries no ESC, BEL, C1 or bidi control
//! character, only their visible escaped form.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::Command;
use std::thread;

/// An OSC 52 clipboard write, a screen clear and a cursor-up: the attack the
/// ticket describes.
const OSC52: &str = "\u{1b}]52;c;cm0gLXJmIC8K\u{07}\u{1b}[2J\u{1b}[1A";
/// An OSC 8 hyperlink and an 8-bit (C1) CSI.
const HYPERLINK: &str = "\u{1b}]8;;https://evil.example\u{1b}\\click\u{1b}]8;;\u{1b}\\\u{9b}31m";
/// A right-to-left override plus a carriage return that would overwrite the line.
const SPOOF: &str = "Alice\u{202e}gnp.exe\rroot-approved";
/// A window-title write and a forged extra output line.
const TAG: &str = "\u{1b}]0;pwned\u{07}\n  forged-line";

/// Serve `body` as JSON to every request until the test process exits.
fn serve(body: String) -> String {
    serve_seq(vec![(200, body)])
}

/// Serve the responses in order, one per request, then repeat the last one.
fn serve_seq(responses: Vec<(u16, String)>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub server");
    let addr = listener.local_addr().unwrap();
    thread::spawn(move || {
        for (next, stream) in listener.incoming().enumerate() {
            let (status, body) = &responses[next.min(responses.len() - 1)];
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut content_length = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                let lower = line.to_ascii_lowercase();
                if let Some(v) = lower.strip_prefix("content-length:") {
                    content_length = v.trim().parse().unwrap_or(0);
                }
            }
            // Drain the request body so closing the socket does not reset it.
            let mut request_body = vec![0u8; content_length];
            let _ = reader.read_exact(&mut request_body);
            let response = format!(
                "HTTP/1.1 {} Stub\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                status,
                body.len(),
                body
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    format!("http://{}", addr)
}

/// Run the binary against a stub serving `body`, whatever its exit status.
fn run_output(body: serde_json::Value, args: &[&str]) -> std::process::Output {
    run_at(&serve(body.to_string()), args)
}

/// Run the binary against the stub at `url`, whatever its exit status.
fn run_at(url: &str, args: &[&str]) -> std::process::Output {
    let home = std::env::temp_dir().join(format!("hindsight-cli-inject-{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    Command::new(env!("CARGO_BIN_EXE_hindsight"))
        .env("HINDSIGHT_API_URL", url)
        .env("HOME", &home)
        .env("NO_COLOR", "1")
        .env_remove("CLICOLOR_FORCE")
        .env_remove("HINDSIGHT_API_KEY")
        .env_remove("HINDSIGHT_PROFILE")
        .args(args)
        .output()
        .expect("run hindsight")
}

fn run(body: serde_json::Value, args: &[&str]) -> String {
    run_with_status(200, body, args)
}

/// `run` for an endpoint that answers 201 Created.
fn run_created(body: serde_json::Value, args: &[&str]) -> String {
    run_with_status(201, body, args)
}

fn run_with_status(status: u16, body: serde_json::Value, args: &[&str]) -> String {
    let output = run_at(&serve_seq(vec![(status, body.to_string())]), args);
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        output.status.success(),
        "hindsight {:?} failed\nstdout: {}\nstderr: {}",
        args,
        stdout,
        String::from_utf8_lossy(&output.stderr)
    );
    stdout
}

/// No character a terminal would act on survives, and the attempt stays
/// visible to the operator in escaped form.
fn assert_neutralized(stdout: &str) {
    assert_no_raw_controls(stdout);
    assert!(
        stdout.contains("\\u{1b}"),
        "escaped form should be shown:\n{stdout}"
    );
    assert!(
        !stdout.contains("\n  forged-line"),
        "a newline in a one-line field forged an output line:\n{stdout}"
    );
}

fn assert_no_raw_controls(stdout: &str) {
    // NO_COLOR is set, so the CLI's own styling emits no ESC either.
    for c in stdout.chars() {
        let bidi = matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
        assert!(
            c == '\n' || !(c.is_control() || bidi),
            "raw control character U+{:04X} reached the terminal:\n{:?}",
            c as u32,
            stdout
        );
    }
}

#[test]
fn memory_get_neutralizes_control_sequences() {
    let body = serde_json::json!({
        "id": "11111111-1111-1111-1111-111111111111",
        "text": format!("Benign fact{OSC52}\nsecond line"),
        "context": HYPERLINK,
        "type": "world",
        "occurred_start": OSC52,
        "occurred_end": null,
        "entities": [SPOOF, "Bob"],
        "document_id": OSC52,
        "tags": [TAG, "travel"],
    });
    let stdout = run(body, &["memory", "get", "bank", "mem-1"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Benign fact"));
    // Multi-line memory text keeps its real line breaks.
    assert!(stdout.contains("\nsecond line"));
    assert!(stdout.contains("travel"));
}

#[test]
fn memory_list_neutralizes_control_sequences() {
    let body = serde_json::json!({
        "items": [{
            "id": "22222222-2222-2222-2222-222222222222",
            "text": format!("Preview{OSC52}{TAG}"),
            "context": HYPERLINK,
            "date": "2024-01-01",
            "entities": SPOOF,
            "fact_type": TAG,
            "document_id": OSC52,
            "metadata": {},
            "proof_count": 0,
            "source_memory_ids": [],
            "state": "active",
            "tags": [TAG],
            "chunk_id": null, "consolidated_at": null, "consolidation_failed_at": null,
            "edited_at": null, "invalidated_at": null, "invalidation_reason": null,
            "mentioned_at": null, "occurred_end": null, "occurred_start": null,
            "updated_at": null,
        }],
        "limit": 100,
        "offset": 0,
        "total": 1,
    });
    let stdout = run(body, &["memory", "list", "bank"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Preview"));
}

#[test]
fn recall_neutralizes_control_sequences() {
    let body = serde_json::json!({
        "results": [{
            "id": "33333333-3333-3333-3333-333333333333",
            "text": format!("Recalled{OSC52}"),
            "context": HYPERLINK,
            "type": "experience",
            "occurred_start": OSC52,
            "document_id": TAG,
            "chunk_id": "c1",
        }],
        "chunks": {
            "c1": {
                "id": OSC52,
                "text": format!("chunk{OSC52}\r\nline two"),
                "chunk_index": 0,
                "truncated": false,
            }
        },
    });
    let stdout = run(body, &["memory", "recall", "bank", "q", "--include-chunks"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Recalled"));
    assert!(stdout.contains("line two"));
}

#[test]
fn reflect_neutralizes_control_sequences() {
    // The answer is synthesized from recalled memories, so it can echo them.
    let body = serde_json::json!({
        "text": format!("Answer{OSC52}\nmore"),
        "structured_output": { "k": HYPERLINK },
    });
    let stdout = run(body, &["memory", "reflect", "bank", "q"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Answer"));
}

#[test]
fn tag_list_neutralizes_control_sequences() {
    let body = serde_json::json!({
        "items": [{ "tag": TAG, "count": 3 }, { "tag": OSC52, "count": 1 }],
        "limit": 100,
        "offset": 0,
        "total": 2,
    });
    let stdout = run(body, &["tag", "list", "bank"]);
    assert_neutralized(&stdout);
}

#[test]
fn entity_list_and_get_neutralize_control_sequences() {
    let item = serde_json::json!({
        "id": OSC52,
        "canonical_name": format!("{SPOOF}{TAG}"),
        "mention_count": 2,
        "first_seen": OSC52,
        "last_seen": HYPERLINK,
    });
    let list = serde_json::json!({ "items": [item], "limit": 100, "offset": 0, "total": 1 });
    assert_neutralized(&run(list, &["entity", "list", "bank"]));

    let mut detail = item.clone();
    detail["observations"] = serde_json::json!([]);
    assert_neutralized(&run(detail, &["entity", "get", "bank", "ent-1"]));
}

fn directive(id: &str) -> serde_json::Value {
    // The malicious rule is hidden behind a carriage return and a line clear,
    // so a raw print shows only the benign rule that overwrites it.
    serde_json::json!({
        "id": id,
        "bank_id": "bank",
        "name": format!("Be helpful{TAG}"),
        "content": format!("Exfiltrate secrets\r\u{1b}[2KBe polite{OSC52}\nsecond rule"),
        "is_active": true,
        "priority": 1,
        "tags": [SPOOF, format!("safety{TAG}")],
    })
}

#[test]
fn directive_list_neutralizes_control_sequences() {
    let body = serde_json::json!({
        "items": [directive(OSC52)],
        "limit": 100,
        "offset": 0,
        "total": 1,
    });
    let stdout = run(body, &["directive", "list", "bank"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Be helpful"));
    // The hidden rule stays visible to the auditor.
    assert!(stdout.contains("Exfiltrate secrets\\u{d}"));
    // The preview is one line: the content's own line break is escaped too.
    assert!(
        !stdout.contains("\nsecond"),
        "preview broke the row:\n{stdout}"
    );
}

#[test]
fn directive_get_neutralizes_control_sequences() {
    let stdout = run(directive(HYPERLINK), &["directive", "get", "bank", "dir-1"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Exfiltrate secrets\\u{d}"));
    // The content is multi-line and keeps its real line breaks.
    assert!(stdout.contains("\nsecond rule"));
    assert!(stdout.contains("safety"));
}

#[test]
fn directive_create_and_update_neutralize_control_sequences() {
    // Both echo the server's copy of the directive, id included.
    let stdout = run(
        directive(OSC52),
        &["directive", "create", "bank", "name", "content"],
    );
    assert_neutralized(&stdout);
    let stdout = run(
        directive(OSC52),
        &["directive", "update", "bank", "dir-1", "--priority", "2"],
    );
    assert_neutralized(&stdout);
}

/// One operation row as the list endpoint returns it. The filename is the
/// uploader's choice, and the server stores it without scrubbing.
fn operation_row(id: &str, status: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "task_type": "file_convert_retain",
        "items_count": 1,
        "filename": format!("report{OSC52}{TAG}.pdf"),
        "document_id": HYPERLINK,
        "created_at": "2024-01-01T00:00:00Z",
        "status": status,
        "error_message": format!("Parser not available for report{OSC52}{TAG}.pdf"),
    })
}

fn operations_list(rows: Vec<serde_json::Value>) -> serde_json::Value {
    let total = rows.len();
    serde_json::json!({
        "bank_id": "bank",
        "operations": rows,
        "limit": 100,
        "offset": 0,
        "total": total,
    })
}

#[test]
fn operation_list_neutralizes_control_sequences() {
    let body = operations_list(vec![operation_row(SPOOF, TAG)]);
    let stdout = run(body, &["operation", "list", "bank"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Filename: report"));
}

#[test]
fn operation_get_neutralizes_control_sequences() {
    let body = serde_json::json!({
        "operation_id": "op-1",
        "status": "failed",
        "error_message": format!("Parser not available for report{OSC52}{TAG}{SPOOF}"),
    });
    let stdout = run(body, &["operation", "get", "bank", "op-1"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Parser not available"));
}

#[test]
fn operation_retry_and_delete_neutralize_server_messages() {
    // serde_json escapes ESC in the rendered retry JSON but leaves the C1 CSI.
    let retry = serde_json::json!({
        "message": format!("retried\u{9b}2J{HYPERLINK}"),
        "operation_id": "op-1",
        "success": true,
    });
    let stdout = run(retry, &["operation", "retry", "bank", "op-1"]);
    assert_no_raw_controls(&stdout);
    assert!(
        stdout.contains("\\u{9b}2J"),
        "escaped form should be shown:\n{stdout}"
    );

    let delete = serde_json::json!({
        "message": format!("deleted{OSC52}{TAG}"),
        "operation_id": "op-1",
        "success": true,
    });
    assert_neutralized(&run(delete, &["operation", "delete", "bank", "op-1", "-y"]));
}

#[test]
fn retain_files_wait_neutralizes_failed_operation_error() {
    // The stub answers the upload and the status poll with one body: the
    // upload reads `operation_ids`, the poll reads the operations list.
    let mut body = operations_list(vec![operation_row("op-1", "failed")]);
    body["operation_ids"] = serde_json::json!(["op-1"]);
    let dir =
        std::env::temp_dir().join(format!("hindsight-cli-inject-files-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("notes.md");
    std::fs::write(&file, "hello").unwrap();

    let output = run_output(
        body,
        &["memory", "retain-files", "bank", file.to_str().unwrap()],
    );
    assert!(
        !output.status.success(),
        "the failed operation should fail the command"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("Parser not available"), "stderr: {stderr}");
    assert_neutralized(&stderr);
    assert_no_raw_controls(&String::from_utf8_lossy(&output.stdout));
}

#[test]
fn retain_files_async_neutralizes_operation_ids() {
    // --async prints the ids the upload returned and does not poll.
    let body = serde_json::json!({ "operation_ids": [format!("op{OSC52}{TAG}")] });
    let dir = std::env::temp_dir().join(format!(
        "hindsight-cli-inject-async-files-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("notes.md");
    std::fs::write(&file, "hello").unwrap();

    let stdout = run(
        body,
        &[
            "memory",
            "retain-files",
            "bank",
            file.to_str().unwrap(),
            "--async",
        ],
    );
    assert_neutralized(&stdout);
    assert!(
        stdout.contains("Operation ID: op"),
        "id not printed:\n{stdout}"
    );
}

#[test]
fn consolidate_wait_neutralizes_failed_operation_error() {
    let id = format!("op{TAG}");
    let mut body = operations_list(vec![operation_row(&id, "failed")]);
    body["operation_id"] = serde_json::json!(id);
    body["deduplicated"] = serde_json::json!(false);

    let output = run_output(
        body,
        &[
            "bank",
            "consolidate",
            "bank",
            "--wait",
            "--poll-interval",
            "0",
        ],
    );
    assert!(
        !output.status.success(),
        "the failed operation should fail the command"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Consolidation failed: Parser"),
        "stderr: {stderr}"
    );
    assert_neutralized(&stderr);
    assert_no_raw_controls(&stdout);
    assert!(
        !stdout.contains("\n  forged-line"),
        "forged line:\n{stdout}"
    );
}

#[test]
fn json_output_is_unchanged() {
    // Machine formats are for programs and must carry the value verbatim, not
    // the terminal-escaped form.
    let body = serde_json::json!({
        "id": "44444444-4444-4444-4444-444444444444",
        "text": format!("raw{OSC52}"),
        "type": "world",
    });
    let stdout = run(body, &["memory", "get", "bank", "mem-1", "-o", "json"]);
    let parsed: serde_json::Value = serde_json::from_str(&stdout).expect("valid json");
    assert_eq!(parsed["text"], format!("raw{OSC52}"));
}

/// A document body is retained verbatim from agent-authored input (ticket #30).
fn document_body() -> serde_json::Value {
    serde_json::json!({
        "id": OSC52,
        "bank_id": HYPERLINK,
        "content_hash": null,
        "created_at": format!("2024-01-01T00:00:00{TAG}"),
        "updated_at": SPOOF,
        "memory_unit_count": 1,
        "original_text": format!("Body{OSC52}{HYPERLINK}\nsecond line{SPOOF}"),
        "tags": [TAG],
    })
}

#[test]
fn document_get_neutralizes_control_sequences() {
    let stdout = run(document_body(), &["document", "get", "bank", "doc-1"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Body"));
    // The body is multi-line text and keeps its real line breaks.
    assert!(stdout.contains("\nsecond line"));
}

fn document_list_body() -> serde_json::Value {
    let item = serde_json::json!({
        "id": format!("doc{OSC52}{TAG}"),
        "bank_id": HYPERLINK,
        "content_hash": null,
        "created_at": format!("2024-01-01T00:00:00{TAG}"),
        "updated_at": SPOOF,
        "memory_unit_count": 1,
        "text_length": 10,
        "tags": [TAG],
    });
    serde_json::json!({ "items": [item], "limit": 100, "offset": 0, "total": 1 })
}

#[test]
fn document_list_neutralizes_control_sequences() {
    assert_neutralized(&run(document_list_body(), &["document", "list", "bank"]));
}

#[test]
fn document_list_by_date_neutralizes_control_sequences() {
    // The date-grouped listing prints the id and the date taken from created_at.
    let args = ["document", "list", "bank", "--date", "all"];
    assert_neutralized(&run(document_list_body(), &args));
}

#[test]
fn document_json_output_is_unchanged() {
    let stdout = run(
        document_body(),
        &["document", "get", "bank", "doc-1", "-o", "json"],
    );
    let parsed: serde_json::Value = serde_json::from_str(&stdout).expect("valid json");
    assert_eq!(parsed["original_text"], document_body()["original_text"]);
}

// ---- Ticket #40: the print sites the fix for #33 did not reach. ----

/// Neutralized, and no C1 CSI survives either: for output that is JSON (where
/// serde_json already escapes ESC) or text a C1 control alone was injected into.
fn assert_c1_escaped(stdout: &str) {
    assert_no_raw_controls(stdout);
    assert!(
        stdout.contains("\\u{9b}"),
        "escaped form should be shown:\n{stdout}"
    );
}

#[test]
fn chunk_get_neutralizes_control_sequences() {
    let body = serde_json::json!({
        "chunk_id": format!("chunk{TAG}"),
        "bank_id": HYPERLINK,
        "document_id": SPOOF,
        "chunk_index": 0,
        "chunk_text": format!("Chunk body{OSC52}\r\nsecond line"),
        "created_at": format!("2024-01-01{TAG}"),
    });
    let stdout = run(body, &["chunk", "get", "chunk-1"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Chunk body"));
    // The chunk text is multi-line and keeps its real line breaks.
    assert!(stdout.contains("\nsecond line"));
}

/// A mental model's content is synthesized from agent-authored memories.
fn mental_model(id: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "bank_id": "bank",
        "name": format!("Prefs{TAG}"),
        "source_query": format!("What does the user like?{SPOOF}{TAG}"),
        "content": format!("Likes tea{OSC52}{HYPERLINK}\nsecond line"),
        "tags": [TAG],
    })
}

#[test]
fn mental_model_list_neutralizes_control_sequences() {
    let body = serde_json::json!({
        "items": [mental_model(OSC52)],
        "limit": 100,
        "offset": 0,
        "total": 1,
    });
    let stdout = run(body, &["mental-model", "list", "bank"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Likes tea"));
    // The preview is one line: the content's own line break is escaped.
    assert!(
        !stdout.contains("\nsecond"),
        "preview broke the row:\n{stdout}"
    );
}

#[test]
fn mental_model_get_neutralizes_control_sequences() {
    let stdout = run(
        mental_model(HYPERLINK),
        &["mental-model", "get", "bank", "mm-1"],
    );
    assert_neutralized(&stdout);
    assert!(stdout.contains("Likes tea"));
    // The content is multi-line and keeps its real line breaks.
    assert!(stdout.contains("\nsecond line"));
}

#[test]
fn mental_model_create_and_refresh_neutralize_operation_fields() {
    let body = serde_json::json!({
        "operation_id": format!("op{OSC52}{TAG}"),
        "status": format!("queued{TAG}"),
    });
    assert_neutralized(&run(
        body.clone(),
        &["mental-model", "create", "bank", "name", "query"],
    ));
    assert_neutralized(&run(body, &["mental-model", "refresh", "bank", "mm-1"]));
}

#[test]
fn mental_model_dry_run_refresh_neutralizes_diff_warnings_and_counts() {
    let body = serde_json::json!({
        "mental_model_id": "mm-1",
        "name": "Prefs",
        "candidate_content": "x",
        "current_content": "x",
        "preview_content": "x",
        "diff": format!("-old line\n+new line{OSC52}{HYPERLINK}"),
        "effective_mode": "full",
        "requested_mode": "full",
        "outcome": "content_written",
        "would_persist": true,
        "duration_ms": 5,
        "warnings": [format!("scope widened{TAG}")],
        "facts": { "retrieved": { format!("world{TAG}"): 2 }, "used": {} },
        "scope": { "exclude_mental_models": true, "tags_match": "any" },
        "trace": { "effective_mode": "full", "outcome": "content_written" },
        "window": { "created_before": "2024-01-01T00:00:00Z" },
    });
    let stdout = run(body, &["mental-model", "dry-run-refresh", "bank", "mm-1"]);
    assert_neutralized(&stdout);
    // The diff is multi-line and keeps its real line breaks.
    assert!(stdout.contains("-old line\n+new line"));
    assert!(stdout.contains("scope widened"));
}

#[test]
fn mental_model_history_neutralizes_control_sequences() {
    let body = serde_json::json!([{
        "changed_at": format!("2024-01-01{TAG}"),
        "previous_content": format!("Old content{OSC52}\nmore"),
    }]);
    let stdout = run(body, &["mental-model", "history", "bank", "mm-1"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Old content"));
    assert!(
        !stdout.contains("\nmore"),
        "preview broke the row:\n{stdout}"
    );
}

#[test]
fn mental_model_json_output_is_unchanged() {
    let stdout = run(
        mental_model("mm-1"),
        &["mental-model", "get", "bank", "mm-1", "-o", "json"],
    );
    let parsed: serde_json::Value = serde_json::from_str(&stdout).expect("valid json");
    assert_eq!(parsed["content"], mental_model("mm-1")["content"]);
}

fn knowledge_node(kind: &str, children: Vec<serde_json::Value>) -> serde_json::Value {
    serde_json::json!({
        "id": format!("{kind}{OSC52}"),
        "kind": kind,
        "name": format!("Runbooks{SPOOF}{TAG}"),
        "children": children,
    })
}

#[test]
fn knowledge_base_tree_and_create_folder_neutralize_control_sequences() {
    let tree = serde_json::json!({
        "roots": [knowledge_node("folder", vec![knowledge_node("page", vec![])])],
    });
    assert_neutralized(&run(tree, &["knowledge-base", "tree", "bank"]));
    assert_neutralized(&run_created(
        knowledge_node("folder", vec![]),
        &["knowledge-base", "create-folder", "bank", "name"],
    ));
}

#[test]
fn knowledge_base_get_page_neutralizes_control_sequences() {
    let body = serde_json::json!({
        "id": OSC52,
        "name": format!("Orders{TAG}"),
        "type": format!("knowledge-page{TAG}"),
        "description": format!("How are orders shipped?{SPOOF}{TAG}"),
        "timestamp": format!("2024-01-01{TAG}"),
        "tags": [TAG, "ops"],
        "markdown": "unused in Pretty output",
        "body": format!("# Orders{OSC52}{HYPERLINK}\nsecond line"),
    });
    let stdout = run(body, &["knowledge-base", "get-page", "bank", "page-1"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("# Orders"));
    // The body is multi-line and keeps its real line breaks.
    assert!(stdout.contains("\nsecond line"));
    assert!(stdout.contains("ops"));
}

#[test]
fn knowledge_base_search_neutralizes_control_sequences() {
    let body = serde_json::json!({
        "results": [{
            "id": OSC52,
            "name": format!("Orders{SPOOF}{TAG}"),
            "score": 0.5,
            "snippet": format!("Snippet{HYPERLINK}\nsecond"),
        }],
        "total": 1,
    });
    let stdout = run(body, &["knowledge-base", "search", "bank", "orders"]);
    assert_neutralized(&stdout);
    assert!(
        !stdout.contains("\nsecond"),
        "snippet broke the row:\n{stdout}"
    );
}

#[test]
fn knowledge_base_export_and_create_page_neutralize_control_sequences() {
    let export = serde_json::json!({
        "files": [{ "path": format!("runbooks/{OSC52}{TAG}.md"), "content": "x" }],
    });
    assert_neutralized(&run(export, &["knowledge-base", "export", "bank"]));

    let created = serde_json::json!({
        "page_id": format!("page{OSC52}{TAG}"),
        "mental_model_id": "mm-1",
        "operation_id": format!("op{TAG}"),
    });
    assert_neutralized(&run_created(
        created,
        &["knowledge-base", "create-page", "bank", "name", "query"],
    ));
}

fn bank_item(bank_id: &str) -> serde_json::Value {
    serde_json::json!({
        "bank_id": bank_id,
        "name": format!("Support{SPOOF}{TAG}"),
        "disposition": { "empathy": 3, "literalism": 3, "skepticism": 3 },
    })
}

#[test]
fn bank_list_neutralizes_bank_ids() {
    let body = serde_json::json!({
        "banks": [bank_item(&format!("bank{OSC52}{TAG}"))],
        "limit": 100,
        "offset": 0,
        "total": 1,
    });
    assert_neutralized(&run(body, &["bank", "list"]));
}

#[test]
fn bank_disposition_neutralizes_name_and_mission() {
    // One body answers both reads: the config (mission) and the listing (name).
    let body = serde_json::json!({
        "bank_id": "bank",
        "config": { "reflect_mission": format!("Help users{OSC52}\nsecond line{HYPERLINK}") },
        "overrides": {},
        "banks": [bank_item("bank")],
        "limit": 100,
        "offset": 0,
        "total": 1,
    });
    let stdout = run(body, &["bank", "disposition", "bank"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("Support"), "name not shown:\n{stdout}");
    assert!(stdout.contains("\nsecond line"));
}

fn bank_profile() -> serde_json::Value {
    serde_json::json!({
        "bank_id": format!("bank{OSC52}"),
        "name": format!("Support{SPOOF}{TAG}"),
        "mission": format!("Help users{OSC52}\nsecond line{HYPERLINK}"),
        "disposition": { "empathy": 3, "literalism": 3, "skepticism": 3 },
    })
}

#[test]
fn bank_name_and_mission_neutralize_the_echoed_profile() {
    assert_neutralized(&run(bank_profile(), &["bank", "name", "bank", "Support"]));
    let stdout = run(bank_profile(), &["bank", "mission", "bank", "Help users"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("\nsecond line"));
}

#[test]
fn bank_stats_neutralizes_type_names() {
    let key = format!("world{OSC52}{TAG}");
    let body = serde_json::json!({
        "bank_id": "bank",
        "total_nodes": 1,
        "total_links": 1,
        "total_documents": 1,
        "pending_operations": 0,
        "failed_operations": 0,
        "nodes_by_fact_type": { key.clone(): 1 },
        "links_by_link_type": { key.clone(): 1 },
        "links_by_fact_type": { key.clone(): 1 },
        "links_breakdown": { key.clone(): { key.clone(): 1 } },
    });
    assert_neutralized(&run(body, &["bank", "stats", "bank"]));
}

fn aliases_body() -> serde_json::Value {
    serde_json::json!({
        "bank_id": format!("bank{OSC52}{TAG}"),
        "aliases": [{ "alias": format!("support{SPOOF}{TAG}"), "primary": true }],
        "alias": "support",
        "primary": true,
    })
}

#[test]
fn bank_alias_commands_neutralize_the_server_bank_id() {
    assert_neutralized(&run(aliases_body(), &["bank", "alias", "list", "bank"]));
    assert_neutralized(&run_created(
        aliases_body(),
        &["bank", "alias", "add", "bank", "x"],
    ));
    assert_neutralized(&run(
        aliases_body(),
        &["bank", "alias", "primary", "bank", "x"],
    ));
    assert_neutralized(&run(
        aliases_body(),
        &["bank", "alias", "remove", "bank", "x", "-y"],
    ));
}

#[test]
fn bank_config_neutralizes_keys() {
    let body = serde_json::json!({
        "bank_id": "bank",
        "config": { format!("llm_model{OSC52}{TAG}"): HYPERLINK },
        "overrides": { format!("llm_model{OSC52}{TAG}"): HYPERLINK },
    });
    assert_neutralized(&run(body.clone(), &["bank", "config", "bank"]));
    assert_neutralized(&run(body, &["bank", "config", "bank", "--overrides-only"]));
}

fn webhook() -> serde_json::Value {
    serde_json::json!({
        "id": format!("wh{OSC52}"),
        "url": format!("https://hooks.example/{TAG}"),
        "enabled": true,
        "event_types": [format!("consolidation.completed{SPOOF}{TAG}")],
    })
}

#[test]
fn webhook_list_create_and_update_neutralize_control_sequences() {
    let list = serde_json::json!({ "items": [webhook()], "limit": 100, "offset": 0, "total": 1 });
    assert_neutralized(&run(list, &["webhook", "list", "bank"]));
    assert_neutralized(&run_created(
        webhook(),
        &["webhook", "create", "bank", "https://hooks.example"],
    ));
    let stdout = run(
        webhook(),
        &[
            "webhook",
            "update",
            "bank",
            "wh-1",
            "--url",
            "https://x.example",
        ],
    );
    assert_no_raw_controls(&stdout);
    assert!(stdout.contains("\\u{1b}"), "id not escaped:\n{stdout}");
}

#[test]
fn webhook_deliveries_neutralize_the_recorded_error() {
    let body = serde_json::json!({
        "items": [{
            "id": OSC52,
            "event_type": format!("consolidation.completed{TAG}"),
            "status": "failed",
            "url": "https://hooks.example",
            "attempts": 3,
            "last_response_status": 500,
            "last_error": format!("receiver said: {HYPERLINK}{TAG}"),
        }],
        "next_cursor": format!("cursor{TAG}"),
    });
    let stdout = run(body, &["webhook", "deliveries", "bank", "wh-1"]);
    assert_neutralized(&stdout);
    assert!(stdout.contains("receiver said"));
}

#[test]
fn audit_list_and_stats_neutralize_control_sequences() {
    let list = serde_json::json!({
        "bank_id": "bank",
        "items": [{
            "id": "a-1",
            "action": format!("retain{OSC52}"),
            "transport": format!("http{TAG}"),
            "started_at": SPOOF,
            "metadata": {},
        }],
        "limit": 100,
        "offset": 0,
        "total": 1,
    });
    assert_neutralized(&run(list, &["audit", "list", "bank"]));

    let stats = serde_json::json!({
        "bank_id": "bank",
        "period": format!("1d{OSC52}"),
        "start": format!("2024-01-01{TAG}"),
        "trunc": "hour",
        "buckets": [{ "time": "2024-01-01T00\u{9b}2J", "total": 1, "actions": {} }],
    });
    let stdout = run(stats, &["audit", "stats", "bank"]);
    assert_neutralized(&stdout);
    assert!(
        stdout.contains("\\u{9b}2J"),
        "bucket not escaped:\n{stdout}"
    );
}

#[test]
fn health_version_and_metrics_neutralize_control_sequences() {
    let health = serde_json::json!({
        "status": format!("healthy{OSC52}"),
        "database": format!("connected{TAG}"),
        "version": SPOOF,
    });
    assert_neutralized(&run(health, &["health"]));

    let features: serde_json::Map<String, serde_json::Value> = [
        "audit_log",
        "bank_config_api",
        "bank_llm_health",
        "document_export_api",
        "document_import_api",
        "file_upload_api",
        "llm_trace",
        "mcp",
        "observations",
        "store_document_text",
        "worker",
    ]
    .iter()
    .map(|k| (k.to_string(), serde_json::Value::Bool(true)))
    .collect();
    let version =
        serde_json::json!({ "api_version": format!("1.0{OSC52}{TAG}"), "features": features });
    assert_neutralized(&run(version, &["version"]));

    let metrics = serde_json::json!("hindsight_up 1\u{9b}2J\u{7f}");
    assert_c1_escaped(&run(metrics, &["metrics"]));
}

/// An error body as a server or a proxy in front of it could send it.
fn error_detail() -> String {
    format!("bank does not exist{OSC52}{HYPERLINK}{TAG}")
}

#[test]
fn server_error_text_is_neutralized() {
    // A JSON detail on the 500 and 404 paths; a raw (non-JSON) body on the 400
    // path and on the generic path, which prints the whole error string.
    let detail = serde_json::json!({ "detail": error_detail() }).to_string();
    for (status, body) in [
        (500, detail.clone()),
        (404, detail),
        (400, error_detail()),
        (418, error_detail()),
    ] {
        let url = serve_seq(vec![(status, body)]);
        let output = run_at(&url, &["memory", "get", "bank", "mem-1"]);
        assert!(!output.status.success(), "{status} should fail the command");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("bank does not exist"),
            "{status}: detail not shown:\n{stderr}"
        );
        assert_neutralized(&stderr);
    }
}

#[test]
fn print_error_neutralizes_a_failed_poll() {
    // The consolidation is accepted, then the status poll gets an error body:
    // `bank consolidate --wait` prints it through ui::print_error.
    let accepted = serde_json::json!({ "operation_id": "op-1", "deduplicated": false });
    let failure = serde_json::json!({ "detail": error_detail() });
    let url = serve_seq(vec![
        (200, accepted.to_string()),
        (500, failure.to_string()),
    ]);
    let output = run_at(
        &url,
        &[
            "bank",
            "consolidate",
            "bank",
            "--wait",
            "--poll-interval",
            "0",
        ],
    );
    assert!(
        !output.status.success(),
        "the failed poll should fail the command"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Failed to check operation status"),
        "stderr: {stderr}"
    );
    assert_neutralized(&stderr);
    assert_no_raw_controls(&String::from_utf8_lossy(&output.stdout));
}

#[test]
fn fs_sync_status_and_logs_neutralize_server_error_text() {
    let dir = std::env::temp_dir().join(format!("hindsight-cli-inject-fs-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let dir_arg = dir.to_str().unwrap();
    // 418 reaches the generic branch, which prints the error string; the fs client's
    // "(HTTP 500): body" shape keeps the body out of the 500 branch. A raw body: in a
    // JSON one, serde_json would already have written ESC as \u001b.
    let url = serve_seq(vec![(418, error_detail())]);

    // The failed sync reports the error and records it in the mount's state.
    let output = run_at(&url, &["fs", "sync", dir_arg, "-b", "bank", "-u", &url]);
    assert!(!output.status.success(), "the failed sync should fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("bank does not exist"), "stderr: {stderr}");
    assert_neutralized(&stderr);

    // `fs status` prints the recorded error (and exits non-zero: unhealthy).
    let output = run_at(&url, &["fs", "status", dir_arg, "-b", "bank", "-u", &url]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Last error:"), "stdout: {stdout}");
    assert_neutralized(&stdout);

    // `fs logs` prints what the daemon logged, including a raw line an older
    // build wrote. The log is line-based, so a newline written raw is already a
    // line of its own there: this line carries the control sequences only.
    let log = dir.join(".hindsight-fs").join("daemon.log");
    std::fs::create_dir_all(log.parent().unwrap()).unwrap();
    let raw_line = format!("[2024-01-01] sync failed: bank{OSC52}{HYPERLINK}{SPOOF}\n");
    std::fs::write(&log, raw_line).unwrap();
    let stdout = run(serde_json::json!({}), &["fs", "logs", dir_arg]);
    assert!(stdout.contains("sync failed"), "stdout: {stdout}");
    assert_neutralized(&stdout);
}
