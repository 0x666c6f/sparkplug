//! What the integration tests share: the binary, the tiny fixture converted by it, a spawned
//! `sparkplug serve`, and the stub server `bench --url` is pointed at.
#![allow(dead_code)]
pub mod stub;

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sparkplug_core::weights::TensorRole;
use sparkplug_format::convert::qwen4::Form;
use sparkplug_format::fixture::{self, TinyPaths};
use sparkplug_format::FormatError;

pub fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_sparkplug"));
    c.env_remove("SPARKPLUG_CONFIG").env_remove("SPARKPLUG_MODEL").env_remove("SPARKPLUG_API_KEY").env("SPARKPLUG_LOG_LEVEL", "warn");
    c
}

pub fn run(args: &[&str]) -> Output {
    bin().args(args).output().unwrap()
}

pub fn code(o: &Output) -> i32 {
    o.status.code().unwrap()
}

pub fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

pub fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

pub fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// A tiny checkpoint and the artifact the CLI converted from it (once per test binary).
pub struct Fixture {
    pub dir: tempfile::TempDir,
    pub paths: TinyPaths,
    pub artifact: PathBuf,
    pub convert_output: String,
}

pub fn fixture() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let paths = fixture::write_checkpoint(dir.path(), 7).unwrap();
        let artifact = dir.path().join("tiny.splug");
        let o = run(&[
            "convert",
            "--from-safetensors",
            s(&paths.checkpoint),
            "--w25",
            s(&paths.w25),
            "--shortlist",
            s(&paths.shortlist),
            "-o",
            s(&artifact),
            "--reproducible",
            "--threads",
            "2",
        ]);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        Fixture { convert_output: stdout(&o), dir, paths, artifact }
    })
}

/// The tiny artifact with the two tensors of a 3-tap drafter's fusion (ADR-013 §2.4) in its table,
/// written to `dir`. They have no bytes: whoever reads the table sees the drafter for what it is,
/// and no program reads the tensors.
pub fn three_tap_artifact(dir: &Path) -> PathBuf {
    use sparkplug_core::weights::{TensorDesc, TensorFormat};
    use sparkplug_format::checksum::blake3;
    use sparkplug_format::header::{FileFooter, FOOTER_BYTES};
    use sparkplug_format::tables::encode_tensor;

    let source = &fixture().artifact;
    let (art, _) = sparkplug_format::Artifact::open(source).unwrap();
    let mut bytes = std::fs::read(source).unwrap();
    let first = art.tensors.iter().position(|t| t.name.starts_with("mtp.")).expect("a drafter");
    let near = art.tensors[first].clone();
    let extra = |name: &str, role: u16, format: TensorFormat, rank: u16, shape: [u32; 4], tile_rows: u32| TensorDesc {
        name: name.into(),
        role,
        format: format as u16,
        rank,
        shape,
        tile_rows,
        bytes: 0,
        stride_bytes: 0,
        group: 0,
        sub_offsets: [0; 4],
        aux: 0,
        crc32c: 0,
        ..near.clone()
    };
    let d = fixture::D as u32;
    let mut tensors = art.tensors.clone();
    tensors.insert(first, extra("mtp.eagle3.taps", 0x0076, TensorFormat::RawU32, 1, [3, 0, 0, 0], 0));
    tensors.insert(first, extra("mtp.eagle3.fc_3tap", 0x0075, TensorFormat::Int4G32T16, 2, [d, 3 * d, 0, 0], 16));

    // The longer tables go behind everything the index region holds.
    let mut h = art.header.clone();
    let (mut table, mut strings) = (vec![], vec![]);
    for t in &tensors {
        table.extend(encode_tensor(t, strings.len() as u32));
        strings.extend(t.name.as_bytes());
        strings.push(0);
    }
    let blobs = art.sections.iter().filter(|s| s.kind().is_some_and(|k| k.is_meta())).map(|s| s.offset + s.bytes);
    let used = blobs.chain([h.string_table_offset + h.string_table_bytes]).max().unwrap();
    h.tensor_table_offset = used.next_multiple_of(4096);
    h.string_table_offset = (h.tensor_table_offset + table.len() as u64).next_multiple_of(4096);
    (h.tensor_count, h.string_table_bytes) = (tensors.len() as u32, strings.len() as u64);
    let end = h.string_table_offset + strings.len() as u64;
    assert!(end <= h.payload_offset, "no room for the tables");
    bytes[h.tensor_table_offset as usize..][..table.len()].copy_from_slice(&table);
    bytes[h.string_table_offset as usize..][..strings.len()].copy_from_slice(&strings);
    h.index_blake3 = blake3(&bytes[4096..h.payload_offset as usize]);
    let head = h.encode();
    bytes[..256].copy_from_slice(&head);
    let footer = FileFooter { header_crc32c: u32::from_le_bytes(head[252..].try_into().unwrap()), ..art.footer.clone() };
    bytes[h.footer_offset as usize..][..FOOTER_BYTES].copy_from_slice(&footer.encode());
    let path = dir.join("three-tap.splug");
    std::fs::write(&path, bytes).unwrap();
    path
}

/// The tiny artifact with not-a-number in its final norm, written to `dir`: whatever the model reads,
/// its logits are not finite, which is a numeric fault. The payload is not checked at a normal
/// start, so the server comes up and the first forward pass finds it.
pub fn faulty_artifact(dir: &Path) -> PathBuf {
    let source = &fixture().artifact;
    let (index, _) = sparkplug_format::Artifact::open(source).unwrap();
    let norm = index.tensors.iter().find(|t| t.role() == Some(TensorRole::FinalNorm)).expect("a final norm");
    let mut bytes = std::fs::read(source).unwrap();
    // All ones is not a number in every float format.
    bytes[norm.offset as usize..][..4].fill(0xff);
    let path = dir.join("faulty.splug");
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Turns the sign of the final norm in `artifact`: from its next step on, a server that has the file mapped takes
/// the least likely token for the likeliest. Done twice, everything is as it was.
pub fn turn(artifact: &Path) {
    use std::os::unix::fs::FileExt;
    let (index, _) = sparkplug_format::Artifact::open(artifact).unwrap();
    let norm = index.tensors.iter().find(|t| t.role() == Some(TensorRole::FinalNorm)).expect("a final norm");
    let width = (norm.bytes / u64::from(norm.shape[0])) as usize;
    let file = std::fs::OpenOptions::new().read(true).write(true).open(artifact).unwrap();
    let mut values = vec![0; norm.bytes as usize];
    file.read_exact_at(&mut values, norm.offset).unwrap();
    // Little-endian: the sign is the top bit of the last byte.
    values.iter_mut().skip(width - 1).step_by(width).for_each(|b| *b ^= 0x80);
    file.write_all_at(&values, norm.offset).unwrap();
}

/// A tiny checkpoint and the artifact the CLI converted from it with the default recipe.
pub struct Converted {
    pub dir: tempfile::TempDir,
    pub checkpoint: PathBuf,
    pub artifact: PathBuf,
    pub convert_output: String,
}

fn converted(write: impl FnOnce(&Path) -> Result<PathBuf, FormatError>) -> Converted {
    let dir = tempfile::tempdir().unwrap();
    let checkpoint = write(dir.path()).unwrap();
    let artifact = dir.path().join("tiny.splug");
    let o = run(&["convert", "--from-safetensors", s(&checkpoint), "-o", s(&artifact), "--reproducible", "--threads", "2"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    Converted { convert_output: stdout(&o), dir, checkpoint, artifact }
}

/// The tiny dense model, from its consolidated layout (once per test binary).
pub fn dense_fixture() -> &'static Converted {
    static F: OnceLock<Converted> = OnceLock::new();
    F.get_or_init(|| converted(|dir| fixture::dense::write_checkpoint(dir, 7, fixture::dense::Variant::NATIVE)))
}

/// The tiny Muse-Glimmer (once per test binary).
pub fn muse_fixture() -> &'static Converted {
    static F: OnceLock<Converted> = OnceLock::new();
    F.get_or_init(|| converted(|dir| fixture::muse::write_checkpoint(dir, 7, fixture::muse::Variant::default())))
}

/// The tiny Qwen4 MoE, from its FP8 release (once per test binary).
pub fn qwen4_fixture() -> &'static Converted {
    static F: OnceLock<Converted> = OnceLock::new();
    F.get_or_init(|| converted(|dir| fixture::qwen4::write_checkpoint(dir, 7, Form::Fp8)))
}

/// One POST of a JSON body on a fresh connection: status and body.
pub fn http_post(addr: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(s, "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
        .unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    let status = r.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, r.split("\r\n\r\n").nth(1).unwrap_or("").to_string())
}

/// One GET on a fresh connection: status and body.
pub fn http_get(addr: &str, path: &str) -> (u16, String) {
    http_get_with(addr, path, "")
}

/// [`http_get`] with more header lines, each ending in `\r\n`.
pub fn http_get_with(addr: &str, path: &str, headers: &str) -> (u16, String) {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    write!(s, "GET {path} HTTP/1.1\r\nHost: {addr}\r\n{headers}Connection: close\r\n\r\n").unwrap();
    let mut r = String::new();
    s.read_to_string(&mut r).unwrap();
    let status = r.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, r.split("\r\n\r\n").nth(1).unwrap_or("").to_string())
}

/// One request as a client that wants to keep its connection sends it.
pub fn request(method: &str, path: &str, body: &str) -> String {
    format!("{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())
}

/// Sends `request` on a fresh connection and reads until the server closes it: status line, headers
/// and body as they came.
pub fn exchange(addr: &str, request: &str) -> std::io::Result<String> {
    let mut s = std::net::TcpStream::connect(addr)?;
    s.set_read_timeout(Some(Duration::from_secs(60)))?;
    s.write_all(request.as_bytes())?;
    let mut raw = String::new();
    s.read_to_string(&mut raw)?;
    Ok(raw)
}

/// The status of a raw response.
pub fn status(raw: &str) -> u16 {
    raw.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or_else(|| panic!("not a response: {raw:?}"))
}

/// Whether the server said that the connection ends with this response.
pub fn says_close(raw: &str) -> bool {
    raw.split("\r\n\r\n").next().unwrap().lines().any(|l| l.eq_ignore_ascii_case("connection: close"))
}

/// A chat request with an answer of `tokens` tokens: the tiny model, which says whatever comes to its
/// mind, is left one letter to say, so nothing ends the answer before.
pub fn long_answer(tokens: u32, stream: bool) -> String {
    let letter = fixture::N_SPECIAL + b'a' as usize;
    format!(
        "{{\"model\":\"nemochonk-nano\",\"stream\":{stream},\"max_tokens\":{tokens},\"temperature\":0,\"logit_bias\":{{\"{letter}\":100}},\
         \"messages\":[{{\"role\":\"user\",\"content\":\"hello\"}}]}}"
    )
}

/// The answer to one chat request, how many tokens its prompt has, and how many of them came from the
/// prefix cache.
pub fn chat(srv: &Server, text: &str) -> (Value, u64, u64) {
    chat_with(srv, json!({"max_tokens": 24, "messages": [{"role": "user", "content": text}]}))
}

/// [`chat`] with a request of the test's own.
pub fn chat_with(srv: &Server, mut request: Value) -> (Value, u64, u64) {
    (request["model"], request["temperature"]) = (json!("nemochonk-nano"), json!(0));
    let body = request.to_string();
    let (_, answer) = http_post(&srv.addr, "/v1/chat/completions", &body);
    let answer: Value = serde_json::from_str(&answer).unwrap_or_else(|e| panic!("{e}: {answer}"));
    let tokens = |v: &Value| v.as_u64().unwrap_or_else(|| panic!("{answer}"));
    let usage = &answer["usage"];
    (answer["choices"][0]["message"].clone(), tokens(&usage["prompt_tokens"]), tokens(&usage["prompt_tokens_details"]["cached_tokens"]))
}

/// The value of one series of a Prometheus exposition, named with its labels.
pub fn metric(text: &str, series: &str) -> Option<f64> {
    text.lines().find_map(|l| l.strip_prefix(series)?.strip_prefix(' ')?.trim().parse().ok())
}

/// A running `sparkplug serve`; killed when dropped.
pub struct Server {
    pub child: Child,
    pub addr: String,
    lines: Receiver<String>,
    /// Every stderr line read so far.
    pub log: Vec<String>,
}

impl Server {
    /// `serve <fixture> --port 0` with a small context and checkpoint budget, at log level `info`,
    /// plus `extra`; returns once it listens. `Err` carries the exit code and stderr of a start
    /// that failed.
    pub fn try_start_on(artifact: &Path, extra: &[&str]) -> Result<Server, (Option<i32>, String)> {
        let mut c = bin();
        c.args(["serve", s(artifact), "--port", "0", "--max-context", "1024", "--checkpoint-budget", "64MiB"]).args(extra).env("SPARKPLUG_LOG_LEVEL", "info");
        Server::try_start(c)
    }

    /// Runs a `serve` command line as it is; returns as [`Server::try_start_on`] does.
    pub fn try_start(mut command: Command) -> Result<Server, (Option<i32>, String)> {
        let mut child = command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
        let err = child.stderr.take().unwrap();
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(|l| l.ok()) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut server = Server { child, addr: String::new(), lines, log: vec![] };
        match server.line_with("listening on ", Duration::from_secs(60)) {
            Some(l) => {
                server.addr = l.split("listening on ").nth(1).unwrap().trim().to_string();
                Ok(server)
            }
            None => {
                let code = server.wait(Duration::from_secs(10));
                Err((code, server.log.join("\n")))
            }
        }
    }

    pub fn start(extra: &[&str]) -> Server {
        Server::try_start_on(&fixture().artifact, extra).unwrap_or_else(|(code, log)| panic!("serve exited with {code:?} before listening:\n{log}"))
    }

    /// Reads stderr until a line contains `needle`; `None` if the stream ends or `timeout` passes first.
    pub fn line_with(&mut self, needle: &str, timeout: Duration) -> Option<String> {
        if let Some(l) = self.log.iter().find(|l| l.contains(needle)) {
            return Some(l.clone());
        }
        let deadline = Instant::now() + timeout;
        loop {
            let line = self.lines.recv_timeout(deadline.saturating_duration_since(Instant::now())).ok()?;
            self.log.push(line.clone());
            if line.contains(needle) {
                return Some(line);
            }
        }
    }

    pub fn signal(&self, signal: i32) {
        // SAFETY: `kill` takes a pid and a signal number; the pid is our own child's, not yet waited for.
        unsafe {
            libc::kill(self.child.id() as libc::pid_t, signal);
        }
    }

    /// The exit code once the server has exited; `None` if it is still running after `timeout`
    /// (it is then killed) or was ended by a signal.
    pub fn wait(&mut self, timeout: Duration) -> Option<i32> {
        let deadline = Instant::now() + timeout;
        loop {
            match self.child.try_wait().unwrap() {
                Some(status) => {
                    // Whatever it still had to say.
                    while let Ok(l) = self.lines.recv_timeout(Duration::from_millis(200)) {
                        self.log.push(l);
                    }
                    return status.code();
                }
                None if Instant::now() > deadline => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    return None;
                }
                None => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    }

    pub fn get(&self, path: &str) -> (u16, String) {
        http_get(&self.addr, path)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}
