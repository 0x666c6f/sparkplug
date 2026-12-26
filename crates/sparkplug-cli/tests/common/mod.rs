//! What the integration tests share: the binary, the tiny fixture converted by it, a spawned
//! `sparkplug serve`, and the stub server `bench --url` is pointed at.
#![allow(dead_code)]
pub mod stub;

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sparkplug_core::weights::{TensorFormat, TensorRole};
use sparkplug_format::convert::qwen4::Form;
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::fixture::{self, TinyPaths};
use sparkplug_format::FormatError;

pub fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_sparkplug"));
    c.env_remove("SPARKPLUG_CONFIG").env_remove("SPARKPLUG_MODEL").env_remove("SPARKPLUG_API_KEY").env("SPARKPLUG_LOG_LEVEL", "warn");
    c
}

/// The program as a shell starts it that has done `first`.
pub fn bin_under(first: &str) -> Command {
    let plain = bin();
    let mut c = Command::new("sh");
    c.args(["-c", &format!("{first}; exec \"$0\" \"$@\"")]).arg(plain.get_program());
    for (name, value) in plain.get_envs() {
        match value {
            Some(value) => c.env(name, value),
            None => c.env_remove(name),
        };
    }
    c
}

pub fn run(args: &[&str]) -> Output {
    bin().args(args).output().unwrap()
}

/// Runs a conversion into `dir`, which is empty, and sends it `signal` while it writes its temporary file. That is a matter
/// of milliseconds here: it is held at the first sight of the file, and one that was faster is started again. It starts with
/// `signal` as a terminal's shell hands it on, also if these tests run under `nohup` or behind an `&`: a conversion leaves
/// alone what it is started to ignore.
pub fn signalled_while_it_writes(c: &mut Command, dir: &Path, signal: i32) -> ExitStatus {
    // SAFETY: between `fork` and `exec` only what is safe in a signal handler may be called, and `signal` is.
    unsafe {
        c.pre_exec(move || match libc::signal(signal, libc::SIG_DFL) {
            libc::SIG_ERR => Err(std::io::Error::last_os_error()),
            _ => Ok(()),
        });
    }
    let writes = || std::fs::read_dir(dir).unwrap().any(|e| e.unwrap().file_name().to_str().unwrap().contains(".tmp."));
    for _ in 0..100 {
        let mut child = c.stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        let pid = child.id() as libc::pid_t;
        // SAFETY: the process is a child that is not waited for yet, so the number is still its own.
        let send = |signal| assert_eq!(unsafe { libc::kill(pid, signal) }, 0);
        while !writes() && child.try_wait().unwrap().is_none() {
            std::thread::sleep(Duration::from_micros(100));
        }
        send(libc::SIGSTOP);
        // SAFETY: as above, and `waitid` fills in the struct it is given. The child can be waited for once more after it.
        let held = unsafe { libc::waitid(libc::P_PID, pid as libc::id_t, &mut std::mem::zeroed(), libc::WSTOPPED | libc::WEXITED | libc::WNOWAIT) };
        assert_eq!(held, 0, "{}", std::io::Error::last_os_error());
        let in_time = writes();
        if in_time {
            send(signal);
        }
        send(libc::SIGCONT);
        let status = child.wait().unwrap();
        if in_time {
            return status;
        }
        for made in std::fs::read_dir(dir).unwrap() {
            std::fs::remove_file(made.unwrap().path()).unwrap();
        }
    }
    panic!("100 conversions were over before their temporary file was seen");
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

/// A port for a server that has to be told which: nobody has it, and nobody is given it who asks the system for any port, as
/// most tests do. One that such a test has had for a moment may be somebody else's when the server takes it.
pub fn free_port() -> u16 {
    static TAKEN: AtomicU16 = AtomicU16::new(0);
    // Below those that the system gives away. Tests that run at the same time begin at different places.
    let nth = |n: u16| 10_000 + ((std::process::id() * 64) as u16).wrapping_add(n) % 20_000;
    let mut candidates = std::iter::repeat_with(|| nth(TAKEN.fetch_add(1, Ordering::Relaxed))).take(20_000);
    candidates.find(|&port| TcpListener::bind(("127.0.0.1", port)).is_ok()).expect("a free port")
}

/// A disk without room: nothing can be written there.
pub fn full_disk() -> File {
    File::options().write(true).open("/dev/full").unwrap()
}

/// The commit that `--version` names.
pub fn revision() -> String {
    let version = stdout(&run(&["--version"]));
    version.split_once("(git ").and_then(|(_, rest)| rest.split_once(';')).unwrap().0.into()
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

/// A tiny hybrid with three distinct trunk outputs and a grafted fusion.
pub fn three_tap_artifact(dir: &Path) -> PathBuf {
    let mut params: Value = serde_json::from_str(&fixture::params_json()).unwrap();
    params["hybrid_layer_pattern"] = json!("M-M*E");
    params["n_layers"] = json!(5);
    let plain = fixture::wide::artifact(&params, sparkplug_core::RecipeId::MXFP4, 7).unwrap();
    let grafted = Parts::of(&plain).unwrap().with_three_taps(TensorFormat::Int4G32T16, [0, 1, 2]);
    let path = dir.join("three-tap.splug");
    std::fs::write(&path, grafted.seal().unwrap()).unwrap();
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

/// The token that a byte is by itself.
pub fn byte_token(b: u8) -> u64 {
    (fixture::N_SPECIAL + usize::from(b)) as u64
}

/// Writes not-a-number over the embedding of `b` in `artifact`: from its next step on, a server that has the file mapped
/// has no numbers for a text with that byte in it. Any other text it reads as before.
pub fn spoil(artifact: &Path, b: u8) {
    use std::os::unix::fs::FileExt;
    let (index, _) = sparkplug_format::Artifact::open(artifact).unwrap();
    let table = index.tensors.iter().find(|t| t.role() == Some(TensorRole::EmbedTok)).expect("embeddings");
    let row = table.bytes / u64::from(table.shape[0]);
    let file = std::fs::OpenOptions::new().write(true).open(artifact).unwrap();
    // All ones is not a number in every float format.
    file.write_all_at(&vec![0xff; row as usize], table.offset + byte_token(b) * row).unwrap();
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

/// The tiny Qwen4 MoE, from its NVFP4 release (once per test binary).
pub fn qwen4_nvfp4_fixture() -> &'static Converted {
    static F: OnceLock<Converted> = OnceLock::new();
    F.get_or_init(|| converted(|dir| fixture::qwen4::write_checkpoint(dir, 7, Form::Nvfp4)))
}

/// Ends what hangs, and is no measure of what is slow. A start with the shipped settings takes gigabytes for checkpoints:
/// where the system has to find those first, a minute is not enough.
pub const HANGS: Duration = Duration::from_secs(600);

/// One POST of a JSON body on a fresh connection: status and body.
pub fn http_post(addr: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(HANGS)).unwrap();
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
    s.set_read_timeout(Some(HANGS)).unwrap();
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
    s.set_read_timeout(Some(HANGS))?;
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
    let letter = byte_token(b'a');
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

/// A process that is killed when dropped. One that a failed test leaves behind has the output of the tests open, and CI
/// reads that to its end.
pub struct Running(pub Child);

impl Running {
    /// The exit code; `None` if it is still running after `timeout`, or was ended by a signal.
    pub fn wait(&mut self, timeout: Duration) -> Option<i32> {
        let deadline = Instant::now() + timeout;
        loop {
            match self.0.try_wait().unwrap() {
                Some(status) => return status.code(),
                None if Instant::now() > deadline => return None,
                None => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Opens a pipe that `reader` reads, to write to it. To open it just so would wait for a reader, also for one that has
/// ended before it came to that.
pub fn write_end(pipe: &Path, reader: &mut Child) -> File {
    try_write_end(pipe, reader, HANGS).unwrap()
}

/// ENXIO only says there was no reader at the instant of the nonblocking open.
pub fn try_write_end(pipe: &Path, reader: &mut Child, timeout: Duration) -> std::io::Result<File> {
    let start = Instant::now();
    loop {
        match File::options().write(true).custom_flags(libc::O_NONBLOCK).open(pipe) {
            Ok(end) => return Ok(end),
            Err(e) if e.raw_os_error() == Some(libc::ENXIO) => {}
            Err(e) => return Err(e),
        }
        let status = reader.try_wait()?;
        let elapsed = start.elapsed();
        if let Some(status) = status {
            return Err(std::io::Error::other(format!("reader {} exited before FIFO handoff after {elapsed:?}: {status}", reader.id())));
        }
        if elapsed >= timeout {
            let why = format!("FIFO handoff deadline after {elapsed:?} (ENXIO, no exit observed for reader {})", reader.id());
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, why));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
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
        match server.line_with("listening on ", HANGS) {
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
                    // Whatever it still had to say: the lines end with the process.
                    while let Ok(l) = self.lines.recv_timeout(HANGS) {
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

    /// The same of a server that may be gone.
    pub fn try_get(&self, path: &str) -> std::io::Result<(u16, String)> {
        let raw = exchange(&self.addr, &format!("GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"))?;
        Ok((status(&raw), raw))
    }

    /// Whether the first answer has come to its last token, or the server is gone.
    pub fn is_over(&self) -> bool {
        !self.try_get("/metrics").is_ok_and(|(_, page)| metric(&page, "sparkplug_requests_total{outcome=\"length\"}") == Some(0.0))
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
