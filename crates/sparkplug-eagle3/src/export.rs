//! EAGLE-3 prefill exports (ADR-013 §2.1). SPK3TAPS v1 is little-endian, without padding.
//!
//! | Offset | Header field |
//! |---:|---|
//! | 0 | ASCII `SPK3TAPS` |
//! | 8 | u16 version (1), u16 flags (bit 0 unit RMS, bit 1 F16 logits, all others zero) |
//! | 12 | u16 tap count (3), three increasing u16 trunk layer indices |
//! | 20 | u32 hidden size d, u32 top K, u32 vocabulary size |
//! | 32 | u64 sequence count, u64 total tokens |
//!
//! Clear bits mean raw taps and BF16 logits respectively. Each sequence is a u32 length L,
//! u32 token IDs `[L]`, BF16 taps `[L, 3, d]`, u32 teacher IDs `[L, K]` and teacher logits `[L, K]`.
//! Arrays are row-major. The logits on row i predict the token following input i. Tap values are finite: a
//! row with one that is not would be in the context of every row behind it. No teacher logit is a NaN, for the
//! loss would be one too; [`extract_top_k_logits`] has −∞ in its place.

mod capture;
pub use capture::{capture_sequence, extract_top_k_logits, TapPrefillProvider, TapRowSink};

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};

use sparkplug_core::numerics::bf16_to_f32;
use tempfile::NamedTempFile;

const MAGIC: &[u8; 8] = b"SPK3TAPS";
const VERSION: u16 = 1;
const UNIT_RMS: u16 = 1;
const F16: u16 = 2;
const HEADER_BYTES: u64 = 48;

/// The values of an array that are looked at, encoded or decoded together.
const BLOCK: usize = 2048;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LogitDtype {
    #[default]
    Bf16,
    F16,
}

impl LogitDtype {
    /// Whether a value is a NaN: more than the infinity, whatever its sign.
    fn is_nan(self, bits: u16) -> bool {
        let infinity = match self {
            LogitDtype::Bf16 => 0x7F80,
            LogitDtype::F16 => 0x7C00,
        };
        bits & 0x7FFF > infinity
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapConfig {
    pub layers: [u16; 3],
    pub hidden_size: u32,
    pub top_k: u32,
    pub vocab_size: u32,
    pub unit_rms: bool,
    pub logit_dtype: LogitDtype,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

impl TapConfig {
    fn validate(self) -> io::Result<()> {
        let [a, b, c] = self.layers;
        if !(a < b && b < c) {
            return Err(invalid("tap layers must be strictly increasing"));
        }
        if self.hidden_size == 0 || self.top_k == 0 || self.top_k > self.vocab_size {
            return Err(invalid("expected positive hidden size and 1 <= top_k <= vocab_size"));
        }
        Ok(())
    }

    fn tap_width(self) -> u64 {
        3 * u64::from(self.hidden_size)
    }

    fn row_bytes(self) -> u64 {
        4 + 2 * self.tap_width() + 6 * u64::from(self.top_k)
    }

    /// Refuses BF16 taps, the rows from `first` on, if one of them is an infinity or a NaN.
    fn check_finite(self, first: usize, taps: &[u16]) -> io::Result<()> {
        let odd = |t: &u16| t & 0x7F80 == 0x7F80;
        // There is hardly ever one. So a block is tested as a whole, many values at a time, and searched only if it has one.
        let block = taps.chunks(BLOCK).enumerate().find(|(_, b)| b.iter().fold(false, |any, t| any | odd(t)));
        let Some(i) = block.and_then(|(at, b)| Some(at * BLOCK + b.iter().position(odd)?)) else { return Ok(()) };
        let tap = i / self.hidden_size as usize;
        Err(invalid(format!("row {}: the tap of layer {} holds {}, and taps are finite", first + tap / 3, self.layers[tap % 3], bf16_to_f32(taps[i]))))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapShardHeader {
    pub config: TapConfig,
    pub num_sequences: u64,
    pub total_tokens: u64,
}

impl TapShardHeader {
    fn write(&self, out: &mut impl Write) -> io::Result<()> {
        let c = self.config;
        let flags = (u16::from(c.unit_rms) * UNIT_RMS) | (u16::from(c.logit_dtype == LogitDtype::F16) * F16);
        out.write_all(MAGIC)?;
        for v in [VERSION, flags, 3].into_iter().chain(c.layers) {
            out.write_all(&v.to_le_bytes())?;
        }
        for v in [c.hidden_size, c.top_k, c.vocab_size] {
            out.write_all(&v.to_le_bytes())?;
        }
        out.write_all(&self.num_sequences.to_le_bytes())?;
        out.write_all(&self.total_tokens.to_le_bytes())
    }

    fn read(input: &mut impl Read) -> io::Result<Self> {
        if &read_bytes(input)? != MAGIC {
            return Err(invalid("bad SPK3TAPS magic"));
        }
        if u16::from_le_bytes(read_bytes(input)?) != VERSION {
            return Err(invalid("unsupported SPK3TAPS version"));
        }
        let flags = u16::from_le_bytes(read_bytes(input)?);
        if flags & !(UNIT_RMS | F16) != 0 {
            return Err(invalid("unknown SPK3TAPS flags"));
        }
        if u16::from_le_bytes(read_bytes(input)?) != 3 {
            return Err(invalid("SPK3TAPS v1 requires three taps"));
        }
        let mut layers = [0; 3];
        for layer in &mut layers {
            *layer = u16::from_le_bytes(read_bytes(input)?);
        }
        let config = TapConfig {
            layers,
            hidden_size: u32::from_le_bytes(read_bytes(input)?),
            top_k: u32::from_le_bytes(read_bytes(input)?),
            vocab_size: u32::from_le_bytes(read_bytes(input)?),
            unit_rms: flags & UNIT_RMS != 0,
            logit_dtype: if flags & F16 == 0 { LogitDtype::Bf16 } else { LogitDtype::F16 },
        };
        config.validate()?;
        Ok(Self { config, num_sequences: u64::from_le_bytes(read_bytes(input)?), total_tokens: u64::from_le_bytes(read_bytes(input)?) })
    }

    fn file_bytes(&self) -> io::Result<u64> {
        let lengths = self.num_sequences.checked_mul(4);
        self.total_tokens
            .checked_mul(self.config.row_bytes())
            .and_then(|n| n.checked_add(lengths?))
            .and_then(|n| n.checked_add(HEADER_BYTES))
            .ok_or_else(|| invalid("shard length overflow"))
    }
}

fn read_bytes<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

/// Flat arrays in wire order. Both floating-point arrays contain the original 16-bit patterns.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct TapSequence {
    pub token_ids: Vec<u32>,
    pub taps: Vec<u16>,
    pub top_k_ids: Vec<u32>,
    pub top_k_logits: Vec<u16>,
}

impl TapSequence {
    pub(crate) fn validate(&self, c: TapConfig) -> io::Result<u32> {
        let len = u32::try_from(self.token_ids.len()).map_err(|_| invalid("sequence too long"))?;
        let n = u64::from(len);
        if len == 0
            || n.checked_mul(c.tap_width()) != Some(self.taps.len() as u64)
            || n * u64::from(c.top_k) != self.top_k_ids.len() as u64
            || self.top_k_ids.len() != self.top_k_logits.len()
        {
            return Err(invalid("empty sequence or inconsistent tap/logit shapes"));
        }
        if self.token_ids.iter().chain(&self.top_k_ids).any(|&id| id >= c.vocab_size) {
            return Err(invalid("token ID outside vocabulary"));
        }
        if let Some(i) = self.top_k_logits.iter().position(|&l| c.logit_dtype.is_nan(l)) {
            return Err(invalid(format!("row {}: a teacher logit is NaN", i / c.top_k as usize)));
        }
        c.check_finite(0, &self.taps)?;
        Ok(len)
    }
}

/// Stages a shard in its target directory. Only `finish` publishes the file, after the
/// sequence and token counts have been patched. Dropping the writer discards the partial shard.
pub struct TapShardWriter {
    path: PathBuf,
    out: BufWriter<NamedTempFile>,
    header: TapShardHeader,
}

impl TapShardWriter {
    pub fn create(path: impl AsRef<Path>, config: TapConfig) -> io::Result<Self> {
        config.validate()?;
        let header = TapShardHeader { config, num_sequences: 0, total_tokens: 0 };
        let path = path.as_ref().to_owned();
        if path.try_exists()? {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("{} already exists", path.display())));
        }
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let mut out = BufWriter::new(NamedTempFile::new_in(dir)?);
        header.write(&mut out)?;
        Ok(Self { path, out, header })
    }

    pub fn write_sequence(&mut self, seq: &TapSequence) -> io::Result<()> {
        let len = seq.validate(self.header.config)?;
        self.append(seq, len)
    }

    /// Writes a sequence that has been validated, of `len` tokens.
    fn append(&mut self, seq: &TapSequence, len: u32) -> io::Result<()> {
        let mut next = self.header;
        next.total_tokens = next.total_tokens.checked_add(len.into()).ok_or_else(|| invalid("token count overflow"))?;
        next.num_sequences += 1;
        next.file_bytes()?;
        self.out.write_all(&len.to_le_bytes())?;
        write_array(&mut self.out, &seq.token_ids, |v| v.to_le_bytes())?;
        write_array(&mut self.out, &seq.taps, |v| v.to_le_bytes())?;
        write_array(&mut self.out, &seq.top_k_ids, |v| v.to_le_bytes())?;
        write_array(&mut self.out, &seq.top_k_logits, |v| v.to_le_bytes())?;
        self.header = next;
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<TapShardHeader> {
        if self.out.stream_position()? != self.header.file_bytes()? {
            return Err(invalid("incomplete shard payload"));
        }
        self.out.rewind()?;
        self.header.write(&mut self.out)?;
        let file = self.out.into_inner().map_err(|e| e.into_error())?;
        file.persist_noclobber(self.path).map_err(|e| e.error)?;
        Ok(self.header)
    }
}

pub struct TapShardReader {
    input: BufReader<File>,
    header: TapShardHeader,
    remaining_sequences: u64,
    remaining_tokens: u64,
    /// A sequence could not be read, and where the next one begins is not known.
    lost: bool,
}

// Every unread sequence must still fit a nonzero u32 length.
fn check_counts(sequences: u64, tokens: u64) -> io::Result<()> {
    if tokens < sequences || tokens > sequences.saturating_mul(u32::MAX.into()) {
        return Err(invalid("inconsistent SPK3TAPS sequence and token counts"));
    }
    Ok(())
}

fn write_array<T, const N: usize>(out: &mut impl Write, values: &[T], encode: impl Fn(&T) -> [u8; N]) -> io::Result<()> {
    let mut bytes = vec![[0; N]; BLOCK.min(values.len())];
    for values in values.chunks(BLOCK) {
        bytes.iter_mut().zip(values).for_each(|(b, v)| *b = encode(v));
        out.write_all(bytes[..values.len()].as_flattened())?;
    }
    Ok(())
}

fn read_array<T, const N: usize>(input: &mut impl Read, count: u64, decode: impl Fn([u8; N]) -> T) -> io::Result<Vec<T>> {
    let mut values = Vec::new();
    let count = usize::try_from(count).map_err(|_| invalid("array length overflow"))?;
    values.try_reserve_exact(count).map_err(io::Error::other)?;
    let mut bytes = vec![[0; N]; BLOCK.min(count)];
    while values.len() < count {
        let bytes = &mut bytes[..BLOCK.min(count - values.len())];
        input.read_exact(bytes.as_flattened_mut())?;
        values.extend(bytes.iter().map(|b| decode(*b)));
    }
    Ok(values)
}

impl TapShardReader {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut input = BufReader::new(File::open(path)?);
        let header = TapShardHeader::read(&mut input)?;
        check_counts(header.num_sequences, header.total_tokens)?;
        if header.file_bytes()? != input.get_ref().metadata()?.len() {
            return Err(invalid("SPK3TAPS file size does not match header"));
        }
        Ok(Self { input, header, remaining_sequences: header.num_sequences, remaining_tokens: header.total_tokens, lost: false })
    }

    pub fn header(&self) -> &TapShardHeader {
        &self.header
    }

    /// The next sequence, or `None` behind the last. An error is the end of the shard: every later call fails.
    pub fn read_sequence(&mut self) -> io::Result<Option<TapSequence>> {
        if self.lost {
            return Err(invalid("an earlier SPK3TAPS sequence could not be read"));
        }
        let next = self.next_sequence();
        self.lost = next.is_err();
        next
    }

    fn next_sequence(&mut self) -> io::Result<Option<TapSequence>> {
        if self.remaining_sequences == 0 {
            return Ok(None);
        }
        let c = self.header.config;
        let len = u64::from(u32::from_le_bytes(read_bytes(&mut self.input)?));
        if len == 0 || len > self.remaining_tokens {
            return Err(invalid("invalid SPK3TAPS sequence length"));
        }
        check_counts(self.remaining_sequences - 1, self.remaining_tokens - len)?;
        // The entire payload fit in u64 at open, and len is bounded by the remaining tokens.
        let k = len * u64::from(c.top_k);
        let seq = TapSequence {
            token_ids: read_array(&mut self.input, len, u32::from_le_bytes)?,
            taps: read_array(&mut self.input, len * c.tap_width(), u16::from_le_bytes)?,
            top_k_ids: read_array(&mut self.input, k, u32::from_le_bytes)?,
            top_k_logits: read_array(&mut self.input, k, u16::from_le_bytes)?,
        };
        seq.validate(c)?;
        self.remaining_tokens -= len;
        self.remaining_sequences -= 1;
        Ok(Some(seq))
    }
}

/// A sequence stays intact, even if it takes the shard past the threshold.
/// Shards are numbered from zero in the order returned by `finish`.
pub struct RotatingTapShardWriter {
    dir: PathBuf,
    config: TapConfig,
    shard_tokens: u64,
    current: Option<TapShardWriter>,
    finished: Vec<TapShardHeader>,
}

impl RotatingTapShardWriter {
    pub fn new(dir: impl AsRef<Path>, config: TapConfig, shard_tokens: usize) -> io::Result<Self> {
        config.validate()?;
        if shard_tokens == 0 {
            return Err(invalid("shard_tokens must be positive"));
        }
        Ok(Self { dir: dir.as_ref().to_owned(), config, shard_tokens: shard_tokens as u64, current: None, finished: Vec::new() })
    }

    fn close_shard(&mut self) -> io::Result<()> {
        if let Some(writer) = self.current.take() {
            self.finished.push(writer.finish()?);
        }
        Ok(())
    }

    pub fn write_sequence(&mut self, seq: &TapSequence) -> io::Result<()> {
        // First, so that a sequence that is refused does not begin a shard.
        let len = seq.validate(self.config)?;
        let writer = match &mut self.current {
            Some(writer) => writer,
            slot => {
                fs::create_dir_all(&self.dir)?;
                let path = self.dir.join(format!("shard_{:06}.spk3taps", self.finished.len()));
                slot.insert(TapShardWriter::create(path, self.config)?)
            }
        };
        writer.append(seq, len)?;
        if writer.header.total_tokens >= self.shard_tokens {
            self.close_shard()?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<Vec<TapShardHeader>> {
        self.close_shard()?;
        Ok(self.finished)
    }
}
