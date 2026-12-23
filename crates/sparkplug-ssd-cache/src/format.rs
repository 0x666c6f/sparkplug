//! The bytes on disk (ADR-008, "Files"): the 256-byte record header of a log segment, and the
//! manifest's 128-byte header and CRC-framed transactions. Everything is little-endian; CRC32C
//! guards everything small, BLAKE3 every payload.
use crate::key::Key;

/// Bumped when any byte layout below changes, or what it means; part of the namespace digest.
///
/// 2: a node may lie between two multiples of the stride, where a prompt ended. Its KV strip holds
/// the positions since the last multiple, and zeros after them.
pub const FORMAT_VERSION: u32 = 2;
/// Records start on, and occupy whole, blocks of this size (the filesystem block and the unit of
/// `O_DIRECT` I/O and of hole punching).
pub const BLOCK: u64 = 4096;
pub const RECORD_HEADER_BYTES: usize = 256;
pub const RECORD_MAGIC: [u8; 8] = *b"SPKREC\r\n";
pub const MANIFEST_HEADER_BYTES: usize = 128;
pub const MANIFEST_MAGIC: [u8; 8] = *b"SPKMAN\r\n";
/// "SPKT": the first four bytes of every manifest frame.
pub const FRAME_MAGIC: u32 = u32::from_le_bytes(*b"SPKT");
const FRAME_HEADER_BYTES: usize = 32;
const FRAME_TRAILER_BYTES: usize = 8;
/// A manifest frame without operations: none is shorter.
pub(crate) const EMPTY_FRAME_BYTES: usize = FRAME_HEADER_BYTES + FRAME_TRAILER_BYTES;
/// A frame larger than this is not one of ours (bounds what a corrupt length can make us read).
pub const MAX_FRAME_BODY: usize = 64 << 20;

pub fn align_up(n: u64, to: u64) -> u64 {
    n.div_ceil(to) * to
}

/// Where the KV strip of the node at `position` starts, and the node it hangs from is: the last
/// multiple of `stride` before it.
pub fn strip_start(position: u64, stride: u64) -> u64 {
    position.saturating_sub(1) / stride * stride
}

/// The two kinds of record a prefix node is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// A KV strip: the token ids, KV rows and indexer keys of one stride of positions. Where a prompt
    /// ended they are fewer, and the rest of the record is zeros.
    Kv = 1,
    /// A GDP checkpoint: the GDP state after exactly the tokens before the node's position.
    Checkpoint = 2,
}

impl Kind {
    pub fn from_code(c: u32) -> Option<Kind> {
        match c {
            1 => Some(Kind::Kv),
            2 => Some(Kind::Checkpoint),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Kv => "KV strip",
            Kind::Checkpoint => "GDP checkpoint",
        }
    }
}

/// The record sizes of one namespace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Tokens per KV strip: the checkpoint grid.
    pub stride: u32,
    /// State bytes of one KV strip (KV rows and indexer keys of `stride` positions, all KV layers).
    pub strip_bytes: u64,
    /// Bytes of one GDP checkpoint.
    pub checkpoint_bytes: u64,
}

impl Layout {
    /// Bytes of token ids at the head of a KV strip's payload.
    pub fn token_bytes(&self) -> u64 {
        self.stride as u64 * 4
    }

    /// [`strip_start`] for the stride of this layout.
    pub fn strip_start(&self, position: u64) -> u64 {
        strip_start(position, self.stride as u64)
    }

    pub fn payload_bytes(&self, kind: Kind) -> u64 {
        match kind {
            Kind::Kv => self.token_bytes() + self.strip_bytes,
            Kind::Checkpoint => self.checkpoint_bytes,
        }
    }

    /// Header, payload and zero padding to the next block.
    pub fn stored_bytes(&self, kind: Kind) -> u64 {
        align_up(RECORD_HEADER_BYTES as u64 + self.payload_bytes(kind), BLOCK)
    }

    pub fn max_stored_bytes(&self) -> u64 {
        self.stored_bytes(Kind::Kv).max(self.stored_bytes(Kind::Checkpoint))
    }

    /// What the KV strips of a path take from the node at `from` to the one at `to`.
    pub fn strips_bytes(&self, from: u64, to: u64) -> u64 {
        to.saturating_sub(from).div_ceil(self.stride as u64).saturating_mul(self.stored_bytes(Kind::Kv))
    }

    /// What a restore point at `to` takes with the KV strips that lead to it from the node at `from`.
    pub fn path_bytes(&self, from: u64, to: u64) -> u64 {
        self.strips_bytes(from, to).saturating_add(self.stored_bytes(Kind::Checkpoint))
    }
}

/// Where a record lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Loc {
    pub segment: u32,
    pub offset: u64,
    pub stored_bytes: u64,
}

impl Loc {
    pub fn end(&self) -> u64 {
        self.offset + self.stored_bytes
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordError {
    Truncated,
    /// The header's CRC32C does not match: torn, rotted, punched or never written.
    Crc,
    Magic,
    Version(u32),
    Kind(u32),
    /// A field differs from what the index (or the namespace) says this record is.
    Mismatch(&'static str),
    /// The payload does not hash to the header's BLAKE3.
    Payload,
    /// The stored token ids are not the prompt's.
    Tokens,
}

impl std::fmt::Display for RecordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RecordError::Truncated => write!(f, "record is shorter than its header"),
            RecordError::Crc => write!(f, "record header CRC32C mismatch"),
            RecordError::Magic => write!(f, "not a record (bad magic)"),
            RecordError::Version(v) => write!(f, "unsupported record version {v}"),
            RecordError::Kind(k) => write!(f, "unknown record kind {k}"),
            RecordError::Mismatch(field) => write!(f, "record {field} differs from the index"),
            RecordError::Payload => write!(f, "record payload BLAKE3 mismatch"),
            RecordError::Tokens => write!(f, "stored token ids differ from the prompt"),
        }
    }
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn key_at(b: &[u8], at: usize) -> Key {
    Key(b[at..at + 32].try_into().unwrap())
}

/// The first 256 bytes of every record. Self-describing: the manifest is the only source of truth
/// for what exists, and this header is how a read proves it got the record the manifest names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordHeader {
    pub kind: Kind,
    pub segment: u32,
    pub offset: u64,
    pub stored_bytes: u64,
    pub payload_bytes: u64,
    pub seq: u64,
    pub position: u64,
    pub namespace: Key,
    pub key: Key,
    pub parent: Key,
    pub payload_blake3: [u8; 32],
    pub stride: u32,
}

impl RecordHeader {
    /// Writes the header into the first [`RECORD_HEADER_BYTES`] of `out`.
    pub fn encode(&self, out: &mut [u8]) {
        let b = &mut out[..RECORD_HEADER_BYTES];
        b.fill(0);
        b[0..8].copy_from_slice(&RECORD_MAGIC);
        b[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        b[12..16].copy_from_slice(&(RECORD_HEADER_BYTES as u32).to_le_bytes());
        b[16..20].copy_from_slice(&(self.kind as u32).to_le_bytes());
        b[20..24].copy_from_slice(&self.segment.to_le_bytes());
        b[24..32].copy_from_slice(&self.offset.to_le_bytes());
        b[32..40].copy_from_slice(&self.stored_bytes.to_le_bytes());
        b[40..48].copy_from_slice(&self.payload_bytes.to_le_bytes());
        b[48..56].copy_from_slice(&self.seq.to_le_bytes());
        b[56..64].copy_from_slice(&self.position.to_le_bytes());
        b[64..96].copy_from_slice(&self.namespace.0);
        b[96..128].copy_from_slice(&self.key.0);
        b[128..160].copy_from_slice(&self.parent.0);
        b[160..192].copy_from_slice(&self.payload_blake3);
        b[192..196].copy_from_slice(&self.stride.to_le_bytes());
        let crc = crc32c::crc32c(&b[..252]);
        b[252..256].copy_from_slice(&crc.to_le_bytes());
    }

    pub fn decode(b: &[u8]) -> Result<RecordHeader, RecordError> {
        if b.len() < RECORD_HEADER_BYTES {
            return Err(RecordError::Truncated);
        }
        let b = &b[..RECORD_HEADER_BYTES];
        // The CRC first: a torn or punched header fails here whatever its other bytes say.
        if crc32c::crc32c(&b[..252]) != u32_at(b, 252) {
            return Err(RecordError::Crc);
        }
        if b[0..8] != RECORD_MAGIC {
            return Err(RecordError::Magic);
        }
        if u32_at(b, 8) != FORMAT_VERSION {
            return Err(RecordError::Version(u32_at(b, 8)));
        }
        if u32_at(b, 12) != RECORD_HEADER_BYTES as u32 {
            return Err(RecordError::Mismatch("header length"));
        }
        let kind = Kind::from_code(u32_at(b, 16)).ok_or(RecordError::Kind(u32_at(b, 16)))?;
        let mut payload_blake3 = [0u8; 32];
        payload_blake3.copy_from_slice(&b[160..192]);
        Ok(RecordHeader {
            kind,
            segment: u32_at(b, 20),
            offset: u64_at(b, 24),
            stored_bytes: u64_at(b, 32),
            payload_bytes: u64_at(b, 40),
            seq: u64_at(b, 48),
            position: u64_at(b, 56),
            namespace: key_at(b, 64),
            key: key_at(b, 96),
            parent: key_at(b, 128),
            payload_blake3,
            stride: u32_at(b, 192),
        })
    }
}

/// The first 128 bytes of a manifest generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestHeader {
    pub generation: u64,
    pub namespace: Key,
    pub layout: Layout,
    /// The frames that make up the snapshot this generation starts with; a generation with fewer
    /// valid frames is incomplete.
    pub snapshot_frames: u32,
    /// The transaction number of the first frame.
    pub first_txn: u64,
}

impl ManifestHeader {
    /// The transaction number of the first frame that is appended to the snapshot.
    pub fn after_snapshot(&self) -> u64 {
        self.first_txn + self.snapshot_frames as u64
    }

    pub fn encode(&self) -> [u8; MANIFEST_HEADER_BYTES] {
        let mut b = [0u8; MANIFEST_HEADER_BYTES];
        b[0..8].copy_from_slice(&MANIFEST_MAGIC);
        b[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        b[12..16].copy_from_slice(&(MANIFEST_HEADER_BYTES as u32).to_le_bytes());
        b[16..24].copy_from_slice(&self.generation.to_le_bytes());
        b[24..56].copy_from_slice(&self.namespace.0);
        b[56..60].copy_from_slice(&self.layout.stride.to_le_bytes());
        b[60..64].copy_from_slice(&self.snapshot_frames.to_le_bytes());
        b[64..72].copy_from_slice(&self.layout.strip_bytes.to_le_bytes());
        b[72..80].copy_from_slice(&self.layout.checkpoint_bytes.to_le_bytes());
        b[80..88].copy_from_slice(&self.first_txn.to_le_bytes());
        let crc = crc32c::crc32c(&b[..124]);
        b[124..128].copy_from_slice(&crc.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> Result<ManifestHeader, RecordError> {
        if b.len() < MANIFEST_HEADER_BYTES {
            return Err(RecordError::Truncated);
        }
        let b = &b[..MANIFEST_HEADER_BYTES];
        if crc32c::crc32c(&b[..124]) != u32_at(b, 124) {
            return Err(RecordError::Crc);
        }
        if b[0..8] != MANIFEST_MAGIC {
            return Err(RecordError::Magic);
        }
        if u32_at(b, 8) != FORMAT_VERSION {
            return Err(RecordError::Version(u32_at(b, 8)));
        }
        if u32_at(b, 12) != MANIFEST_HEADER_BYTES as u32 {
            return Err(RecordError::Mismatch("header length"));
        }
        Ok(ManifestHeader {
            generation: u64_at(b, 16),
            namespace: key_at(b, 24),
            layout: Layout { stride: u32_at(b, 56), strip_bytes: u64_at(b, 64), checkpoint_bytes: u64_at(b, 72) },
            snapshot_frames: u32_at(b, 60),
            first_txn: u64_at(b, 80),
        })
    }
}

/// One operation of a manifest transaction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    /// A record exists.
    Put { kind: Kind, key: Key, parent: Key, position: u64, seq: u64, loc: Loc, payload_bytes: u64, tick: u64 },
    /// A record no longer exists; its bytes at `loc` may be punched once this is durable.
    Del { kind: Kind, key: Key, loc: Loc },
    /// A GDP checkpoint was used at logical time `tick` (LRU order; losing one is harmless).
    Touch { key: Key, tick: u64 },
}

const OP_PUT: u8 = 1;
const OP_DEL: u8 = 2;
const OP_TOUCH: u8 = 3;
pub(crate) const PUT_BYTES: usize = 120;
pub(crate) const DEL_BYTES: usize = 56;
pub(crate) const TOUCH_BYTES: usize = 48;

impl Op {
    pub fn encoded_len(&self) -> usize {
        match self {
            Op::Put { .. } => PUT_BYTES,
            Op::Del { .. } => DEL_BYTES,
            Op::Touch { .. } => TOUCH_BYTES,
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Op::Put { kind, key, parent, position, seq, loc, payload_bytes, tick } => {
                out.extend_from_slice(&[OP_PUT, *kind as u8, 0, 0]);
                out.extend_from_slice(&loc.segment.to_le_bytes());
                out.extend_from_slice(&key.0);
                out.extend_from_slice(&parent.0);
                for v in [*position, *seq, loc.offset, loc.stored_bytes, *payload_bytes, *tick] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Op::Del { kind, key, loc } => {
                out.extend_from_slice(&[OP_DEL, *kind as u8, 0, 0]);
                out.extend_from_slice(&loc.segment.to_le_bytes());
                out.extend_from_slice(&key.0);
                out.extend_from_slice(&loc.offset.to_le_bytes());
                out.extend_from_slice(&loc.stored_bytes.to_le_bytes());
            }
            Op::Touch { key, tick } => {
                out.extend_from_slice(&[OP_TOUCH, 0, 0, 0, 0, 0, 0, 0]);
                out.extend_from_slice(&key.0);
                out.extend_from_slice(&tick.to_le_bytes());
            }
        }
    }

    /// Decodes one operation from the head of `b`; `None` if it is not one.
    fn decode(b: &[u8]) -> Option<(Op, usize)> {
        let kind = |c: u8| Kind::from_code(c as u32);
        match *b.first()? {
            OP_PUT if b.len() >= PUT_BYTES => {
                let loc = Loc { segment: u32_at(b, 4), offset: u64_at(b, 88), stored_bytes: u64_at(b, 96) };
                let op = Op::Put {
                    kind: kind(b[1])?,
                    key: key_at(b, 8),
                    parent: key_at(b, 40),
                    position: u64_at(b, 72),
                    seq: u64_at(b, 80),
                    loc,
                    payload_bytes: u64_at(b, 104),
                    tick: u64_at(b, 112),
                };
                Some((op, PUT_BYTES))
            }
            OP_DEL if b.len() >= DEL_BYTES => {
                let loc = Loc { segment: u32_at(b, 4), offset: u64_at(b, 40), stored_bytes: u64_at(b, 48) };
                Some((Op::Del { kind: kind(b[1])?, key: key_at(b, 8), loc }, DEL_BYTES))
            }
            OP_TOUCH if b.len() >= TOUCH_BYTES => Some((Op::Touch { key: key_at(b, 8), tick: u64_at(b, 40) }, TOUCH_BYTES)),
            _ => None,
        }
    }
}

/// One manifest transaction: valid as a whole or not at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Consecutive within a generation, continued across generations.
    pub txn: u64,
    /// The next free record sequence number after this transaction.
    pub next_seq: u64,
    /// The next free log segment id after this transaction.
    pub next_segment: u32,
    pub ops: Vec<Op>,
}

impl Frame {
    pub fn encoded_len(&self) -> usize {
        FRAME_HEADER_BYTES + self.ops.iter().map(Op::encoded_len).sum::<usize>() + FRAME_TRAILER_BYTES
    }

    /// Appends the frame to `out`: header, operations, CRC32C over both, four zero bytes.
    pub fn encode(&self, out: &mut Vec<u8>) {
        let start = out.len();
        let body: usize = self.ops.iter().map(Op::encoded_len).sum();
        assert!(body <= MAX_FRAME_BODY, "a manifest frame of {body} bytes exceeds the format's limit");
        out.extend_from_slice(&FRAME_MAGIC.to_le_bytes());
        out.extend_from_slice(&(body as u32).to_le_bytes());
        out.extend_from_slice(&(self.ops.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.next_segment.to_le_bytes());
        out.extend_from_slice(&self.txn.to_le_bytes());
        out.extend_from_slice(&self.next_seq.to_le_bytes());
        for op in &self.ops {
            op.encode(out);
        }
        let crc = crc32c::crc32c(&out[start..]);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
    }

    /// Decodes the frame at the head of `b`: the frame and the bytes it occupies, or `None` if
    /// what is there is not a whole valid frame (a torn tail, noise, or the end of the file).
    pub fn decode(b: &[u8]) -> Option<(Frame, usize)> {
        if b.len() < FRAME_HEADER_BYTES + FRAME_TRAILER_BYTES || u32_at(b, 0) != FRAME_MAGIC {
            return None;
        }
        let body = u32_at(b, 4) as usize;
        if body > MAX_FRAME_BODY || b.len() < FRAME_HEADER_BYTES + body + FRAME_TRAILER_BYTES {
            return None;
        }
        let end = FRAME_HEADER_BYTES + body;
        if crc32c::crc32c(&b[..end]) != u32_at(b, end) {
            return None;
        }
        let count = u32_at(b, 8) as usize;
        let mut ops = Vec::with_capacity(count.min(body / TOUCH_BYTES + 1));
        let mut at = FRAME_HEADER_BYTES;
        while at < end {
            let (op, n) = Op::decode(&b[at..end])?;
            ops.push(op);
            at += n;
        }
        if ops.len() != count {
            return None;
        }
        Some((Frame { txn: u64_at(b, 16), next_seq: u64_at(b, 24), next_segment: u32_at(b, 12), ops }, end + FRAME_TRAILER_BYTES))
    }
}

/// `seg-<id>.log`
pub fn segment_file_name(id: u32) -> String {
    format!("seg-{id:08}.log")
}

pub fn parse_segment_file_name(name: &str) -> Option<u32> {
    let digits = name.strip_prefix("seg-")?.strip_suffix(".log")?;
    (digits.len() >= 8 && digits.bytes().all(|b| b.is_ascii_digit())).then(|| digits.parse().ok())?
}

/// `MANIFEST-<generation>`
pub fn manifest_file_name(generation: u64) -> String {
    format!("MANIFEST-{generation:08}")
}

pub fn parse_manifest_file_name(name: &str) -> Option<u64> {
    let digits = name.strip_prefix("MANIFEST-")?;
    (digits.len() >= 8 && digits.bytes().all(|b| b.is_ascii_digit())).then(|| digits.parse().ok())?
}

pub const MARKER_FILE: &str = "SPARKPLUG-SSD-PREFIX-CACHE";
pub const LOCK_FILE: &str = "LOCK";
pub const TMP_SUFFIX: &str = ".tmp";

#[cfg(test)]
mod tests {
    use super::*;

    fn header() -> RecordHeader {
        RecordHeader {
            kind: Kind::Checkpoint,
            segment: 7,
            offset: 12 * BLOCK,
            stored_bytes: 28_413_952,
            payload_bytes: 28_409_856,
            seq: 99,
            position: 5_632,
            namespace: Key([1; 32]),
            key: Key([2; 32]),
            parent: Key([3; 32]),
            payload_blake3: [4; 32],
            stride: 64,
        }
    }

    #[test]
    fn a_record_header_round_trips_and_is_256_bytes_with_its_crc_last() {
        let mut b = vec![0xEEu8; 300];
        header().encode(&mut b);
        assert_eq!(&b[..8], b"SPKREC\r\n");
        assert_eq!(u32_at(&b, 252), crc32c::crc32c(&b[..252]));
        assert_eq!(b[256], 0xEE, "encode writes the header only");
        assert!(b[196..252].iter().all(|&x| x == 0), "reserved bytes are zero");
        assert_eq!(RecordHeader::decode(&b).unwrap(), header());
    }

    #[test]
    fn every_single_bit_flip_in_a_record_header_is_rejected() {
        let mut b = vec![0u8; RECORD_HEADER_BYTES];
        header().encode(&mut b);
        for bit in 0..RECORD_HEADER_BYTES * 8 {
            let mut c = b.clone();
            c[bit / 8] ^= 1 << (bit % 8);
            assert_eq!(RecordHeader::decode(&c), Err(RecordError::Crc), "bit {bit}");
        }
        assert_eq!(RecordHeader::decode(&b[..255]), Err(RecordError::Truncated));
        assert_eq!(RecordHeader::decode(&[0u8; 256]), Err(RecordError::Crc), "a punched hole is not a record");
    }

    #[test]
    fn a_record_header_with_a_valid_crc_but_foreign_fields_is_still_rejected() {
        let fix = |b: &mut Vec<u8>| {
            let crc = crc32c::crc32c(&b[..252]);
            b[252..256].copy_from_slice(&crc.to_le_bytes());
        };
        let mut b = vec![0u8; RECORD_HEADER_BYTES];
        header().encode(&mut b);
        let mut c = b.clone();
        c[0] = b'X';
        fix(&mut c);
        assert_eq!(RecordHeader::decode(&c), Err(RecordError::Magic));
        let mut c = b.clone();
        c[8] = 1;
        fix(&mut c);
        assert_eq!(RecordHeader::decode(&c), Err(RecordError::Version(1)), "the format before this one");
        let mut c = b.clone();
        c[16] = 9;
        fix(&mut c);
        assert_eq!(RecordHeader::decode(&c), Err(RecordError::Kind(9)));
    }

    #[test]
    fn a_manifest_header_round_trips_and_rejects_damage() {
        let h = ManifestHeader {
            generation: 12,
            namespace: Key([9; 32]),
            layout: Layout { stride: 64, strip_bytes: 380_160, checkpoint_bytes: 28_409_856 },
            snapshot_frames: 3,
            first_txn: 77,
        };
        let b = h.encode();
        assert_eq!(&b[..8], b"SPKMAN\r\n");
        assert_eq!(ManifestHeader::decode(&b).unwrap(), h);
        for byte in 0..MANIFEST_HEADER_BYTES {
            let mut c = b;
            c[byte] ^= 0x40;
            assert_eq!(ManifestHeader::decode(&c), Err(RecordError::Crc), "byte {byte}");
        }
    }

    fn ops() -> Vec<Op> {
        let loc = Loc { segment: 3, offset: 8 * BLOCK, stored_bytes: 2 * BLOCK };
        vec![
            Op::Put { kind: Kind::Kv, key: Key([5; 32]), parent: Key([6; 32]), position: 128, seq: 41, loc, payload_bytes: 5_000, tick: 0 },
            Op::Put { kind: Kind::Checkpoint, key: Key([5; 32]), parent: Key([6; 32]), position: 128, seq: 42, loc, payload_bytes: 6_000, tick: 17 },
            Op::Del { kind: Kind::Kv, key: Key([7; 32]), loc },
            Op::Touch { key: Key([8; 32]), tick: 18 },
        ]
    }

    #[test]
    fn frames_round_trip_back_to_back() {
        let a = Frame { txn: 1, next_seq: 43, next_segment: 4, ops: ops() };
        let b = Frame { txn: 2, next_seq: 43, next_segment: 4, ops: vec![] };
        let mut buf = vec![];
        a.encode(&mut buf);
        assert_eq!(buf.len(), a.encoded_len());
        assert_eq!(buf.len() % 8, 0);
        b.encode(&mut buf);
        let (got_a, n) = Frame::decode(&buf).unwrap();
        assert_eq!((got_a, n), (a.clone(), a.encoded_len()));
        let (got_b, m) = Frame::decode(&buf[n..]).unwrap();
        assert_eq!((got_b, n + m), (b, buf.len()));
        assert_eq!(Frame::decode(&buf[n + m..]), None, "the end of the file is not a frame");
    }

    #[test]
    fn a_torn_or_damaged_frame_is_not_a_frame() {
        let f = Frame { txn: 9, next_seq: 100, next_segment: 2, ops: ops() };
        let mut buf = vec![];
        f.encode(&mut buf);
        // Every proper prefix: a write that stopped anywhere.
        for len in 0..buf.len() {
            assert_eq!(Frame::decode(&buf[..len]), None, "prefix of {len} bytes");
        }
        // Every byte damaged in turn (the four trailing pad bytes are outside the CRC).
        for byte in 0..buf.len() - 4 {
            let mut c = buf.clone();
            c[byte] ^= 0x01;
            assert_eq!(Frame::decode(&c), None, "byte {byte}");
        }
        // A length that points past any sane frame.
        let mut c = buf.clone();
        c[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(Frame::decode(&c), None);
    }

    #[test]
    fn a_frame_whose_operation_count_disagrees_with_its_body_is_rejected() {
        let f = Frame { txn: 1, next_seq: 1, next_segment: 1, ops: ops() };
        let mut buf = vec![];
        f.encode(&mut buf);
        let end = buf.len() - FRAME_TRAILER_BYTES;
        buf[8..12].copy_from_slice(&3u32.to_le_bytes());
        let crc = crc32c::crc32c(&buf[..end]);
        buf[end..end + 4].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(Frame::decode(&buf), None);
    }

    #[test]
    fn file_names_parse_back_and_nothing_else_does() {
        assert_eq!(segment_file_name(42), "seg-00000042.log");
        assert_eq!(parse_segment_file_name("seg-00000042.log"), Some(42));
        assert_eq!(manifest_file_name(7), "MANIFEST-00000007");
        assert_eq!(parse_manifest_file_name("MANIFEST-00000007"), Some(7));
        for bad in ["seg-42.log", "seg-0000004x.log", "seg-00000042.log.tmp", "MANIFEST-00000007.tmp", "MANIFEST-7", "LOCK", "notes.txt"] {
            assert_eq!(parse_segment_file_name(bad), None, "{bad}");
            assert_eq!(parse_manifest_file_name(bad), None, "{bad}");
        }
    }

    #[test]
    fn a_strip_starts_at_the_last_grid_position_before_its_end() {
        for (position, start) in [(1, 0), (63, 0), (64, 0), (65, 64), (127, 64), (128, 64), (129, 128)] {
            assert_eq!(strip_start(position, 64), start, "{position}");
        }
    }

    #[test]
    fn stored_sizes_are_whole_blocks() {
        let l = Layout { stride: 64, strip_bytes: 380_160, checkpoint_bytes: 28_409_856 };
        assert_eq!(l.stored_bytes(Kind::Kv), 93 * BLOCK);
        assert_eq!(l.stored_bytes(Kind::Checkpoint), 6_937 * BLOCK);
        let tiny = Layout { stride: 64, strip_bytes: 0, checkpoint_bytes: 0 };
        assert_eq!(tiny.stored_bytes(Kind::Checkpoint), BLOCK);
    }
}
