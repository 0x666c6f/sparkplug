//! The bytes of the TCP transport: one hello in each direction when a connection opens, then
//! frames of a fixed 32-byte header followed by a payload of FP32 values.
//!
//! Header and hello fields are little-endian. The payload is the sender's values as they lie in
//! memory, so neither side converts or stages them; the hello carries the byte order, and two
//! machines that differ in it do not connect.
//!
//! ```text
//! frame header (32 B)                       hello (64 B)
//!  0..4   "SPTP"                             0..4   "SPTP"
//!  4..6   format version                     4..6   format version
//!  6..8   kind: 1 data, 2 abort, 3 bye       6..8   kind: 16 hello (dialer), 17 welcome (acceptor)
//!  8..12  channel                            8..12  rank of the sender
//! 12..16  values in the payload             12..16  world
//! 16..24  sequence number (the flag)        16..20  mailboxes per peer and direction
//! 24..32  zero                              20..24  values per mailbox
//!                                           24      payload byte order: 1 little, 2 big
//!                                           25..32  zero
//!                                           32..64  digest chosen by the caller
//! ```

/// The first four bytes of every hello and every frame.
pub const MAGIC: [u8; 4] = *b"SPTP";
/// Version of the format. A peer with another one does not connect.
pub const VERSION: u16 = 1;
/// Bytes of a frame header.
pub const HEADER_BYTES: usize = 32;
/// Bytes of a hello.
pub const HELLO_BYTES: usize = 64;

const HELLO: u16 = 16;
const WELCOME: u16 = 17;

/// What a frame carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `len` values for mailbox `channel`, published under flag value `seq`.
    Data,
    /// The sender raised the abort flag.
    Abort,
    /// The sender sends nothing more on this connection.
    Bye,
}

impl Kind {
    const fn code(self) -> u16 {
        match self {
            Kind::Data => 1,
            Kind::Abort => 2,
            Kind::Bye => 3,
        }
    }

    const fn from_code(code: u16) -> Option<Kind> {
        match code {
            1 => Some(Kind::Data),
            2 => Some(Kind::Abort),
            3 => Some(Kind::Bye),
            _ => None,
        }
    }
}

/// A frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub kind: Kind,
    pub channel: u32,
    /// Values in the payload that follows; 0 for anything but data.
    pub len: u32,
    pub seq: u64,
}

impl Header {
    /// A frame without a payload.
    pub const fn control(kind: Kind) -> Header {
        Header { kind, channel: 0, len: 0, seq: 0 }
    }

    pub fn encode(&self) -> [u8; HEADER_BYTES] {
        let mut b = [0u8; HEADER_BYTES];
        b[0..4].copy_from_slice(&MAGIC);
        b[4..6].copy_from_slice(&VERSION.to_le_bytes());
        b[6..8].copy_from_slice(&self.kind.code().to_le_bytes());
        b[8..12].copy_from_slice(&self.channel.to_le_bytes());
        b[12..16].copy_from_slice(&self.len.to_le_bytes());
        b[16..24].copy_from_slice(&self.seq.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8; HEADER_BYTES]) -> Result<Header, String> {
        check_prefix(b)?;
        let kind = Kind::from_code(u16_at(b, 6)).ok_or_else(|| format!("unknown frame kind {}", u16_at(b, 6)))?;
        if b[24..32].iter().any(|&x| x != 0) {
            return Err("the reserved bytes of a frame header are not zero".into());
        }
        let header = Header { kind, channel: u32_at(b, 8), len: u32_at(b, 12), seq: u64::from_le_bytes(b[16..24].try_into().expect("8 bytes")) };
        if kind != Kind::Data && (header.channel, header.len, header.seq) != (0, 0, 0) {
            return Err(format!("a {kind:?} frame with channel {}, {} values and sequence {}", header.channel, header.len, header.seq));
        }
        Ok(header)
    }
}

/// The byte order of this machine's FP32 values, as the hello carries it.
pub const fn native_order() -> u8 {
    if cfg!(target_endian = "little") {
        1
    } else {
        2
    }
}

/// What each side of a new connection says about itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hello {
    /// `false` from the side that dialed, `true` in the acceptor's answer.
    pub welcome: bool,
    pub rank: u32,
    pub world: u32,
    pub channels: u32,
    pub capacity: u32,
    /// [`native_order`] of the sender.
    pub order: u8,
    pub digest: [u8; 32],
}

impl Hello {
    pub fn encode(&self) -> [u8; HELLO_BYTES] {
        let mut b = [0u8; HELLO_BYTES];
        b[0..4].copy_from_slice(&MAGIC);
        b[4..6].copy_from_slice(&VERSION.to_le_bytes());
        b[6..8].copy_from_slice(&(if self.welcome { WELCOME } else { HELLO }).to_le_bytes());
        b[8..12].copy_from_slice(&self.rank.to_le_bytes());
        b[12..16].copy_from_slice(&self.world.to_le_bytes());
        b[16..20].copy_from_slice(&self.channels.to_le_bytes());
        b[20..24].copy_from_slice(&self.capacity.to_le_bytes());
        b[24] = self.order;
        b[32..64].copy_from_slice(&self.digest);
        b
    }

    /// Fails on bytes that are not a hello of this format at all; a hello whose fields differ
    /// from the receiver's decodes, and the receiver decides.
    pub fn decode(b: &[u8; HELLO_BYTES]) -> Result<Hello, String> {
        check_prefix(b)?;
        let welcome = match u16_at(b, 6) {
            HELLO => false,
            WELCOME => true,
            other => return Err(format!("kind {other} where a hello was expected")),
        };
        if b[25..32].iter().any(|&x| x != 0) {
            return Err("the reserved bytes of a hello are not zero".into());
        }
        Ok(Hello {
            welcome,
            rank: u32_at(b, 8),
            world: u32_at(b, 12),
            channels: u32_at(b, 16),
            capacity: u32_at(b, 20),
            order: b[24],
            digest: b[32..64].try_into().expect("32 bytes"),
        })
    }

    /// The first field in which `theirs` differs from this side's expectations, as a sentence.
    pub fn mismatch(&self, theirs: &Hello) -> Option<String> {
        let fields: [(&str, u64, u64); 4] = [
            ("world", self.world.into(), theirs.world.into()),
            ("mailboxes per peer", self.channels.into(), theirs.channels.into()),
            ("values per mailbox", self.capacity.into(), theirs.capacity.into()),
            ("payload byte order", self.order.into(), theirs.order.into()),
        ];
        if let Some((what, ours, other)) = fields.into_iter().find(|f| f.1 != f.2) {
            return Some(format!("{what} differs: {ours} here, {other} there"));
        }
        (self.digest != theirs.digest).then(|| format!("the digest differs: {} here, {} there", hex(&self.digest[..8]), hex(&theirs.digest[..8])))
    }
}

/// Whether the first bytes of a hello or a frame, as many as have arrived, can become one of this
/// format: magic and version stand in the same place in every version.
pub(crate) fn check_start(b: &[u8]) -> Result<(), String> {
    if b.len() < 6 {
        return Ok(());
    }
    check_prefix(b)
}

fn check_prefix(b: &[u8]) -> Result<(), String> {
    if b[0..4] != MAGIC {
        return Err(format!("bad magic {:02x?}: the peer does not speak this format, or the stream lost its framing", &b[0..4]));
    }
    match u16_at(b, 4) {
        VERSION => Ok(()),
        other => Err(format!("format version {other}, this side speaks {VERSION}")),
    }
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A 32-byte digest of `parts`, for callers without a hash of their own (the benchmark uses it
/// for its plan): four 64-bit FNV-1a lanes with different offsets. It detects mismatched
/// configurations; it is not a cryptographic hash.
pub fn digest_of(parts: &[&[u8]]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (lane, chunk) in out.chunks_exact_mut(8).enumerate() {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (lane as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for part in parts {
            for &byte in part.iter().chain((part.len() as u64).to_le_bytes().iter()) {
                h ^= u64::from(byte);
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        chunk.copy_from_slice(&h.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_survives_the_wire_and_its_layout_is_fixed() {
        let h = Header { kind: Kind::Data, channel: 221, len: 9_216, seq: 7 * 128 + 110 + 1 };
        let bytes = h.encode();
        assert_eq!(&bytes[0..4], b"SPTP");
        assert_eq!(bytes[6], 1);
        assert_eq!(u32_at(&bytes, 8), 221);
        assert_eq!(u32_at(&bytes, 12), 9_216);
        assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), 1007);
        assert_eq!(Header::decode(&bytes), Ok(h));
        for kind in [Kind::Abort, Kind::Bye] {
            assert_eq!(Header::decode(&Header::control(kind).encode()), Ok(Header::control(kind)));
        }
    }

    #[test]
    fn a_header_that_is_not_one_is_refused() {
        let good = Header { kind: Kind::Data, channel: 1, len: 2, seq: 3 }.encode();
        let mut bad = good;
        bad[0] = b'X';
        assert!(Header::decode(&bad).unwrap_err().contains("magic"));
        let mut bad = good;
        bad[4] = 2;
        assert!(Header::decode(&bad).unwrap_err().contains("version 2"));
        let mut bad = good;
        bad[6] = 9;
        assert!(Header::decode(&bad).unwrap_err().contains("kind 9"));
        let mut bad = good;
        bad[31] = 1;
        assert!(Header::decode(&bad).unwrap_err().contains("reserved"));
        let mut bad = Header::control(Kind::Bye).encode();
        bad[16] = 1;
        assert!(Header::decode(&bad).unwrap_err().contains("Bye"));
    }

    #[test]
    fn a_hello_survives_the_wire_and_names_the_first_difference() {
        let ours = Hello { welcome: false, rank: 1, world: 2, channels: 222, capacity: 9_216, order: native_order(), digest: digest_of(&[b"plan"]) };
        assert_eq!(Hello::decode(&ours.encode()), Ok(ours));
        let welcome = Hello { welcome: true, rank: 0, ..ours };
        assert_eq!(Hello::decode(&welcome.encode()), Ok(welcome));
        assert_eq!(ours.mismatch(&welcome), None, "rank and direction are not compared");
        assert_eq!(ours.mismatch(&Hello { capacity: 4, ..ours }).unwrap(), "values per mailbox differs: 9216 here, 4 there");
        assert_eq!(ours.mismatch(&Hello { order: 2, ..ours }).unwrap(), "payload byte order differs: 1 here, 2 there");
        assert!(ours.mismatch(&Hello { digest: digest_of(&[b"other plan"]), ..ours }).unwrap().starts_with("the digest differs"));
        assert!(Hello::decode(&Header::control(Kind::Bye).encode().repeat(2).try_into().unwrap()).unwrap_err().contains("kind 3"));
    }

    /// Whatever a later version puts there, a peer of this one must not read past it.
    #[test]
    fn a_hello_that_uses_a_reserved_byte_is_refused() {
        let hello = Hello { welcome: true, rank: 0, world: 2, channels: 1, capacity: 1, order: native_order(), digest: [0xff; 32] };
        for at in 25..32 {
            let mut bytes = hello.encode();
            bytes[at] = 1;
            assert!(Hello::decode(&bytes).unwrap_err().contains("reserved"), "byte {at}");
        }
    }

    /// Every single-byte change of a hello or a header is refused or shows in a field: nothing in
    /// these bytes is ignored.
    #[test]
    fn no_byte_of_the_format_is_ignored() {
        let hello = Hello { welcome: false, rank: 1, world: 2, channels: 222, capacity: 9_216, order: native_order(), digest: digest_of(&[b"plan"]) };
        let header = Header { kind: Kind::Data, channel: 221, len: 9_216, seq: 7 };
        for bit in 0..8 {
            for at in 0..HELLO_BYTES {
                let mut bytes = hello.encode();
                bytes[at] ^= 1 << bit;
                let read = Hello::decode(&bytes);
                assert_ne!(read, Ok(hello), "bit {bit} of byte {at} of a hello");
                assert!(read.is_err() || read.unwrap().encode() == bytes, "bit {bit} of byte {at} of a hello");
            }
            for at in 0..HEADER_BYTES {
                let mut bytes = header.encode();
                bytes[at] ^= 1 << bit;
                let read = Header::decode(&bytes);
                assert_ne!(read, Ok(header), "bit {bit} of byte {at} of a header");
                assert!(read.is_err() || read.unwrap().encode() == bytes, "bit {bit} of byte {at} of a header");
            }
        }
    }

    #[test]
    fn the_start_of_a_stream_is_judged_as_soon_as_its_version_is_there() {
        let hello = Hello { welcome: false, rank: 1, world: 2, channels: 1, capacity: 1, order: native_order(), digest: [0; 32] }.encode();
        assert!((0..=HELLO_BYTES).all(|have| check_start(&hello[..have]).is_ok()));
        let mut later = hello;
        later[4] = 2;
        assert_eq!(check_start(&later[..5]), Ok(()), "half a version");
        assert!(check_start(&later[..6]).unwrap_err().contains("version 2, this side speaks 1"));
        assert!(check_start(b"GET / HTTP/1.1").unwrap_err().contains("magic"));
    }

    #[test]
    fn digests_separate_their_parts() {
        assert_eq!(digest_of(&[b"ab", b"c"]), digest_of(&[b"ab", b"c"]));
        assert_ne!(digest_of(&[b"ab", b"c"]), digest_of(&[b"a", b"bc"]));
        assert_ne!(digest_of(&[]), [0u8; 32]);
        let d = digest_of(&[b"x"]);
        assert!(d.chunks_exact(8).collect::<std::collections::HashSet<_>>().len() == 4, "the lanes differ");
    }
}
