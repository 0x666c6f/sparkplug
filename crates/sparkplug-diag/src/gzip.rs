//! gzip (RFC 1952) whose data is stored, not compressed (RFC 1951 §3.2.4). Every `gunzip` opens it, and
//! writing it takes no compressor: this may run while the process around it is going down.
//!
//! There is one way to write a given text: a fixed header, blocks that are all full but the last, the
//! trailer, the end. The reader takes nothing else, so that a change shows in the few bytes too which the
//! checksum of gzip does not cover.
use std::io::{self, Read, Write};

use crate::ReadError;

/// Deflate; no name, no time and no system that it comes from.
const HEADER: [u8; 10] = [0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255];
/// The most a stored block holds: its length has 16 bits.
const BLOCK: usize = 65_535;

/// Table `n` takes a byte that has `n` more bytes behind it.
static TABLES: [[u32; 256]; 8] = tables();

const fn tables() -> [[u32; 256]; 8] {
    let mut t = [[0; 256]; 8];
    let mut i = 0;
    while i < 256 * 8 {
        let (n, byte) = (i / 256, i % 256);
        let (mut c, bits) = if n == 0 { (byte as u32, 8) } else { (t[n - 1][byte], 0) };
        let mut bit = 0;
        while bit < bits {
            c = if c & 1 == 1 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            bit += 1;
        }
        t[n][byte] = if n == 0 { c } else { t[0][(c & 0xff) as usize] ^ (c >> 8) };
        i += 1;
    }
    t
}

/// The CRC-32 of gzip, zip and PNG. The artifact format has another one, CRC32C.
#[derive(Clone, Copy)]
struct Crc32(u32);

impl Crc32 {
    const fn new() -> Crc32 {
        Crc32(!0)
    }
    fn update(&mut self, data: &[u8]) {
        let mut c = self.0;
        let mut eights = data.chunks_exact(8);
        for b in &mut eights {
            let near = (c ^ u32::from_le_bytes([b[0], b[1], b[2], b[3]])).to_le_bytes();
            c = 0;
            for (i, byte) in near.iter().chain(&b[4..]).enumerate() {
                c ^= TABLES[7 - i][*byte as usize];
            }
        }
        for byte in eights.remainder() {
            c = TABLES[0][(c as u8 ^ byte) as usize] ^ (c >> 8);
        }
        self.0 = c;
    }
    fn value(self) -> u32 {
        !self.0
    }
}

pub(crate) fn crc32(data: &[u8]) -> u32 {
    let mut c = Crc32::new();
    c.update(data);
    c.value()
}

pub(crate) struct Writer<W: Write> {
    out: W,
    block: Vec<u8>,
    crc: Crc32,
    bytes: u32,
}

impl<W: Write> Writer<W> {
    pub fn new(mut out: W) -> io::Result<Writer<W>> {
        out.write_all(&HEADER)?;
        Ok(Writer { out, block: Vec::with_capacity(BLOCK), crc: Crc32::new(), bytes: 0 })
    }

    fn put_block(&mut self, last: bool) -> io::Result<()> {
        let [low, high] = (self.block.len() as u16).to_le_bytes();
        self.out.write_all(&[last as u8, low, high, !low, !high])?;
        self.out.write_all(&self.block)?;
        self.block.clear();
        Ok(())
    }

    /// Writes what is left and the trailer. Without it the file is one that was cut off.
    pub fn finish(mut self) -> io::Result<()> {
        self.put_block(true)?;
        self.out.write_all(&self.crc.value().to_le_bytes())?;
        self.out.write_all(&self.bytes.to_le_bytes())?;
        self.out.flush()
    }
}

impl<W: Write> Write for Writer<W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        // A full block waits until there is more, because the last one says so.
        if self.block.len() == BLOCK && !data.is_empty() {
            self.put_block(false)?;
        }
        let n = data.len().min(BLOCK - self.block.len());
        self.block.extend_from_slice(&data[..n]);
        self.crc.update(&data[..n]);
        self.bytes = self.bytes.wrapping_add(n as u32);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Reads what [`Writer`] writes, and holds no more of it than the caller asks for.
pub(crate) struct Reader<R: Read> {
    input: R,
    /// Bytes left in the block.
    left: usize,
    last: bool,
    crc: Crc32,
    bytes: u32,
}

/// `read_exact`, where the end of the file is damage and not an error of the machine.
fn exact(input: &mut impl Read, out: &mut [u8]) -> Result<(), ReadError> {
    input.read_exact(out).map_err(|e| match e.kind() {
        io::ErrorKind::UnexpectedEof => ReadError::Damaged("it ends too early".into()),
        _ => ReadError::Io(e),
    })
}

impl<R: Read> Reader<R> {
    pub fn new(mut input: R) -> Result<Reader<R>, ReadError> {
        let mut h = [0; HEADER.len()];
        exact(&mut input, &mut h)?;
        if h[..2] != HEADER[..2] {
            return Err(ReadError::NotABundle("it is no gzip file; some browsers unpack what they download".into()));
        }
        if h != HEADER {
            return Err(ReadError::NotABundle("another program made this gzip file, or it is damaged".into()));
        }
        Ok(Reader { input, left: 0, last: false, crc: Crc32::new(), bytes: 0 })
    }

    fn next_block(&mut self) -> Result<(), ReadError> {
        let mut h = [0; 5];
        exact(&mut self.input, &mut h)?;
        let n = u16::from_le_bytes([h[1], h[2]]);
        let (last, empty) = (h[0] == 1, self.bytes == 0);
        let whole = if last { n > 0 || empty } else { n as usize == BLOCK };
        if h[0] > 1 || n != !u16::from_le_bytes([h[3], h[4]]) || !whole {
            return Err(ReadError::Damaged("a block of it has a wrong header".into()));
        }
        (self.left, self.last) = (n as usize, last);
        Ok(())
    }

    /// Fills `out`.
    pub fn fill(&mut self, mut out: &mut [u8]) -> Result<(), ReadError> {
        while !out.is_empty() {
            if self.left == 0 {
                if self.last {
                    return Err(ReadError::Damaged("the archive in it ends too early".into()));
                }
                self.next_block()?;
            }
            let (now, rest) = out.split_at_mut(self.left.min(out.len()));
            exact(&mut self.input, now)?;
            self.crc.update(now);
            self.bytes = self.bytes.wrapping_add(now.len() as u32);
            self.left -= now.len();
            out = rest;
        }
        Ok(())
    }

    /// To be called when everything that was expected has been read: that it is all there is, and that the
    /// sums are right.
    pub fn end(mut self) -> Result<(), ReadError> {
        // Of nothing at all there is still the one block.
        if self.left == 0 && !self.last {
            self.next_block()?;
        }
        if self.left > 0 || !self.last {
            return Err(ReadError::Damaged("it goes on after its end".into()));
        }
        let mut t = [0; 8];
        exact(&mut self.input, &mut t)?;
        let sums = [self.crc.value().to_le_bytes(), self.bytes.to_le_bytes()].concat();
        if t[..] != sums[..] {
            return Err(ReadError::Damaged("its checksum is wrong".into()));
        }
        // Not `read`, which a signal may interrupt here as well.
        match self.input.read_exact(&mut [0]) {
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(()),
            Err(e) => Err(ReadError::Io(e)),
            Ok(()) => Err(ReadError::Damaged("it goes on after its end".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_checksum_is_that_of_gzip() {
        // The check values of the catalogue of CRCs: CRC-32/ISO-HDLC, and what CRC32C would give.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_ne!(crc32(b"123456789"), 0xE306_9283);
        assert_eq!(crc32(b""), 0);
        // Any length and any place to cut: the eight tables agree with the one.
        let data: Vec<u8> = (0..1000u32).map(|i| ((i * i) >> 3) as u8).collect();
        for n in [1, 7, 8, 9, 15, 16, 17, 999] {
            let slow = !data[..n].iter().fold(!0u32, |c, b| TABLES[0][(c as u8 ^ b) as usize] ^ (c >> 8));
            assert_eq!(crc32(&data[..n]), slow, "{n}");
            let mut c = Crc32::new();
            c.update(&data[..n / 3]);
            c.update(&data[n / 3..n]);
            assert_eq!(c.value(), slow, "{n}");
        }
    }

    fn packed(data: &[u8]) -> Vec<u8> {
        let mut out = vec![];
        let mut w = Writer::new(&mut out).unwrap();
        w.write_all(data).unwrap();
        w.finish().unwrap();
        out
    }

    #[test]
    fn what_is_written_is_read_whatever_its_length() {
        for n in [0, 1, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK, 3 * BLOCK + 7] {
            let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
            let gz = packed(&data);
            let blocks = n.div_ceil(BLOCK).max(1);
            assert_eq!(gz.len(), n + 10 + 5 * blocks + 8, "{n}");
            let mut r = Reader::new(&gz[..]).unwrap();
            let mut back = vec![0; n];
            // In two pieces, across the border of a block.
            let (a, b) = back.split_at_mut(n / 2);
            r.fill(a).unwrap();
            r.fill(b).unwrap();
            r.end().unwrap();
            assert!(back == data, "{n}");
        }
    }

    /// Each bit of the checksum and of the length behind it counts, and so does each byte that is missing.
    #[test]
    fn a_wrong_sum_at_the_end_is_seen() {
        let good = packed(b"abc");
        let read = |gz: &[u8]| {
            let mut r = Reader::new(gz)?;
            r.fill(&mut [0; 3])?;
            r.end()
        };
        read(&good).unwrap();
        for bit in 0..64 {
            let mut bad = good.clone();
            bad[good.len() - 8 + bit / 8] ^= 1 << (bit % 8);
            assert!(matches!(read(&bad), Err(ReadError::Damaged(m)) if m == "its checksum is wrong"), "bit {bit}");
            assert!(matches!(read(&good[..good.len() - 8 + bit / 8]), Err(ReadError::Damaged(m)) if m == "it ends too early"), "bit {bit}");
        }
    }

    /// Lengths that a stream may have by the letter of the standard, and that this writer never makes.
    #[test]
    fn a_second_way_to_write_the_same_is_refused() {
        let mut two = HEADER.to_vec();
        for (last, text) in [(0, &b"ab"[..]), (1, b"c")] {
            two.extend([last, text.len() as u8, 0, !(text.len() as u8), 255]);
            two.extend(text);
        }
        two.extend(crc32(b"abc").to_le_bytes());
        two.extend(3u32.to_le_bytes());
        let read = |gz: &[u8]| {
            let mut r = Reader::new(gz)?;
            r.fill(&mut [0; 3])?;
            r.end()
        };
        assert!(matches!(read(&two), Err(ReadError::Damaged(_))));
        let mut one = packed(b"abc");
        read(&one).unwrap();
        one.push(0);
        assert!(matches!(read(&one), Err(ReadError::Damaged(m)) if m.contains("after its end")));
        assert!(matches!(read(&packed(b"ab")), Err(ReadError::Damaged(m)) if m.contains("too early")));
        assert!(matches!(read(&packed(b"abcd")), Err(ReadError::Damaged(m)) if m.contains("after its end")));
        assert!(matches!(read(b"PK\x03\x04 is a zip"), Err(ReadError::NotABundle(_))));
    }
}
