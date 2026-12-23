//! CRC32C (Castagnoli) on everything small, BLAKE3 on everything large (WEIGHT_FORMAT.md §1, §3.1).

/// CRC32C: polynomial 0x1EDC6F41 reflected, init and final XOR 0xFFFFFFFF (hardware-accelerated
/// with the Armv8 / SSE4.2 CRC instructions where available).
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c::crc32c(data)
}

/// Continues a CRC32C over more data.
pub fn crc32c_append(crc: u32, data: &[u8]) -> u32 {
    crc32c::crc32c_append(crc, data)
}

pub fn blake3(data: &[u8]) -> [u8; 32] {
    *blake3::hash(data).as_bytes()
}

/// Hashes more data, on every thread of the pool if there is enough of it for more than one.
pub(crate) fn blake3_update(h: &mut blake3::Hasher, data: &[u8]) {
    if data.len() < SHARED {
        h.update(data);
    } else {
        h.update_rayon(data);
    }
}

/// Does both, at the same time if the two have at least [`SHARED`] bytes to go through.
pub(crate) fn both(bytes: usize, a: impl FnOnce() + Send, b: impl FnOnce() + Send) {
    if bytes < SHARED {
        a();
        b();
    } else {
        rayon::join(a, b);
    }
}

/// Fewer bytes than these are through before another thread has begun.
const SHARED: usize = 128 << 10;

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_check_value() {
        // The standard CRC-32C check value of "123456789".
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_append(crc32c(b"1234"), b"56789"), 0xE306_9283);
    }

    #[test]
    fn a_digest_is_the_same_on_any_number_of_threads() {
        let data: Vec<u8> = (0..700_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        for n in [0, 1, SHARED - 1, SHARED, SHARED + 1, 2 * SHARED + 77, data.len()] {
            let mut h = blake3::Hasher::new();
            // In two parts, the second of which does not begin where a chunk of the tree does.
            let (first, second) = data[..n].split_at(n / 3);
            blake3_update(&mut h, first);
            blake3_update(&mut h, second);
            assert_eq!(*h.finalize().as_bytes(), blake3(&data[..n]), "{n} bytes");
        }
    }

    #[test]
    fn blake3_empty_input() {
        assert_eq!(hex(&blake3(b"")), "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262");
    }
}
