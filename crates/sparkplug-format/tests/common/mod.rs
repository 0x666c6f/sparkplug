use sparkplug_format::checksum::{blake3, crc32c};

/// Re-seals a modified index region (index_blake3, header CRC, footer copy) so that a corruption
/// reaches the rule under test instead of failing rule 1 or 2.
pub fn reseal(b: &mut [u8]) {
    let payload = u64::from_le_bytes(b[96..104].try_into().unwrap()) as usize;
    let footer = u64::from_le_bytes(b[216..224].try_into().unwrap()) as usize;
    let d = blake3(&b[4096..payload]);
    b[128..160].copy_from_slice(&d);
    let crc = crc32c(&b[..252]);
    b[252..256].copy_from_slice(&crc.to_le_bytes());
    b[footer + 16..footer + 20].copy_from_slice(&crc.to_le_bytes());
    let fcrc = crc32c(&b[footer..footer + 20]);
    b[footer + 20..footer + 24].copy_from_slice(&fcrc.to_le_bytes());
}
