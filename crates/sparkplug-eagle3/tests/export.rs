//! Wire compatibility, corruption checks, rotation and teacher selection on CPU.
use std::{fs, io};

use sparkplug_core::numerics::{f32_to_bf16, f32_to_f16};
use sparkplug_eagle3::export::*;

fn config() -> TapConfig {
    TapConfig { layers: [2, 20, 39], hidden_size: 2, top_k: 2, vocab_size: 8, unit_rms: true, logit_dtype: LogitDtype::Bf16 }
}

fn sequence(n: usize) -> TapSequence {
    TapSequence {
        token_ids: (0..n as u32).collect(),
        taps: (0..6 * n as u16).map(|i| 0x3f80 + i).collect(),
        top_k_ids: [7, 3].repeat(n),
        top_k_logits: [0x4123, 0xbc00].repeat(n),
    }
}

#[test]
fn single_record_has_the_documented_little_endian_layout() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.spk3taps");
    let mut writer = TapShardWriter::create(&path, config()).unwrap();
    writer.write_sequence(&sequence(1)).unwrap();
    writer.finish().unwrap();
    let bytes = fs::read(&path).unwrap();
    let mut expected = b"SPK3TAPS".to_vec();
    expected.extend([1, 0, 1, 0, 3, 0, 2, 0, 20, 0, 39, 0]);
    expected.extend([2, 0, 0, 0, 2, 0, 0, 0, 8, 0, 0, 0]);
    expected.extend([1, 0, 0, 0, 0, 0, 0, 0].repeat(2));
    expected.extend([1, 0, 0, 0, 0, 0, 0, 0]);
    expected.extend([0x80, 63, 0x81, 63, 0x82, 63, 0x83, 63, 0x84, 63, 0x85, 63]);
    expected.extend([7, 0, 0, 0, 3, 0, 0, 0, 0x23, 0x41, 0, 0xbc]);
    assert_eq!(bytes, expected);
    let mut reader = TapShardReader::open(&path).unwrap();
    assert_eq!(reader.read_sequence().unwrap(), Some(sequence(1)));
    assert_eq!(reader.read_sequence().unwrap(), None);
}

#[test]
fn counts_and_flags_round_trip_in_all_four_modes() {
    for flags in 0..4 {
        let c = TapConfig { unit_rms: flags & 1 != 0, logit_dtype: if flags & 2 == 0 { LogitDtype::Bf16 } else { LogitDtype::F16 }, ..config() };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.spk3taps");
        let mut writer = TapShardWriter::create(&path, c).unwrap();
        for n in [2, 5] {
            writer.write_sequence(&sequence(n)).unwrap();
        }
        let header = writer.finish().unwrap();
        assert_eq!(header, TapShardHeader { config: c, num_sequences: 2, total_tokens: 7 });
        assert_eq!(fs::read(&path).unwrap()[10], flags);
        let mut reader = TapShardReader::open(&path).unwrap();
        assert_eq!(*reader.header(), header);
        for n in [2, 5] {
            assert_eq!(reader.read_sequence().unwrap(), Some(sequence(n)));
        }
        assert_eq!(reader.read_sequence().unwrap(), None);
        assert!(TapShardWriter::create(&path, c).is_err());
    }
}

#[test]
fn damaged_headers_lengths_and_ids_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.spk3taps");
    let mut writer = TapShardWriter::create(&path, config()).unwrap();
    writer.write_sequence(&sequence(2)).unwrap();
    writer.finish().unwrap();
    let bytes = fs::read(&path).unwrap();
    let reject = |bad: &[u8]| {
        fs::write(&path, bad).unwrap();
        assert!(TapShardReader::open(&path).and_then(|mut r| r.read_sequence()).is_err());
    };
    for n in [0, 7, 47, 48, bytes.len() - 1] {
        reject(&bytes[..n]);
    }
    reject(&[&bytes[..], &[0]].concat());
    // Magic, version, unknown flag, count, duplicate layer, d, K, vocab, counts, L, token and teacher ID.
    for (offset, value) in
        [(0, 0), (8, 2), (11, 1), (12, 4), (16, 2), (20, 0), (24, 0), (24, 9), (28, 0), (32, 0), (40, 3), (48, 0), (48, 1), (48, 255), (52, 8), (84, 9)]
    {
        let mut bad = bytes.clone();
        bad[offset] = value;
        reject(&bad);
    }
    let mut bad = bytes;
    bad[32..48].fill(0xff);
    reject(&bad);
}

#[test]
fn invalid_records_do_not_advance_the_writer() {
    let dir = tempfile::tempdir().unwrap();
    let mut writer = TapShardWriter::create(dir.path().join("test.spk3taps"), config()).unwrap();
    assert!(writer.write_sequence(&sequence(0)).is_err());
    let mut seq = sequence(1);
    seq.taps.pop();
    assert!(writer.write_sequence(&seq).is_err());
    seq = sequence(1);
    seq.top_k_ids[0] = 8;
    assert!(writer.write_sequence(&seq).is_err());
    writer.write_sequence(&sequence(2)).unwrap();
    assert_eq!(writer.finish().unwrap().total_tokens, 2);
}

#[test]
fn rotation_keeps_whole_sequences_and_never_opens_an_empty_tail() {
    let dir = tempfile::tempdir().unwrap();
    let mut writer = RotatingTapShardWriter::new(dir.path(), config(), 4).unwrap();
    for n in [1, 3, 5, 2, 2] {
        writer.write_sequence(&sequence(n)).unwrap();
    }
    let shards = writer.finish().unwrap();
    assert_eq!(shards.len(), 3);
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 3);
    let mut counts = (0, 0);
    for (i, lengths) in [&[1, 3][..], &[5], &[2, 2]].iter().enumerate() {
        let mut reader = TapShardReader::open(dir.path().join(format!("shard_{i:06}.spk3taps"))).unwrap();
        let header = reader.header();
        assert_eq!(*header, shards[i]);
        assert_eq!(header.num_sequences, lengths.len() as u64);
        assert_eq!(header.total_tokens, lengths.iter().sum::<usize>() as u64);
        counts.0 += header.num_sequences;
        counts.1 += header.total_tokens;
        for &n in *lengths {
            assert_eq!(reader.read_sequence().unwrap(), Some(sequence(n)));
        }
        assert_eq!(reader.read_sequence().unwrap(), None);
    }
    assert_eq!(counts, (5, 13));
}

#[test]
fn refused_sequences_leave_no_shard_behind() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("shards");
    let mut writer = RotatingTapShardWriter::new(&out, config(), 4).unwrap();
    assert!(writer.write_sequence(&sequence(0)).is_err());
    assert_eq!(writer.finish().unwrap(), []);
    assert!(!out.exists());
    // Nor one more behind the last.
    let mut writer = RotatingTapShardWriter::new(&out, config(), 4).unwrap();
    writer.write_sequence(&sequence(4)).unwrap();
    assert!(writer.write_sequence(&sequence(0)).is_err());
    assert_eq!(writer.finish().unwrap().len(), 1);
    assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
}

#[test]
fn a_reader_does_not_go_on_behind_a_sequence_that_it_could_not_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.spk3taps");
    let mut writer = TapShardWriter::create(&path, config()).unwrap();
    for _ in 0..3 {
        writer.write_sequence(&sequence(2)).unwrap();
    }
    writer.finish().unwrap();
    // The length of the second sequence, or its first token: with the other length, every number behind it would
    // be read as another one.
    let bytes = fs::read(&path).unwrap();
    let second = 48 + (bytes.len() - 48) / 3;
    for (offset, value) in [(second, 0), (second, 3), (second + 4, 8)] {
        let mut bad = bytes.clone();
        bad[offset] = value;
        fs::write(&path, bad).unwrap();
        let mut reader = TapShardReader::open(&path).unwrap();
        assert_eq!(reader.read_sequence().unwrap(), Some(sequence(2)));
        for _ in 0..4 {
            assert!(reader.read_sequence().is_err(), "byte {offset} is {value}");
        }
    }
}

#[test]
fn top_k_ranks_before_rounding_and_breaks_cutoff_ties_by_id() {
    let scores = [-2.0, -1.0, -0.9999, -1.0, -1.0, -10.0];
    let (ids, bits) = extract_top_k_logits(&scores, 3, LogitDtype::Bf16);
    assert_eq!(ids, [2, 1, 3]);
    assert_eq!(bits, [f32_to_bf16(-1.0); 3]);
    assert_eq!(extract_top_k_logits(&scores, 0, LogitDtype::F16), (vec![], vec![]));
    assert_eq!(extract_top_k_logits(&[], 3, LogitDtype::F16), (vec![], vec![]));
}

#[test]
fn top_k_clamps_and_orders_infinities_nan_and_signed_zero() {
    let scores = [f32::NAN, -0.0, f32::INFINITY, 0.0, -4.5, f32::NEG_INFINITY, 2.0];
    for k in [scores.len(), usize::MAX] {
        let (ids, bits) = extract_top_k_logits(&scores, k, LogitDtype::F16);
        assert_eq!(ids, [2, 6, 1, 3, 4, 0, 5]);
        assert_eq!(bits, [f32::INFINITY, 2.0, -0.0, 0.0, -4.5, f32::NEG_INFINITY, f32::NEG_INFINITY].map(f32_to_f16));
    }
}

/// The text's rows, each with a bit pattern of its own for a value of some tap.
struct Rows(Vec<[u16; 6]>);

impl TapPrefillProvider for Rows {
    fn prefill(&mut self, _: &[u32], _: [u16; 3], emit: &mut TapRowSink<'_>) -> io::Result<()> {
        self.0.iter().try_for_each(|row| emit(row, &[0.5; 8]))
    }
}

/// The engine ends a request whose trunk gives no numbers, so a text of its own has none in the taps. One in a
/// shard is all that a drafter reads from there on: the row stays in its context.
#[test]
fn taps_that_are_no_numbers_are_refused_wherever_they_come_up() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.spk3taps");
    let expect = |e: io::Error, at: &str| {
        let why = e.to_string();
        assert!(e.kind() == io::ErrorKind::InvalidData && why.contains("row 1") && why.contains("layer 20") && why.contains("finite"), "{at}: {why}");
    };
    // Both infinities, the usual NaN and others.
    for bits in [0x7f80, 0xff80, 0x7fc0, 0xffff, 0x7f81] {
        for unit_rms in [false, true] {
            let c = TapConfig { unit_rms, ..config() };
            let mut rows = [[0x3f80; 6]; 3];
            assert!(capture_sequence(&mut Rows(rows.to_vec()), vec![1, 2, 3], c, 1e-5).is_ok());
            // The first value of the second tap, of the second row.
            rows[1][2] = bits;
            expect(capture_sequence(&mut Rows(rows.to_vec()), vec![1, 2, 3], c, 1e-5).unwrap_err(), "captured");

            let mut seq = sequence(3);
            let mut writer = TapShardWriter::create(&path, c).unwrap();
            writer.write_sequence(&seq).unwrap();
            seq.taps[6 + 2] = bits;
            expect(writer.write_sequence(&seq).unwrap_err(), "written");
            assert_eq!(writer.finish().unwrap().num_sequences, 1);
            // The header, the length and three tokens lie before the taps.
            let mut shard = fs::read(&path).unwrap();
            shard[48 + 4 + 12 + 2 * (6 + 2)..][..2].copy_from_slice(&bits.to_le_bytes());
            fs::write(&path, shard).unwrap();
            expect(TapShardReader::open(&path).unwrap().read_sequence().unwrap_err(), "read");
            fs::remove_file(&path).unwrap();
        }
    }
    // The largest numbers there are, and the smallest: they are none of these.
    let mut seq = sequence(1);
    seq.taps.copy_from_slice(&[0x7f7f, 0xff7f, 0x0001, 0x8001, 0x8000, 0]);
    let mut writer = TapShardWriter::create(&path, config()).unwrap();
    writer.write_sequence(&seq).unwrap();
    writer.finish().unwrap();
    assert_eq!(TapShardReader::open(&path).unwrap().read_sequence().unwrap(), Some(seq));
}

#[test]
fn provider_must_emit_one_complete_row_per_token() {
    struct Bad(usize, usize, usize);
    impl TapPrefillProvider for Bad {
        fn prefill(&mut self, _: &[u32], _: [u16; 3], emit: &mut TapRowSink<'_>) -> io::Result<()> {
            for _ in 0..self.0 {
                emit(&vec![0; self.1], &vec![0.0; self.2])?;
            }
            Ok(())
        }
    }
    for mut bad in [Bad(0, 6, 8), Bad(2, 6, 8), Bad(1, 5, 8), Bad(1, 6, 9)] {
        assert!(capture_sequence(&mut bad, vec![1], config(), 1e-5).is_err());
    }
}

#[test]
fn abandoned_or_racing_writes_never_publish_partial_data() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.spk3taps");
    let mut writer = TapShardWriter::create(&path, config()).unwrap();
    writer.write_sequence(&sequence(1)).unwrap();
    assert!(!path.exists());
    drop(writer);
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);

    let mut writer = TapShardWriter::create(&path, config()).unwrap();
    writer.write_sequence(&sequence(2)).unwrap();
    fs::write(&path, b"existing").unwrap();
    assert!(writer.finish().is_err());
    assert_eq!(fs::read(&path).unwrap(), b"existing");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}
