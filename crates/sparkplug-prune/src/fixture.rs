//! Synthetic experts with planted dead units, in every payload kind, and synthetic checkpoints
//! in the SafeTensors naming the analyzer reads. Everything is generated from a seed: no binary
//! fixture is committed. Used by the tests and by `sparkplug-prune fixture` / `selftest`.
use std::io::Write;
use std::path::Path;

use crate::bits::LiveMask;
use crate::codec::Int4Dense;
use crate::error::{PruneError, Result};
use crate::eval::Route;
use crate::numerics::{f32_to_bf16, f32_to_f16, round_f16};
use crate::payload::{FfnGeom, MatrixPlanes, PayloadKind, RecordLayout};
use crate::repack::UnitScan;
use crate::routes::RouteTrace;

/// SplitMix64: a tiny deterministic generator.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x5EED_5EED_5EED_5EED)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Approximately N(0, 1).
    pub fn normal(&mut self) -> f32 {
        let s: f32 = (0..4).map(|_| self.uniform()).sum();
        (s - 2.0) * 1.732_050_8
    }

    /// Uniform in `[0, n)`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }

    pub fn coin(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }

    /// `+0.0` or `−0.0`.
    pub fn signed_zero(&mut self) -> f32 {
        if self.coin() {
            -0.0
        } else {
            0.0
        }
    }
}

/// What to plant in a synthetic expert. Indices beyond the expert's hidden size are ignored.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Planted {
    /// 64-unit blocks whose `down_proj` columns are all exactly zero. Every kind can store this.
    pub dead_blocks: Vec<usize>,
    /// 32-unit groups whose `down_proj` columns are all exactly zero. Not storable in `W25Q2`,
    /// where a zero is a zero scale over 64 columns; ignored there.
    pub dead_groups: Vec<usize>,
    /// Single units whose `down_proj` column is exactly zero. Ignored for `W25Q2`.
    pub dead_units: Vec<usize>,
    /// Units whose `up_proj` (and `gate_proj`) row is exactly zero. Their `down_proj` column is
    /// left alone: the companion-row statistic must not be confused with deadness.
    pub zero_rows: Vec<usize>,
}

impl Planted {
    pub fn none() -> Planted {
        Planted::default()
    }

    /// One of everything, all below unit 128: a dead block, a dead group, scattered dead units
    /// and two zero rows (one of them on a dead unit).
    pub fn mixed() -> Planted {
        Planted { dead_blocks: vec![0], dead_groups: vec![2], dead_units: vec![100, 101, 110], zero_rows: vec![120, 5] }
    }

    /// A random pattern killing about `fraction` of the units, `clustered` of it as whole blocks.
    pub fn random(rng: &mut Rng, hidden: usize, fraction: f32, clustered: f32) -> Planted {
        let mut p = Planted::default();
        let blocks = hidden / 64;
        for b in 0..blocks {
            if rng.uniform() < fraction * clustered {
                p.dead_blocks.push(b);
            }
        }
        for g in 0..hidden / 32 {
            if rng.uniform() < fraction * (1.0 - clustered) * 0.5 {
                p.dead_groups.push(g);
            }
        }
        for u in 0..hidden {
            if rng.uniform() < fraction * (1.0 - clustered) * 0.5 {
                p.dead_units.push(u);
            }
            if rng.uniform() < 0.01 {
                p.zero_rows.push(u);
            }
        }
        p
    }

    /// The units whose `down_proj` column this pattern zeroes in an expert of `kind`.
    pub fn dead_set(&self, kind: PayloadKind, hidden: usize) -> Vec<usize> {
        let mut dead = vec![false; hidden];
        for &b in &self.dead_blocks {
            (b * 64..(b + 1) * 64).filter(|&u| u < hidden).for_each(|u| dead[u] = true);
        }
        if kind != PayloadKind::W25Q2 {
            for &g in &self.dead_groups {
                (g * 32..(g + 1) * 32).filter(|&u| u < hidden).for_each(|u| dead[u] = true);
            }
            self.dead_units.iter().filter(|&&u| u < hidden).for_each(|&u| dead[u] = true);
        }
        (0..hidden).filter(|&u| dead[u]).collect()
    }
}

fn put_raw(kind: PayloadKind, dst: &mut [u8], i: usize, v: f32) {
    match kind {
        PayloadKind::RawF16 => dst[2 * i..2 * i + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes()),
        PayloadKind::RawBf16 => dst[2 * i..2 * i + 2].copy_from_slice(&f32_to_bf16(v).to_le_bytes()),
        _ => dst[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes()),
    }
}

/// Fills one stored matrix with random values and plants zero rows and zero columns.
fn fill_matrix(kind: PayloadKind, rec: &mut [u8], m: &MatrixPlanes, rng: &mut Rng, zero_rows: &[usize], zero_cols: &[usize]) {
    let (rows, cols) = (m.rows, m.cols);
    match kind {
        PayloadKind::RawF16 | PayloadKind::RawBf16 | PayloadKind::RawF32 => {
            let std = 1.0 / (cols as f32).sqrt();
            let plane = &mut rec[m.codes.range()];
            for i in 0..rows * cols {
                // Never an accidental zero: the planted pattern is the ground truth.
                let v = rng.normal() * std;
                put_raw(kind, plane, i, if v.abs() < 1e-3 { 1e-3 } else { v });
            }
            for &r in zero_rows {
                (0..cols).for_each(|c| put_raw(kind, plane, r * cols + c, rng.signed_zero()));
            }
            for &c in zero_cols {
                (0..rows).for_each(|r| put_raw(kind, plane, r * cols + c, rng.signed_zero()));
            }
        }
        PayloadKind::Mxfp4 => {
            let (codes, scales) = (m.codes, m.scales.expect("MXFP4 has scales"));
            for i in 0..rows * cols / 2 {
                // Nibbles 1–7 and 9–15: a non-zero magnitude with either sign.
                let nib = |rng: &mut Rng| (1 + rng.below(7)) as u8 | if rng.coin() { 8 } else { 0 };
                rec[codes.offset + i] = nib(rng) | (nib(rng) << 4);
            }
            for i in 0..rows * (cols / 32) {
                rec[scales.offset + i] = (124 + rng.below(7)) as u8;
            }
            let zero_nib = |rng: &mut Rng| if rng.coin() { 8u8 } else { 0 };
            for &r in zero_rows {
                for b in 0..cols / 2 {
                    rec[codes.offset + r * (cols / 2) + b] = zero_nib(rng) | (zero_nib(rng) << 4);
                }
            }
            for &c in zero_cols {
                for r in 0..rows {
                    let byte = &mut rec[codes.offset + r * (cols / 2) + c / 2];
                    *byte = if c % 2 == 0 { (*byte & 0xF0) | zero_nib(rng) } else { (*byte & 0x0F) | (zero_nib(rng) << 4) };
                }
            }
        }
        PayloadKind::W25Q2 => {
            let (codes, scales, g) = (m.codes, m.scales.expect("W25 has scales"), cols / 64);
            for i in 0..rows * g * 16 {
                rec[codes.offset + i] = rng.next_u64() as u8;
            }
            let put = |rec: &mut [u8], i: usize, bits: u16| rec[scales.offset + 2 * i..scales.offset + 2 * i + 2].copy_from_slice(&bits.to_le_bytes());
            for i in 0..rows * g {
                put(rec, i, f32_to_f16(0.02 + 0.18 * rng.uniform()));
            }
            let zero_scale = |rng: &mut Rng| if rng.coin() { 0x8000u16 } else { 0 };
            for &r in zero_rows {
                (0..g).for_each(|gi| put(rec, r * g + gi, zero_scale(rng)));
            }
            // A zero column of W25 is a zero scale: callers pass whole 64-column groups.
            let mut groups: Vec<usize> = zero_cols.iter().map(|c| c / 64).collect();
            groups.dedup();
            for gi in groups {
                (0..rows).for_each(|r| put(rec, r * g + gi, zero_scale(rng)));
            }
        }
        PayloadKind::Int4G32T16 => {
            let g = cols / 32;
            let mut d = Int4Dense::zeros(rows, cols);
            for r in 0..rows {
                for gi in 0..g {
                    d.zp[r * g + gi] = rng.below(16) as u8;
                    d.scale[r * g + gi] = f32_to_bf16(0.005 + 0.045 * rng.uniform());
                }
                for c in 0..cols {
                    // Never the zero point: the planted pattern is the ground truth.
                    let zp = d.zp[r * g + c / 32];
                    d.codes[r * cols + c] = ((zp as usize + 1 + rng.below(15)) % 16) as u8;
                }
            }
            for &r in zero_rows {
                (0..cols).for_each(|c| d.codes[r * cols + c] = d.zp[r * g + c / 32]);
            }
            for &c in zero_cols {
                (0..rows).for_each(|r| d.codes[r * cols + c] = d.zp[r * g + c / 32]);
            }
            rec[m.codes.range()].copy_from_slice(&d.pack());
        }
    }
}

/// One synthetic expert record and the ground truth of what was planted in it.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertFixture {
    pub kind: PayloadKind,
    pub geom: FfnGeom,
    /// The dense record.
    pub record: Vec<u8>,
    /// Units whose `down_proj` column is exactly zero, ascending.
    pub dead_units: Vec<usize>,
    /// Units whose `up_proj` (and `gate_proj`) row is exactly zero, ascending.
    pub zero_rows: Vec<usize>,
}

impl ExpertFixture {
    pub fn generate(kind: PayloadKind, geom: FfnGeom, seed: u64, planted: &Planted) -> ExpertFixture {
        let layout = RecordLayout::dense(kind, geom).expect("fixture geometry");
        let mut rng = Rng::new(seed);
        let mut record = vec![0u8; layout.bytes];
        let dead_units = planted.dead_set(kind, geom.hidden);
        let mut zero_rows: Vec<usize> = planted.zero_rows.iter().copied().filter(|&u| u < geom.hidden).collect();
        zero_rows.sort_unstable();
        zero_rows.dedup();
        for m in layout.row_matrices() {
            fill_matrix(kind, &mut record, &m, &mut rng, &zero_rows, &[]);
        }
        fill_matrix(kind, &mut record, &layout.down, &mut rng, &[], &dead_units);
        ExpertFixture { kind, geom, record, dead_units, zero_rows }
    }

    pub fn layout(&self) -> RecordLayout {
        RecordLayout::dense(self.kind, self.geom).expect("fixture geometry")
    }

    /// The lossless mask a repack derives from the record itself.
    pub fn lossless_mask(&self) -> Result<LiveMask> {
        UnitScan::of(&self.record, &self.layout(), false)?.live_mask(None)
    }

    /// The mask of the planted ground truth.
    pub fn planted_mask(&self) -> LiveMask {
        LiveMask::from_dead_indices(self.geom.hidden, self.dead_units.iter().copied())
    }

    /// Makes one weight of `unit`'s `down_proj` column non-finite.
    pub fn poison_down(&mut self, unit: usize) {
        self.poison(&self.layout().down, 0, unit);
    }

    /// Makes one weight of `unit`'s `up_proj` row non-finite, or of its `gate_proj` row.
    pub fn poison_row(&mut self, unit: usize, gate: bool) {
        let l = self.layout();
        self.poison(&if gate { l.gate.expect("a gated expert") } else { l.up }, unit, 0);
    }

    fn poison(&mut self, m: &MatrixPlanes, row: usize, col: usize) {
        match self.kind {
            PayloadKind::RawF16 | PayloadKind::RawBf16 | PayloadKind::RawF32 => {
                put_raw(self.kind, &mut self.record[m.codes.range()], row * m.cols + col, f32::NAN)
            }
            PayloadKind::Mxfp4 => self.record[m.scales.unwrap().offset + row * m.groups + col / 32] = 0xFF,
            PayloadKind::W25Q2 => {
                let o = m.scales.unwrap().offset + 2 * (row * m.groups + col / 64);
                self.record[o..o + 2].copy_from_slice(&0x7C00u16.to_le_bytes());
            }
            PayloadKind::Int4G32T16 => {
                let mut d = Int4Dense::unpack(m.codes.of(&self.record), m.stored_rows, m.cols).expect("fixture tiles");
                d.scale[row * m.groups + col / 32] = 0x7FC0;
                self.record[m.codes.range()].copy_from_slice(&d.pack());
            }
        }
    }

    /// Scales every weight of `unit`'s `down_proj` column down to magnitude `tiny`, for the
    /// epsilon tests. Raw kinds only.
    pub fn shrink_down(&mut self, unit: usize, tiny: f32) -> Result<()> {
        if self.kind.raw_elem_bytes().is_none() {
            return Err(PruneError::unsupported("near-zero columns are planted in raw kinds only"));
        }
        let l = self.layout();
        for n in 0..self.geom.d_out {
            let v = if n % 2 == 0 { tiny } else { -tiny };
            put_raw(self.kind, &mut self.record[l.down.codes.range()], n * self.geom.hidden + unit, v);
        }
        Ok(())
    }
}

/// A random input row, FP16-representable like the latent the engine feeds its experts.
pub fn input(rng: &mut Rng, d_in: usize) -> Vec<f32> {
    (0..d_in).map(|_| round_f16(rng.normal())).collect()
}

/// A synthetic MoE layer: `experts` records with a different dead pattern each.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerFixture {
    pub layer_id: u32,
    pub kind: PayloadKind,
    pub geom: FfnGeom,
    pub experts: Vec<ExpertFixture>,
}

impl LayerFixture {
    /// Experts 0 and 1 are the corner cases — nothing dead, and (where the kind allows) nearly
    /// everything dead; the rest draw a random pattern around `dead_fraction`.
    pub fn generate(layer_id: u32, kind: PayloadKind, geom: FfnGeom, experts: usize, seed: u64, dead_fraction: f32) -> LayerFixture {
        let mut rng = Rng::new(seed ^ ((layer_id as u64) << 32));
        let experts = (0..experts)
            .map(|e| {
                let planted = match e {
                    0 => Planted::none(),
                    1 => Planted { dead_blocks: (0..geom.hidden / 64).filter(|b| b % 4 != 3).collect(), ..Planted::default() },
                    _ => Planted::random(&mut rng, geom.hidden, dead_fraction, 0.6),
                };
                ExpertFixture::generate(kind, geom, rng.next_u64(), &planted)
            })
            .collect();
        LayerFixture { layer_id, kind, geom, experts }
    }

    pub fn dead_units(&self) -> usize {
        self.experts.iter().map(|e| e.dead_units.len()).sum()
    }
}

/// `top_k` distinct experts with positive weights, as a router would pick them.
pub fn routes(rng: &mut Rng, experts: usize, top_k: usize) -> Vec<Route> {
    let mut ids: Vec<usize> = (0..experts).collect();
    for i in 0..top_k.min(experts) {
        let j = i + rng.below(experts - i);
        ids.swap(i, j);
    }
    ids.truncate(top_k.min(experts));
    ids.into_iter().map(|e| (e, round_f16(0.05 + 0.4 * rng.uniform()))).collect()
}

/// A synthetic route trace: `windows` windows of `rows` rows in every block, every row with the
/// [`routes`] of its own. Their weights come in no order, as those of a router do that chooses by
/// biased scores. It is there to exercise the calibration, and resembles no model.
pub fn route_trace(blocks: &[u32], windows: usize, rows: usize, experts: usize, top_k: usize, seed: u64) -> Result<RouteTrace> {
    let mut rng = Rng::new(seed);
    let mut trace = RouteTrace::default();
    for _ in 0..windows {
        for &block in blocks {
            let window: Vec<Vec<Route>> = (0..rows).map(|_| routes(&mut rng, experts, top_k)).collect();
            trace.push(block, &window)?;
        }
    }
    Ok(trace)
}

/// One tensor of a SafeTensors file: name, dtype, shape, payload.
pub type Tensor<'a> = (String, &'a str, Vec<u64>, Vec<u8>);

/// Serialises tensors into one SafeTensors file: 8-byte header length, JSON header, data.
pub fn encode_safetensors(tensors: &[Tensor<'_>]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut off = 0u64;
    for (name, dtype, shape, data) in tensors {
        header.insert(name.clone(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + data.len() as u64]}));
        off += data.len() as u64;
    }
    header.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).expect("a JSON object serialises");
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    for (_, _, _, data) in tensors {
        out.extend_from_slice(data);
    }
    out
}

/// The SafeTensors entries of one layer, in the naming of its kind:
///
/// - `MXFP4`: `<prefix>.experts.<e>.w{1,2}.weight{,_scale}`, dtype `U8` — the reference
///   checkpoint's packed experts (WEIGHT_FORMAT.md §6.6);
/// - raw kinds: `<prefix>.experts.<e>.{up_proj,gate_proj,down_proj}.weight`, a float dtype.
pub fn layer_tensors(prefix: &str, layer: &LayerFixture) -> Result<Vec<Tensor<'static>>> {
    let g = layer.geom;
    let (h, k, n) = (g.hidden as u64, g.d_in as u64, g.d_out as u64);
    let mut out = Vec::new();
    for (e, fx) in layer.experts.iter().enumerate() {
        let l = fx.layout();
        let p = format!("{prefix}.experts.{e}");
        match layer.kind {
            PayloadKind::Mxfp4 => {
                out.push((format!("{p}.w1.weight"), "U8", vec![h, k / 2], l.up.codes.of(&fx.record).to_vec()));
                out.push((format!("{p}.w1.weight_scale"), "U8", vec![h, k / 32], l.up.scales.unwrap().of(&fx.record).to_vec()));
                out.push((format!("{p}.w2.weight"), "U8", vec![n, h / 2], l.down.codes.of(&fx.record).to_vec()));
                out.push((format!("{p}.w2.weight_scale"), "U8", vec![n, h / 32], l.down.scales.unwrap().of(&fx.record).to_vec()));
            }
            PayloadKind::RawF16 | PayloadKind::RawBf16 | PayloadKind::RawF32 => {
                let dtype = match layer.kind {
                    PayloadKind::RawF16 => "F16",
                    PayloadKind::RawBf16 => "BF16",
                    _ => "F32",
                };
                let unpadded = |m: &MatrixPlanes| m.codes.of(&fx.record)[..m.rows * m.cols * layer.kind.raw_elem_bytes().unwrap()].to_vec();
                out.push((format!("{p}.up_proj.weight"), dtype, vec![h, k], unpadded(&l.up)));
                if let Some(gate) = &l.gate {
                    out.push((format!("{p}.gate_proj.weight"), dtype, vec![h, k], unpadded(gate)));
                }
                out.push((format!("{p}.down_proj.weight"), dtype, vec![n, h], unpadded(&l.down)));
            }
            k => return Err(PruneError::unsupported(format!("no SafeTensors naming for {k} experts"))),
        }
    }
    Ok(out)
}

/// Writes a synthetic checkpoint directory: one SafeTensors shard holding `layers`, each under
/// its `prefix` (for example `layers.5` or `mtp_layers.0`). Returns the shard's path. A shard that is
/// there already stays as it is: the name is also that of the only shard of a real checkpoint.
pub fn write_checkpoint(dir: &Path, layers: &[(String, LayerFixture)]) -> Result<std::path::PathBuf> {
    std::fs::create_dir_all(dir).map_err(|e| PruneError::io(dir.display(), e))?;
    let mut tensors = Vec::new();
    for (prefix, layer) in layers {
        tensors.extend(layer_tensors(prefix, layer)?);
    }
    let path = dir.join("consolidated-00001-of-00001.safetensors");
    let mut shard = std::fs::File::create_new(&path).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => PruneError::invalid(format!("{} is there already: give the fixture a directory of its own", path.display())),
        _ => PruneError::io(path.display(), e),
    })?;
    shard.write_all(&encode_safetensors(&tensors)).map_err(|e| PruneError::io(path.display(), e))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{scan_record_columns, scan_record_rows};

    #[test]
    fn the_analyzer_finds_exactly_what_was_planted_in_every_kind() {
        for kind in PayloadKind::ALL {
            for gated in [false, kind.supports_gate()] {
                let geom = FfnGeom { hidden: 256, d_in: 64, d_out: 32, gated };
                let fx = ExpertFixture::generate(kind, geom, 42, &Planted::mixed());
                let scan = scan_record_columns(&fx.record, &fx.layout(), true).unwrap();
                assert_eq!(scan.zero.iter_ones().collect::<Vec<_>>(), fx.dead_units, "{kind}");
                assert_eq!(scan.nonfinite.count_ones(), 0, "{kind}");
                assert_eq!(fx.lossless_mask().unwrap(), fx.planted_mask(), "{kind}");
                let max = scan.max_abs.unwrap();
                assert!((0..256).all(|u| (max[u] == 0.0) == fx.dead_units.contains(&u)), "{kind}");
                for rows in scan_record_rows(&fx.record, &fx.layout()).unwrap() {
                    assert_eq!(rows.zero.iter_ones().collect::<Vec<_>>(), fx.zero_rows, "{kind}");
                }
                assert_eq!(scan_record_rows(&fx.record, &fx.layout()).unwrap().len(), 1 + gated as usize);
            }
        }
        // What W25 cannot store as a zero is not planted in it.
        assert_eq!(Planted::mixed().dead_set(PayloadKind::W25Q2, 256), (0..64).collect::<Vec<_>>());
        assert_eq!(Planted::mixed().dead_set(PayloadKind::Mxfp4, 256).len(), 64 + 32 + 3);
    }

    #[test]
    fn fixtures_are_deterministic_and_seed_dependent() {
        let geom = FfnGeom::new(128, 64, 16);
        let a = ExpertFixture::generate(PayloadKind::Mxfp4, geom, 1, &Planted::mixed());
        assert_eq!(a, ExpertFixture::generate(PayloadKind::Mxfp4, geom, 1, &Planted::mixed()));
        assert_ne!(a.record, ExpertFixture::generate(PayloadKind::Mxfp4, geom, 2, &Planted::mixed()).record);
        let l = LayerFixture::generate(5, PayloadKind::W25Q2, FfnGeom::new(256, 64, 32), 6, 9, 0.3);
        assert_eq!(l.experts[0].dead_units.len(), 0);
        assert_eq!(l.experts[1].dead_units.len(), 192);
        assert!(l.dead_units() >= 192);
    }

    #[test]
    fn routes_are_distinct_experts_with_positive_weights() {
        let mut rng = Rng::new(3);
        for _ in 0..50 {
            let r = routes(&mut rng, 8, 3);
            assert_eq!(r.len(), 3);
            let mut ids: Vec<usize> = r.iter().map(|x| x.0).collect();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), 3);
            assert!(r.iter().all(|x| x.1 > 0.0 && x.0 < 8));
        }
        assert_eq!(routes(&mut rng, 2, 5).len(), 2);
    }

    #[test]
    fn poison_and_shrink_change_what_the_scan_sees() {
        let geom = FfnGeom::new(128, 64, 16);
        let mut fx = ExpertFixture::generate(PayloadKind::RawBf16, geom, 4, &Planted::none());
        fx.shrink_down(9, 1e-6).unwrap();
        let scan = scan_record_columns(&fx.record, &fx.layout(), true).unwrap();
        assert_eq!(scan.zero.count_ones(), 0);
        assert!(scan.max_abs.unwrap()[9] < 2e-6);
        fx.poison_down(9);
        assert_eq!(scan_record_columns(&fx.record, &fx.layout(), false).unwrap().nonfinite.iter_ones().collect::<Vec<_>>(), vec![9]);
        assert!(ExpertFixture::generate(PayloadKind::W25Q2, geom, 4, &Planted::none()).shrink_down(9, 1e-6).is_err());
    }
}
