//! The offline repacker and its proof: source → prune pack, and prune pack against source.
//!
//! [`repack`] decides a mask for every expert, checks it, compacts the record and writes the
//! pack. [`verify_parity`] then re-reads the source, evaluates the dense record and the pack's
//! compact record on the same inputs and compares the outputs bit for bit. [`prove_parity`] does
//! both in memory for a sample of experts, without writing anything.
use std::path::Path;
use std::time::Instant;

use crate::analyze::{in_order, pool};
use crate::bits::LiveMask;
use crate::error::{PruneError, Result};
use crate::eval::{sum_slots, DenseExpert, FfnSpec, Parity, PrunedExpert};
use crate::fixture::{input, Rng};
use crate::mask::{Criterion, LayerSpec, LayerView, PackFile, PackHeader, PackOptions, PackView, PackWriter, Sink};
use crate::payload::{FfnGeom, PayloadKind, ALIGN_TILE};
use crate::plan::PrunePlan;
use crate::policy::Policy;
use crate::repack::{compact, compact_checked, UnitScan};
use crate::source::{sample_ids, select, ExpertSource, Parts, SourceLayer};

/// Where the dead units of an expert come from.
#[derive(Debug, Clone, Copy)]
pub enum MaskSource<'a> {
    /// From the record itself: exact zero, or an epsilon.
    Scan { epsilon: Option<f32> },
    /// From another pack, matched by layer id and expert index — for example masks computed on
    /// the checkpoint, applied to an artifact that stores the same experts in another kind.
    Pack(&'a PackView<'a>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct RepackOptions {
    pub policy: Policy,
    /// Write masks and index tables only, no records.
    pub masks_only: bool,
    /// Accept masks that change what an expert computes. Without it such a mask is an error.
    pub allow_lossy: bool,
    /// Only the layers with these ids.
    pub layers: Option<Vec<u32>>,
    pub threads: usize,
    pub align_record: u32,
}

impl Default for RepackOptions {
    fn default() -> RepackOptions {
        RepackOptions { policy: Policy::default(), masks_only: false, allow_lossy: false, layers: None, threads: 4, align_record: ALIGN_TILE as u32 }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerSummary {
    pub name: String,
    pub layer_id: u32,
    pub kind: PayloadKind,
    pub n_experts: u32,
    /// Experts stored with fewer units than the source has.
    pub pruned: u32,
    /// Hidden units the masks remove: the dead units the policy found worth removing.
    pub pruned_units: u64,
    pub dense_bytes: u64,
    /// Bytes of the compact records (what they would be, for a masks-only pack).
    pub compact_bytes: u64,
    /// Bytes of mask and index table a kernel reads when it visits an expert, summed over the
    /// experts that need them (those whose stored rows and columns differ).
    pub index_bytes: u64,
}

impl LayerSummary {
    /// Share of the layer's dense record bytes that visiting every expert once stops streaming.
    pub fn net_share(&self) -> f64 {
        (self.dense_bytes as f64 - self.compact_bytes as f64 - self.index_bytes as f64) / self.dense_bytes.max(1) as f64
    }
}

/// The share of `dense` bytes that `compact` ones do without, in percent. It is negative where the
/// padding of the planes of a small record outweighs what was dropped from it.
fn percent_removed(dense: u64, compact: u64) -> f64 {
    100.0 * (dense as f64 - compact as f64) / dense.max(1) as f64
}

#[derive(Debug, Clone, PartialEq)]
pub struct RepackReport {
    pub header: PackHeader,
    pub layers: Vec<LayerSummary>,
    pub seconds: f64,
}

impl RepackReport {
    pub fn dense_bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.dense_bytes).sum()
    }

    pub fn compact_bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.compact_bytes).sum()
    }

    pub fn to_markdown(&self) -> String {
        let h = &self.header;
        let mut s = format!(
            "prune pack: {} layers, {} experts, {} of {} hidden units pruned; {}{}; {} bytes\n\n",
            h.layer_count,
            h.expert_count,
            h.pruned_units(),
            h.total_units,
            if h.is_lossless() { "lossless (every mask checked against its record)" } else { "NOT lossless (some masks change what an expert computes)" },
            if h.has_records() { ", with records" } else { ", masks only" },
            h.file_bytes
        );
        s += "| layer | name | kind | experts pruned | units pruned | dense bytes | compact bytes | record bytes removed | net of index |\n|---:|---|---|---:|---:|---:|---:|---:|---:|\n";
        for l in &self.layers {
            s += &format!(
                "| {} | {} | {} | {} of {} | {} | {} | {} | {:.3}% | {:.3}% |\n",
                l.layer_id,
                l.name,
                l.kind,
                l.pruned,
                l.n_experts,
                l.pruned_units,
                l.dense_bytes,
                l.compact_bytes,
                percent_removed(l.dense_bytes, l.compact_bytes),
                100.0 * l.net_share()
            );
        }
        let (dense, compact) = (self.dense_bytes(), self.compact_bytes());
        s += &format!("\nrecords: {dense} → {compact} bytes ({:.3}% removed) in {:.1} s\n", percent_removed(dense, compact), self.seconds);
        s
    }
}

/// One expert, decided and compacted.
struct Done {
    plan: PrunePlan,
    record: Option<Vec<u8>>,
    source_crc32c: u32,
    lossless: bool,
    compact_bytes: usize,
    index_bytes: usize,
}

/// The layer of a mask pack that holds the masks of `layer`.
fn masks_of<'a>(view: &PackView<'a>, layer: &SourceLayer) -> Result<LayerView<'a>> {
    let l = view.find_layer(layer.layer_id).ok_or_else(|| PruneError::invalid(format!("the mask pack has no layer {}", layer.layer_id)))?;
    if l.entry().geom.hidden != layer.geom.hidden || l.entry().n_experts != layer.n_experts {
        return Err(PruneError::invalid(format!(
            "layer {}: the mask pack describes {} experts of {} units, the source {} of {}",
            layer.layer_id,
            l.entry().n_experts,
            l.entry().geom.hidden,
            layer.n_experts,
            layer.geom.hidden
        )));
    }
    Ok(l)
}

fn process(
    source: &dyn ExpertSource,
    li: usize,
    layer: &SourceLayer,
    expert: u32,
    masks: &MaskSource,
    opts: &RepackOptions,
    buf: &mut Vec<u8>,
) -> Result<Done> {
    let ctx = |e: PruneError| e.within(format!("{} expert {expert}", layer.name));
    source.read(li, expert, Parts::All, buf).map_err(ctx)?;
    let max_abs = matches!(masks, MaskSource::Scan { epsilon: Some(epsilon) } if *epsilon > 0.0);
    let scan = UnitScan::of(buf, &layer.layout()?, max_abs).map_err(ctx)?;
    let mask = match masks {
        MaskSource::Scan { epsilon } => scan.live_mask(*epsilon)?,
        MaskSource::Pack(view) => masks_of(view, layer)?.expert(expert).and_then(|x| x.live_mask()).map_err(ctx)?,
    };
    let decision = opts.policy.decide(layer.kind, layer.geom, &mask)?;
    let lossless = match scan.check_lossless(&decision.plan) {
        Ok(()) => true,
        Err(PruneError::NotLossless(_)) if opts.allow_lossy => false,
        Err(e) => return Err(ctx(e)),
    };
    scan.check_droppable(&decision.plan).map_err(ctx)?;
    let compact_bytes = decision.plan.compact_layout()?.bytes;
    let record = if opts.masks_only { None } else { Some(compact_checked(buf, &decision.plan).map_err(ctx)?) };
    Ok(Done { index_bytes: decision.index_bytes, plan: decision.plan, record, source_crc32c: crc32c::crc32c(buf), lossless, compact_bytes })
}

fn criterion_of(masks: &MaskSource) -> (Criterion, f32) {
    match masks {
        MaskSource::Scan { epsilon: Some(eps) } if *eps > 0.0 => (Criterion::Epsilon, *eps),
        MaskSource::Scan { .. } => (Criterion::ExactZero, 0.0),
        MaskSource::Pack(_) => (Criterion::External, 0.0),
    }
}

/// Repacks the experts of `source` into a prune pack written to `out`.
pub fn repack_to<W: Sink + Send>(source: &dyn ExpertSource, masks: MaskSource, out: W, opts: &RepackOptions) -> Result<(W, RepackReport)> {
    let started = Instant::now();
    let selected = select("the source", source.layers().iter().enumerate(), |(_, l)| l.layer_id, opts.layers.as_deref())?;
    if let MaskSource::Pack(view) = &masks {
        // All of them before the first record is read: the last layer's turn is hours away.
        selected.iter().try_for_each(|(_, l)| masks_of(view, l).map(drop))?;
    }
    let specs: Vec<LayerSpec> =
        selected.iter().map(|(_, l)| LayerSpec { layer_id: l.layer_id, kind: l.kind, geom: l.geom, n_experts: l.n_experts, aux: l.aux }).collect();
    let (criterion, epsilon) = criterion_of(&masks);
    let pack_opts =
        PackOptions { criterion, epsilon, lossless: false, store_records: !opts.masks_only, source_id: source.source_id(), align_record: opts.align_record };
    let mut writer = PackWriter::new(out, &specs, pack_opts)?;
    let workers = pool(opts.threads)?;
    let chunk = opts.threads.max(1) * 4;
    let mut all_lossless = true;
    let mut layers = Vec::with_capacity(selected.len());
    for &(li, layer) in &selected {
        let dense = layer.layout()?.bytes as u64;
        let mut sum = LayerSummary {
            name: layer.name.clone(),
            layer_id: layer.layer_id,
            kind: layer.kind,
            n_experts: layer.n_experts,
            pruned: 0,
            pruned_units: 0,
            dense_bytes: dense * layer.n_experts as u64,
            compact_bytes: 0,
            index_bytes: 0,
        };
        let ids: Vec<u32> = (0..layer.n_experts).collect();
        for part in ids.chunks(chunk) {
            let done = in_order(&workers, part, |&e, buf| process(source, li, layer, e, &masks, opts, buf))?;
            // The writer hashes the records, for which it takes the same threads.
            workers.install(|| done.iter().try_for_each(|d| writer.push(&d.plan, d.record.as_deref(), d.source_crc32c)))?;
            for d in done {
                all_lossless &= d.lossless;
                sum.pruned += !d.plan.is_dense() as u32;
                sum.pruned_units += d.plan.n_dead() as u64;
                sum.compact_bytes += d.compact_bytes as u64;
                sum.index_bytes += d.index_bytes as u64;
            }
        }
        layers.push(sum);
    }
    writer.set_lossless(all_lossless);
    let (out, header) = writer.finish()?;
    Ok((out, RepackReport { header, layers, seconds: started.elapsed().as_secs_f64() }))
}

/// Repacks into a file. The file appears under its name only once it is complete and durable. It takes
/// the place of an earlier pack of that name; any other file there is refused before an expert is read.
pub fn repack(source: &dyn ExpertSource, masks: MaskSource, dst: &Path, opts: &RepackOptions) -> Result<RepackReport> {
    let file = PackFile::begin(dst)?;
    let (file, report) = repack_to(source, masks, file, opts)?;
    file.commit()?;
    Ok(report)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParityOptions {
    /// Experts checked per layer, evenly spaced; `None` checks all of them.
    pub per_layer: Option<u32>,
    /// Random inputs per expert.
    pub inputs: usize,
    /// Experts routed together in the multi-expert check of each layer; 0 skips it.
    pub routes: usize,
    pub seed: u64,
    pub threads: usize,
    pub layers: Option<Vec<u32>>,
}

impl Default for ParityOptions {
    fn default() -> ParityOptions {
        ParityOptions { per_layer: Some(4), inputs: 4, routes: 4, seed: 0x5EED, threads: 4, layers: None }
    }
}

impl ParityOptions {
    /// Outputs that agree are a proof only if there are some.
    fn check(&self) -> Result<()> {
        if self.inputs == 0 || self.per_layer == Some(0) {
            return Err(PruneError::invalid("a parity check over no expert or no input proves nothing"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParityReport {
    pub experts: u64,
    /// Experts of those checked that the pack stores with fewer units.
    pub pruned_experts: u64,
    /// The dense record against the pack's compact record: bit-exact when the pack is lossless.
    pub reference_vs_pruned: Parity,
    /// The dense record with dead activations zeroed against the compact record: bit-exact for
    /// every pack, lossless or not.
    pub masked_vs_pruned: Parity,
    /// Slot sums of several routed experts, dense against compact.
    pub layer_reference_vs_pruned: Parity,
    pub lossless_claimed: bool,
    /// Bytes of the dense records of the experts checked, and of their compact records.
    pub dense_bytes: u64,
    pub compact_bytes: u64,
    pub seconds: f64,
}

impl ParityReport {
    /// True if the pack does what it claims: the repacker is exact, and a pack flagged lossless
    /// reproduces the dense experts bit for bit.
    pub fn holds(&self) -> bool {
        self.masked_vs_pruned.is_bit_exact()
            && (!self.lossless_claimed || (self.reference_vs_pruned.is_bit_exact() && self.layer_reference_vs_pruned.is_bit_exact()))
    }

    pub fn to_markdown(&self) -> String {
        format!(
            "parity over {} experts ({} pruned), {} outputs, in {:.1} s\n- records of these experts: {} → {} bytes ({:.3}% removed)\n- compact record vs dense record with dead activations zeroed: {}\n- compact record vs dense record (the unpruned reference): {}\n- routed slot sums, compact vs dense: {}\n- {} lossless: {}\n",
            self.experts,
            self.pruned_experts,
            self.reference_vs_pruned.outputs,
            self.seconds,
            self.dense_bytes,
            self.compact_bytes,
            percent_removed(self.dense_bytes, self.compact_bytes),
            self.masked_vs_pruned,
            self.reference_vs_pruned,
            self.layer_reference_vs_pruned,
            if self.lossless_claimed { "claimed" } else { "not claimed" },
            if self.holds() { "PASS" } else { "FAIL" }
        )
    }
}

/// The semantics an expert of this shape is evaluated with: the engine's routed expert, or a
/// SwiGLU FFN when it has a gate.
pub fn spec_for(kind: PayloadKind, geom: FfnGeom) -> Result<FfnSpec> {
    if geom.gated {
        FfnSpec::swiglu(kind, geom)
    } else {
        FfnSpec::routed_expert(kind, geom)
    }
}

/// One expert decoded twice: its dense record and its compact record.
struct Pair {
    dense: DenseExpert,
    pruned: PrunedExpert,
    mask: LiveMask,
    dense_bytes: usize,
    compact_bytes: usize,
}

fn pair_of(
    layer: &SourceLayer,
    dense_record: &[u8],
    plan: &PrunePlan,
    compact_record: &[u8],
    mask_words: &[u64],
    ait: &[crate::plan::AitEntry],
) -> Result<Pair> {
    let spec = spec_for(layer.kind, layer.geom)?;
    Ok(Pair {
        dense: DenseExpert::new(spec, dense_record)?,
        pruned: PrunedExpert::new(spec, compact_record, mask_words, ait)?,
        mask: plan.mask().clone(),
        dense_bytes: layer.layout()?.bytes,
        compact_bytes: compact_record.len(),
    })
}

/// Expert `expert` of a pack next to its dense source record.
fn load_pair(source: &dyn ExpertSource, li: usize, layer: &SourceLayer, view: &LayerView, expert: u32, buf: &mut Vec<u8>) -> Result<Pair> {
    let ctx = |e: PruneError| e.within(format!("{} expert {expert}", layer.name));
    source.read(li, expert, Parts::All, buf).map_err(ctx)?;
    let x = view.expert(expert)?;
    // 0 is a checksum that is not known.
    if x.entry.source_crc32c != 0 && x.entry.source_crc32c != crc32c::crc32c(buf) {
        return Err(PruneError::Checksum(format!("{} expert {expert}: the pack was not made from this record", layer.name)));
    }
    let plan = x.plan()?;
    let owned;
    let record = match x.record() {
        Some(r) => r,
        None => {
            // A masks-only pack: the compact record is what the mask makes of the source.
            owned = compact(buf, &plan).map_err(ctx)?;
            &owned[..]
        }
    };
    // The evaluator is given the tables as the pack stores them, not the plan they came from.
    pair_of(layer, buf, &plan, record, &x.mask_words(), &x.ait()).map_err(ctx)
}

/// Expert `expert` of a source, decided by `policy` on its exactly-zero columns, checked lossless
/// and compacted in memory.
fn make_pair(source: &dyn ExpertSource, li: usize, layer: &SourceLayer, policy: &Policy, expert: u32, buf: &mut Vec<u8>) -> Result<Pair> {
    let ctx = |e: PruneError| e.within(format!("{} expert {expert}", layer.name));
    source.read(li, expert, Parts::All, buf).map_err(ctx)?;
    let scan = UnitScan::of(buf, &layer.layout()?, false).map_err(ctx)?;
    let plan = policy.decide(layer.kind, layer.geom, &scan.live_mask(None)?)?.plan;
    scan.check_lossless(&plan).and_then(|()| scan.check_droppable(&plan)).map_err(ctx)?;
    let small = compact_checked(buf, &plan).map_err(ctx)?;
    pair_of(layer, buf, &plan, &small, plan.mask().words(), &plan.ait()).map_err(ctx)
}

/// A token of the routed check: an input, and the weight of every expert that it is routed to.
type Token = (Vec<f32>, Vec<f32>);

/// What an expert gives to a token: the output of its dense record and that of its compact one.
type Slot = (Vec<f32>, Vec<f32>);

/// Tokens of the routed check whose slots are in memory at a time.
const TOKENS_AT_ONCE: usize = 64;

impl Pair {
    /// Its slots of `tokens`, which have its weight at `place`.
    fn slots(&self, place: usize, tokens: &[Token]) -> Result<Vec<Slot>> {
        tokens.iter().map(|(x, weights)| Ok((self.dense.forward(x, weights[place])?, self.pruned.forward(x, weights[place])?))).collect()
    }
}

/// What the check of one expert found.
struct Checked {
    vs_reference: Parity,
    vs_masked: Parity,
    pruned: bool,
    dense_bytes: usize,
    compact_bytes: usize,
    slots: Vec<Slot>,
}

/// Evaluates the experts `ids` of one layer, each on its own and the first `opts.routes` of them
/// routed together, and adds what it finds to `report`.
fn check_layer(
    report: &mut ParityReport,
    workers: &rayon::ThreadPool,
    layer_id: u32,
    geom: FfnGeom,
    ids: &[u32],
    opts: &ParityOptions,
    load: &(dyn Fn(u32, &mut Vec<u8>) -> Result<Pair> + Sync),
) -> Result<()> {
    let together = match ids.len().min(opts.routes) {
        1 => 0,
        n => n,
    };
    let mut rng = Rng::new(opts.seed ^ 0xA11 ^ ((layer_id as u64) << 32));
    let mut token = || (input(&mut rng, geom.d_in), (0..together).map(|_| 0.05 + 0.4 * rng.uniform()).collect());
    let mut left = if together > 0 { opts.inputs } else { 0 };
    let mut next_tokens = || -> Vec<Token> {
        let n = left.min(TOKENS_AT_ONCE);
        left -= n;
        (0..n).map(|_| token()).collect()
    };
    // The experts give their slots to the first tokens when they are there anyway. They are read and
    // decoded again only if there are more tokens than that.
    let mut tokens = next_tokens();
    let places: Vec<(usize, u32)> = ids.iter().copied().enumerate().collect();
    let checked = in_order(workers, &places, |&(place, e), buf| {
        let pair = load(e, buf)?;
        let mut rng = Rng::new(opts.seed ^ ((layer_id as u64) << 32) ^ e as u64);
        let (mut vs_reference, mut vs_masked) = (Parity::default(), Parity::default());
        for _ in 0..opts.inputs {
            let x = input(&mut rng, geom.d_in);
            let w = 0.05 + 0.4 * rng.uniform();
            let small = pair.pruned.forward(&x, w)?;
            let (reference, masked) = pair.dense.forward_both(&pair.mask, &x, w)?;
            vs_reference.merge(&Parity::compare(&reference, &small));
            vs_masked.merge(&Parity::compare(&masked, &small));
        }
        let slots = if place < together { pair.slots(place, &tokens)? } else { Vec::new() };
        Ok(Checked { vs_reference, vs_masked, pruned: pair.mask.n_dead() > 0, dense_bytes: pair.dense_bytes, compact_bytes: pair.compact_bytes, slots })
    })?;
    let mut slots = Vec::with_capacity(checked.len());
    for c in checked {
        report.experts += 1;
        report.pruned_experts += c.pruned as u64;
        report.reference_vs_pruned.merge(&c.vs_reference);
        report.masked_vs_pruned.merge(&c.vs_masked);
        report.dense_bytes += c.dense_bytes as u64;
        report.compact_bytes += c.compact_bytes as u64;
        slots.push(c.slots);
    }
    // Several experts routed together, summed in slot order: the MoE reduction of one token.
    loop {
        for t in 0..tokens.len() {
            let of_token = || slots[..together].iter().map(|expert| &expert[t]);
            let (dense, pruned) = (sum_slots(geom.d_out, of_token().map(|slot| &slot.0)), sum_slots(geom.d_out, of_token().map(|slot| &slot.1)));
            report.layer_reference_vs_pruned.merge(&Parity::compare(&dense, &pruned));
        }
        tokens = next_tokens();
        if tokens.is_empty() {
            return Ok(());
        }
        slots = in_order(workers, &places[..together], |&(place, e), buf| load(e, buf)?.slots(place, &tokens))?;
    }
}

/// Evaluates dense records of `source` against the experts of `pack` on random inputs.
pub fn verify_parity(source: &dyn ExpertSource, pack: &PackView, opts: &ParityOptions) -> Result<ParityReport> {
    opts.check()?;
    let started = Instant::now();
    // Every layer finds its records before the first one is evaluated.
    let mut layers = Vec::new();
    for view in select("the pack", pack.layers(), |l| l.entry().layer_id, opts.layers.as_deref())? {
        let entry = *view.entry();
        let (li, layer) = source
            .layers()
            .iter()
            .enumerate()
            .find(|(_, l)| l.layer_id == entry.layer_id)
            .ok_or_else(|| PruneError::invalid(format!("the source has no layer {}", entry.layer_id)))?;
        if (layer.kind, layer.geom, layer.n_experts, layer.aux) != (entry.kind, entry.geom, entry.n_experts, entry.aux) {
            return Err(PruneError::invalid(format!("layer {}: the pack and the source disagree on kind, shape, expert count or sign mask", entry.layer_id)));
        }
        layers.push((view, li, layer));
    }
    let workers = pool(opts.threads)?;
    let mut report = ParityReport { lossless_claimed: pack.header().is_lossless(), ..ParityReport::default() };
    for (view, li, layer) in &layers {
        let ids = sample_ids(layer.n_experts, opts.per_layer);
        check_layer(&mut report, &workers, layer.layer_id, layer.geom, &ids, opts, &|e, buf| load_pair(source, *li, layer, view, e, buf))?;
    }
    report.seconds = started.elapsed().as_secs_f64();
    Ok(report)
}

/// Proves on a sample what a repack of `source` would do, without writing a pack: every sampled
/// expert is scanned for exactly-zero columns, planned by `policy`, checked lossless, compacted in
/// memory and evaluated against its dense record. Reads only the sampled records.
pub fn prove_parity(source: &dyn ExpertSource, policy: &Policy, opts: &ParityOptions) -> Result<ParityReport> {
    opts.check()?;
    let started = Instant::now();
    let selected = select("the source", source.layers().iter().enumerate(), |(_, l)| l.layer_id, opts.layers.as_deref())?;
    let workers = pool(opts.threads)?;
    let mut report = ParityReport { lossless_claimed: true, ..ParityReport::default() };
    for (li, layer) in selected {
        let ids = sample_ids(layer.n_experts, opts.per_layer);
        check_layer(&mut report, &workers, layer.layer_id, layer.geom, &ids, opts, &|e, buf| make_pair(source, li, layer, policy, e, buf))?;
    }
    report.seconds = started.elapsed().as_secs_f64();
    Ok(report)
}

/// A pack's header and layers as text.
pub fn describe_pack(view: &PackView) -> Result<String> {
    let h = view.header();
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let mut s = format!(
        "prune pack v{}.{}: {} bytes, {} layers, {} experts\n- criterion: {}{}\n- {}\n- {}\n- hidden units: {} of {} pruned ({:.3}%)\n- source id: {}\n- index: [4096, {}), BLAKE3 {}\n",
        h.version_major,
        h.version_minor,
        h.file_bytes,
        h.layer_count,
        h.expert_count,
        h.criterion.name(),
        if h.criterion == Criterion::Epsilon { format!(" (ε = {:e})", h.epsilon) } else { String::new() },
        if h.is_lossless() { "lossless: every mask was checked against its record" } else { "not flagged lossless" },
        if h.has_records() { format!("records: [{}, {}), aligned to {} B, BLAKE3 {}", h.records_offset, h.records_end, h.align_record, hex(&h.records_blake3[..8])) } else { "masks and index tables only".to_string() },
        h.pruned_units(),
        h.total_units,
        100.0 * h.pruned_units() as f64 / h.total_units.max(1) as f64,
        hex(&h.source_id),
        h.index_end,
        hex(&h.index_blake3[..8])
    );
    s += "\n| layer | kind | experts | hidden × d_in → d_out | units pruned | dense | aligned | need index | empty | record bytes | of dense |\n|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|\n";
    for l in view.layers() {
        let e = l.entry();
        // One class per expert, whatever its flags say: a view is parsed, not necessarily
        // verified, and an entry may carry flags that exclude each other.
        let (mut dense, mut aligned, mut empty, mut ragged) = (0u32, 0u32, 0u32, 0u32);
        for x in l.experts() {
            let x = x?.entry;
            match (x.is_dense(), x.is_empty(), x.is_aligned()) {
                (true, _, _) => dense += 1,
                (false, true, _) => empty += 1,
                (false, false, true) => aligned += 1,
                (false, false, false) => ragged += 1,
            }
        }
        let full = e.dense_record_bytes as f64 * e.n_experts as f64;
        s += &format!(
            "| {} | {} | {} | {} × {} → {}{} | {} | {dense} | {aligned} | {ragged} | {empty} | {} | {} |\n",
            e.layer_id,
            e.kind,
            e.n_experts,
            e.geom.hidden,
            e.geom.d_in,
            e.geom.d_out,
            if e.geom.gated { ", gated" } else { "" },
            e.pruned_units(),
            e.records_bytes,
            if h.has_records() { format!("{:.3}%", 100.0 * e.records_bytes as f64 / full.max(1.0)) } else { "—".to_string() },
        );
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::{analyze, AnalyzeOptions};
    use crate::eval::{DenseLayer, PrunedLayer, Route};
    use crate::fixture::{ExpertFixture, LayerFixture, Planted};
    use crate::policy::Granularity;
    use crate::source::{small_geom, FixtureSource};
    use std::io::Cursor;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    fn source(kinds: &[PayloadKind], gated: bool) -> FixtureSource {
        FixtureSource::new(
            kinds
                .iter()
                .enumerate()
                .map(|(i, &k)| (format!("layers.{i}"), LayerFixture::generate(i as u32, k, small_geom(k, gated), 6, 40 + i as u64, 0.3)))
                .collect(),
        )
    }

    fn pack(src: &FixtureSource, masks: MaskSource, opts: &RepackOptions) -> Result<(Vec<u8>, RepackReport)> {
        repack_to(src, masks, Cursor::new(Vec::new()), opts).map(|(c, r)| (c.into_inner(), r))
    }

    const EXACT: MaskSource = MaskSource::Scan { epsilon: None };

    #[test]
    fn every_kind_repacks_losslessly_and_proves_it() {
        for gated in [false, true] {
            let src = source(&PayloadKind::ALL, gated);
            let (blob, rep) = pack(&src, EXACT, &RepackOptions::default()).unwrap();
            let view = PackView::parse(&blob).unwrap();
            view.verify().unwrap();
            assert!(view.header().is_lossless() && view.header().has_records());
            assert_eq!(view.header().criterion, Criterion::ExactZero);
            assert_eq!(view.header().source_id, src.source_id());
            assert_eq!(rep.layers.len(), 6);
            for (l, fx) in rep.layers.iter().zip(src.fixtures()) {
                // The policy never keeps a unit the analyzer found dead for more than it costs.
                assert!(l.pruned_units as usize <= fx.dead_units(), "{}", l.kind);
                assert!(l.pruned_units as usize >= fx.experts[1].dead_units.len(), "{}: the mostly dead expert is pruned", l.kind);
                assert!(l.net_share() > 0.0 && l.net_share() <= (l.dense_bytes - l.compact_bytes) as f64 / l.dense_bytes as f64, "{}", l.kind);
                assert!(l.compact_bytes < l.dense_bytes && l.pruned >= 1, "{}", l.kind);
            }
            assert_eq!(view.stored_record_bytes().unwrap(), rep.compact_bytes());
            let parity = verify_parity(&src, &view, &ParityOptions { per_layer: None, inputs: 3, routes: 6, ..ParityOptions::default() }).unwrap();
            assert_eq!(parity.experts, 36);
            assert!(parity.pruned_experts >= 6 && parity.reference_vs_pruned.outputs == 36 * 3 * 32);
            assert!(parity.reference_vs_pruned.is_bit_exact(), "gated {gated}: {}", parity.reference_vs_pruned);
            assert!(parity.masked_vs_pruned.is_bit_exact() && parity.layer_reference_vs_pruned.is_bit_exact());
            assert_eq!(parity.layer_reference_vs_pruned.outputs, 6 * 3 * 32);
            assert!(parity.holds() && parity.to_markdown().contains("PASS"));
            assert!(rep.to_markdown().contains("lossless (every mask checked") && describe_pack(&view).unwrap().contains("lossless: every mask"));
        }
    }

    #[test]
    fn a_source_is_proved_in_memory_without_a_pack() {
        let src = source(&PayloadKind::ALL, false);
        for granularity in Granularity::ALL {
            let policy = Policy { granularity, ..Policy::default() };
            let all = prove_parity(&src, &policy, &ParityOptions { per_layer: None, routes: 6, ..ParityOptions::default() }).unwrap();
            assert_eq!((all.experts, all.lossless_claimed), (36, true));
            assert!(all.holds() && all.reference_vs_pruned.is_bit_exact() && all.layer_reference_vs_pruned.is_bit_exact(), "{}", all.to_markdown());
            assert!(all.pruned_experts >= 6 && all.compact_bytes < all.dense_bytes);
            // It measures what a repack then stores.
            let (blob, rep) = pack(&src, EXACT, &RepackOptions { policy, ..RepackOptions::default() }).unwrap();
            assert_eq!((all.dense_bytes, all.compact_bytes), (rep.dense_bytes(), rep.compact_bytes()));
            let stored = verify_parity(&src, &PackView::parse(&blob).unwrap(), &ParityOptions { per_layer: None, ..ParityOptions::default() }).unwrap();
            assert_eq!((stored.dense_bytes, stored.compact_bytes), (all.dense_bytes, all.compact_bytes));
        }
        // A sample reads fewer experts; a selection fewer layers.
        let some = prove_parity(&src, &Policy::default(), &ParityOptions { per_layer: Some(2), layers: Some(vec![1, 4]), ..ParityOptions::default() }).unwrap();
        assert_eq!(some.experts, 4);
        assert!(prove_parity(&src, &Policy::default(), &ParityOptions { layers: Some(vec![77]), ..ParityOptions::default() }).is_err());
    }

    #[test]
    fn a_masks_only_pack_proves_the_same_thing_from_the_source() {
        let src = source(&[PayloadKind::Mxfp4, PayloadKind::W25Q2], false);
        let (blob, rep) = pack(&src, EXACT, &RepackOptions { masks_only: true, ..RepackOptions::default() }).unwrap();
        let view = PackView::parse(&blob).unwrap();
        view.verify().unwrap();
        assert!(!view.header().has_records() && view.header().is_lossless());
        assert!(blob.len() < 64 * 1024, "masks and index tables of twelve small experts");
        assert!(rep.compact_bytes() < rep.dense_bytes(), "the report still says what records would shrink to");
        let parity = verify_parity(&src, &view, &ParityOptions::default()).unwrap();
        assert!(parity.holds() && parity.reference_vs_pruned.is_bit_exact());
        assert!(describe_pack(&view).unwrap().contains("masks and index tables only"));
    }

    #[test]
    fn external_masks_carry_a_census_to_another_kind() {
        // The census is run on the checkpoint (MXFP4); the artifact stores the same experts as
        // W25, where those units are not stored zeros.
        let geom = small_geom(PayloadKind::Mxfp4, false);
        let ckpt = FixtureSource::new(vec![("layers.5".into(), LayerFixture::generate(3, PayloadKind::Mxfp4, geom, 6, 9, 0.4))]);
        let artifact = FixtureSource::new(vec![("blk.3.moe.experts".into(), LayerFixture::generate(3, PayloadKind::W25Q2, geom, 6, 10, 0.0))]);
        let unit = RepackOptions { policy: Policy { census: true, ..Policy::default() }, masks_only: true, ..RepackOptions::default() };
        let (census, counted) = pack(&ckpt, EXACT, &unit).unwrap();
        let census = PackView::parse(&census).unwrap();
        assert_eq!(counted.layers[0].pruned_units as usize, ckpt.fixtures()[0].dead_units(), "a census drops no dead unit for what it would cost");
        let (priced, _) = pack(&ckpt, EXACT, &RepackOptions { masks_only: true, ..RepackOptions::default() }).unwrap();
        assert!(PackView::parse(&priced).unwrap().header().pruned_units() < census.header().pruned_units(), "a priced plan leaves scattered units alone");
        // Applied to the W25 records it is refused as lossless …
        let err = pack(&artifact, MaskSource::Pack(&census), &RepackOptions::default()).unwrap_err();
        assert!(matches!(err, PruneError::NotLossless(_)), "{err}");
        // … and accepted as what it is.
        let (blob, rep) = pack(&artifact, MaskSource::Pack(&census), &RepackOptions { allow_lossy: true, ..RepackOptions::default() }).unwrap();
        let view = PackView::parse(&blob).unwrap();
        view.verify().unwrap();
        assert_eq!(view.header().criterion, Criterion::External);
        assert!(!view.header().is_lossless());
        assert!(rep.layers[0].pruned_units > 0 && rep.compact_bytes() < rep.dense_bytes());
        let parity = verify_parity(&artifact, &view, &ParityOptions { per_layer: None, ..ParityOptions::default() }).unwrap();
        assert!(parity.masked_vs_pruned.is_bit_exact(), "the repacker is exact for any mask: {}", parity.masked_vs_pruned);
        assert!(!parity.reference_vs_pruned.is_bit_exact(), "the W25 artifact computed something with those units");
        assert!(parity.holds(), "a pack that does not claim to be lossless is held to the masked reference only");
        // A census for other layers or other shapes is refused.
        let other = FixtureSource::new(vec![("x".into(), LayerFixture::generate(4, PayloadKind::W25Q2, geom, 6, 10, 0.0))]);
        assert!(pack(&other, MaskSource::Pack(&census), &RepackOptions { allow_lossy: true, ..RepackOptions::default() })
            .unwrap_err()
            .to_string()
            .contains("no layer 4"));
    }

    #[test]
    fn an_epsilon_pack_is_lossy_and_says_so() {
        let geom = small_geom(PayloadKind::RawBf16, false);
        let mut fx = LayerFixture::generate(1, PayloadKind::RawBf16, geom, 3, 3, 0.2);
        (0..20).for_each(|u| fx.experts[0].shrink_down(u + 200, 1e-5).unwrap());
        let src = FixtureSource::new(vec![("layers.1".into(), fx)]);
        let eps = MaskSource::Scan { epsilon: Some(1e-3) };
        assert!(matches!(pack(&src, eps, &RepackOptions::default()), Err(PruneError::NotLossless(_))));
        let (blob, _) = pack(&src, eps, &RepackOptions { allow_lossy: true, ..RepackOptions::default() }).unwrap();
        let view = PackView::parse(&blob).unwrap();
        assert_eq!((view.header().criterion, view.header().epsilon, view.header().is_lossless()), (Criterion::Epsilon, 1e-3, false));
        let parity = verify_parity(&src, &view, &ParityOptions { per_layer: None, ..ParityOptions::default() }).unwrap();
        assert!(parity.masked_vs_pruned.is_bit_exact() && !parity.reference_vs_pruned.is_bit_exact());
        assert!(parity.reference_vs_pruned.max_abs_diff < 1e-2, "tiny columns change the output a little: {}", parity.reference_vs_pruned);
        // An epsilon of zero is the exact criterion.
        let (blob, _) = pack(&src, MaskSource::Scan { epsilon: Some(0.0) }, &RepackOptions::default()).unwrap();
        assert_eq!(PackView::parse(&blob).unwrap().header().criterion, Criterion::ExactZero);
    }

    #[test]
    fn the_routed_check_sums_what_the_layers_sum() {
        // The pack drops units with weights so small that they change only some of the sums, by a rounding.
        // How many it changes depends on the tokens, their weights, the experts and the order of these.
        let small = [PayloadKind::RawBf16, PayloadKind::RawF32].map(|kind| {
            let mut fx = LayerFixture::generate(kind as u32, kind, small_geom(kind, false), 5, 41, 0.3);
            fx.experts.iter_mut().for_each(|e| (100..140).for_each(|u| e.shrink_down(u, 1e-9).unwrap()));
            (format!("layers.{kind}"), fx)
        });
        let src = FixtureSource::new(small.into());
        let lossy = RepackOptions { allow_lossy: true, ..RepackOptions::default() };
        let (blob, _) = pack(&src, MaskSource::Scan { epsilon: Some(1e-6) }, &lossy).unwrap();
        let view = PackView::parse(&blob).unwrap();
        // More than are in memory at a time, and at the end a few that do not fill it.
        let tokens = 2 * TOKENS_AT_ONCE + 5;
        let mut expected = Parity::default();
        for (li, layer) in src.layers().iter().enumerate() {
            let spec = spec_for(layer.kind, layer.geom).unwrap();
            let stored = masks_of(&view, layer).unwrap();
            let (mut dense, mut pruned) = (DenseLayer { experts: Vec::new() }, PrunedLayer { experts: Vec::new() });
            for e in 0..5 {
                let (mut record, x) = (Vec::new(), stored.expert(e).unwrap());
                src.read(li, e, Parts::All, &mut record).unwrap();
                dense.experts.push(DenseExpert::new(spec, &record).unwrap());
                pruned.experts.push(PrunedExpert::new(spec, x.record().unwrap(), &x.mask_words(), &x.ait()).unwrap());
            }
            let mut rng = Rng::new(9 ^ 0xA11 ^ ((layer.layer_id as u64) << 32));
            for _ in 0..tokens {
                let x = input(&mut rng, layer.geom.d_in);
                let routes: Vec<Route> = (0..5).map(|e| (e, 0.05 + 0.4 * rng.uniform())).collect();
                expected.merge(&Parity::compare(&dense.forward(&x, &routes).unwrap(), &pruned.forward(&x, &routes).unwrap()));
            }
        }
        assert!(expected.outputs == 2 * tokens * 32 && (expected.outputs / 10..expected.outputs / 2).contains(&expected.mismatched), "{expected}");
        for threads in [1, 4] {
            let opts = ParityOptions { per_layer: None, inputs: tokens, routes: 5, seed: 9, threads, ..ParityOptions::default() };
            assert_eq!(verify_parity(&src, &view, &opts).unwrap().layer_reference_vs_pruned, expected, "{threads} threads");
        }
        // One expert alone, or none, is not a sum of several.
        for routes in [0, 1] {
            let alone = verify_parity(&src, &view, &ParityOptions { routes, ..ParityOptions::default() }).unwrap();
            assert_eq!(alone.layer_reference_vs_pruned.outputs, 0);
        }
    }

    #[test]
    fn a_pack_is_tied_to_its_source_and_to_the_selection() {
        let src = source(&[PayloadKind::Mxfp4, PayloadKind::RawF16], false);
        let (blob, rep) = pack(&src, EXACT, &RepackOptions { layers: Some(vec![1]), ..RepackOptions::default() }).unwrap();
        let view = PackView::parse(&blob).unwrap();
        assert_eq!((view.header().layer_count, rep.layers[0].layer_id, rep.layers[0].kind), (1, 1, PayloadKind::RawF16));
        assert!(verify_parity(&src, &view, &ParityOptions::default()).unwrap().holds());
        assert!(pack(&src, EXACT, &RepackOptions { layers: Some(vec![7]), ..RepackOptions::default() }).is_err());
        assert!(verify_parity(&src, &view, &ParityOptions { layers: Some(vec![0]), ..ParityOptions::default() }).is_err(), "layer 0 is not in the pack");
        // Another source with the same shapes: the record checksums differ.
        let other = FixtureSource::new(vec![
            ("a".into(), LayerFixture::generate(0, PayloadKind::Mxfp4, small_geom(PayloadKind::Mxfp4, false), 6, 77, 0.3)),
            ("b".into(), LayerFixture::generate(1, PayloadKind::RawF16, small_geom(PayloadKind::RawF16, false), 6, 78, 0.3)),
        ]);
        assert!(matches!(verify_parity(&other, &view, &ParityOptions::default()), Err(PruneError::Checksum(_))));
    }

    #[test]
    fn a_pack_that_is_larger_than_its_dense_records_is_reported_as_that() {
        // Every plane of a compact record is padded to 128 B and those of a `.splug` record are not. With
        // nothing dead, a tiny expert gets larger, and the report has to say so and not wrap below zero.
        let geom = FfnGeom::new(64, 32, 8);
        let experts = vec![ExpertFixture::generate(PayloadKind::Mxfp4, geom, 1, &Planted::none())];
        let src = FixtureSource::new(vec![("layers.0".into(), LayerFixture { layer_id: 0, kind: PayloadKind::Mxfp4, geom, experts })]);
        let (_, rep) = pack(&src, EXACT, &RepackOptions::default()).unwrap();
        assert_eq!((rep.dense_bytes(), rep.compact_bytes()), (1360, 1536));
        let text = rep.to_markdown();
        assert!(text.contains("| 1360 | 1536 | -12.941% | -12.941% |") && text.contains("1360 → 1536 bytes (-12.941% removed)"), "{text}");
    }

    #[test]
    fn a_parity_check_of_nothing_is_refused() {
        // No output differs among none. That is not what PASS means.
        let src = source(&[PayloadKind::Mxfp4], false);
        let (blob, _) = pack(&src, EXACT, &RepackOptions::default()).unwrap();
        let view = PackView::parse(&blob).unwrap();
        for nothing in [ParityOptions { inputs: 0, ..ParityOptions::default() }, ParityOptions { per_layer: Some(0), ..ParityOptions::default() }] {
            for checked in [verify_parity(&src, &view, &nothing), prove_parity(&src, &Policy::default(), &nothing)] {
                assert!(matches!(&checked, Err(PruneError::Invalid(m)) if m.contains("proves nothing")), "{nothing:?}: {checked:?}");
            }
        }
    }

    #[test]
    fn a_gated_expert_keeps_the_units_whose_rows_are_not_finite() {
        for kind in PayloadKind::ALL.into_iter().filter(|k| k.supports_gate()) {
            let mut layer = LayerFixture::generate(1, kind, small_geom(kind, true), 4, 23, 0.3);
            // Expert 1 has blocks 0 to 2 dead: a NaN in the up_proj row of unit 70 and in the gate_proj row
            // of unit 130, whose down_proj columns are exactly zero.
            layer.experts[1].poison_row(70, false);
            layer.experts[1].poison_row(130, true);
            let dead = layer.dead_units() as u64;
            let src = FixtureSource::new(vec![("layers.1".into(), layer)]);
            let census = RepackOptions { policy: Policy { census: true, ..Policy::default() }, ..RepackOptions::default() };
            let (blob, rep) = pack(&src, EXACT, &census).unwrap();
            let view = PackView::parse(&blob).unwrap();
            let mask = view.layer(0).unwrap().expert(1).unwrap().live_mask().unwrap();
            assert!(mask.is_live(70) && mask.is_live(130) && !mask.is_live(71), "{kind}");
            assert_eq!(rep.layers[0].pruned_units, dead - 2, "{kind}: every other dead unit goes");
            // The pack says that it is lossless, and is held to it.
            let all = ParityOptions { per_layer: None, ..ParityOptions::default() };
            let verified = verify_parity(&src, &view, &all).unwrap();
            assert!(verified.lossless_claimed && verified.holds(), "{kind}: {}", verified.to_markdown());
            let proved = prove_parity(&src, &Policy::default(), &all).unwrap();
            assert!(proved.holds(), "{kind}: {}", proved.to_markdown());
        }
    }

    #[test]
    fn a_lossy_mask_does_not_drop_a_column_that_is_not_finite() {
        // The masks are those of another checkpoint. There the column of unit 70 of expert 1 is zero, and
        // here it holds a NaN: every output of the dense record is NaN, and none of a pruned one would be.
        for kind in PayloadKind::ALL {
            let layer = LayerFixture::generate(1, kind, small_geom(kind, false), 4, 29, 0.3);
            let mut other = layer.clone();
            other.experts[1].poison_down(70);
            let policy = Policy { census: true, ..Policy::default() };
            let (blob, _) = pack(&FixtureSource::new(vec![("layers.1".into(), layer)]), EXACT, &RepackOptions { policy, ..RepackOptions::default() }).unwrap();
            let masks = PackView::parse(&blob).unwrap();
            assert!(!masks.layer(0).unwrap().expert(1).unwrap().live_mask().unwrap().is_live(70), "{kind}");
            let src = FixtureSource::new(vec![("layers.1".into(), other)]);
            for masks_only in [false, true] {
                let opts = RepackOptions { policy, masks_only, allow_lossy: true, ..RepackOptions::default() };
                let e = pack(&src, MaskSource::Pack(&masks), &opts).unwrap_err();
                assert!(matches!(&e, PruneError::Invalid(m) if m.contains("layers.1 expert 1: ") && m.contains("cannot be dropped")), "{kind}: {e}");
            }
        }
    }

    /// A source that answers for some experts of every layer with an error, and counts what it is asked for.
    /// The first of these experts is the last to fail.
    struct Faulty {
        source: FixtureSource,
        experts: Vec<u32>,
        error: PruneError,
        reads: AtomicUsize,
        failed: AtomicUsize,
    }

    impl Faulty {
        fn new(source: FixtureSource, experts: &[u32], error: PruneError) -> Faulty {
            Faulty { source, experts: experts.to_vec(), error, reads: AtomicUsize::new(0), failed: AtomicUsize::new(0) }
        }

        /// Waits until the others have failed, and a little longer, so that their failure is known by then.
        fn wait_for_the_others(&self) {
            let others = self.experts.len() - 1;
            let deadline = Instant::now() + Duration::from_secs(10);
            while self.failed.load(Ordering::Relaxed) < others && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            std::thread::sleep(Duration::from_millis(50 * others as u64));
        }
    }

    impl ExpertSource for Faulty {
        fn describe(&self) -> String {
            self.source.describe()
        }

        fn layers(&self) -> &[SourceLayer] {
            self.source.layers()
        }

        fn read(&self, layer: usize, expert: u32, parts: Parts, record: &mut Vec<u8>) -> Result<()> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            if self.experts.contains(&expert) {
                if expert == self.experts[0] {
                    self.wait_for_the_others();
                }
                self.failed.fetch_add(1, Ordering::Relaxed);
                return Err(self.error.clone());
            }
            self.source.read(layer, expert, parts, record)
        }

        fn source_id(&self) -> [u8; 16] {
            self.source.source_id()
        }
    }

    #[test]
    fn a_failure_says_which_expert_it_was_and_keeps_its_class() {
        // A disk that fails under expert 2 is an I/O error, and not an invalid checkpoint.
        let (blob, _) = pack(&source(&[PayloadKind::Mxfp4], false), EXACT, &RepackOptions::default()).unwrap();
        let view = PackView::parse(&blob).unwrap();
        let classes: [fn(String) -> PruneError; 3] = [PruneError::Io, PruneError::Truncated, PruneError::Unsupported];
        for class in classes {
            let src = Faulty::new(source(&[PayloadKind::Mxfp4], false), &[2], class("as it was".into()));
            let all = ParityOptions { per_layer: None, ..ParityOptions::default() };
            let said = class("layers.0 expert 2: as it was".into());
            assert_eq!(repack_to(&src, EXACT, Cursor::new(Vec::new()), &RepackOptions::default()).unwrap_err(), said);
            assert_eq!(verify_parity(&src, &view, &all).unwrap_err(), said);
            assert_eq!(prove_parity(&src, &Policy::default(), &all).unwrap_err(), said);
            assert_eq!(analyze(&src, &AnalyzeOptions::default()).unwrap_err(), said);
        }
    }

    #[test]
    fn of_several_failures_the_first_expert_is_named_whichever_failed_first() {
        // The same damaged file gives the same message on every run and with any number of threads.
        let layers = || source(&[PayloadKind::Mxfp4], false);
        let (blob, _) = pack(&layers(), EXACT, &RepackOptions::default()).unwrap();
        let view = PackView::parse(&blob).unwrap();
        let said = PruneError::Io("layers.0 expert 1: as it was".into());
        for threads in [2, 4] {
            let src = || Faulty::new(layers(), &[1, 5], PruneError::Io("as it was".into()));
            let opts = RepackOptions { threads, ..RepackOptions::default() };
            let all = ParityOptions { per_layer: None, threads, ..ParityOptions::default() };
            assert_eq!(repack_to(&src(), EXACT, Cursor::new(Vec::new()), &opts).unwrap_err(), said, "repack, {threads} threads");
            assert_eq!(verify_parity(&src(), &view, &all).unwrap_err(), said, "verify, {threads} threads");
            assert_eq!(prove_parity(&src(), &Policy::default(), &all).unwrap_err(), said, "prove, {threads} threads");
            assert_eq!(analyze(&src(), &AnalyzeOptions { threads, ..AnalyzeOptions::default() }).unwrap_err(), said, "analyze, {threads} threads");
        }
    }

    #[test]
    fn a_pack_that_does_not_know_the_checksum_of_its_source_is_still_proved() {
        // §5.4 of the design: `source_crc32c` is 0 if it is not known.
        let src = source(&[PayloadKind::Mxfp4], false);
        let fx = &src.fixtures()[0];
        let layer = LayerSpec { layer_id: 0, kind: fx.kind, geom: fx.geom, n_experts: 6, aux: 0 };
        let all = ParityOptions { per_layer: None, ..ParityOptions::default() };
        let packed = |crc: u32| {
            let mut writer = PackWriter::new(Cursor::new(Vec::new()), &[layer], PackOptions::default()).unwrap();
            for e in &fx.experts {
                writer.push(&PrunePlan::dense(fx.kind, fx.geom).unwrap(), Some(&e.record), crc).unwrap();
            }
            writer.finish().unwrap().0.into_inner()
        };
        let report = verify_parity(&src, &PackView::parse(&packed(0)).unwrap(), &all).unwrap();
        assert!(report.experts == 6 && report.holds() && report.reference_vs_pruned.is_bit_exact(), "{}", report.to_markdown());
        // One that is known has to agree.
        let e = verify_parity(&src, &PackView::parse(&packed(1)).unwrap(), &all).unwrap_err();
        assert!(matches!(&e, PruneError::Checksum(m) if m.contains("layers.0 expert 0")), "{e}");
    }

    #[test]
    fn a_selection_names_layers_that_exist() {
        // Of layers 1 and 7 there is only the first. A run over that one would look like what was asked for.
        let src = source(&[PayloadKind::Mxfp4, PayloadKind::RawF16], false);
        let (blob, _) = pack(&src, EXACT, &RepackOptions::default()).unwrap();
        let view = PackView::parse(&blob).unwrap();
        for ids in [vec![1, 7], vec![7]] {
            let layers = Some(ids);
            let parity = ParityOptions { layers: layers.clone(), ..ParityOptions::default() };
            let refusals = [
                pack(&src, EXACT, &RepackOptions { layers: layers.clone(), ..RepackOptions::default() }).err(),
                verify_parity(&src, &view, &parity).err(),
                prove_parity(&src, &Policy::default(), &parity).err(),
                analyze(&src, &AnalyzeOptions { layers, ..AnalyzeOptions::default() }).err(),
            ];
            for refusal in refusals {
                assert!(matches!(&refusal, Some(PruneError::Invalid(m)) if m.contains("no layer 7") && m.contains("0, 1")), "{refusal:?}");
            }
        }
        // An empty selection is no selection of everything either.
        assert!(prove_parity(&src, &Policy::default(), &ParityOptions { layers: Some(vec![]), ..ParityOptions::default() }).is_err());
    }

    #[test]
    fn a_mask_pack_is_held_against_every_layer_before_an_expert_is_read() {
        // The masks are those of layer 0. Layer 1 comes hours later in a real model, and by then the
        // records of layer 0 would be written for nothing.
        let both = [PayloadKind::Mxfp4, PayloadKind::RawF16];
        let (first, _) = pack(&source(&both, false), EXACT, &RepackOptions { layers: Some(vec![0]), masks_only: true, ..RepackOptions::default() }).unwrap();
        let masks = PackView::parse(&first).unwrap();
        let src = Faulty::new(source(&both, false), &[], PruneError::invalid("unused"));
        let e = repack_to(&src, MaskSource::Pack(&masks), Cursor::new(Vec::new()), &RepackOptions::default()).unwrap_err();
        assert!(e.to_string().contains("the mask pack has no layer 1"), "{e}");
        assert_eq!(src.reads.load(Ordering::Relaxed), 0);
        // For the layer it has, it is taken.
        assert!(
            repack_to(&src, MaskSource::Pack(&masks), Cursor::new(Vec::new()), &RepackOptions { layers: Some(vec![0]), ..RepackOptions::default() }).is_ok()
        );
    }

    #[test]
    fn a_pack_and_a_source_with_different_sign_masks_are_not_compared() {
        // The rotation of W25 is part of what the codes mean: with another sign mask they are another expert.
        let src = source(&[PayloadKind::W25Q2], false);
        let fx = &src.fixtures()[0];
        let layer = LayerSpec { layer_id: 0, kind: fx.kind, geom: fx.geom, n_experts: 6, aux: !crate::numerics::W25_SIGN_MASK };
        let mut writer = PackWriter::new(Cursor::new(Vec::new()), &[layer], PackOptions { store_records: false, ..PackOptions::default() }).unwrap();
        for e in &fx.experts {
            writer.push(&PrunePlan::dense(fx.kind, fx.geom).unwrap(), None, crc32c::crc32c(&e.record)).unwrap();
        }
        let blob = writer.finish().unwrap().0.into_inner();
        let e = verify_parity(&src, &PackView::parse(&blob).unwrap(), &ParityOptions::default()).unwrap_err();
        assert!(e.to_string().contains("sign mask"), "{e}");
    }

    #[test]
    fn a_pack_file_is_written_atomically_and_reads_back_through_a_mapping() {
        let dir = std::env::temp_dir().join(format!("sparkplug-prune-pipeline-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = source(&[PayloadKind::W25Q2, PayloadKind::Int4G32T16], false);
        let dst = dir.join("experts.spprmask");
        let rep = repack(&src, EXACT, &dst, &RepackOptions::default()).unwrap();
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no temporary file is left behind");
        assert_eq!(std::fs::metadata(&dst).unwrap().len(), rep.header.file_bytes);
        let mapped = crate::mmap::MappedPack::open(&dst).unwrap();
        let view = mapped.view().unwrap();
        view.verify().unwrap();
        assert_eq!(view.header(), &rep.header);
        let x = view.layer(0).unwrap().expert(1).unwrap();
        assert!(x.mask_words_zero_copy().is_some(), "a mapping is page-aligned: the mask words are read in place");
        assert_eq!(x.mask_words_zero_copy().unwrap(), &x.mask_words()[..]);
        assert!(verify_parity(&src, &view, &ParityOptions::default()).unwrap().holds());
        // A failed repack leaves neither the file nor a temporary behind.
        let bad = dir.join("bad.spprmask");
        assert!(repack(&src, EXACT, &bad, &RepackOptions { layers: Some(vec![99]), ..RepackOptions::default() }).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
