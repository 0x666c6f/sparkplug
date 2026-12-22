//! Batched calls over 4, 8 and 16 slots, each slot held byte for byte to the calls it has alone.
//!
//! A case is drawn from a seed: the dimensions, and one conversation per slot, with its state, its
//! control block and its input rows — random also where the conversation has nothing yet, so that
//! reading there shows. [`World`] lays conversations out as a step program finds them, and
//! [`World::calls`] is a small step program over them: every family that finds a slot by the entry
//! of a row, each reading what the ones before it wrote. The same code runs many conversations in
//! one program and one of them alone, so there is no second implementation of what a slot should
//! hold: it is what the same calls leave when no other slot is there.
use std::collections::BTreeMap;

use super::k11::encode_kv_row;
use super::*;
use crate::geometry::{GdpGeom, GroupsLayout};
use crate::numerics::{f32_bytes, f32_to_bf16_bytes, f32_to_f16_bytes};
use crate::speculation::WindowShape;
use crate::tree::{SpkTreeCommitArgs, SpkTreeWindow, TreeCall};
use crate::weights::TensorFormat;

/// SplitMix64.
struct Rng(u64);

impl Rng {
    /// The numbers behind one array of one conversation: the same wherever it is laid out.
    fn of(seed: u64, name: &str, who: usize) -> Rng {
        let mut r = Rng(seed);
        for x in name.bytes().map(u64::from).chain([who as u64]) {
            r.0 = r.next() ^ x;
        }
        r
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// One of `lo ..= hi`.
    fn within(&mut self, lo: u32, hi: u32) -> u32 {
        lo + (self.next() % (hi - lo + 1) as u64) as u32
    }
    /// `n` numbers in `[-1, 1)`.
    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| (self.next() >> 40) as f32 / (1 << 23) as f32 - 1.0).collect()
    }
    fn bf16(&mut self, n: usize) -> Vec<u8> {
        f32_to_bf16_bytes(&self.floats(n))
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.within(0, i as u32) as usize);
        }
    }
}

const MIXERS: usize = 2;
const LAYERS: usize = 2;
/// Width of the heads' input: the Q2 screen's group.
const HEAD_D: usize = 64;
const DRAFT_VOCAB: usize = 16;

/// The dimensions of a case.
#[derive(Debug, Clone)]
struct Shape {
    window: u32,
    d: usize,
    g: GdpGeom,
    ring_entries: u32,
    q_heads: u32,
    head_dim: u32,
    idx_heads: u32,
    idx_dim: u32,
    topk: u32,
    capacity: u32,
    /// Conversations have at least this many positions.
    history: u32,
    experts: u32,
    routes: u32,
    vocab: usize,
    cap: u32,
    /// K14 samples from the screen's candidates, or from the full logits.
    screened: bool,
}

impl Shape {
    fn draw(r: &mut Rng) -> Shape {
        let window = r.within(1, 4);
        Shape {
            window,
            d: 2 * r.within(4, 12) as usize,
            g: GdpGeom { heads: r.within(1, 3), key_dim: r.within(2, 8), value_dim: r.within(1, 6), householder: r.within(1, 3) },
            ring_entries: window + r.within(1, 3),
            q_heads: r.within(1, 3),
            // One scale per 128 dimensions: now and then a second one.
            head_dim: if r.within(0, 5) == 0 { 136 } else { r.within(4, 20) },
            idx_heads: r.within(1, 2),
            idx_dim: r.within(4, 12),
            topk: r.within(1, 6),
            capacity: r.within(16, 40),
            history: 0,
            experts: r.within(4, 8),
            routes: r.within(2, 3),
            vocab: 16 * r.within(1, 3) as usize,
            cap: r.within(3, 12),
            screened: r.within(0, 1) == 0,
        }
    }

    /// A shape in which no array is too small to tell two entries apart.
    fn telling(screened: bool) -> Shape {
        Shape {
            window: 3,
            d: 16,
            g: GdpGeom { heads: 2, key_dim: 6, value_dim: 4, householder: 2 },
            ring_entries: 4,
            q_heads: 2,
            head_dim: 12,
            idx_heads: 2,
            idx_dim: 8,
            topk: 4,
            capacity: 48,
            history: 16,
            experts: 8,
            routes: 3,
            vocab: 48,
            cap: 12,
            screened,
        }
    }
}

/// Conversations in memory: those of a program, entry by entry, and idle ones in slots beside it.
struct World<'a> {
    b: ReferenceBackend,
    s: &'a Shape,
    /// The conversation of each entry; its slot has the same number.
    who: Vec<usize>,
    /// The arrays with a part for every entry: address, and bytes of a part.
    arrays: BTreeMap<&'static str, (Dev, u64)>,
    weights: BTreeMap<&'static str, Dev>,
    /// The state allocations of every conversation, the idle ones included.
    state: BTreeMap<usize, Vec<(Dev, u64)>>,
    ctl: Dev,
    records: Dev,
}

/// What a conversation looks like in a world: names and bytes.
type Looks = Vec<(String, Vec<u8>)>;

impl<'a> World<'a> {
    fn new(s: &'a Shape, seed: u64, who: &[usize], idle: &[usize]) -> World<'a> {
        let n = who.len() as u64;
        let mut b = ReferenceBackend::new();
        let ctl = b.alloc(n * SpkStepCtl::BYTES as u64, MemClass::Control).unwrap().dev;
        let records = b.alloc(n * SpkSlotView::BYTES as u64, MemClass::Control).unwrap().dev;
        let mut w = World { b, s, who: who.to_vec(), arrays: BTreeMap::new(), weights: BTreeMap::new(), state: BTreeMap::new(), ctl, records };
        for &c in who.iter().chain(idle) {
            w.settle(seed, c);
        }
        for (e, &c) in who.iter().enumerate() {
            w.set_ctl(e, &w.first_ctl(seed, c));
            w.set_record(e, c);
        }
        w.lay_out(seed);
        w
    }

    /// The state of conversation `c`: random up to the end of its slot.
    fn settle(&mut self, seed: u64, c: usize) {
        let s = self.s;
        let mut own = vec![];
        let mut put = |b: &mut ReferenceBackend, bytes: Vec<u8>| {
            let buf = b.alloc(bytes.len() as u64, MemClass::State).unwrap();
            b.write(buf.dev, &bytes).unwrap();
            own.push((buf.dev, buf.bytes));
        };
        for name in ["kv0", "kv1"] {
            let mut r = Rng::of(seed, name, c);
            let hd = s.head_dim as usize;
            put(&mut self.b, (0..s.capacity).flat_map(|_| encode_kv_row(&r.floats(hd), &r.floats(hd))).collect());
        }
        for name in ["keys0", "keys1"] {
            let mut r = Rng::of(seed, name, c);
            let key = |x: Vec<f32>| {
                let (codes, scale) = common::fp8_quant(&x);
                [codes, scale.to_le_bytes().to_vec()].concat()
            };
            put(&mut self.b, (0..s.capacity).flat_map(|_| key(r.floats(s.idx_dim as usize))).collect());
        }
        let mut r = Rng::of(seed, "ring", c);
        let mixer = |r: &mut Rng| [f32_bytes(&r.floats(s.g.recurrent_bytes() as usize / 4)), r.bf16(s.g.conv_bytes() as usize / 2)].concat();
        put(&mut self.b, (0..s.ring_entries as usize * MIXERS).flat_map(|_| mixer(&mut r)).collect());
        self.state.insert(c, own);
    }

    fn first_ctl(&self, seed: u64, c: usize) -> SpkStepCtl {
        let (s, mut r) = (self.s, Rng::of(seed, "ctl", c));
        // Room for the window, for the drafts after it, and now and then for nothing else.
        let last = s.capacity - 2 * s.window;
        let position = if r.within(0, 3) == 0 { last } else { r.within(s.history, last) } as u64;
        let warm = r.within(0, 1) == 1;
        SpkStepCtl {
            request_seed: r.next(),
            position,
            context_len: position,
            rows: s.window,
            k_drafts: r.within(0, s.window - 1),
            window_ids: std::array::from_fn(|_| r.within(0, s.vocab as u32 - 1)),
            slot_of_row: [c as u32; 8],
            temperature: if warm { 0.8 } else { 0.0 },
            min_p: if warm { 0.05 } else { 0.0 },
            n_stop_ids: 1,
            stop_ids: std::array::from_fn(|_| r.within(0, s.vocab as u32 - 1)),
            ring_base: r.within(0, s.ring_entries - 1),
            slot_id: c as u32,
            active_routes: r.within(0, 9),
            ..Default::default()
        }
    }

    fn set_ctl(&mut self, entry: usize, c: &SpkStepCtl) {
        self.b.write(self.ctl + (entry * SpkStepCtl::BYTES) as u64, &c.to_bytes()).unwrap();
    }

    /// The slot record of `entry` names the state of conversation `c`.
    fn set_record(&mut self, entry: usize, c: usize) {
        let (s, own) = (self.s, &self.state[&c]);
        let mut v = SpkSlotView {
            ring: own[2 * LAYERS].0,
            capacity_tokens: s.capacity as u64,
            kv_layers: LAYERS as u32,
            ring_entries: s.ring_entries,
            recurrent_bytes: MIXERS as u64 * s.g.state_bytes(),
            ..Default::default()
        };
        for l in 0..LAYERS {
            (v.kv_rows[l], v.index_keys[l]) = (own[l].0, own[LAYERS + l].0);
        }
        self.b.write(self.records + (entry * SpkSlotView::BYTES) as u64, &v.to_bytes()).unwrap();
    }

    /// The weights, once, and the rows of every array, entry by entry: inputs from the numbers of
    /// their conversation, outputs from a pattern no kernel writes.
    fn lay_out(&mut self, seed: u64) {
        let (s, e) = (self.s, self.s.window as usize);
        let g = s.g;
        let (hd, ih, idim) = (s.head_dim as usize, s.idx_heads as usize, s.idx_dim as usize);
        let (nrow, width) = ((g.heads * (1 + g.householder)) as usize, (g.conv_channels() + g.o_dim()) as usize);
        for (name, n) in [
            ("table", s.vocab * s.d),
            ("decay_beta", nrow * s.d),
            ("conv", 4 * g.conv_channels() as usize),
            ("decay_params", 2 * g.heads as usize),
            ("o_norm", g.o_dim() as usize),
            ("wk_wp", (idim + ih) * s.d),
            ("q_norm", 2 * s.d),
            ("k_norm", 2 * idim),
            ("head", s.vocab * HEAD_D),
            ("draft_head", DRAFT_VOCAB * HEAD_D),
        ] {
            let bytes = Rng::of(seed, name, 0).bf16(n);
            self.weight(name, &bytes);
        }
        let mut r = Rng::of(seed, "q2", 0);
        let codes: Vec<u8> = (0..s.vocab * HEAD_D / 4).map(|_| r.next() as u8).collect();
        let params: Vec<u8> = (0..s.vocab).flat_map(|_| f32_to_f16_bytes(&r.floats(2))).collect();
        self.weight("q2_codes", &codes);
        self.weight("q2_params", &params);
        self.weight("bias", &f32_bytes(&vec![0.0; s.experts as usize]));
        self.weight("shortlist", &(0..DRAFT_VOCAB as u32).flat_map(|i| (3 * i).to_le_bytes()).collect::<Vec<_>>());

        // Rows of a window, and rows of the one-row passes of the drafter.
        let qkv = (s.q_heads as usize + 2) * hd;
        for (name, values) in [
            ("u0", e * width),
            ("u1", e * width),
            ("qkv0", e * qkv),
            ("qkv1", e * qkv),
            ("q_idx0", e * ih * idim),
            ("q_idx1", e * ih * idim),
            ("fin", e * HEAD_D),
            ("draft_x", s.d),
            ("draft_qkv", qkv),
            ("draft_q_idx", ih * idim),
        ] {
            self.array(name, &mut |c| Rng::of(seed, name, c).bf16(values));
        }
        self.array("route_logits", &mut |c| f32_bytes(&Rng::of(seed, "route_logits", c).floats(e * s.experts as usize)));
        let (out, attn, topk) = (2 * g.o_dim() as usize, 2 * s.q_heads as usize * hd, 4 * s.topk as usize);
        for (name, bytes) in [
            ("x", e * 2 * s.d),
            ("route_ids", e * 4 * s.routes as usize),
            ("route_weights", e * 4 * s.routes as usize),
            ("out0", e * out),
            ("out1", e * out),
            ("head_w0", e * 4 * ih),
            ("head_w1", e * 4 * ih),
            ("x_ln0", e * 2 * s.d),
            ("x_ln1", e * 2 * s.d),
            ("sel0", e * topk),
            ("sel1", e * topk),
            ("attn0", e * attn),
            ("attn1", e * attn),
            ("logits", e * 4 * s.vocab),
            ("approx", e * 4 * s.vocab),
            ("cand_ids", e * 4 * s.cap as usize),
            ("cand_logits", e * 4 * s.cap as usize),
            ("sampled", e * 4),
            ("commit", 2 * HEAD_D),
            ("draft_logits", 4 * DRAFT_VOCAB),
            ("draft_head_w", 4 * ih),
            ("draft_x_ln", 2 * s.d),
            ("draft_sel", topk),
            ("draft_attn", attn),
        ] {
            self.array(name, &mut |_| vec![0xEE; bytes]);
        }
        // Routes grouped by expert, over all rows: the one output that is nobody's.
        let groups = GroupsLayout::new(s.experts, self.who.len() as u32 * s.window, s.routes).bytes();
        let groups = self.b.alloc(groups, MemClass::Scratch).unwrap().dev;
        self.weights.insert("groups", groups);
    }

    /// Weights are in state memory, where a store that uploads its tensors puts them: every slot
    /// reads them, and they belong to none.
    fn weight(&mut self, name: &'static str, bytes: &[u8]) {
        let dev = self.b.alloc(bytes.len() as u64, MemClass::State).unwrap().dev;
        self.b.write(dev, bytes).unwrap();
        self.weights.insert(name, dev);
    }

    fn array(&mut self, name: &'static str, part: &mut dyn FnMut(usize) -> Vec<u8>) {
        let parts: Vec<Vec<u8>> = self.who.iter().map(|&c| part(c)).collect();
        let dev = self.b.alloc(parts.iter().map(|p| p.len() as u64).sum(), MemClass::Scratch).unwrap().dev;
        self.b.write(dev, &parts.concat()).unwrap();
        self.arrays.insert(name, (dev, parts[0].len() as u64));
    }

    /// The program, as the hybrid's step runs these families: `entry_rows` 0 with one entry.
    fn calls(&self) -> Vec<OwnedCall> {
        let (s, g, n) = (self.s, self.s.g, self.who.len() as u32);
        let entry_rows = |window: u32| if n > 1 { window } else { 0 };
        let rows = n * s.window;
        let at = |name: &str| self.arrays[name].0;
        let w = |name: &str| self.weights[name];
        let bf16 = |dev: Dev, n: u32, k: usize| SpkWeight {
            dev,
            bytes: n as u64 * k as u64 * 2,
            format: TensorFormat::RawBf16 as u32,
            n,
            k: k as u32,
            ..Default::default()
        };
        let dsa = |window: u32, kv_layer: u32, [qkv, x, q_idx, head_w, x_ln, sel]: [&str; 6]| {
            OwnedCall::DsaIndex(SpkDsaIndexArgs {
                qkv: at(qkv),
                x: at(x),
                q_idx: at(q_idx),
                wk_wp: bf16(w("wk_wp"), s.idx_dim + s.idx_heads, s.d),
                q_norm: w("q_norm"),
                k_norm: w("k_norm"),
                head_w: at(head_w),
                x_ln: at(x_ln),
                sel: at(sel),
                ctl: self.ctl,
                slot: self.records,
                ops: SPK_DSA_APPEND | SPK_DSA_TOPK,
                rows: n * window,
                kv_layer,
                topk: s.topk,
                from_ctl: 1,
                q_heads: s.q_heads,
                head_dim: s.head_dim,
                idx_heads: s.idx_heads,
                idx_dim: s.idx_dim,
                entry_rows: entry_rows(window),
                ..Default::default()
            })
        };
        let smqa = |window: u32, kv_layer: u32, [qkv, sel, out]: [&str; 3]| {
            OwnedCall::SmqaAttend(SpkSmqaArgs {
                qkv: at(qkv),
                sel: at(sel),
                out: at(out),
                ctl: self.ctl,
                slot: self.records,
                rows: n * window,
                kv_layer,
                heads: s.q_heads,
                head_dim: s.head_dim,
                topk: s.topk,
                entry_rows: entry_rows(window),
                ..Default::default()
            })
        };
        let gdp = |mixer: u64, u: &str, out: &str| {
            OwnedCall::GdpDecode(SpkGdpDecodeArgs {
                u: at(u),
                x: at("x"),
                out: at(out),
                decay_beta: w("decay_beta"),
                conv: w("conv"),
                decay_params: w("decay_params"),
                o_norm_weight: w("o_norm"),
                ctl: self.ctl,
                slot: self.records,
                ring_offset: mixer * g.state_bytes(),
                rows,
                heads: g.heads,
                key_dim: g.key_dim,
                value_dim: g.value_dim,
                householder: g.householder,
                d_model: s.d as u32,
                entry_rows: entry_rows(s.window),
                ..Default::default()
            })
        };
        let block = SpkStepCtl::BYTES as u32;
        vec![
            // The windows' embeddings, and routes whose count goes to each entry's block.
            OwnedCall::EmbedGather(SpkEmbedGatherArgs {
                ctl: self.ctl,
                table: bf16(w("table"), s.vocab as u32, s.d),
                plain: at("x"),
                rows,
                d_model: s.d as u32,
                entry_rows: entry_rows(s.window),
                ..Default::default()
            }),
            OwnedCall::RouterTopk(SpkRouterArgs {
                gate: SpkWeight { n: s.experts, ..Default::default() },
                bias: w("bias"),
                logits_in: at("route_logits"),
                ids: at("route_ids"),
                weights: at("route_weights"),
                groups: w("groups"),
                ctl: self.ctl,
                routed_scale: 1.0,
                cum_mass: 0.7,
                top_k: s.routes,
                min_k: 1,
                prune: 1,
                rows,
                entry_rows: entry_rows(s.window),
                ..Default::default()
            }),
            // The slots' state: both mixers' rings, both layers' KV rows and keys.
            gdp(0, "u0", "out0"),
            dsa(s.window, 0, ["qkv0", "x", "q_idx0", "head_w0", "x_ln0", "sel0"]),
            smqa(s.window, 0, ["qkv0", "sel0", "attn0"]),
            gdp(1, "u1", "out1"),
            dsa(s.window, 1, ["qkv1", "x", "q_idx1", "head_w1", "x_ln1", "sel1"]),
            smqa(s.window, 1, ["qkv1", "sel1", "attn1"]),
            // The head, sampling and the commit.
            OwnedCall::HeadScreen(SpkHeadArgs {
                head: bf16(w("head"), s.vocab as u32, HEAD_D),
                q2_codes: SpkWeight { dev: w("q2_codes"), bytes: (s.vocab * HEAD_D / 4) as u64, ..Default::default() },
                q2_params: SpkWeight { dev: w("q2_params"), bytes: (s.vocab * 4) as u64, ..Default::default() },
                x: at("fin"),
                logits: at("logits"),
                approx: at("approx"),
                cand_ids: at("cand_ids"),
                cand_logits: at("cand_logits"),
                ctl: self.ctl,
                margin: 6.0,
                ops: SPK_HEAD_FULL | SPK_HEAD_SCREEN | SPK_HEAD_RESCORE,
                rows,
                cap: s.cap,
                min_rank: 1,
                entry_rows: entry_rows(s.window),
                ..Default::default()
            }),
            OwnedCall::SampleVerify(SpkSampleArgs {
                ctl: self.ctl,
                cand_ids: if s.screened { at("cand_ids") } else { 0 },
                cand_logits: if s.screened { at("cand_logits") } else { 0 },
                logits: if s.screened { 0 } else { at("logits") },
                sampled: at("sampled"),
                ops: SPK_SV_SAMPLE | SPK_SV_VERIFY,
                rows,
                cap: if s.screened { s.cap } else { 0 },
                vocab: s.vocab as u32,
                ring_entries: s.ring_entries,
                entry_rows: entry_rows(s.window),
            }),
            // The drafter, a row per entry: the commit rows, a draft into every block's window,
            // and a pass over the second layer at the positions the commit moved to.
            OwnedCall::EmbedGather(SpkEmbedGatherArgs {
                ids: self.ctl + SpkStepCtl::COMMIT_ROW_OFFSET,
                table: bf16(at("fin"), rows, HEAD_D),
                plain: at("commit"),
                rows: n,
                d_model: HEAD_D as u32,
                ids_stride: block,
                id_step: s.window,
                ..Default::default()
            }),
            OwnedCall::HeadScreen(SpkHeadArgs {
                head: bf16(w("draft_head"), DRAFT_VOCAB as u32, HEAD_D),
                shortlist: w("shortlist"),
                x: at("commit"),
                logits: at("draft_logits"),
                argmax_out: self.ctl + SpkStepCtl::window_id_offset(1),
                ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX,
                rows: n,
                argmax_stride: block,
                entry_rows: entry_rows(1),
                ..Default::default()
            }),
            dsa(1, 1, ["draft_qkv", "draft_x", "draft_q_idx", "draft_head_w", "draft_x_ln", "draft_sel"]),
            smqa(1, 1, ["draft_qkv", "draft_sel", "draft_attn"]),
        ]
    }

    fn run(&mut self) -> Result<(), BackendError> {
        self.calls().iter().try_for_each(|c| self.b.launch(&c.as_call()))
    }

    /// Everything of conversation `c`: its control block, its part of every array, and its state
    /// to the end of the slot.
    fn looks(&self, c: usize) -> Looks {
        let read = |at: Dev, n: u64| self.b.mem().read(at, n as usize).unwrap();
        let e = self.who.iter().position(|&w| w == c).expect("an entry of the program") as u64;
        let block = SpkStepCtl::BYTES as u64;
        let mut v = vec![("ctl".into(), read(self.ctl + e * block, block))];
        v.extend(self.arrays.iter().map(|(name, &(dev, n))| (name.to_string(), read(dev + e * n, n))));
        v.extend(self.state_of(c));
        v
    }

    fn state_of(&self, c: usize) -> Looks {
        let names = ["kv0", "kv1", "keys0", "keys1", "ring"];
        names.iter().zip(&self.state[&c]).map(|(name, &(dev, n))| (name.to_string(), self.b.mem().read(dev, n as usize).unwrap())).collect()
    }
}

/// Where two looks at a conversation differ first.
fn difference(got: &Looks, want: &Looks) -> Option<String> {
    let first = |(g, w): (&Vec<u8>, &Vec<u8>)| g.iter().zip(w).position(|(a, b)| a != b);
    got.iter().zip(want).find_map(|(g, w)| {
        assert_eq!((&g.0, g.1.len()), (&w.0, w.1.len()));
        first((&g.1, &w.1)).map(|at| format!("{} from byte {at} of {}", g.0, g.1.len()))
    })
}

/// The first entry of `w`'s program that is not what it is alone.
fn first_difference(w: &World<'_>, alone: &[Looks]) -> Option<String> {
    w.who.iter().zip(alone).find_map(|(&c, want)| difference(&w.looks(c), want).map(|d| format!("slot {c}: {d}")))
}

/// Which conversations a program of `n` entries runs, in a random order of slots, and three that
/// stay idle.
fn cast(r: &mut Rng, n: usize) -> (Vec<usize>, Vec<usize>) {
    let mut all: Vec<usize> = (0..n + 3).collect();
    r.shuffle(&mut all);
    let idle = all.split_off(n);
    (all, idle)
}

fn alone(s: &Shape, seed: u64, who: &[usize]) -> Vec<Looks> {
    let one = |&c: &usize| {
        let mut w = World::new(s, seed, &[c], &[]);
        w.run().unwrap();
        w.looks(c)
    };
    who.iter().map(one).collect()
}

/// A program over 4, 8 or 16 slots leaves every byte of each — state, control block, rows of every
/// array — what the program of that slot alone leaves, and the slots beside it as they were.
#[test]
fn a_program_over_many_slots_is_the_programs_of_each() {
    for (n, cases) in [(4, 40), (8, 24), (16, 12)] {
        for case in 0..cases {
            let seed = Rng::of(case, "batched", n).next();
            let mut r = Rng::of(seed, "shape", 0);
            let s = Shape::draw(&mut r);
            let (who, idle) = cast(&mut r, n);
            let mut w = World::new(&s, seed, &who, &idle);
            let before: Vec<Looks> = idle.iter().map(|&c| w.state_of(c)).collect();
            w.run().unwrap_or_else(|e| panic!("{n} entries, case {case}: {e}\n{s:?}"));
            let d = first_difference(&w, &alone(&s, seed, &who));
            assert_eq!(d, None, "{n} entries, case {case}: {s:?}");
            for (&c, before) in idle.iter().zip(&before) {
                assert_eq!(difference(&w.state_of(c), before), None, "{n} entries, case {case}: idle slot {c}");
            }
        }
    }
}

/// The pointers of a per-entry call that lead to a row, block or record of its entry.
fn pointers(c: &mut OwnedCall) -> Vec<(&'static str, &mut Dev)> {
    let all: Vec<(&'static str, &mut Dev)> = match c {
        OwnedCall::GdpDecode(a) => vec![("u", &mut a.u), ("x", &mut a.x), ("out", &mut a.out), ("ctl", &mut a.ctl), ("slot", &mut a.slot)],
        OwnedCall::DsaIndex(a) => vec![
            ("qkv", &mut a.qkv),
            ("x", &mut a.x),
            ("q_idx", &mut a.q_idx),
            ("head_w", &mut a.head_w),
            ("x_ln", &mut a.x_ln),
            ("sel", &mut a.sel),
            ("ctl", &mut a.ctl),
            ("slot", &mut a.slot),
        ],
        OwnedCall::SmqaAttend(a) => vec![("qkv", &mut a.qkv), ("sel", &mut a.sel), ("out", &mut a.out), ("ctl", &mut a.ctl), ("slot", &mut a.slot)],
        OwnedCall::HeadScreen(a) => vec![
            ("x", &mut a.x),
            ("logits", &mut a.logits),
            ("approx", &mut a.approx),
            ("cand_ids", &mut a.cand_ids),
            ("cand_logits", &mut a.cand_logits),
            ("argmax_out", &mut a.argmax_out),
            ("ctl", &mut a.ctl),
        ],
        OwnedCall::SampleVerify(a) => vec![
            ("ctl", &mut a.ctl),
            ("cand_ids", &mut a.cand_ids),
            ("cand_logits", &mut a.cand_logits),
            ("logits", &mut a.logits),
            ("sampled", &mut a.sampled),
        ],
        _ => vec![],
    };
    all.into_iter().filter(|(_, p)| **p != 0).collect()
}

/// Whether a kernel only reads the rows behind pointer `name`. Two entries may read the same rows:
/// one of them then computes from the wrong ones, which its results show.
fn only_read(family: &str, name: &str) -> bool {
    matches!(
        (family, name),
        ("K09", "u" | "x") | ("K11", "qkv" | "x" | "q_idx") | ("K12", "qkv" | "sel") | ("K13", "x") | ("K14", "cand_ids" | "cand_logits" | "logits")
    )
}

/// No entry takes another's place unnoticed. In every per-entry call of the program, each pointer
/// of one entry in turn is that of another — the wrong index a batched kernel can compute. The
/// guard refuses all that lead to a block, a slot or an output; and without the guard, the
/// comparison with the slots' own programs finds them, and the wrong inputs too.
#[test]
fn every_pointer_of_another_entry_is_noticed() {
    let mut tried = 0;
    for (n, screened) in [(4, true), (4, false), (8, true), (16, false)] {
        let seed = Rng::of(n as u64, "crossed", screened as usize).next();
        let s = Shape::telling(screened);
        let mut r = Rng::of(seed, "cast", 0);
        let (who, _) = cast(&mut r, n);
        let want = alone(&s, seed, &who);
        // The program with entry `b`'s pointer `p` of call `i` taken from entry `from`.
        let crossed = |guard: bool, i: usize, p: usize, b: usize, from: usize| {
            let mut w = World::new(&s, seed, &who, &[]);
            w.b.mem_mut().guard_slots(guard);
            let calls = w.calls();
            let ran = calls.iter().enumerate().try_for_each(|(j, c)| {
                if j != i {
                    return w.b.launch(&c.as_call());
                }
                let mut entries = c.as_call().split_entries()?.expect("a per-entry call");
                let other = *pointers(&mut entries[from])[p].1;
                *pointers(&mut entries[b])[p].1 = other;
                guard::entries(&mut w.b.mem, &entries, ReferenceBackend::run)
            });
            (ran, w)
        };
        let w = World::new(&s, seed, &who, &[]);
        let (calls, ctls) = (w.calls(), who.iter().map(|&c| w.first_ctl(seed, c)).collect::<Vec<_>>());
        // Two entries with one ring base, or whose windows overlap, may take each other's block and
        // compute the same: cross those that differ in both.
        let apart = |b: usize, from: usize| {
            let (x, y) = (&ctls[b], &ctls[from]);
            x.ring_base != y.ring_base && x.position.abs_diff(y.position) > s.window as u64
        };
        let pairs: Vec<(usize, usize)> = (0..n * n).map(|i| (i / n, i % n)).filter(|&(b, from)| apart(b, from)).collect();
        for (i, c) in calls.iter().enumerate() {
            let Some(mut entries) = c.as_call().split_entries().unwrap() else { continue };
            let names: Vec<&str> = pointers(&mut entries[0]).iter().map(|p| p.0).collect();
            for (p, name) in names.iter().enumerate() {
                let (b, from) = pairs[r.within(0, pairs.len() as u32 - 1) as usize];
                let what = format!("{n} entries, call {i} ({}): entry {b} with the `{name}` of entry {from}", c.family());
                let (ran, _) = crossed(true, i, p, b, from);
                assert_eq!(ran.is_err(), !only_read(c.family(), name), "{what}: {ran:?}");
                let (ran, w) = crossed(false, i, p, b, from);
                // K12 takes everything from the record: a wrong block changes nothing it computes.
                let harmless = (c.family(), *name) == ("K12", "ctl");
                assert_eq!(ran.is_ok() && first_difference(&w, &want).is_none(), harmless, "{what}, unguarded: {ran:?}");
                tried += 1;
            }
        }
    }
    assert!(tried >= 4 * 60, "{tried} pointers crossed");
}

/// A slot record that is out of date — the state of a slot that is not in the program — is
/// refused before anything is written there once that slot has decoded. Before its first step
/// nobody owns the state, and the slot shows it instead.
#[test]
fn a_record_of_a_slot_outside_the_program_is_noticed() {
    let (s, seed) = (Shape::telling(true), 11);
    for stepped in [true, false] {
        let mut w = World::new(&s, seed, &[0, 1, 2, 3], &[7]);
        if stepped {
            // Slot 7 decodes alone, as entry 0.
            let ctl = w.first_ctl(seed, 7);
            (w.who, _) = (vec![7], w.set_ctl(0, &ctl));
            w.set_record(0, 7);
            w.run().unwrap();
            (w.who, _) = (vec![0, 1, 2, 3], w.set_ctl(0, &w.first_ctl(seed, 0)));
            w.set_record(0, 0);
        }
        let before = w.state_of(7);
        w.set_record(2, 7);
        let ran = w.run();
        assert_eq!(ran.is_err(), stepped, "{ran:?}");
        assert_eq!(difference(&w.state_of(7), &before).is_none(), stepped);
        if let Err(e) = ran {
            assert!(e.to_string().contains("K09: the control block names slot 2, the slot record the state of slot 7"), "{e}");
        }
    }
}

/// The state of a slot that has decoded is out of reach of every kernel that does not run for it:
/// an output that strays there, whether of another slot's step, of a prefill or of a family that
/// knows no slots, is refused before it is written. The host may copy from slot to slot.
#[test]
fn a_kernel_stays_out_of_the_state_of_other_slots() {
    let (s, seed) = (Shape::telling(true), 5);
    let mut w = World::new(&s, seed, &[0, 1], &[]);
    w.run().unwrap();
    let (kv, ring) = (w.state[&1][0], w.state[&1][2 * LAYERS]);
    let before = w.state_of(1);
    let calls = w.calls();
    let (OwnedCall::EmbedGather(embed), OwnedCall::GdpDecode(gdp)) = (calls[0], calls[2]) else { panic!("{calls:?}") };
    // The first entry's step, its output in the ring of slot 1.
    let stray = SpkGdpDecodeArgs { out: ring.0, rows: s.window, entry_rows: 0, ..gdp };
    let e = w.b.launch(&KernelCall::GdpDecode(&stray)).unwrap_err().to_string();
    assert!(e.contains("K09 for slot 0 writes the state of slot 1 at"), "{e}");
    // Embeddings in its KV rows.
    let stray = SpkEmbedGatherArgs { plain: kv.0, ..embed };
    let e = w.b.launch(&KernelCall::EmbedGather(&stray)).unwrap_err().to_string();
    assert!(e.contains("K01 for a call without a slot writes the state of slot 1 at"), "{e}");
    // A prefill of slot 0: into its own ring, with a checkpoint in memory no record names; then
    // with the checkpoint in slot 1, and with a record that has the ring of slot 1.
    let staging = w.b.alloc(ring.1, MemClass::State).unwrap().dev;
    let bitmap = w.b.alloc(16, MemClass::Control).unwrap().dev;
    w.b.write(bitmap, &1u128.to_le_bytes()).unwrap();
    let prefill = SpkGdpPrefillArgs {
        u: gdp.u,
        x: gdp.x,
        out: gdp.out,
        decay_beta: gdp.decay_beta,
        conv: gdp.conv,
        decay_params: gdp.decay_params,
        o_norm_weight: gdp.o_norm_weight,
        slot: w.records,
        ring_out: 1,
        checkpoint_bitmap: bitmap,
        checkpoint_out: staging,
        start_position: 63,
        rows: s.window,
        heads: gdp.heads,
        key_dim: gdp.key_dim,
        value_dim: gdp.value_dim,
        householder: gdp.householder,
        d_model: gdp.d_model,
        ..Default::default()
    };
    w.b.launch(&KernelCall::GdpPrefill(&prefill)).unwrap();
    assert!(w.b.mem().read(staging, 64).unwrap().iter().any(|&b| b != 0), "position 64 is a checkpoint");
    let e = w.b.launch(&KernelCall::GdpPrefill(&SpkGdpPrefillArgs { checkpoint_out: ring.0, ..prefill })).unwrap_err().to_string();
    assert!(e.contains("K10 for slot 0 writes the state of slot 1 at"), "{e}");
    w.b.write(w.records + std::mem::offset_of!(SpkSlotView, ring) as u64, &ring.0.to_le_bytes()).unwrap();
    let e = w.b.launch(&KernelCall::GdpPrefill(&prefill)).unwrap_err().to_string();
    assert!(e.contains("K10: the slot record names the state of slots 0 and 1"), "{e}");
    assert_eq!(difference(&w.state_of(1), &before), None);
    // A fork is the host's.
    let from = w.state[&0][0];
    w.b.copy(BufSlice { dev: kv.0, bytes: kv.1 }, BufSlice { dev: from.0, bytes: from.1 }).unwrap();
    assert_eq!(w.state_of(1)[0], w.state_of(0)[0]);
    // Memory a pool gave back belongs to nobody.
    w.b.free(Buf { dev: ring.0, bytes: ring.1, class: MemClass::State });
    assert_eq!(w.b.mem().owner(ring.0), None);
}

/// So it is of a draft tree's launches, which run for the slot their control block names: the
/// window record says which row a row follows, not whose rows they are.
#[test]
fn the_launches_of_a_tree_stay_out_of_the_state_of_other_slots() {
    // The full head: K14 needs no candidates of the block's.
    let (s, seed) = (Shape::telling(false), 6);
    let mut w = World::new(&s, seed, &[0, 1], &[]);
    w.run().unwrap();
    // Slot 0's next window, a chain, with its record. A tree's rows are the input and its drafts.
    let ctl = SpkStepCtl { k_drafts: s.window - 1, ..w.first_ctl(seed, 0) };
    w.set_ctl(0, &ctl);
    let tree = SpkTreeWindow::new(&WindowShape::chain(s.window as u8 - 1), &ctl.window_ids[..s.window as usize]).unwrap();
    let record = w.b.alloc(SpkTreeWindow::BYTES as u64, MemClass::Control).unwrap().dev;
    w.b.write(record, &tree.to_bytes()).unwrap();
    let calls = w.calls();
    let (OwnedCall::GdpDecode(gdp), OwnedCall::DsaIndex(dsa), OwnedCall::SampleVerify(sample)) = (calls[2], calls[3], calls[9]) else { panic!("{calls:?}") };
    let gdp = SpkGdpDecodeArgs { rows: s.window, entry_rows: 0, ..gdp };
    let dsa = SpkDsaIndexArgs { rows: s.window, entry_rows: 0, ..dsa };
    let sample = SpkSampleArgs { rows: s.window, entry_rows: 0, ..sample };
    let commit = SpkTreeCommitArgs {
        ctl: w.ctl,
        slot: w.records,
        tree: record,
        kv_row_bytes: (w.state[&0][0].1 / s.capacity as u64) as u32,
        index_key_bytes: (w.state[&0][LAYERS].1 / s.capacity as u64) as u32,
        first_layer: 0,
        layers: LAYERS as u32,
    };
    let (kv, ring) = (w.state[&1][0], w.state[&1][2 * LAYERS]);
    let before = w.state_of(1);
    let strays = [
        (TreeCall::GdpDecode(&SpkGdpDecodeArgs { out: ring.0, ..gdp }, record), "K09 tree for slot 0 writes the state of slot 1 at"),
        (TreeCall::DsaIndex(&SpkDsaIndexArgs { sel: kv.0, ..dsa }, record), "K11 tree for slot 0 writes the state of slot 1 at"),
        // Without a slot record a launch runs for no slot.
        (TreeCall::SampleVerify(&SpkSampleArgs { sampled: kv.0, ..sample }, record), "K14 tree for a call without a slot writes the state of slot 1 at"),
        // The accepted path of slot 0, moved in slot 1.
        (
            TreeCall::KvCommit(&SpkTreeCommitArgs { slot: w.records + SpkSlotView::BYTES as u64, ..commit }),
            "KV tree: the control block names slot 0, the slot record the state of slot 1",
        ),
    ];
    for (stray, says) in &strays {
        let e = w.b.launch_tree(stray).unwrap_err().to_string();
        assert!(e.contains(says), "{e}");
    }
    assert_eq!(difference(&w.state_of(1), &before), None);
    // In its own slot the same step runs.
    for call in [TreeCall::GdpDecode(&gdp, record), TreeCall::DsaIndex(&dsa, record), TreeCall::SampleVerify(&sample, record), TreeCall::KvCommit(&commit)] {
        w.b.launch_tree(&call).unwrap();
    }
    assert_eq!(difference(&w.state_of(1), &before), None);
}
