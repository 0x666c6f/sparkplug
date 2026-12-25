//! Dual stream (ADR-013 §3): the two lanes of a fork touch disjoint memory.
//!
//! `Backend::fork` leaves it to the program that no launch between fork and join writes what a launch
//! of the other lane reads or writes. Nothing on the device checks that, and the reference backend runs
//! the lanes one after the other: a race would show as a token that differs now and then. Here every
//! launch between fork and join is recorded with what it reads and writes, and no write of one lane may
//! meet anything of the other ([`races`]).
//!
//! What a launch touches is the table [`touches`]. It is held to the reference kernels: each launch
//! runs a second time with noise in all memory the table does not say it reads, and has to write the
//! same bytes, where the table says it writes and nowhere else ([`Watched::holds`]). No such run shows
//! what the CUDA kernels alone touch, which was read off their sources: `records` of K09, `scores` of
//! K11, `parts` of K12, and `flags_out` of the control block.
//!
//! What a launcher keeps for itself (`rt_internal.h`) is in no argument, and not seen here. Each lane has
//! its own of K03's partial sums and K06's queues. K13 and K14 have one scratch for both lanes, so
//! neither may run between fork and join; nor may any kernel the table does not have.
mod common;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::mem::offset_of;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use sparkplug_core::arch::{ControlAddrs, Drafter, HeadMode, Limits, ScratchMap, StepPart, StepShape};
use sparkplug_core::backend::*;
use sparkplug_core::engine::{finish_reason, Engine, EngineConfig, EngineParts, FinishReason, HeadConfig, RouterConfig};
use sparkplug_core::error::{BackendError, WeightError};
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes, GdpGeom, GroupsLayout};
use sparkplug_core::ids::{ArchId, RecipeId, TokenId};
use sparkplug_core::reference::{Mem, ReferenceBackend};
use sparkplug_core::testing::{GatedEngine, InterposedBackend};
use sparkplug_core::weights::{HostRegion, MetaKind, Residency, TensorDesc, TensorRole, TensorView, WeightStore, LAYER_GLOBAL};
use sparkplug_core::{HostStatePool, ModelArch, PoolConfig};
use sparkplug_format::convert::inventory::{tensors, Dims};
use sparkplug_format::MemStore;
use sparkplug_models::{arch_from_store, HybridArch};

/// A range of memory a launch reads, or one it writes, by the argument that points to it.
#[derive(Debug, Clone, Copy)]
struct Touch {
    arg: &'static str,
    write: bool,
    at: Dev,
    bytes: u64,
}

#[derive(Default)]
struct Touches(Vec<Touch>);

impl Touches {
    fn add(&mut self, arg: &'static str, write: bool, at: Dev, bytes: u64) {
        // A null argument is one the launch does without.
        if at != 0 && bytes != 0 {
            self.0.push(Touch { arg, write, at, bytes });
        }
    }
    fn read(&mut self, arg: &'static str, at: Dev, bytes: u64) {
        self.add(arg, false, at, bytes);
    }
    fn write(&mut self, arg: &'static str, at: Dev, bytes: u64) {
        self.add(arg, true, at, bytes);
    }
    fn update(&mut self, arg: &'static str, at: Dev, bytes: u64) {
        self.read(arg, at, bytes);
        self.write(arg, at, bytes);
    }
    /// An entry's control block, for the kernels that may read any of it but the count of active
    /// routes: K05 may be adding to that on the other lane.
    fn control(&mut self, ctl: Dev) {
        if ctl != 0 {
            let count = offset_of!(SpkStepCtl, active_routes) as u64;
            self.read("ctl", ctl, count);
            self.read("ctl", ctl + count + 4, SpkStepCtl::BYTES as u64 - count - 4);
        }
    }
    /// An entry's slot record, which the state's addresses are read from.
    fn slot(&mut self, slot: Dev, mem: &Mem) -> Result<SpkSlotView, BackendError> {
        self.read("slot", slot, SpkSlotView::BYTES as u64);
        Ok(SpkSlotView::from_bytes(&mem.read(slot, SpkSlotView::BYTES)?))
    }
}

/// What a launch reads and writes; `None` for a family that no program runs between fork and join.
///
/// The arguments are taken apart without `..`: a field that is added does not compile until it is
/// named here, and if it is an address, the table has to say what the kernel does there. State is
/// given whole, whatever part of it a position selects: every row of a KV layer, every entry of a ring.
fn touches(call: &KernelCall<'_>, mem: &Mem) -> Result<Option<Vec<Touch>>, BackendError> {
    if let Some(entries) = call.split_entries()? {
        let each: Result<Option<Vec<_>>, _> = entries.iter().map(|e| touches(&e.as_call(), mem)).collect();
        return Ok(each?.map(|t| t.concat()));
    }
    let every_row = |row_sel: u32| match row_sel {
        SPK_ROWS_ALL => Ok(()),
        _ => Err(BackendError::Unsupported(format!("{} on rows the control block selects: not in `touches`", call.family()))),
    };
    let mut t = Touches::default();
    match *call {
        KernelCall::ResidNorm(a) => {
            #[rustfmt::skip]
            let SpkResidNormArgs { streams, update, out_a, out_b, plain_in, weight_a, weight_b, ops, rows, d_model,
                write_gain: _, retain: _, read_a: _, read_b: _, eps: _ } = *a;
            let row = d_model as u64 * 2;
            let all = rows as u64 * row;
            let on = |op: u32| ops & op != 0;
            if on(SPK_RN_PLAIN) {
                t.read("plain_in", plain_in, all);
                t.read("weight_a", weight_a, row);
                if on(SPK_RN_PAIR) {
                    t.read("update", update, all);
                    t.read("weight_b", weight_b, row);
                }
                t.write("out_a", out_a, if on(SPK_RN_PAIR) { 2 * all } else { all });
            } else {
                t.read("streams", streams, 3 * all);
                if on(SPK_RN_WRITE) {
                    t.write("streams", streams, 3 * all);
                    t.read("update", update, all);
                }
                if on(SPK_RN_SUM) {
                    t.read("plain_in", plain_in, 2 * all);
                }
                if on(SPK_RN_READ_A) {
                    t.read("weight_a", weight_a, row);
                    t.write("out_a", out_a, all);
                }
                if on(SPK_RN_READ_B) {
                    t.read("weight_b", weight_b, row);
                    t.write("out_b", out_b, all);
                }
            }
        }
        KernelCall::LinearDecode(a) | KernelCall::LinearPrefill(a) => {
            #[rustfmt::skip]
            let SpkLinearArgs { w, x, y, add, ctl: _, epilogue, rows, row_sel,
                wht_sign_mask: _, clamp: _, ksplit: _, reserved: _ } = *a;
            every_row(row_sel)?;
            let (wide, tall) = (rows as u64 * w.k as u64, rows as u64 * w.n as u64);
            t.read("w", w.dev, w.bytes);
            t.read("x", x, wide * 2);
            if epilogue == SPK_EPI_ADD_BF16 {
                t.read("add", add, tall * 2);
            }
            t.write("y", y, if epilogue == SPK_EPI_F32 { tall * 4 } else { tall * 2 });
        }
        KernelCall::RouterTopk(a) => {
            #[rustfmt::skip]
            let SpkRouterArgs { gate, bias, x, logits_in, logits, ids, weights, groups, ctl, top_k, rows, row_sel, entry_rows,
                routed_scale: _, cum_mass: _, min_k: _, prune: _, group_width: _, reserved: _ } = *a;
            every_row(row_sel)?;
            let (scores, routes) = (rows as u64 * gate.n as u64, rows as u64 * top_k as u64);
            if logits_in == 0 {
                t.read("gate", gate.dev, gate.bytes);
                t.read("x", x, rows as u64 * gate.k as u64 * 2);
            }
            t.read("logits_in", logits_in, scores * 4);
            t.read("bias", bias, gate.n as u64 * 4);
            t.write("logits", logits, scores * 4);
            t.write("ids", ids, routes * 4);
            t.write("weights", weights, routes * 4);
            t.write("groups", groups, GroupsLayout::new(gate.n, rows, top_k).bytes());
            if ctl != 0 {
                // An atomic add.
                let count = |b: u64| ctl + b * SpkStepCtl::BYTES as u64 + offset_of!(SpkStepCtl, active_routes) as u64;
                (0..entry_count(rows, entry_rows)? as u64).for_each(|b| t.update("ctl.active_routes", count(b), 4));
            }
        }
        KernelCall::W25Decode(a) | KernelCall::W25Prefill(a) | KernelCall::Mxfp4Moe(a) => {
            #[rustfmt::skip]
            let SpkExpertArgs { experts, a: latent, groups, h, y, out, latent_norm_weight, rows, flags, top_k,
                eps: _, clamp: _, chunk_rows: _ } = *a;
            let (hidden, width, routes) = (experts.n as u64, experts.k as u64, rows as u64 * top_k as u64);
            t.read("experts", experts.dev, experts.bytes);
            t.read("a", latent, rows as u64 * width * 2);
            t.read("groups", groups, GroupsLayout::new((experts.bytes / experts.stride_bytes) as u32, rows, top_k).bytes());
            t.write("h", h, routes * hidden * 2);
            t.write("y", y, routes * width * 4);
            if flags & 1 == 0 {
                t.read("latent_norm_weight", latent_norm_weight, width * 2);
                t.write("out", out, rows as u64 * width * 2);
            }
        }
        KernelCall::GdpDecode(a) => {
            #[rustfmt::skip]
            let SpkGdpDecodeArgs { u, x, out, decay_beta, conv, decay_params, o_norm_weight, ctl, slot, ring_offset, rows,
                heads, key_dim, value_dim, householder, d_model, records,
                flags: _, entry_rows: _, reserved: _, reserved2: _ } = *a;
            let g = GdpGeom { heads, key_dim, value_dim, householder };
            let (r, d) = (rows as u64, d_model as u64);
            t.read("u", u, r * (g.conv_channels() + g.o_dim()) as u64 * 2);
            t.read("x", x, r * d * 2);
            t.read("decay_beta", decay_beta, (heads * (1 + householder)) as u64 * d * 2);
            t.read("conv", conv, g.conv_channels() as u64 * 4 * 2);
            t.read("decay_params", decay_params, heads as u64 * 2 * 2);
            t.read("o_norm_weight", o_norm_weight, g.o_dim() as u64 * 2);
            t.write("out", out, r * g.o_dim() as u64 * 2);
            t.write("records", records, r * g.record_bytes());
            t.control(ctl);
            t.update("ctl.flags_out", ctl + offset_of!(SpkStepCtl, flags_out) as u64, 4);
            let view = t.slot(slot, mem)?;
            for e in 0..view.ring_entries as u64 {
                t.update("slot.ring", view.ring + e * view.recurrent_bytes + ring_offset, g.state_bytes());
            }
        }
        KernelCall::DsaIndex(a) => {
            #[rustfmt::skip]
            let SpkDsaIndexArgs { qkv, x, q_idx, wk_wp, q_norm, k_norm, head_w, x_ln, sel, ctl, slot, ops, rows, kv_layer, topk,
                row_sel, q_heads, head_dim, idx_heads, idx_dim, scores, scores_stride, scores_rows,
                start_position: _, from_ctl: _, entry_rows: _, window } = *a;
            every_row(row_sel)?;
            let (r, d, l) = (rows as u64, wk_wp.k as u64, kv_layer as usize);
            t.control(ctl);
            let view = t.slot(slot, mem)?;
            if ops == SPK_DSA_EXTEND {
                t.read("qkv", qkv, r * ((q_heads + 2) * head_dim) as u64 * 2);
                t.read("x", x, r * (window * topk) as u64 * 4);
                t.write("slot.kv_rows", view.kv_rows[l], view.capacity_tokens * kv_row_bytes(head_dim) as u64);
                t.write("sel", sel, r * (topk + SPK_DSA_EXTRA) as u64 * 4);
                return Ok(Some(t.0));
            }
            let keys = (view.index_keys[l], view.capacity_tokens * index_key_bytes(idx_dim) as u64);
            if ops & SPK_DSA_APPEND != 0 {
                // Each norm is a weight and a bias, one after the other or packed beside the other norm's.
                let norm = |width: u64| 2 * (width + if ops & SPK_DSA_PACKED_NORMS != 0 { d + idx_dim as u64 } else { width });
                t.read("wk_wp", wk_wp.dev, wk_wp.bytes);
                t.read("q_norm", q_norm, norm(d));
                t.read("k_norm", k_norm, norm(idx_dim as u64));
                t.read("qkv", qkv, r * ((q_heads + 2) * head_dim) as u64 * 2);
                t.read("x", x, r * d * 2);
                t.write("slot.kv_rows", view.kv_rows[l], view.capacity_tokens * kv_row_bytes(head_dim) as u64);
                t.write("slot.index_keys", keys.0, keys.1);
                t.write("head_w", head_w, r * idx_heads as u64 * 4);
                t.write("x_ln", x_ln, r * d * 2);
            }
            if ops & SPK_DSA_TOPK != 0 {
                t.read("q_idx", q_idx, r * (idx_heads * idx_dim) as u64 * 2);
                t.read("head_w", head_w, r * idx_heads as u64 * 4);
                t.read("slot.index_keys", keys.0, keys.1);
                t.write("sel", sel, r * topk as u64 * 4);
            }
            t.write("scores", scores, scores_rows as u64 * scores_stride as u64 * 4);
        }
        KernelCall::SmqaAttend(a) => {
            #[rustfmt::skip]
            let SpkSmqaArgs { qkv, sel, out, ctl, slot, rows, kv_layer, heads, head_dim, topk, row_sel, parts, parts_floats,
                entry_rows: _ } = *a;
            every_row(row_sel)?;
            let r = rows as u64;
            t.control(ctl);
            let view = t.slot(slot, mem)?;
            t.read("qkv", qkv, r * ((heads + 2) * head_dim) as u64 * 2);
            t.read("sel", sel, r * topk as u64 * 4);
            t.read("slot.kv_rows", view.kv_rows[kv_layer as usize], view.capacity_tokens * kv_row_bytes(head_dim) as u64);
            t.write("out", out, r * (heads * head_dim) as u64 * 2);
            t.write("parts", parts, parts_floats as u64 * 4);
        }
        _ => return Ok(None),
    }
    Ok(Some(t.0))
}

/// One launch between fork and join.
struct Launch {
    side: bool,
    call: OwnedCall,
    touches: Vec<Touch>,
}

/// Every write of one lane that meets something of the other.
fn races(fork: &[Launch]) -> Vec<String> {
    let lane = |side: bool| fork.iter().filter(move |l| l.side == side).flat_map(|l| l.touches.iter().map(move |t| (l.call.family(), t)));
    let does = |(family, t): (&str, &Touch)| format!("{family} {} `{}` [{:#x}, +{})", if t.write { "writes" } else { "reads" }, t.arg, t.at, t.bytes);
    let mut found = vec![];
    for s in lane(true) {
        for o in lane(false) {
            if (s.1.write || o.1.write) && s.1.at < o.1.at + o.1.bytes && o.1.at < s.1.at + s.1.bytes {
                found.push(format!("the side's {} while the origin's {}", does(s), does(o)));
            }
        }
    }
    found
}

/// The kernel families of one lane of a fork, in issue order.
fn families(fork: &[Launch], side: bool) -> Vec<&'static str> {
    fork.iter().filter(|l| l.side == side).map(|l| l.call.family()).collect()
}

#[derive(Default)]
struct Seen {
    forks: Vec<Vec<Launch>>,
    /// Where a launch did not do what [`touches`] says, or the lanes did not commute.
    problems: BTreeSet<String>,
    /// The entries of the table by family, argument and whether it is written, and whether a launch
    /// was ever found to need this one.
    needed: BTreeMap<(&'static str, &'static str, bool), bool>,
}

/// All memory a launch may write, allocation by allocation.
type Image = Vec<Vec<u8>>;

/// The reference backend, recording what runs between fork and join and holding every launch that
/// [`touches`] knows to it.
struct Watched {
    inner: ReferenceBackend,
    /// Only record what a program launches: its weights are not here.
    on_paper: bool,
    /// What `alloc` handed out, and noise of the same sizes.
    memory: Vec<Buf>,
    noise: Image,
    /// Memory no launch may write.
    read_only: Vec<HostRegion>,
    side: bool,
    /// The memory at the fork, and the launches since.
    fork: Option<(Image, Vec<Launch>)>,
    seen: Arc<Mutex<Seen>>,
}

/// Where `t` lies in `buf`, if it does.
fn part(buf: &Buf, t: &Touch) -> Option<Range<usize>> {
    (buf.dev <= t.at && t.at + t.bytes <= buf.dev + buf.bytes).then(|| (t.at - buf.dev) as usize..(t.at - buf.dev + t.bytes) as usize)
}

impl Watched {
    fn new(on_paper: bool) -> Watched {
        let (inner, seen) = (ReferenceBackend::new(), Arc::default());
        Watched { inner, on_paper, memory: vec![], noise: vec![], read_only: vec![], side: false, fork: None, seen }
    }

    fn image(&self) -> Result<Image, BackendError> {
        if self.on_paper {
            return Ok(vec![]);
        }
        self.memory.iter().map(|b| self.inner.mem().read(b.dev, b.bytes as usize)).collect()
    }

    fn put(&mut self, image: &Image) -> Result<(), BackendError> {
        self.memory.iter().zip(image).try_for_each(|(b, bytes)| self.inner.mem_mut().write(b.dev, bytes))
    }

    fn problem(&self, what: String) {
        self.seen.lock().unwrap().problems.insert(what);
    }

    /// Runs `call` on the memory as it is, then again with noise in all that `t` does not say it
    /// reads. Returns what is wrong with `t`: a byte the launch wrote elsewhere, or one that came out
    /// different with the noise. Leaves the memory of the first run.
    fn holds(&mut self, call: &KernelCall<'_>, t: &[Touch]) -> Result<Option<String>, BackendError> {
        let before = self.image()?;
        self.inner.launch(call)?;
        let after = self.image()?;
        let mut noisy = self.noise.clone();
        for (i, buf) in self.memory.iter().enumerate() {
            for r in t.iter().filter(|t| !t.write).filter_map(|t| part(buf, t)) {
                noisy[i][r.clone()].copy_from_slice(&before[i][r]);
            }
        }
        self.put(&noisy)?;
        let again = match self.inner.launch(call) {
            Ok(()) => self.image()?,
            Err(e) => {
                self.put(&after)?;
                return Ok(Some(format!("reads more than the table says: with noise there it fails: {e}")));
            }
        };
        self.put(&after)?;
        for (i, buf) in self.memory.iter().enumerate() {
            let writes: Vec<(&'static str, Range<usize>)> = t.iter().filter(|t| t.write).filter_map(|t| Some((t.arg, part(buf, t)?))).collect();
            // Between two of these, either one entry covers every byte or none does.
            let mut cuts: Vec<usize> = writes.iter().flat_map(|(_, r)| [r.start, r.end]).chain([0, buf.bytes as usize]).collect();
            cuts.sort_unstable();
            for r in cuts.windows(2).map(|c| c[0]..c[1]) {
                let arg = writes.iter().find(|(_, w)| w.start <= r.start && r.end <= w.end).map(|(arg, _)| arg);
                let fine = |r: Range<usize>| {
                    let untouched = after[i][r.clone()] == before[i][r.clone()] && again[i][r.clone()] == noisy[i][r.clone()];
                    untouched || arg.is_some() && after[i][r.clone()] == again[i][r]
                };
                // Where the whole range is not one or the other, bytes it wrote and bytes it left alone take turns.
                if let Some(p) = (!fine(r.clone())).then(|| r.clone().find(|&p| !fine(p..p + 1))).flatten() {
                    return Ok(Some(match arg {
                        Some(arg) => format!("reads more than the table says: with noise there, byte {} of `{arg}` differs", p - r.start),
                        None => format!("writes byte {p} of an allocation of {} bytes, which the table does not say", buf.bytes),
                    }));
                }
            }
        }
        Ok(None)
    }

    /// Takes entries of `t` out, one argument at a time, to see that [`Watched::holds`] notices, until a
    /// launch has been found to need each. Memory no launch can write stays, and so do the control
    /// block and the slot record: a kernel would follow the noise in them anywhere.
    fn try_without(&mut self, call: &KernelCall<'_>, t: &[Touch]) -> Result<(), BackendError> {
        let writable = |t: &&Touch| self.memory.iter().any(|b| part(b, t).is_some());
        let args: BTreeSet<_> = t.iter().filter(writable).map(|t| (t.arg, t.write)).filter(|(arg, _)| *arg != "slot" && !arg.starts_with("ctl")).collect();
        for (arg, write) in args {
            let entry = (call.family(), arg, write);
            if self.seen.lock().unwrap().needed.get(&entry) == Some(&true) {
                continue;
            }
            let before = self.image()?;
            let rest: Vec<Touch> = t.iter().filter(|t| (t.arg, t.write) != (arg, write)).copied().collect();
            let noticed = self.holds(call, &rest)?.is_some();
            self.put(&before)?;
            self.seen.lock().unwrap().needed.insert(entry, noticed);
        }
        Ok(())
    }
}

impl Backend for Watched {
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    fn alloc(&mut self, bytes: u64, class: MemClass) -> Result<Buf, BackendError> {
        let buf = self.inner.alloc(bytes, class)?;
        // The same in every run. No byte is zero, and no number made of them is infinite, a small index
        // or a mapped address.
        let mut x = 0x9E37_79B9_7F4A_7C15 ^ self.memory.len() as u64;
        let noise = std::iter::repeat_with(|| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            0x10 | (x as u8 & 0x2F)
        });
        let mut noise: Vec<u8> = noise.take(bytes as usize).collect();
        if class == MemClass::Control {
            // The reference K05 writes a control block back whole, with zeros for its padding.
            noise.chunks_exact_mut(SpkStepCtl::BYTES).for_each(|b| b.copy_from_slice(&SpkStepCtl::from_bytes(b).to_bytes()));
        }
        self.noise.push(noise);
        self.memory.push(buf);
        Ok(buf)
    }
    fn free(&mut self, buf: Buf) {
        let i = self.memory.iter().position(|b| *b == buf).unwrap();
        self.memory.remove(i);
        self.noise.remove(i);
        self.inner.free(buf);
    }
    fn adopt(&mut self, region: HostRegion, read_only: bool) -> Result<Dev, BackendError> {
        assert!(read_only, "only the weights are adopted here");
        self.read_only.push(region);
        self.inner.adopt(region, read_only)
    }
    fn copy(&mut self, dst: BufSlice, src: BufSlice) -> Result<(), BackendError> {
        self.inner.copy(dst, src)
    }
    fn fork(&mut self) -> Result<(), BackendError> {
        assert!(self.fork.is_none(), "a fork inside a fork");
        self.fork = Some((self.image()?, vec![]));
        Ok(())
    }
    fn lane(&mut self, side: bool) -> Result<(), BackendError> {
        assert!(self.fork.is_some(), "a lane outside a fork");
        self.side = side;
        Ok(())
    }
    fn join(&mut self) -> Result<(), BackendError> {
        let (start, launches) = self.fork.take().expect("a join without a fork");
        self.side = false;
        if !self.on_paper {
            // The other way round, the origin's launches first, they have to leave the same memory.
            let end = self.image()?;
            self.put(&start)?;
            for l in [false, true].iter().flat_map(|side| launches.iter().filter(move |l| l.side == *side)) {
                self.inner.launch(&l.call.as_call())?;
            }
            if self.image()? != end {
                self.problem("the lanes leave other bytes when the origin runs first".into());
            }
            self.put(&end)?;
        }
        self.seen.lock().unwrap().forks.push(launches);
        Ok(())
    }
    fn launch(&mut self, call: &KernelCall<'_>) -> Result<(), BackendError> {
        let Some(t) = touches(call, self.inner.mem())? else {
            if self.fork.is_some() {
                self.problem(format!("{} runs between fork and join, and `touches` does not say what it reads and writes", call.family()));
            }
            return if self.on_paper { Ok(()) } else { self.inner.launch(call) };
        };
        for t in &t {
            let known = self.memory.iter().any(|b| part(b, t).is_some());
            if !known && (t.write || !self.read_only.iter().any(|w| w.addr <= t.at && t.at + t.bytes <= w.addr + w.bytes)) {
                self.problem(format!("{} `{}`: [{:#x}, +{}) is in no one buffer", call.family(), t.arg, t.at, t.bytes));
            }
        }
        if !self.on_paper {
            self.try_without(call, &t)?;
            if let Some(p) = self.holds(call, &t)? {
                self.problem(format!("{} {p}", call.family()));
            }
        }
        if let Some((_, launches)) = &mut self.fork {
            launches.push(Launch { side: self.side, call: OwnedCall::of(call), touches: t });
        }
        Ok(())
    }
    /// Launch by launch only: a replay would not be seen.
    fn begin_graph(&mut self) -> Result<(), BackendError> {
        Err(BackendError::Unsupported("every launch is watched".into()))
    }
    fn end_graph(&mut self) -> Result<GraphId, BackendError> {
        self.inner.end_graph()
    }
    fn run_graph(&mut self, g: GraphId) -> Result<(), BackendError> {
        self.inner.run_graph(g)
    }
    fn sync(&mut self) -> Result<(), BackendError> {
        self.inner.sync()
    }
    fn write(&mut self, dst: Dev, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(dst, data)
    }
    fn read(&mut self, src: Dev, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(src, out)
    }
}

/// The tiny fixture's two blocks, a GDP mixer with a dense FFN and attention with experts, taken apart
/// and put together as four. In the reference model 20 of the 28 blocks with experts have a GDP mixer;
/// the fixture has no such block.
struct Rebuilt {
    fixture: MemStore,
    /// The fixture's `params.json`, with these blocks in its `hybrid_layer_pattern`: what they are can be
    /// read there as well as off the tensors.
    params: Vec<u8>,
}

/// The block of the fixture each block's mixer comes from, and the one its FFN comes from.
const BLOCKS: [(u16, u16); 4] = [(0, 0), (0, 1), (1, 1), (0, 1)];
/// The layer of the fixture's drafter: the number of its blocks.
const FIXTURE_BLOCKS: u16 = 2;

impl Rebuilt {
    fn new(recipe: RecipeId) -> Rebuilt {
        let fixture = MemStore::from_bytes(common::artifact(recipe)).unwrap();
        let mut params: serde_json::Value = serde_json::from_slice(fixture.metadata(MetaKind::Params).unwrap()).unwrap();
        let sublayers: Vec<char> = params["hybrid_layer_pattern"].as_str().unwrap().chars().collect();
        assert_eq!(sublayers.len(), 2 * FIXTURE_BLOCKS as usize, "each block of the fixture is a mixer and an FFN");
        let pattern: String = BLOCKS.iter().flat_map(|&(mixer, ffn)| [sublayers[2 * mixer as usize], sublayers[2 * ffn as usize + 1]]).collect();
        params["n_layers"] = pattern.len().into();
        params["hybrid_layer_pattern"] = pattern.into();
        Rebuilt { fixture, params: params.to_string().into_bytes() }
    }
}

impl WeightStore for Rebuilt {
    fn tensor(&self, role: TensorRole, layer: Option<u16>) -> Result<TensorView<'_>, WeightError> {
        use TensorRole as R;
        let ffn = matches!(
            role,
            R::ResidFfnNorm
                | R::ResidFfnLogits
                | R::MlpW1
                | R::MlpW2
                | R::MoeShortcut
                | R::MoeGate
                | R::MoeRouterBias
                | R::MoeLatentDown
                | R::MoeLatentNorm
                | R::MoeLatentUp
                | R::MoeSharedW1
                | R::MoeSharedW2
                | R::MoeExperts
        );
        let from = match layer {
            Some(l) if (l as usize) < BLOCKS.len() => Some(if ffn { BLOCKS[l as usize].1 } else { BLOCKS[l as usize].0 }),
            Some(l) => Some(l - BLOCKS.len() as u16 + FIXTURE_BLOCKS),
            None => None,
        };
        self.fixture.tensor(role, from)
    }
    fn arch_id(&self) -> ArchId {
        self.fixture.arch_id()
    }
    fn recipe(&self) -> RecipeId {
        self.fixture.recipe()
    }
    fn tensors(&self) -> &[TensorDesc] {
        self.fixture.tensors()
    }
    fn metadata(&self, kind: MetaKind) -> Option<&[u8]> {
        if kind == MetaKind::Params {
            return Some(&self.params);
        }
        self.fixture.metadata(kind)
    }
    fn residency(&self) -> Residency {
        self.fixture.residency()
    }
    fn total_bytes(&self) -> u64 {
        self.fixture.total_bytes()
    }
    fn payload_region(&self) -> HostRegion {
        self.fixture.payload_region()
    }
}

/// What was seen while `requests` requests generated at `k`, in one batch.
fn generate(recipe: RecipeId, k: u8, requests: u32) -> Seen {
    let store = Arc::new(Rebuilt::new(recipe));
    let arch = arch_from_store(store.as_ref(), &RouterConfig::default()).unwrap();
    assert_eq!((arch.blocks.len(), arch.mtp.is_some()), (BLOCKS.len(), true));
    // Small, for every launch copies all of it: passes of 16 rows, a context of 64.
    let context = 64;
    let mut backend = Watched::new(false);
    let seen = backend.seen.clone();
    let pool = PoolConfig { slots: requests, capacity_tokens: context as u64, checkpoint_budget: 1 << 16, turn_keep: 1 };
    let pool = HostStatePool::new(arch.state_geometry(), pool, &mut backend).unwrap();
    let mut first = true;
    let backend = InterposedBackend::new(backend).pause_on(Box::new(move |c| common::step_entries(c).is_some() && std::mem::take(&mut first)));
    let gate = backend.gate.clone();
    let cfg = EngineConfig {
        max_context: context,
        max_prefill_rows: 16,
        max_concurrency: requests,
        default_k: k,
        head: HeadConfig { screen: false, ..Default::default() },
        dual_stream: true,
        ..Default::default()
    };
    let engine = GatedEngine::new(&gate, Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(backend), pool: Box::new(pool) }).unwrap());
    // More tokens than the indexer selects, so that it has to choose, and no two prompts alike.
    let prompt = |i: u32| -> Vec<TokenId> { (0..24).map(|t| if t == 0 { 1 } else { 20 + (t * (7 + i)) % 400 }).collect() };
    // The first one runs for longer, so that the others are there before it ends.
    let mut running = vec![engine.submit(common::fixed(&prompt(0), 10)).unwrap()];
    gate.wait_paused();
    running.extend((1..requests).map(|i| engine.submit(common::fixed(&prompt(i), 5)).unwrap()));
    gate.release();
    for g in running {
        let events = g.collect_blocking();
        assert_eq!(finish_reason(&events), Some(FinishReason::Length), "{events:?}");
    }
    let seen = std::mem::take(&mut *seen.lock().unwrap());
    seen
}

fn check(recipe: RecipeId) {
    for (k, requests) in [(0, 1), (1, 1), (2, 1), (1, 3), (2, 3)] {
        let at = format!("{} at K = {k}, {requests} requests", recipe.name());
        let seen = generate(recipe, k, requests);
        assert!(seen.problems.is_empty(), "{at}: {:#?}", seen.problems);
        for fork in &seen.forks {
            assert_eq!(races(fork), Vec::<String>::new(), "{at}");
        }
        // Every kernel of the lanes was there: behind both mixers, and in the drafter, whose fork alone
        // begins with a norm on the side lane.
        let lane = |side: bool| -> BTreeSet<_> { seen.forks.iter().flat_map(|f| families(f, side)).collect() };
        let experts = if recipe == RecipeId::MXFP4 { "K08" } else { "K06" };
        assert!(lane(true).is_superset(&["K03", "K05", experts].into()) && lane(false).is_superset(&["K02", "K03", "K09", "K11", "K12"].into()), "{at}");
        assert_eq!(lane(true).contains("K02"), k > 0, "{at}");
        let entries = |l: &Launch| if let OwnedCall::GdpDecode(a) = l.call { entry_count(a.rows, a.entry_rows).unwrap() } else { 0 };
        assert_eq!(seen.forks.iter().flatten().map(entries).max(), Some(requests), "{at}");
        // And each entry of the table is needed, but for the scratch the CUDA kernels alone use.
        let spare: Vec<_> = seen.needed.iter().filter(|(_, needed)| !**needed).map(|(entry, _)| *entry).collect();
        assert_eq!(spare, [("K09", "records", true), ("K11", "scores", true), ("K12", "parts", true)], "{at}");
    }
}

#[test]
fn no_lane_writes_what_the_other_touches_w25() {
    check(RecipeId::W25_INT4_MXFP8);
}

#[test]
fn no_lane_writes_what_the_other_touches_mxfp4() {
    check(RecipeId::MXFP4);
}

/// `params.json` of the reference checkpoint, reduced to what the converter and the program read.
const REFERENCE_MODEL: &str = r#"{"dim":3072,"n_layers":72,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,"vocab_size":262144,
    "hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    "dsa":{"n_heads":4,"head_dim":128,"topk":2048},
    "moe":{"num_experts":512,"num_experts_per_tok":10,"expert_hidden_dim":4096,"expert_latent_dim":768,"routed_scale":3.16},
    "gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"num_householder":3},"mtp":{"n_layers":1}}"#;

/// The tensors a conversion of the reference checkpoint writes, by role and layer, without their
/// bytes: each has addresses of its own, and nothing behind them.
struct Planned {
    recipe: RecipeId,
    tensors: Vec<TensorDesc>,
    by_role: HashMap<(u16, u16), usize>,
    /// What the host reads of the small ones.
    zeros: Vec<u8>,
}

/// Addresses no allocation of this process has.
const WEIGHTS: Dev = 1 << 60;
const SCRATCH: Dev = 2 << 60;
const STATE: Dev = 3 << 60;

impl Planned {
    fn new(recipe: RecipeId) -> Planned {
        let plan = tensors(&Dims::from_params(REFERENCE_MODEL.as_bytes()).unwrap(), recipe, Some(44_800), None).unwrap();
        let mut offset = 0;
        let mut desc = |p: sparkplug_format::convert::inventory::Planned| {
            let mut shape = [0; 4];
            shape[..p.shape.len()].copy_from_slice(&p.shape);
            offset += p.bytes.next_multiple_of(4096);
            TensorDesc {
                name: p.name,
                role: p.role as u16,
                layer: p.layer,
                format: p.format as u16,
                section_index: 0,
                rank: p.shape.len() as u16,
                offset: offset - p.bytes.next_multiple_of(4096),
                bytes: p.bytes,
                shape,
                group: p.group,
                tile_rows: p.tile_rows,
                stride_bytes: p.stride,
                sub_offsets: p.sub_offsets,
                aux: p.aux,
                crc32c: 0,
                flags: 0,
            }
        };
        let tensors: Vec<TensorDesc> = plan.into_iter().map(&mut desc).collect();
        let by_role = tensors.iter().enumerate().map(|(i, t)| ((t.role, t.layer), i)).collect();
        Planned { recipe, tensors, by_role, zeros: vec![0; 8192] }
    }
}

impl WeightStore for Planned {
    fn tensor(&self, role: TensorRole, layer: Option<u16>) -> Result<TensorView<'_>, WeightError> {
        let i = self.by_role.get(&(role as u16, layer.unwrap_or(LAYER_GLOBAL))).ok_or(WeightError::Missing { role: role as u16, layer })?;
        let desc = &self.tensors[*i];
        Ok(TensorView { desc, host: self.zeros.get(..desc.bytes as usize).unwrap_or(&[]), device_addr: WEIGHTS + desc.offset })
    }
    fn arch_id(&self) -> ArchId {
        ArchId::NEMOCHONK_NANO
    }
    fn recipe(&self) -> RecipeId {
        self.recipe
    }
    fn tensors(&self) -> &[TensorDesc] {
        &self.tensors
    }
    fn metadata(&self, kind: MetaKind) -> Option<&[u8]> {
        (kind == MetaKind::Params).then_some(REFERENCE_MODEL.as_bytes())
    }
    fn residency(&self) -> Residency {
        Residency::Device
    }
    fn total_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.bytes).sum()
    }
    fn payload_region(&self) -> HostRegion {
        HostRegion { addr: WEIGHTS, bytes: self.tensors.last().map_or(0, |t| t.offset + t.bytes) }
    }
}

/// The reference model's step programs, launched on paper.
struct OnPaper {
    store: Planned,
    arch: Arc<HybridArch>,
    scratch: HashMap<String, Buf>,
}

impl OnPaper {
    fn new(recipe: RecipeId) -> OnPaper {
        let store = Planned::new(recipe);
        let arch = arch_from_store(&store, &RouterConfig::default()).unwrap();
        // As the server runs it.
        let limits =
            Limits { max_prefill_rows: 8192, max_step_rows: 3, max_step_entries: SPK_MAX_ENTRIES, max_program_rows: SPK_STEP_ROWS, max_context: 131_072 };
        let mut at = SCRATCH;
        let mut scratch = HashMap::new();
        for (name, bytes) in arch.scratch_plan(&limits).buffers {
            scratch.insert(name, Buf { dev: at, bytes, class: MemClass::Scratch });
            at += bytes.next_multiple_of(4096);
        }
        OnPaper { store, arch, scratch }
    }

    /// What a step program over `entries` slots at `k` launches between fork and join, if its scratch is `scratch`.
    /// `reuse`: the drafter's passes after the first reuse its selection.
    fn step(&self, scratch: &HashMap<String, Buf>, entries: u32, k: u8, reuse: bool) -> Seen {
        let mut backend = Watched::new(true);
        backend.read_only.push(self.store.payload_region());
        backend.memory.extend(scratch.values());
        // The state of each slot, and the records that point to it.
        let g = self.arch.state_geometry();
        let capacity = 131_072;
        let (rows, keys) = (capacity * g.kv_row_bytes as u64, capacity * g.index_key_bytes as u64);
        let mut at = STATE;
        let mut state = |bytes: u64| {
            let buf = Buf { dev: at, bytes, class: MemClass::State };
            at += bytes.next_multiple_of(4096);
            backend.memory.push(buf);
            buf.dev
        };
        let mut views = vec![];
        for _ in 0..entries {
            let mut v = SpkSlotView { capacity_tokens: capacity, kv_layers: g.kv_layers as u32, ring_entries: g.ring_entries as u32, ..Default::default() };
            v.recurrent_bytes = g.recurrent_bytes;
            v.ring = state(g.ring_entries as u64 * g.recurrent_bytes);
            for l in 0..g.kv_layers as usize {
                (v.kv_rows[l], v.index_keys[l]) = (state(rows), state(keys));
            }
            views.extend(v.to_bytes());
        }
        let ctl = backend.alloc(entries as u64 * SpkStepCtl::BYTES as u64, MemClass::Control).unwrap().dev;
        let slot = backend.alloc(views.len() as u64, MemClass::Control).unwrap().dev;
        backend.write(slot, &views).unwrap();
        let control = ControlAddrs { ctl, slot, ..Default::default() };
        let mut bound = self.arch.bind(&self.store, &ScratchMap { buffers: scratch.clone(), control }, self.store.recipe).unwrap();
        assert!(bound.enable_dual_stream());
        assert!(!reuse || bound.reuse_draft_selection());
        let drafter = if k > 0 { Drafter::Draft(k) } else { Drafter::Off };
        bound.emit_step(StepShape { entries: entries as u8, k, head: HeadMode::Full, part: StepPart::Whole, drafter }, &mut backend).unwrap();
        let seen = std::mem::take(&mut *backend.seen.lock().unwrap());
        seen
    }
}

#[test]
fn nor_does_a_lane_of_the_reference_model() {
    for recipe in [RecipeId::W25_INT4_MXFP8, RecipeId::MXFP4] {
        let model = OnPaper::new(recipe);
        for (entries, k) in (1..=SPK_MAX_ENTRIES).flat_map(|e| (0..=2.min((SPK_STEP_ROWS / e - 1) as u8)).map(move |k| (e, k))) {
            for reuse in [false, true] {
                let at = format!("{} at K = {k}, {entries} entries{}", recipe.name(), if reuse { ", the drafter's selection reused" } else { "" });
                let seen = model.step(&model.scratch, entries, k, reuse);
                assert!(seen.problems.is_empty(), "{at}: {:#?}", seen.problems);
                for fork in &seen.forks {
                    assert_eq!(races(fork), Vec::<String>::new(), "{at}");
                }
                // Its 28 blocks with experts, 20 of them behind a GDP mixer, and one fork per draft.
                let behind = |mixer: &str| seen.forks.iter().filter(|f| families(f, false).contains(&mixer)).count();
                assert_eq!((seen.forks.len(), behind("K09"), behind("K12")), (28 + k as usize, 20, 8 + (k == 2) as usize), "{at}");
            }
        }
    }
}

/// Every two scratch buffers of which one lane writes the first and the other lane touches the second
/// are given one address in turn, and each time [`races`] has to find it.
#[test]
fn two_buffers_at_one_address_are_found() {
    let model = OnPaper::new(RecipeId::W25_INT4_MXFP8);
    // With the drafter's selection reused, or nobody would touch `mtp_sel`.
    let seen = model.step(&model.scratch, 1, 2, true);
    // The buffers of one lane of a fork: the name, whether it is written, whether that is at its start.
    let buffers = |fork: &[Launch], side: bool| -> BTreeSet<(&str, bool, bool)> {
        let of = |t: &Touch| model.scratch.iter().find(|(_, b)| part(b, t).is_some()).map(|(name, b)| (name.as_str(), t.write, t.at == b.dev));
        fork.iter().filter(|l| l.side == side).flat_map(|l| l.touches.iter().filter_map(of)).collect()
    };
    let (mut touched, mut pairs) = (BTreeSet::new(), BTreeSet::new());
    for fork in &seen.forks {
        let (side, origin) = (buffers(fork, true), buffers(fork, false));
        touched.extend(side.iter().chain(&origin).map(|b| b.0));
        for s in side.iter().filter(|s| s.2) {
            pairs.extend(origin.iter().filter(|o| o.2 && (s.1 || o.1)).map(|o| (s.0, o.0)));
        }
    }
    for (a, b) in &pairs {
        let mut scratch = model.scratch.clone();
        scratch.get_mut(*b).unwrap().dev = model.scratch[*a].dev;
        assert!(model.step(&scratch, 1, 2, true).forks.iter().any(|f| !races(f).is_empty()), "`{a}` of the side lane and `{b}` of the origin at one address");
    }
    assert!(pairs.len() > 100, "{pairs:?}");
    // The rest of the scratch is for the heads and the dense FFN, which never run beside anything. Another
    // buffer that turns up here is one more of those, or one that `touches` does not know a kernel of the
    // lanes uses.
    let rest: BTreeSet<&str> = model.scratch.keys().map(String::as_str).filter(|name| !touched.contains(name)).collect();
    let heads = ["fin", "logits", "sampled", "cand_ids", "cand_logits", "approx", "mtp_logits", "mtp_approx", "mtp_cand_ids", "mtp_cand_logits"];
    assert_eq!(rest, heads.into_iter().chain(["mlp_h"]).collect());
}
