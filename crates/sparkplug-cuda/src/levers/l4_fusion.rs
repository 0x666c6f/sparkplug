//! Lever L4: launch fusion (ROADMAP.md §5 item 10; CUDA_KERNELS.md §4.1).
//!
//! The design names three runs of launches a decode step emits back to back and that can become
//! one launch each:
//!
//! | Fused call | Run it replaces | Per step at K = 2 |
//! |---|---|---:|
//! | `spk_m2_router_latent` | K05 `router_topk`, K03 `latent_down` on the same input | 30 |
//! | `spk_m2_dsa_select` | K11 `dsa_append`, K03 `wq_b`, K11 `dsa_index_topk` | 10 |
//! | `spk_m2_experts_latent_up` | K06 / K08 experts with reduction and norm, K03 `latent_up` | 30 |
//!
//! [`classify`] recognises the runs in a launch list — by what the calls read and write, not by
//! where they sit in a program — and [`StepStructure`] counts launches with and without them:
//! 526 → 446 in the design's accounting.
//!
//! What sits behind the three entry points today is the same launchers, called in the same order
//! from one C function (`kernels/l4_fused.cu`): the result is identical by construction and the
//! step makes fewer launcher calls, but the device still executes as many kernels. The kernel
//! bodies live in anonymous namespaces of `k03_linear.cu`, `k05_router.cu`, `k06_experts.cu` and
//! `k11_dsa.cu`; merging them is a change inside those files (docs/M2_STEPGRAPH_NOTES.md §6).
use sparkplug_core::backend::*;
use sparkplug_core::weights::TensorFormat;

use super::SPK_M2_FMT_MXFP4_W2T;
use crate::step_graph::launch::{M2Call, OwnedCall};

/// What a short run of pending calls is to the fuser.
// One variant carries a call (two argument structs), the others nothing; values live on the stack.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy)]
pub enum Fusion {
    /// The whole run is one fused call.
    Complete(M2Call),
    /// The run may still grow into one: wait for the next call.
    Prefix,
    /// The first call of the run starts no fusion.
    None,
}

/// K05 then K03 on the same rows of the same input: the router's gate and the latent
/// down-projection both read `x`.
fn router_latent(r: &SpkRouterArgs, l: &SpkLinearArgs) -> bool {
    r.logits_in == 0 && l.x == r.x && l.rows == r.rows && l.row_sel == r.row_sel
}

/// The append's `x_ln` is the input of `wq_b` and its `q_idx` the output.
fn dsa_projection(a: &SpkDsaIndexArgs, l: &SpkLinearArgs) -> bool {
    a.ops == SPK_DSA_APPEND && l.x == a.x_ln && l.y == a.q_idx && l.rows == a.rows && l.row_sel == a.row_sel
}

/// The top-k of the same mixer on the same buffers as the append: equal in all but `ops`, since the
/// fused call carries the append's arguments for both.
fn dsa_same_mixer(a: &SpkDsaIndexArgs, b: &SpkDsaIndexArgs) -> bool {
    b.ops == SPK_DSA_TOPK
        && (a.qkv, a.x, a.q_idx, a.head_w, a.x_ln, a.sel, a.ctl, a.slot) == (b.qkv, b.x, b.q_idx, b.head_w, b.x_ln, b.sel, b.ctl, b.slot)
        && (a.rows, a.kv_layer, a.topk, a.from_ctl, a.row_sel, a.start_position) == (b.rows, b.kv_layer, b.topk, b.from_ctl, b.row_sel, b.start_position)
        && (a.wk_wp, a.q_norm, a.k_norm, a.q_heads, a.head_dim, a.idx_heads, a.idx_dim)
            == (b.wk_wp, b.q_norm, b.k_norm, b.q_heads, b.head_dim, b.idx_heads, b.idx_dim)
        && (a.scores, a.scores_stride, a.scores_rows, a.entry_rows) == (b.scores, b.scores_stride, b.scores_rows, b.entry_rows)
}

/// Experts that end with their reduction and norm into `out` (not the sparse-W2 copy of L2,
/// which has its own entry point).
fn experts_reduce(e: &SpkExpertArgs) -> bool {
    e.flags & 1 == 0 && e.out != 0 && e.experts.format != SPK_M2_FMT_MXFP4_W2T
}

/// The up-projection reads what the experts reduced.
fn experts_latent_up(e: &SpkExpertArgs, l: &SpkLinearArgs) -> bool {
    experts_reduce(e) && l.x == e.out && l.rows == e.rows && l.row_sel == SPK_ROWS_ALL
}

/// Classifies the calls a sink holds back. Only decode calls fuse: the fused entry points launch
/// the decode kernels, and a prefill program's K04 calls match nothing here.
pub fn classify(pending: &[OwnedCall]) -> Fusion {
    use OwnedCall as C;
    match pending {
        [C::RouterTopk(r)] if r.logits_in == 0 => Fusion::Prefix,
        [C::RouterTopk(r), C::LinearDecode(l)] if router_latent(r, l) => Fusion::Complete(M2Call::RouterLatent(*r, *l)),
        [C::DsaIndex(a)] if a.ops == SPK_DSA_APPEND => Fusion::Prefix,
        [C::DsaIndex(a), C::LinearDecode(l)] if dsa_projection(a, l) => Fusion::Prefix,
        [C::DsaIndex(a), C::LinearDecode(l), C::DsaIndex(b)] if dsa_projection(a, l) && dsa_same_mixer(a, b) => {
            Fusion::Complete(M2Call::DsaSelect(SpkDsaIndexArgs { ops: SPK_DSA_APPEND | SPK_DSA_TOPK, ..*a }, *l))
        }
        [C::W25Decode(e) | C::Mxfp4Moe(e)] if experts_reduce(e) => Fusion::Prefix,
        [C::W25Decode(e) | C::Mxfp4Moe(e), C::LinearDecode(l)] if experts_latent_up(e, l) => Fusion::Complete(M2Call::ExpertsLatentUp(*e, *l)),
        _ => Fusion::None,
    }
}

/// The launcher calls a fused call stands for, in order: what `kernels/l4_fused.cu` and the CPU
/// oracle execute. `None` for a call that is not one of the three.
pub fn expand(call: &M2Call) -> Option<Vec<OwnedCall>> {
    match call {
        M2Call::RouterLatent(r, l) => Some(vec![OwnedCall::RouterTopk(*r), OwnedCall::LinearDecode(*l)]),
        M2Call::DsaSelect(a, l) => Some(vec![
            OwnedCall::DsaIndex(SpkDsaIndexArgs { ops: SPK_DSA_APPEND, ..*a }),
            OwnedCall::LinearDecode(*l),
            OwnedCall::DsaIndex(SpkDsaIndexArgs { ops: SPK_DSA_TOPK, ..*a }),
        ]),
        M2Call::ExpertsLatentUp(e, l) => {
            let mxfp4 = [TensorFormat::Mxfp4, TensorFormat::Mxfp4S2].iter().any(|&f| e.experts.format == f as u32);
            let experts = if mxfp4 { OwnedCall::Mxfp4Moe(*e) } else { OwnedCall::W25Decode(*e) };
            Some(vec![experts, OwnedCall::LinearDecode(*l)])
        }
        _ => None,
    }
}

/// The parts of a decode step that launch counts depend on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepStructure {
    pub gdp_mixers: u32,
    pub dsa_mixers: u32,
    pub moe_blocks: u32,
    pub dense_blocks: u32,
    /// Draft steps per step (K).
    pub k: u32,
}

impl StepStructure {
    /// NemoChonk-Nano: 32 GDP and 8 DSA mixers, 28 latent-MoE and 4 dense FFNs.
    pub const fn nemochonk_nano(k: u32) -> StepStructure {
        StepStructure { gdp_mixers: 32, dsa_mixers: 8, moe_blocks: 28, dense_blocks: 4, k }
    }

    /// Kernel launches of the step as CUDA_KERNELS.md §4.1 counts them: per GDP mixer 4, per DSA
    /// mixer 7, per latent MoE 10, per dense MLP 3, 6 for embedding, readout, head and sampling,
    /// 22 per draft step. With L4 a DSA mixer and a latent MoE lose 2 each, in the trunk and in
    /// the draft step (which has one of each).
    pub const fn design_launches(&self, l4: bool) -> u32 {
        let (dsa, moe, draft) = if l4 { (5, 8, 18) } else { (7, 10, 22) };
        self.gdp_mixers * 4 + self.dsa_mixers * dsa + self.moe_blocks * moe + self.dense_blocks * 3 + 6 + self.k * draft
    }

    /// Launcher calls of the trunk step as M1 emits it (K = 0, full head): per GDP mixer 4, per
    /// DSA mixer 7, per latent MoE 7, per dense MLP 3, and K01, the final K02, K13, K14. With the
    /// fuser a DSA mixer and a latent MoE make 2 calls fewer each.
    pub const fn m1_launcher_calls(&self, l4: bool) -> u32 {
        let (dsa, moe) = if l4 { (5, 5) } else { (7, 7) };
        self.gdp_mixers * 4 + self.dsa_mixers * dsa + self.moe_blocks * moe + self.dense_blocks * 3 + 4
    }

    /// Kernels the device executes for the trunk step as built in M1: a GDP mixer 5, a DSA mixer
    /// 10, a latent MoE 10, a dense MLP 3, and 5 for the rest. The fused entry points do not
    /// change it: they call the same launchers.
    pub const fn m1_kernel_launches(&self) -> u32 {
        self.gdp_mixers * 5 + self.dsa_mixers * 10 + self.moe_blocks * 10 + self.dense_blocks * 3 + 5
    }
}

/// The design's launch target with L4 (CUDA_KERNELS.md §4.1).
pub const L4_TARGET_LAUNCHES: u32 = 450;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_design_count_drops_from_526_to_446() {
        let step = StepStructure::nemochonk_nano(2);
        assert_eq!(StepStructure::nemochonk_nano(0).design_launches(false), 482);
        assert_eq!(step.design_launches(false), 526);
        assert_eq!(step.design_launches(true), 446);
        const { assert!(StepStructure::nemochonk_nano(2).design_launches(true) <= L4_TARGET_LAUNCHES) };
        // The three candidates of §4.1: −30, −20, −30.
        assert_eq!(526 - 446, 30 + 20 + 30);
    }

    #[test]
    fn the_m1_program_makes_396_calls_and_324_fused() {
        let step = StepStructure::nemochonk_nano(0);
        assert_eq!(step.m1_launcher_calls(false), 396);
        assert_eq!(step.m1_launcher_calls(true), 324);
        assert_eq!(step.m1_kernel_launches(), 537);
    }

    #[test]
    fn runs_are_recognised_by_their_buffers() {
        let r = SpkRouterArgs { x: 0x100, rows: 1, ..Default::default() };
        let l = SpkLinearArgs { x: 0x100, y: 0x200, rows: 1, ..Default::default() };
        assert!(matches!(classify(&[OwnedCall::RouterTopk(r)]), Fusion::Prefix));
        assert!(matches!(classify(&[OwnedCall::RouterTopk(r), OwnedCall::LinearDecode(l)]), Fusion::Complete(M2Call::RouterLatent(..))));
        // Another input, other rows, or a router fed with logits: no fusion.
        for other in [SpkLinearArgs { x: 0x108, ..l }, SpkLinearArgs { rows: 2, ..l }, SpkLinearArgs { row_sel: SPK_ROWS_COMMIT, ..l }] {
            assert!(matches!(classify(&[OwnedCall::RouterTopk(r), OwnedCall::LinearDecode(other)]), Fusion::None));
        }
        assert!(matches!(classify(&[OwnedCall::RouterTopk(SpkRouterArgs { logits_in: 0x10, ..r })]), Fusion::None));
        assert!(matches!(classify(&[OwnedCall::RouterTopk(r), OwnedCall::LinearPrefill(l)]), Fusion::None));

        let a = SpkDsaIndexArgs { x_ln: 0x500, q_idx: 0x600, sel: 0x700, ops: SPK_DSA_APPEND, rows: 1, kv_layer: 3, ..Default::default() };
        let wq = SpkLinearArgs { x: 0x500, y: 0x600, rows: 1, ..Default::default() };
        let b = SpkDsaIndexArgs { ops: SPK_DSA_TOPK, ..a };
        assert!(matches!(classify(&[OwnedCall::DsaIndex(a), OwnedCall::LinearDecode(wq)]), Fusion::Prefix));
        match classify(&[OwnedCall::DsaIndex(a), OwnedCall::LinearDecode(wq), OwnedCall::DsaIndex(b)]) {
            Fusion::Complete(M2Call::DsaSelect(args, _)) => assert_eq!(args.ops, SPK_DSA_APPEND | SPK_DSA_TOPK),
            other => panic!("{other:?}"),
        }
        // The fused call has the append's arguments alone, so a top-k with any other is not part of it.
        let others: [fn(&mut SpkDsaIndexArgs); 25] = [
            |b| b.qkv += 1,
            |b| b.x += 1,
            |b| b.q_idx += 1,
            |b| b.wk_wp.dev += 1,
            |b| b.q_norm += 1,
            |b| b.k_norm += 1,
            |b| b.head_w += 1,
            |b| b.x_ln += 1,
            |b| b.sel += 1,
            |b| b.ctl += 1,
            |b| b.slot += 1,
            |b| b.start_position += 1,
            |b| b.rows += 1,
            |b| b.kv_layer += 1,
            |b| b.topk += 1,
            |b| b.from_ctl += 1,
            |b| b.row_sel += 1,
            |b| b.q_heads += 1,
            |b| b.head_dim += 1,
            |b| b.idx_heads += 1,
            |b| b.idx_dim += 1,
            |b| b.scores += 1,
            |b| b.scores_stride += 1,
            |b| b.scores_rows += 1,
            |b| b.entry_rows += 1,
        ];
        for (i, change) in others.iter().enumerate() {
            let mut other = b;
            change(&mut other);
            let run = [OwnedCall::DsaIndex(a), OwnedCall::LinearDecode(wq), OwnedCall::DsaIndex(other)];
            assert!(matches!(classify(&run), Fusion::None), "change {i}: {other:?}");
        }
        assert!(matches!(classify(&[OwnedCall::DsaIndex(b)]), Fusion::None), "a top-k alone starts nothing");

        let e = SpkExpertArgs { out: 0x300, rows: 1, ..Default::default() };
        let up = SpkLinearArgs { x: 0x300, y: 0x400, rows: 1, ..Default::default() };
        assert!(matches!(classify(&[OwnedCall::Mxfp4Moe(e), OwnedCall::LinearDecode(up)]), Fusion::Complete(M2Call::ExpertsLatentUp(..))));
        assert!(matches!(classify(&[OwnedCall::W25Prefill(e)]), Fusion::None));
        assert!(matches!(classify(&[OwnedCall::W25Decode(SpkExpertArgs { flags: 1, ..e })]), Fusion::None), "no reduction, nothing to project");
        assert!(matches!(classify(&[]), Fusion::None));
    }

    #[test]
    fn a_fused_call_expands_to_the_run_it_replaced() {
        let a = SpkDsaIndexArgs { x_ln: 0x500, q_idx: 0x600, ops: SPK_DSA_APPEND, rows: 1, ..Default::default() };
        let wq = SpkLinearArgs { x: 0x500, y: 0x600, rows: 1, ..Default::default() };
        let run = [OwnedCall::DsaIndex(a), OwnedCall::LinearDecode(wq), OwnedCall::DsaIndex(SpkDsaIndexArgs { ops: SPK_DSA_TOPK, ..a })];
        let Fusion::Complete(call) = classify(&run) else { panic!("not fused") };
        let back = expand(&call).unwrap();
        assert_eq!(format!("{back:?}"), format!("{run:?}"));
        assert_eq!(call.stands_for() as usize, back.len());

        let up = SpkLinearArgs::default();
        let kinds: Vec<&str> = [TensorFormat::Mxfp4, TensorFormat::Mxfp4S2, TensorFormat::W25Q2]
            .into_iter()
            .map(|format| SpkWeight { format: format as u32, ..Default::default() })
            .map(|experts| expand(&M2Call::ExpertsLatentUp(SpkExpertArgs { experts, ..Default::default() }, up)).unwrap()[0].family())
            .collect();
        assert_eq!(kinds, ["K08", "K08", "K06"]);
        assert!(expand(&M2Call::SparseW2(Default::default())).is_none());
    }
}
