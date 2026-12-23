//! Prints GOLDEN of test_rollout.py: what `sparkplug_eagle3::forward::draft` drafts on its golden_case(), which this
//! builds from the same draws in the same order. To run it, copy it to `crates/sparkplug-eagle3/examples/`, then
//! `cargo run --release -p sparkplug-eagle3 --example golden_rollout`.

use sparkplug_core::numerics::round_bf16;
use sparkplug_eagle3::forward::{draft, BlockWeights, DraftKv, DrafterWeights, Expert, Indexer, Mat, Taps, TrunkRow};
use sparkplug_eagle3::Eagle3Arch;

const SEED: u64 = 268;
const ROWS: usize = 12;
const K: usize = 5;

struct Draws {
    call: u64,
}

impl Draws {
    /// `n` BF16 values uniform in `centre` ± `scale`: SplitMix64 of the seed, the number of the call, and the index.
    fn next(&mut self, n: usize, centre: f32, scale: f32) -> Vec<f32> {
        let base = SEED << 48 | self.call << 32;
        self.call += 1;
        (1..=n as u64)
            .map(|i| {
                let mut z = (base + i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                round_bf16(centre + scale * ((z >> 40) as f32 / (1 << 23) as f32 - 1.0))
            })
            .collect()
    }

    fn matrix(&mut self, n: usize, k: usize, gain: f32) -> Vec<f32> {
        self.next(n * k, 0.0, gain * (3.0 / k as f32).sqrt())
    }
}

fn main() {
    let a = Eagle3Arch::tiny();
    let (d, q, hd, sh, n_mid, k_lat) = (a.d_model, a.dsa_q(), a.head_dim, a.shared_hidden, a.expert.n_mid, a.expert.k_lat);
    let mut r = Draws { call: 0 };

    let fc_3tap = r.matrix(d, 3 * d, 1.0);
    let eagle = r.matrix(d, 2 * d, 1.0);
    let qkv = [r.matrix(q, d, 1.0), r.matrix(hd, d, 1.0), r.matrix(hd, d, 1.0)].concat();
    let o_proj = r.matrix(d, q, 1.0);
    let gate = r.matrix(a.experts, d, 1.0);
    let latent_down = r.matrix(k_lat, d, 1.0);
    let latent_up = r.matrix(d, k_lat, 0.25);
    let shared_w1 = r.matrix(sh, d, 1.0);
    let shared_w2 = r.matrix(d, sh, 0.25);
    let [norm_e, norm_h, attn_norm, ffn_norm, shortcut_norm, latent_norm, out_norm] = [d, d, d, d, d, k_lat, d].map(|n| r.next(n, 1.0, 0.25));
    let router_bias = r.next(a.experts, 0.0, 0.25);
    let (w1, w2) = (r.matrix(a.experts * n_mid, k_lat, 1.0), r.matrix(a.experts * k_lat, n_mid, 1.0));
    let experts = w1.chunks(n_mid * k_lat).zip(w2.chunks(n_mid * k_lat));
    let embed = r.next(a.vocab * d, 0.0, 1.75);
    let head = r.matrix(a.shortlist, d, 1.0);
    let taps = r.next(ROWS * 3 * d, 0.0, 1.75);
    let tokens = r.next(ROWS, 0.5, 0.5).into_iter().map(|u| (u * (a.vocab - 1) as f32) as u32).collect::<Vec<_>>();

    // The trainer has no indexer. It needs none as long as no row has more context than the indexer selects.
    assert!(ROWS <= a.idx_topk);
    let indexer = Indexer {
        wq: Mat::zeros(a.idx_heads * a.idx_dim, d),
        wk_wp: vec![0.0; (a.idx_dim + a.idx_heads) * d],
        q_norm: [vec![0.0; d], vec![0.0; d]],
        k_norm: [vec![0.0; a.idx_dim], vec![0.0; a.idx_dim]],
    };

    let weights = DrafterWeights {
        fc_3tap: Some(Mat::dense(d, 3 * d, fc_3tap)),
        block: BlockWeights {
            norm_e,
            norm_h,
            attn_norm,
            ffn_norm,
            shortcut_norm,
            out_norm,
            eagle: Mat::dense(d, 2 * d, eagle),
            qkv: Mat::dense(q + 2 * hd, d, qkv),
            indexer,
            o_proj: Mat::dense(d, q, o_proj),
            gate: Mat::dense(a.experts, d, gate),
            router_bias,
            latent_down: Mat::dense(k_lat, d, latent_down),
            latent_norm,
            latent_up: Mat::dense(d, k_lat, latent_up),
            experts: experts.map(|(w1, w2)| Expert { w1: w1.to_vec(), w2: w2.to_vec() }).collect(),
            shared_w1: Mat::dense(sh, d, shared_w1),
            shared_w2: Mat::dense(d, sh, shared_w2),
        },
        embed,
        head: Mat::dense(a.shortlist, d, head),
        head_ids: Some((0..a.shortlist as u32).map(|i| 3 * i + 1).collect()),
        arch: a,
    };
    let taps: Vec<Taps> = taps.chunks(3 * d).map(|t| Taps { t0: t[..d].to_vec(), t1: t[d..2 * d].to_vec(), t2: t[2 * d..].to_vec() }).collect();
    // The engine pairs what the trunk read out at a row with the token after it.
    let rows: Vec<TrunkRow> = taps.iter().zip(&tokens[1..]).map(|(t, &token)| TrunkRow { token, fin: &t.t2, taps: Some(t) }).collect();

    for t in 0..ROWS - K {
        let chain = draft(&weights, &mut DraftKv::default(), &rows[..=t], K);
        let best = chain.iter().map(|b| format!("({}, {:.4})", b.token, b.logits.iter().fold(f32::MIN, |m, &x| m.max(x))));
        println!("    ({}),", best.collect::<Vec<_>>().join(", "));
    }
}
