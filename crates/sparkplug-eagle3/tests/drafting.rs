//! What holds of drafting whatever the drafter, the text and the number of drafts are. A context is what the
//! trunk's rows make of it: not how they came, not what was drafted between them, not what was taken back. And
//! no value that a trunk or a drafter can come up with ends a request.
use std::sync::LazyLock;

use sparkplug_core::numerics::{bf16_to_f32, f32_to_bf16};
use sparkplug_core::ArchId;
use sparkplug_eagle3::forward::{argmax, chain, draft, enter, trunk_hidden, BlockOut, DraftKv, DrafterWeights, Entered, KvRow, Mat, Taps, TrunkRow};
use sparkplug_eagle3::{fixture, load, replay, LogitDtype, TapConfig, TapSequence};
use sparkplug_format::fixture::Rng;
use sparkplug_format::MemStore;

const K: usize = 5;

/// A plain drafter with random weights, and one with a fusion.
static DRAFTERS: LazyLock<[DrafterWeights; 2]> = LazyLock::new(|| {
    let a = fixture::tiny();
    let plain = load(&MemStore::from_bytes(&fixture::base_artifact(&a, ArchId::TINY_FIXTURE, 7)).unwrap(), &a).unwrap();
    let mut rng = Rng::new(8);
    let fc = (0..3 * a.d_model * a.d_model).map(|_| 0.1 * rng.normal()).collect();
    let fused = DrafterWeights { fc_3tap: Some(Mat::dense(a.d_model, 3 * a.d_model, fc)), ..plain.clone() };
    [plain, fused]
});

fn below(rng: &mut Rng, n: usize) -> usize {
    (rng.next_u64() % n as u64) as usize
}

/// A row of a trunk, and the token behind it.
struct Row {
    token: u32,
    fin: Vec<f32>,
    taps: Taps,
}

impl Row {
    /// Of what the trunk has at its three taps, one after the other.
    fn new(token: u32, values: &[f32]) -> Row {
        let a = &DRAFTERS[0].arch;
        let [xa0, xa1, fin] = [0, 1, 2].map(|t| &values[t * a.d_model..][..a.d_model]);
        Row { token, fin: fin.to_vec(), taps: Taps::capture(xa0, xa1, fin, a.eps) }
    }

    fn any(rng: &mut Rng) -> Row {
        let a = &DRAFTERS[0].arch;
        let values: Vec<f32> = (0..3 * a.d_model).map(|_| bf16_to_f32(f32_to_bf16(rng.normal()))).collect();
        Row::new(below(rng, a.vocab) as u32, &values)
    }

    fn of_trunk(&self) -> TrunkRow<'_> {
        TrunkRow { token: self.token, fin: &self.fin, taps: Some(&self.taps) }
    }
}

/// The engine writes a window's rows into the context before it knows which of them stay. The next window
/// begins behind the last that does.
#[test]
fn a_window_that_was_rolled_back_leaves_nothing_behind() {
    for w in DRAFTERS.iter() {
        let mut rng = Rng::new(21);
        let text: Vec<Row> = (0..40).map(|_| Row::any(&mut rng)).collect();
        let (mut kv, mut right) = (DraftKv::default(), DraftKv::default());
        while kv.len() < text.len() {
            let at = kv.len();
            let kept = 1 + below(&mut rng, 4.min(text.len() - at));
            let rejected: Vec<Row> = (0..below(&mut rng, 4)).map(|_| Row::any(&mut rng)).collect();
            let window: Vec<TrunkRow> = text[at..at + kept].iter().chain(&rejected).map(Row::of_trunk).collect();
            let entered: Vec<Entered> = window.iter().map(|r| enter(w, r.token, &trunk_hidden(w, r))).collect();
            kv.rows.extend(entered.iter().map(|e| e.kv.clone()));
            kv.truncate(at + kept);
            let context: Vec<&KvRow> = kv.rows.iter().collect();
            let drafts: Vec<BlockOut> = chain(w, &entered[kept - 1], &context).take(K).collect();
            assert_eq!(drafts, draft(w, &mut right, &window[..kept], K), "{kept} of {} rows stay behind {at}", window.len());
            assert_eq!(kv, right);
        }
    }
}

#[test]
fn a_context_is_the_same_however_it_came_about() {
    for w in DRAFTERS.iter() {
        let mut rng = Rng::new(22);
        let text: Vec<Row> = (0..40).map(|_| Row::any(&mut rng)).collect();
        let rows: Vec<TrunkRow> = text.iter().map(Row::of_trunk).collect();
        let mut whole = DraftKv::default();
        let last = draft(w, &mut whole, &rows, K);
        assert_eq!((whole.len(), last.len()), (rows.len(), K), "what is drafted is no row of it");
        for _ in 0..4 {
            let (mut kv, mut drafts) = (DraftKv::default(), vec![]);
            while kv.len() < rows.len() {
                let end = kv.len() + 1 + below(&mut rng, 7.min(rows.len() - kv.len()));
                let k = if end == rows.len() { K } else { below(&mut rng, K + 1) };
                let at = kv.len();
                drafts = draft(w, &mut kv, &rows[at..end], k);
                assert_eq!(drafts.len(), k);
            }
            assert_eq!((&kv, &drafts), (&whole, &last));
        }
        // Fewer drafts are the first ones of more, and without a row there are none.
        for k in 0..K {
            assert_eq!(draft(w, &mut DraftKv::default(), &rows, k), last[..k]);
        }
        let mut kv = whole.clone();
        assert!(draft(w, &mut kv, &[], K).is_empty() && kv == whole);
    }
}

/// Drafts behind rows of `values`, more of them than a draft attends to, so that the indexer has to rank them.
/// Every draft is the head's choice and a token of the shortlist.
fn drafts_on(w: &DrafterWeights, rng: &mut Rng, mut values: impl FnMut(&mut Rng) -> f32) -> Vec<BlockOut> {
    let a = &w.arch;
    let text: Vec<Row> = (0..a.idx_topk + 24)
        .map(|_| {
            let row: Vec<f32> = (0..3 * a.d_model).map(|_| values(rng)).collect();
            Row::new(below(rng, a.vocab) as u32, &row)
        })
        .collect();
    let drafts = draft(w, &mut DraftKv::default(), &text.iter().map(Row::of_trunk).collect::<Vec<_>>(), K);
    assert_eq!(drafts.len(), K);
    let ids = w.head_ids.as_ref().unwrap();
    for d in &drafts {
        assert_eq!(d.token, ids[argmax(&d.logits)]);
    }
    drafts
}

#[test]
fn no_value_of_the_trunk_ends_a_request() {
    let odd = [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY, bf16_to_f32(0x7F7F), bf16_to_f32(0xFF7F), f32::MIN_POSITIVE, bf16_to_f32(1), -0.0, 0.0];
    for w in DRAFTERS.iter() {
        let mut rng = Rng::new(23);
        // One of so many values is odd: every one of them, one to a row, one to every few rows.
        for one_in in [1, 2, 64, 192, 1000] {
            for _ in 0..4 {
                drafts_on(w, &mut rng, |rng| if below(rng, one_in) == 0 { odd[below(rng, odd.len())] } else { bf16_to_f32(f32_to_bf16(rng.normal())) });
            }
        }
        for v in odd {
            drafts_on(w, &mut rng, |_| v);
        }
    }
}

#[test]
fn no_weight_of_a_drafter_ends_a_request() {
    fn values(m: &mut Mat) -> &mut [f32] {
        match m {
            Mat::Dense { w, .. } => w,
            Mat::Group(g) => &mut g.scale,
        }
    }
    type Place = (&'static str, fn(&mut DrafterWeights) -> &mut [f32]);
    let places: [Place; 20] = [
        ("norm_e", |w| &mut w.block.norm_e),
        ("norm_h", |w| &mut w.block.norm_h),
        ("eagle", |w| values(&mut w.block.eagle)),
        ("attn_norm", |w| &mut w.block.attn_norm),
        ("qkv", |w| values(&mut w.block.qkv)),
        ("indexer.wq", |w| values(&mut w.block.indexer.wq)),
        ("indexer.wk_wp", |w| &mut w.block.indexer.wk_wp),
        ("indexer.q_norm", |w| &mut w.block.indexer.q_norm[0]),
        ("indexer.k_norm", |w| &mut w.block.indexer.k_norm[1]),
        ("o_proj", |w| values(&mut w.block.o_proj)),
        ("gate", |w| values(&mut w.block.gate)),
        ("router_bias", |w| &mut w.block.router_bias),
        ("latent_down", |w| values(&mut w.block.latent_down)),
        ("experts", |w| &mut w.block.experts[0].w1),
        ("latent_norm", |w| &mut w.block.latent_norm),
        ("latent_up", |w| values(&mut w.block.latent_up)),
        ("shared_w1", |w| values(&mut w.block.shared_w1)),
        ("shared_w2", |w| values(&mut w.block.shared_w2)),
        ("out_norm", |w| &mut w.block.out_norm),
        ("head", |w| values(&mut w.head)),
    ];
    let mut rng = Rng::new(24);
    let mut without_numbers = 0;
    for (i, (place, of)) in places.into_iter().enumerate() {
        let mut w = DRAFTERS[i % 2].clone();
        // Every other weight by a factor that no format has, and by one that leaves nothing.
        for by in [1e38, f32::INFINITY, f32::NAN, 1e-45] {
            println!("{place} · {by}");
            let was = of(&mut w).to_vec();
            of(&mut w).iter_mut().step_by(2).for_each(|v| *v *= by);
            let drafts = drafts_on(&w, &mut rng, |rng| bf16_to_f32(f32_to_bf16(rng.normal())));
            without_numbers += drafts.iter().filter(|d| d.logits.iter().any(|l| !l.is_finite())).count();
            of(&mut w).copy_from_slice(&was);
        }
    }
    assert!(without_numbers > 100, "of {} drafts only {without_numbers} are of overflows", 20 * 4 * K);
}

#[test]
#[should_panic(expected = "token 512 in a vocabulary of 512")]
fn a_token_that_the_vocabulary_does_not_have_is_a_mistake() {
    let row = Row { token: 512, ..Row::any(&mut Rng::new(1)) };
    draft(&DRAFTERS[1], &mut DraftKv::default(), &[row.of_trunk()], 1);
}

#[test]
#[should_panic(expected = "the taps and the readout of a trunk with 64 dimensions")]
fn taps_of_another_trunk_are_a_mistake() {
    let mut row = Row::any(&mut Rng::new(1));
    row.taps.t1.pop();
    draft(&DRAFTERS[1], &mut DraftKv::default(), &[row.of_trunk()], 1);
}

#[test]
#[should_panic(expected = "a context of 1 rows does not go back to 2")]
fn a_roll_back_to_rows_that_never_were_is_a_mistake() {
    let mut kv = DraftKv::default();
    draft(&DRAFTERS[0], &mut kv, &[Row::any(&mut Rng::new(1)).of_trunk()], K);
    kv.truncate(2);
}

#[test]
fn a_replay_is_the_same_on_one_thread_and_on_many() {
    for w in DRAFTERS.iter() {
        let (a, n) = (&w.arch, 50);
        let mut rng = Rng::new(25);
        let shard =
            TapConfig { layers: a.taps, hidden_size: a.d_model as u32, top_k: 1, vocab_size: a.vocab as u32, unit_rms: false, logit_dtype: LogitDtype::Bf16 };
        let ids = w.head_ids.as_ref().unwrap();
        let seq = TapSequence {
            // Of few tokens, so that some drafts hold.
            token_ids: (0..n).map(|_| ids[below(&mut rng, 4)]).collect(),
            taps: (0..n * 3 * a.d_model).map(|_| f32_to_bf16(rng.normal())).collect(),
            top_k_ids: vec![0; n],
            top_k_logits: vec![0; n],
        };
        let on = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| replay(w, &shard, &seq, 3, K).unwrap())
        };
        let one = on(1);
        assert_eq!(one.tokens(), n - 4);
        for threads in [2, 7] {
            assert_eq!(on(threads), one, "{threads} threads");
        }
    }
}
