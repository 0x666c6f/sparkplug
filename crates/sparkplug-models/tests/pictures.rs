//! Pictures in a prompt (docs/P6_VISION_GPU.md §6.2 and §6.6): the encoder's rows reach the trunk and the drafter where
//! the prompt has them, and the encoder's pass is cut between the steps of the other streams.
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use common::{armed, decode_start, fixed, prefill_start, rig_with, DraftScript, Rig, RigOptions};
use sparkplug_core::backend::{Backend, KernelCall};
use sparkplug_core::engine::{emitted_tokens, finish_reason, Event, FinishReason, GenerateRequest, Health, HostDraftConfig, HostDrafter, TokenLogprobs};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes};
use sparkplug_core::picture::{Picture, PictureInput};
use sparkplug_core::reference::vision::{encode_images, inject_image_embeddings, VisionEncoderWeights, VisionImageInput};
use sparkplug_core::{EngineError, Rejected};
use sparkplug_format::fixture::vision::{config, BREAK, END, IMG};
use sparkplug_format::fixture::D;

fn weights() -> VisionEncoderWeights {
    VisionEncoderWeights::synthetic(&config(), 5)
}

fn options() -> RigOptions {
    RigOptions { recipe: RecipeId::MXFP4, pictures: Some((config(), weights(), 256)), ..Default::default() }
}

/// Picture `id` of `rows` by `columns` tokens.
fn picture(id: u32, rows: u32, columns: u32) -> Arc<PictureInput> {
    let value = |i: u32| ((i * 37 + id * 101 + (i * i) % 113 * (id + 3)) % 255) as f32 / 127.5 - 1.0;
    Arc::new(PictureInput::new((0..3 * 64 * rows * columns).map(value).collect(), columns * 8, rows * 8).unwrap())
}

/// What the encoder makes of it, computed apart from any engine.
fn rows_of(image: &PictureInput) -> Vec<f32> {
    let input = VisionImageInput { chw: image.chw().to_vec(), height: image.height() as usize, width: image.width() as usize };
    let rows = encode_images(&config(), &weights(), &[input]).unwrap();
    // A slot takes them in BF16, as the embeddings are.
    bf16_slice_to_f32(&f32_to_bf16_bytes(&rows))
}

fn text(id: u32, n: usize) -> Vec<TokenId> {
    (0..n as u32).map(|i| 18 + (id * 479 + i * 31 + (i * i) % 97 * 13) % 494).collect()
}

/// `text`, and behind each of them a picture, but for the last.
fn ask(texts: &[Vec<TokenId>], images: &[Arc<PictureInput>], n: u32) -> GenerateRequest {
    let (mut ids, mut pictures) = (vec![1], vec![]);
    for (i, t) in texts.iter().enumerate() {
        ids.extend(t);
        let Some(image) = images.get(i) else { continue };
        pictures.push(Picture { at: ids.len(), image: image.clone() });
        let (rows, columns) = (image.height() / 8, image.width() / 8);
        for r in 0..rows {
            ids.extend((0..columns).map(|_| IMG));
            ids.push(if r + 1 == rows { END } else { BREAK });
        }
    }
    GenerateRequest { pictures, logprobs: Some(5), ..fixed(&ids, n) }
}

/// The tokens and the bits of the log-probabilities.
fn answer(events: &[Event]) -> Vec<(TokenId, Vec<(TokenId, u32)>)> {
    assert_eq!(finish_reason(events), Some(FinishReason::Length), "{events:?}");
    let bits = |l: &TokenLogprobs| (l.token, [(l.token, l.logprob)].iter().chain(&l.top).map(|&(t, p)| (t, p.to_bits())).collect());
    events.iter().flat_map(|e| if let Event::Tokens { logprobs, .. } = e { logprobs.iter().flatten().map(bits).collect() } else { vec![] }).collect()
}

/// An engine without an encoder whose prefill passes have the embeddings of `images` put in by hand, where the ids it
/// reads say `[IMG]`: in the trunk's three rows a token, and in what the drafter reads. For one prompt in one pass.
fn by_hand(images: &[Arc<PictureInput>], o: RigOptions, script: &DraftScript) -> Rig {
    let rows: Vec<f32> = images.iter().flat_map(|i| rows_of(i)).collect();
    let mut watch = script.hook();
    let after = Box::new(move |call: &KernelCall<'_>, b: &mut dyn Backend| {
        watch(call, b);
        let KernelCall::EmbedGather(a) = call else { return };
        if a.ids == 0 {
            return;
        }
        let mut ids = vec![0; a.rows as usize * 4];
        b.read(a.ids, &mut ids).unwrap();
        let ids: Vec<u32> = ids.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        // The drafter reads single ids too, of the tokens it has drafted.
        if ids.iter().filter(|&&id| id == IMG).count() * D != rows.len() {
            return;
        }
        let (at, copies) = if a.streams != 0 { (a.streams, 3) } else { (a.plain, 1) };
        for copy in 0..copies {
            // The three rows of a token lie side by side.
            let row = |i: usize| at + ((i * copies + copy) * D * 2) as u64;
            let mut all = vec![0u8; ids.len() * D * 2];
            all.chunks_exact_mut(D * 2).enumerate().for_each(|(i, r)| b.read(row(i), r).unwrap());
            let mut all = bf16_slice_to_f32(&all);
            inject_image_embeddings(&ids, &mut all, D, IMG, &rows).unwrap();
            f32_to_bf16_bytes(&all).chunks_exact(D * 2).enumerate().for_each(|(i, r)| b.write(row(i), r).unwrap());
        }
    });
    rig_with(RigOptions { after: Some(after), pictures: None, ..o })
}

/// Whatever the passes are cut into, and wherever the pictures stand: the answer, the trunk's KV rows and the
/// drafter's are those of the rows put in by hand.
#[test]
fn a_prompt_reads_the_rows_of_its_pictures_and_so_does_the_drafter() {
    let (a, b, c) = (picture(1, 6, 8), picture(2, 1, 1), picture(3, 3, 5));
    let cases: [(Vec<usize>, Vec<Arc<PictureInput>>); 5] = [
        (vec![90, 40], vec![a.clone()]),
        // Right behind BOS, one behind the other, and with a single token in front of the answer.
        (vec![0, 0, 1], vec![a.clone(), b.clone()]),
        (vec![3, 7, 0, 30], vec![b.clone(), c.clone(), a.clone()]),
        // More text than a pass waits for in front, and between.
        (vec![200, 230, 5], vec![c.clone(), a.clone()]),
        (vec![62, 2], vec![b]),
    ];
    for (n, (texts, images)) in cases.iter().enumerate() {
        let texts: Vec<_> = texts.iter().enumerate().map(|(i, &n)| text(i as u32, n)).collect();
        for k in [0, 2] {
            let request = GenerateRequest { k: Some(k), ..ask(&texts, images, 12) };
            let script = DraftScript::default();
            let hand = by_hand(images, options(), &script);
            let without = GenerateRequest { pictures: vec![], ..request.clone() };
            let want = answer(&hand.run(without));
            let end = request.prompt.len() as u64 - 1;
            let kv = |r: &Rig, s: &DraftScript, layer| r.kv(&r.slot_view(s), layer, end);
            for max_prefill_rows in [8_192, 64, 7] {
                let own = DraftScript::default();
                let r = rig_with(RigOptions { max_prefill_rows, after: Some(own.hook()), ..options() });
                let what = format!("case {n}, K = {k}, passes of {max_prefill_rows}");
                assert_eq!(answer(&r.run(request.clone())), want, "{what}");
                for layer in 0..=(k > 0) as usize {
                    assert!(kv(&r, &own, layer) == kv(&hand, &script, layer), "{what}: other KV rows, layer {layer}");
                }
                let stats = r.engine.stats();
                assert_eq!((stats.pictures_encoded, stats.picture_turns), (images.len() as u64, 2 * images.len() as u64), "{what}");
            }
        }
    }
}

/// While others decode, a round has a turn of the encoder or a prefill pass, never both, and every stream its step.
#[test]
fn the_encoder_takes_turns_with_the_steps_and_the_prompts_of_others() {
    let on = Arc::new(AtomicBool::new(false));
    let r = rig_with(RigOptions { slots: 4, step_batch: 4, interleaved_prefill_rows: Some(32), pause_on: Some(armed(&on, decode_start())), ..options() });
    let alone = |q: &GenerateRequest| answer(&rig_with(options()).run(q.clone()));
    let stream = GenerateRequest { logprobs: Some(5), ..fixed(&[1, 40, 41], 60) };
    let pictures =
        [ask(&[text(1, 30), text(2, 20)], &[picture(1, 6, 8)], 4), ask(&[text(3, 9), text(4, 3), text(5, 70)], &[picture(2, 4, 4), picture(3, 2, 7)], 4)];
    let plain = GenerateRequest { logprobs: Some(5), ..fixed(&[&[1], &text(6, 150)[..]].concat(), 4) };

    on.store(true, Ordering::SeqCst);
    let first = r.engine.submit(stream.clone()).unwrap();
    r.gate.wait_paused();
    let rest: Vec<_> = pictures.iter().chain([&plain]).map(|q| r.engine.submit(q.clone()).unwrap()).collect();
    let mut seen = vec![];
    for _ in 0..45 {
        let s = r.engine.stats();
        seen.push((s.picture_turns, s.prefill_passes));
        r.gate.release();
        r.gate.wait_paused();
    }
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    assert_eq!(answer(&first.collect_blocking()), alone(&stream), "the stream that was there first");
    for (n, (g, q)) in rest.into_iter().zip(pictures.iter().chain([&plain])).enumerate() {
        assert_eq!(answer(&g.collect_blocking()), alone(q), "request {n}");
    }
    // Between two steps: at most one of the two.
    let between: Vec<_> = seen.windows(2).map(|w| (w[1].0 - w[0].0, w[1].1 - w[0].1)).collect();
    assert!(between.iter().all(|&(turns, passes)| turns + passes <= 1), "{between:?}");
    assert_eq!(between.iter().map(|b| b.0).sum::<u64>(), 6, "three pictures of two turns: {between:?}");
    // The prompt without a picture does not wait until all pictures are done.
    let last_turn = between.iter().rposition(|b| b.0 > 0).unwrap();
    assert!(between[..last_turn].iter().any(|b| b.1 > 0), "{between:?}");
}

/// A request that goes while its picture is under way, or lies in the buffer, leaves both to the next.
#[test]
fn a_picture_whose_request_has_gone_makes_room_for_the_next() {
    let next = ask(&[text(3, 9), text(4, 30)], &[picture(2, 5, 6)], 8);
    let want = answer(&rig_with(options()).run(next.clone()));
    for turns in 1..=3 {
        let on = Arc::new(AtomicBool::new(true));
        let r = rig_with(RigOptions { slots: 3, interleaved_prefill_rows: Some(16), pause_on: Some(armed(&on, decode_start())), ..options() });
        let stream = r.engine.submit(fixed(&[1, 40, 41], 40)).unwrap();
        r.gate.wait_paused();
        let gone = r.engine.submit(ask(&[text(1, 30), text(2, 20)], &[picture(1, 6, 8)], 4)).unwrap();
        for _ in 0..turns {
            r.gate.release();
            r.gate.wait_paused();
        }
        // After the third round the rows are there, and a part of them is in the slot.
        assert_eq!(r.engine.stats().picture_turns, turns.min(2), "after {turns} rounds");
        gone.cancel();
        let got = r.engine.submit(next.clone()).unwrap();
        on.store(false, Ordering::SeqCst);
        r.gate.release();
        assert_eq!(answer(&got.collect_blocking()), want, "after {turns} rounds");
        assert_eq!(finish_reason(&gone.collect_blocking()), Some(FinishReason::Cancelled));
        assert_eq!(emitted_tokens(&stream.collect_blocking()).len(), 40);
        assert_ne!(r.engine.health(), Health::Failed);
    }
}

/// A picture that the encoder makes no numbers of ends its request, and nobody else's.
#[test]
fn a_picture_without_numbers_ends_its_own_request_only() {
    let r = rig_with(RigOptions { slots: 3, ..options() });
    let good = ask(&[text(3, 9), text(4, 30)], &[picture(2, 5, 6)], 8);
    let want = answer(&rig_with(options()).run(good.clone()));
    let mut chw = picture(1, 5, 6).chw().to_vec();
    chw[77] = f32::NAN;
    let bad = ask(&[text(3, 9), text(4, 30)], &[Arc::new(PictureInput::new(chw, 48, 40).unwrap())], 8);
    let stream = r.engine.submit(fixed(&[1, 40, 41], 40)).unwrap();
    let running = [&bad, &good].map(|q| r.engine.submit(q.clone()).unwrap());
    let [bad, got] = running.map(|g| g.collect_blocking());
    assert!(matches!(bad.last(), Some(Event::Failed(EngineError::Numeric(_)))), "{bad:?}");
    assert_eq!(answer(&got), want);
    assert_eq!(emitted_tokens(&stream.collect_blocking()).len(), 40);
    assert_ne!(r.engine.health(), Health::Failed);
    assert_eq!(r.engine.stats().numeric_faults, 1);
}

/// Requests with one picture have it encoded once if their prompts go on alike for a while behind it: the later ones
/// wait for the prefix of the first, as they do for a text, if it saves them a pass. A prefix begins again on the grid of
/// the checkpoints. Where prompts part right behind the picture, that is inside it, and each has it encoded for the rows
/// from there.
#[test]
fn a_picture_that_several_ask_about_is_encoded_once() {
    let image = picture(1, 8, 8);
    for (alike, encoded) in [(250, 1), (0, 3)] {
        let on = Arc::new(AtomicBool::new(true));
        let r = rig_with(RigOptions { slots: 3, pause_on: Some(armed(&on, prefill_start())), ..options() });
        let about = |n: u32| ask(&[text(1, 200), [text(5, alike), text(2 + n, 20)].concat()], std::slice::from_ref(&image), 6);
        let want: Vec<_> = (0..3u32).map(|n| answer(&rig_with(options()).run(about(n)))).collect();
        let first = r.engine.submit(about(0)).unwrap();
        r.gate.wait_paused();
        let rest = [1, 2].map(|n| r.engine.submit(about(n)).unwrap());
        on.store(false, Ordering::SeqCst);
        r.gate.release();
        for (n, g) in [first].into_iter().chain(rest).enumerate() {
            assert_eq!(answer(&g.collect_blocking()), want[n], "question {n}, {alike} tokens alike");
        }
        // One that comes again finds all of its prompt.
        assert_eq!(answer(&r.run(about(1))), want[1], "{alike} tokens alike");
        let stats = r.engine.stats();
        assert_eq!((stats.pictures_encoded, stats.picture_turns), (encoded, 2 * encoded), "{alike} tokens alike");
    }
}

/// What a host drafter is given has the ids of the vocabulary: it may index a table by them.
#[test]
fn a_host_drafter_never_sees_a_mark() {
    struct Listens(Arc<Mutex<Vec<TokenId>>>);
    impl HostDrafter for Listens {
        fn begin(&mut self, prompt: &[TokenId]) {
            self.0.lock().unwrap().extend(prompt);
        }
        fn extend(&mut self, emitted: &[TokenId]) {
            self.0.lock().unwrap().extend(emitted);
        }
        fn propose(&mut self, _: &mut [TokenId]) -> usize {
            0
        }
        fn observe(&mut self, _: usize, _: usize, _: bool) {}
    }
    let heard = Arc::new(Mutex::new(vec![]));
    let log = heard.clone();
    let r = rig_with(RigOptions {
        host: Some(Arc::new(move || Box::new(Listens(log.clone())))),
        host_drafts: HostDraftConfig { max_k: 2 },
        default_k: 2,
        ..options()
    });
    let q = GenerateRequest { logprobs: None, ..ask(&[text(1, 30), text(2, 20)], &[picture(1, 6, 8)], 8) };
    for _ in 0..2 {
        heard.lock().unwrap().clear();
        r.run(q.clone());
        assert!(heard.lock().unwrap().starts_with(&q.prompt));
    }
    // And there were some: the second time the picture was known, and one that differs from it is not.
    assert_eq!(r.engine.stats().pictures_encoded, 1);
    r.run(GenerateRequest { logprobs: None, ..ask(&[text(1, 30), text(2, 20)], &[picture(2, 6, 8)], 8) });
    assert_eq!(r.engine.stats().pictures_encoded, 2);
}

#[test]
fn a_picture_that_cannot_be_taken_is_refused_before_it_is_queued() {
    let q = ask(&[text(1, 30), text(2, 20)], &[picture(1, 6, 8)], 8);
    let refused = |r: &Rig, q: GenerateRequest, says: &str| match r.engine.submit(q) {
        Err(Rejected::Invalid(why)) => assert!(why.contains(says), "{why}"),
        other => panic!("{:?}", other.map(|g| g.id)),
    };
    refused(&rig_with(RigOptions { pictures: None, ..options() }), q.clone(), "no image encoder");
    let r = rig_with(options());
    refused(&r, GenerateRequest { pictures: vec![Picture { at: 30, ..q.pictures[0].clone() }], ..q.clone() }, "picture 0");
    refused(&r, ask(&[text(1, 30), text(2, 20)], &[picture(1, 9, 1)], 8), "a side may have 64");
    // Its last token is one of the picture's.
    refused(&r, ask(&[text(1, 30)], &[picture(1, 6, 8)], 8), "picture 0");
    // An encoder for smaller pictures only.
    let small = rig_with(RigOptions { pictures: Some((config(), weights(), 4 * 47)), ..options() });
    refused(&small, q.clone(), "may have 47");
    // Nothing of it reached the engine.
    assert_eq!(r.engine.stats().submitted, 0);
    assert_eq!(answer(&r.run(q)).len(), 8);
}
