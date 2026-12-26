//! Pictures in a prompt (docs/P6_VISION_GPU.md §6.2 and §6.6): the encoder's rows reach the trunk and the drafter where
//! the prompt has them, and the encoder's pass is cut between the steps of the other streams.
mod common;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{armed, decode_start, fixed, prefill_start, rig_with, start_together, usage_of, DraftScript, Rig, RigOptions};
use sparkplug_core::backend::{Backend, KernelCall};
use sparkplug_core::engine::{emitted_tokens, finish_reason, Event, FinishReason, GenerateRequest, Health, HostDraftConfig, HostDrafter, TokenLogprobs};
use sparkplug_core::ids::{RecipeId, SlotId, TokenId};
use sparkplug_core::numerics::{bf16_slice_to_f32, f32_to_bf16_bytes};
use sparkplug_core::picture::{Picture, PictureFile, PictureInput};
use sparkplug_core::reference::vision::{encode_images, inject_image_embeddings, VisionEncoderWeights, VisionImageInput};
use sparkplug_core::state::{CacheKey, CachePriority, CacheRetention, KvPoolConfig, StatePool};
use sparkplug_core::telemetry::{PauseCause, Pauses, SpanKind};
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

/// A stream that stands still while the encoder has its turn is told why: the turn leaves the span of a pass over the
/// prompt that has the picture, of no rows.
#[test]
fn a_turn_of_the_encoder_is_a_part_of_reading_its_prompt() {
    let r = rig_with(RigOptions { slots: 2, ..options() });
    let stream = r.engine.submit(fixed(&[1, 40, 41], 60)).unwrap();
    let asks = r.engine.submit(ask(&[text(1, 30), text(2, 20)], &[picture(1, 8, 8)], 4)).unwrap();
    let id = asks.id.0;
    assert_eq!(answer(&asks.collect_blocking()).len(), 4);
    assert_eq!(emitted_tokens(&stream.collect_blocking()).len(), 60);
    let mut spans = vec![];
    assert_eq!(r.engine.telemetry().ring.read_from(&mut 0, &mut spans), 0);
    let read: Vec<_> = spans.iter().filter(|s| s.kind == SpanKind::PrefillChunk && s.request == id).collect();
    let turns: Vec<_> = read.iter().filter(|s| s.args[1] == 0).collect();
    assert_eq!(turns.len() as u64, r.engine.stats().picture_turns, "{read:?}");
    assert!(turns.iter().all(|s| s.args[0] <= 30 && s.dur_us > 0), "the text before the picture is all that was read: {turns:?}");
    assert_eq!(read.iter().map(|s| s.args[1]).sum::<u64>(), 1 + 30 + 72 + 20 - 1, "the rows of the prompt are counted once");
    // The last turn does all of the work here. What the stream lost in it has a cause.
    let (longest, mut pauses) = (turns.iter().map(|s| s.dur_us).max().unwrap(), Pauses::default());
    let told: Vec<_> = spans.iter().filter_map(|s| pauses.apply(s)).filter(|p| p.by[PauseCause::Prompt as usize] >= longest).collect();
    assert!(!told.is_empty(), "no gap says that a prompt was read for {longest} µs");
}

/// Beside a stream a picture's file is read in a turn of its own, in front of the encoder's first. It leaves a span as those
/// do, also where the file gives nothing, and the stream is told why it stood still.
#[test]
fn a_file_that_is_read_beside_a_stream_is_a_part_of_reading_its_prompt() {
    const TAKES: Duration = Duration::from_millis(20);
    struct Slow(Result<Vec<f32>, String>);
    impl PictureFile for Slow {
        fn pixels(&self) -> Result<Vec<f32>, String> {
            std::thread::sleep(TAKES);
            self.0.clone()
        }
    }
    let image = picture(1, 8, 8);
    for (pixels, encoded) in [(Ok(image.chw().to_vec()), 1), (Err("gone".to_string()), 0)] {
        let on = Arc::new(AtomicBool::new(true));
        let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&on, decode_start())), ..options() });
        let stream = r.engine.submit(fixed(&[1, 40, 41], 60)).unwrap();
        r.gate.wait_paused();
        let file = PictureInput::in_file(*image.digest(), (image.width(), image.height()), Arc::new(Slow(pixels)));
        let asks = r.engine.submit(ask(&[text(1, 30), text(2, 20)], &[Arc::new(file)], 4)).unwrap();
        let id = asks.id.0;
        on.store(false, Ordering::SeqCst);
        r.gate.release();
        let failed = matches!(asks.collect_blocking().last(), Some(Event::Failed(EngineError::Config(_))));
        assert_eq!(emitted_tokens(&stream.collect_blocking()).len(), 60);
        let stats = r.engine.stats();
        assert_eq!((stats.pictures_encoded, failed), (encoded, encoded == 0));
        let mut spans = vec![];
        assert_eq!(r.engine.telemetry().ring.read_from(&mut 0, &mut spans), 0);
        let turns: Vec<_> = spans.iter().filter(|s| s.kind == SpanKind::PrefillChunk && s.request == id && s.args[1] == 0).collect();
        assert_eq!(turns.len() as u64, stats.picture_turns + 1, "{turns:?}");
        let takes = TAKES.as_micros() as u64;
        assert!(turns[0].dur_us >= takes, "{turns:?}");
        let mut pauses = Pauses::default();
        let told = spans.iter().filter_map(|s| pauses.apply(s)).any(|p| p.by[PauseCause::Prompt as usize] >= takes);
        assert!(told, "no gap of the stream says that a prompt was read");
    }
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

/// Requests with one new picture at the same time have it encoded once. Without the rows that are kept, that is so only if
/// their prompts go on alike for a while behind it: the later ones wait for the prefix of the first, as they do for a
/// text, if it saves them a pass. A prefix begins again on the grid of the checkpoints. Where prompts part right behind the
/// picture, that is inside it, and each has it encoded for the rows from there.
#[test]
fn a_picture_that_several_ask_about_is_encoded_once() {
    let image = picture(1, 8, 8);
    let kept = RigOptions::default().picture_cache;
    for (alike, picture_cache, encoded) in [(250, kept, 1), (0, kept, 1), (250, 0, 1), (0, 0, 3)] {
        let on = Arc::new(AtomicBool::new(true));
        let r = rig_with(RigOptions { slots: 3, picture_cache, pause_on: Some(armed(&on, prefill_start())), ..options() });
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
        let looked_up = if picture_cache == 0 { (0, 0, 0) } else { (if alike == 0 { 2 } else { 0 }, 1, rows_bytes(&image)) };
        assert_eq!((stats.picture_cache_hits, stats.picture_cache_misses, stats.picture_cache_bytes), looked_up, "{alike} tokens alike");
    }
}

/// The bytes of the rows of a picture.
fn rows_bytes(image: &PictureInput) -> u64 {
    (image.width() / 8 * (image.height() / 8)) as u64 * 2 * D as u64
}

/// The encodings, and what the rows that are kept came to: hits, misses and bytes.
fn counted(r: &Rig) -> [u64; 4] {
    let s = r.engine.stats();
    [s.pictures_encoded, s.picture_cache_hits, s.picture_cache_misses, s.picture_cache_bytes]
}

/// Rows that were kept go where those of the encoder go: the answer, the trunk's KV rows and the drafter's are those of
/// the rows put in by hand, whatever stood in front of the pictures when they were encoded.
#[test]
fn rows_that_were_kept_are_those_the_encoder_makes() {
    let images = [picture(1, 6, 8), picture(2, 6, 8), picture(3, 3, 5)];
    let request = ask(&[text(1, 90), text(2, 7), text(3, 0), text(4, 40)], &images, 12);
    // Every picture once, in another order and behind another text, so that no prefix is of use.
    let others = images.iter().rev().cloned().collect::<Vec<_>>();
    let before = ask(&[text(7, 33), text(8, 3), text(9, 20), text(5, 9)], &others, 2);
    for k in [0, 2] {
        let request = GenerateRequest { k: Some(k), ..request.clone() };
        let script = DraftScript::default();
        let hand = by_hand(&images, options(), &script);
        let want = answer(&hand.run(GenerateRequest { pictures: vec![], ..request.clone() }));
        let end = request.prompt.len() as u64 - 1;
        for max_prefill_rows in [8_192, 64, 7] {
            let own = DraftScript::default();
            let r = rig_with(RigOptions { max_prefill_rows, after: Some(own.hook()), ..options() });
            r.run(GenerateRequest { k: Some(k), ..before.clone() });
            let bytes = images.iter().map(|i| rows_bytes(i)).sum();
            assert_eq!(counted(&r), [3, 0, 3, bytes]);
            let what = format!("K = {k}, passes of {max_prefill_rows}");
            assert_eq!(answer(&r.run(request.clone())), want, "{what}");
            assert_eq!(counted(&r), [3, 3, 3, bytes], "{what}");
            for layer in 0..=(k > 0) as usize {
                let kv = |r: &Rig, s: &DraftScript| r.kv(&r.slot_view(s), layer, end);
                assert!(kv(&r, &own) == kv(&hand, &script), "{what}: other KV rows, layer {layer}");
            }
        }
    }
}

/// While one prompt reads the rows of its picture, pass by pass, those of another push them out of what is kept. Nothing of
/// that reaches the one that reads.
#[test]
fn a_picture_that_is_pushed_out_is_read_to_its_end() {
    let (a, b) = (picture(1, 6, 8), picture(2, 6, 8));
    let about = |image: &Arc<PictureInput>, n: u32| ask(&[text(n, 20), text(n + 1, 30)], std::slice::from_ref(image), 8);
    let requests = [about(&a, 3), about(&b, 5), about(&a, 7), about(&b, 9)];
    let want = requests.each_ref().map(|q| answer(&rig_with(options()).run(q.clone())));
    let on = Arc::new(AtomicBool::new(false));
    // Passes of 7 rows, and room for one picture.
    let one = rows_bytes(&a);
    let r = rig_with(RigOptions { slots: 4, max_prefill_rows: 7, picture_cache: one, pause_on: Some(armed(&on, prefill_start())), ..options() });
    r.run(about(&a, 11));
    assert_eq!(counted(&r), [1, 0, 1, one]);
    on.store(true, Ordering::SeqCst);
    let first = r.engine.submit(requests[0].clone()).unwrap();
    r.gate.wait_paused();
    let rest = [1, 2, 3].map(|n: usize| r.engine.submit(requests[n].clone()).unwrap());
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    for (n, g) in [first].into_iter().chain(rest).enumerate() {
        assert_eq!(answer(&g.collect_blocking()), want[n], "request {n}");
        assert!(r.engine.stats().picture_cache_bytes <= one);
    }
    let [encoded, hits, misses, held] = counted(&r);
    assert!(encoded >= 2 && encoded == misses && hits + misses == 5 && held == one, "{encoded} encoded, {hits} hits, {misses} misses, {held} bytes");
}

/// A picture that is kept does not wait for the encoder, which is at that of another request.
#[test]
fn a_picture_that_is_kept_does_not_wait_for_the_encoder() {
    let (known, new) = (picture(1, 6, 8), picture(2, 8, 8));
    let on = Arc::new(AtomicBool::new(false));
    // A turn is worth 64 rows of text, which is a part of the encoder's work: the new picture takes several.
    let r = rig_with(RigOptions { slots: 3, interleaved_prefill_rows: Some(64), pause_on: Some(armed(&on, decode_start())), ..options() });
    r.run(ask(&[text(1, 9), text(2, 20)], std::slice::from_ref(&known), 2));
    let requests = [ask(&[text(3, 9), text(4, 30)], std::slice::from_ref(&new), 4), ask(&[text(5, 9), text(6, 30)], std::slice::from_ref(&known), 4)];
    let want = requests.each_ref().map(|q| answer(&rig_with(options()).run(q.clone())));
    on.store(true, Ordering::SeqCst);
    let stream = r.engine.submit(fixed(&[1, 40, 41], 60)).unwrap();
    r.gate.wait_paused();
    let newer = r.engine.submit(requests[0].clone()).unwrap();
    // Until the new picture has had its first turn.
    let turns = r.engine.stats().picture_turns;
    while r.engine.stats().picture_turns == turns {
        r.gate.release();
        r.gate.wait_paused();
    }
    let older = r.engine.submit(requests[1].clone()).unwrap();
    r.gate.release();
    r.gate.wait_paused();
    assert_eq!(
        (r.engine.stats().pictures_encoded, r.engine.stats().picture_cache_hits),
        (1, 1),
        "the encoder is at the new picture, and the known one is there"
    );
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    for (n, g) in [newer, older].into_iter().enumerate() {
        assert_eq!(answer(&g.collect_blocking()), want[n], "request {n}");
    }
    assert_eq!(emitted_tokens(&stream.collect_blocking()).len(), 60);
    assert_eq!(counted(&r)[..3], [2, 1, 2]);
}

/// Nor does the encoder wait until nobody asks about a picture that is kept.
#[test]
fn a_new_picture_is_not_passed_by_all_that_are_kept() {
    let (known, new) = ([picture(1, 6, 8), picture(3, 8, 6)], picture(2, 8, 8));
    let on = Arc::new(AtomicBool::new(false));
    let r = rig_with(RigOptions { slots: 3, interleaved_prefill_rows: Some(64), pause_on: Some(armed(&on, decode_start())), ..options() });
    r.run(ask(&[text(1, 9), text(2, 9), text(3, 9)], &known, 2));
    // Three questions about both in one prompt: six times rows that are kept.
    let texts: Vec<_> = (0..7).map(|n| text(10 + n, 9)).collect();
    let requests = [ask(&texts, &known.iter().cycle().take(6).cloned().collect::<Vec<_>>(), 4), ask(&[text(5, 9), text(6, 30)], std::slice::from_ref(&new), 4)];
    let want = requests.each_ref().map(|q| answer(&rig_with(options()).run(q.clone())));
    on.store(true, Ordering::SeqCst);
    let stream = r.engine.submit(fixed(&[1, 40, 41], 60)).unwrap();
    r.gate.wait_paused();
    let running = requests.each_ref().map(|q| r.engine.submit(q.clone()).unwrap());
    let turns = r.engine.stats().picture_turns;
    while r.engine.stats().picture_turns == turns {
        r.gate.release();
        r.gate.wait_paused();
    }
    let hits = r.engine.stats().picture_cache_hits;
    assert!((1..3).contains(&hits), "the encoder has begun after {hits} of 6");
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    for (n, g) in running.into_iter().enumerate() {
        assert_eq!(answer(&g.collect_blocking()), want[n], "request {n}");
    }
    assert_eq!(emitted_tokens(&stream.collect_blocking()).len(), 60);
    assert_eq!(counted(&r)[..3], [3, 6, 3]);
}

/// What a request says about the prefix cache holds for the rows of its pictures: one that starts cold has them made for
/// itself and leaves nothing, and one that only uses leaves nothing.
#[test]
fn the_cache_policy_of_a_request_holds_for_its_pictures() {
    use sparkplug_core::CachePolicy;
    let image = picture(1, 6, 8);
    let bytes = rows_bytes(&image);
    let r = rig_with(options());
    for (n, (cache, want)) in [
        (CachePolicy::Bypass, [1, 0, 0, 0]),
        (CachePolicy::UseOnly, [2, 0, 1, 0]),
        (CachePolicy::UseAndStore, [3, 0, 2, bytes]),
        (CachePolicy::Bypass, [4, 0, 2, bytes]),
        (CachePolicy::UseOnly, [4, 1, 2, bytes]),
        (CachePolicy::UseAndStore, [4, 2, 2, bytes]),
    ]
    .into_iter()
    .enumerate()
    {
        let q = GenerateRequest { cache, ..ask(&[text(20 + n as u32, 9), text(2, 20)], std::slice::from_ref(&image), 4) };
        assert_eq!(answer(&r.run(q.clone())), answer(&rig_with(options()).run(q)), "request {n}");
        assert_eq!(counted(&r), want, "request {n}, {cache:?}");
    }
}

/// Rows of which one is no number are never kept, and a request that ends in a numeric fault takes with it what it may
/// have read: what is wrong there would come back with every question about the picture.
#[test]
fn a_numeric_fault_leaves_no_rows_behind() {
    let good = picture(2, 5, 6);
    let r = rig_with(options());
    let about = |image: &Arc<PictureInput>, n: u32| ask(&[text(n, 9), text(4, 30)], std::slice::from_ref(image), 4);
    r.run(about(&good, 1));
    assert_eq!(counted(&r), [1, 0, 1, rows_bytes(&good)]);
    let mut chw = good.chw().to_vec();
    chw[77] = f32::NAN;
    let bad = Arc::new(PictureInput::new(chw, 48, 40).unwrap());
    assert!(matches!(r.run(about(&bad, 2)).last(), Some(Event::Failed(EngineError::Numeric(_)))));
    assert_eq!(counted(&r), [2, 0, 2, 0]);
    assert_eq!(answer(&r.run(about(&good, 3))), answer(&rig_with(options()).run(about(&good, 3))));
    assert_eq!(counted(&r), [3, 0, 3, rows_bytes(&good)]);
}

/// The repetition penalty sees the image token even after the slot has restored all the pictures.
#[test]
fn picture_repetition_engine_check() {
    use common::{under, Draft, Next, Rule};
    use sparkplug_core::arch::WindowLimits;

    let allowed: Rule = Arc::new(|_| Next::of(|t| t == IMG || t == 43));
    let mut request = ask(&[vec![], vec![42; 80]], &[picture(1, 1, 1)], 6);
    request.sampling.repetition_penalty = 2.0;
    request.sampling.logit_bias = vec![(IMG, 100.0), (43, 75.0)];
    let usual = answer(&rig_with(options()).run(request.clone()));
    assert_eq!(usual[0].0, IMG);
    for masked in [false, true] {
        let mut want = None;
        for k in [0, 3] {
            let script = DraftScript::default();
            let r = rig_with(RigOptions {
                picture_repetition: true,
                picture_cache: 0,
                window: WindowLimits::for_k(3).unwrap(),
                after: Some(script.hook()),
                ..options()
            });
            let mut q = GenerateRequest { k: Some(k), ..request.clone() };
            if masked {
                q.sampling.logit_bias.push((44, 200.0));
                q = under(&allowed, q).0;
            }
            script.set(q.prompt.len(), &[43; 6], &[[Draft::Wrong; 3]]);
            for hot in [false, true] {
                let ev = r.run(q.clone());
                assert_eq!(usage_of(&ev).cached_tokens >= 3, hot);
                let got = answer(&ev);
                assert_eq!(got[0].0, 43);
                assert_eq!(got[0].1[1..], usual[0].1[1..]);
                assert_eq!(&got, want.get_or_insert_with(|| got.clone()));
            }
            assert_eq!(r.engine.stats().pictures_encoded, 1);
            if k > 0 && !masked {
                assert!(script.rewritten().1 > 0);
            }
        }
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

/// A question about these pictures, in this order, with a few tokens of text between them.
fn about(images: &[Arc<PictureInput>], n: u32) -> GenerateRequest {
    let texts: Vec<_> = (0..=images.len() as u32).map(|i| text(100 + i, 5)).collect();
    ask(&texts, images, n)
}

/// Each distinct picture missing after prefix restore counts once at admission. A request beyond the limit
/// ends before the encoder runs, and nobody else notices.
#[test]
fn a_request_with_too_many_new_pictures_ends_before_the_encoder_runs() {
    let images: Vec<_> = (0..12).map(|n| picture(n, 1, 2)).collect();
    let refused = |events: &[Event]| match events.last() {
        Some(Event::Failed(EngineError::TooManyPictures { new, most })) => (*new, *most),
        _ => panic!("{events:?}"),
    };
    let r = rig_with(RigOptions { max_new_pictures: 3, slots: 2, ..options() });
    let stream = r.engine.submit(fixed(&[1, 40, 41], 60)).unwrap();
    assert_eq!(refused(&r.run(about(&images[..4], 2))), (4, 3));
    assert_eq!((counted(&r), r.engine.stats().refused), ([0; 4], 1));
    let twice = [&images[..3], &images[..3]].concat();
    for (n, request) in
        [about(&twice, 2), about(&images[..3], 2), about(&images[..6], 2), about(&[&images[3..6], &images[..1]].concat(), 2)].into_iter().enumerate()
    {
        let want = answer(&rig_with(options()).run(request.clone()));
        assert_eq!(answer(&r.run(request)), want, "request {n}");
    }
    assert_eq!(counted(&r)[0], 6);
    // A growing conversation passes the limit without being held to it, and a jump does not.
    assert_eq!(refused(&r.run(about(&images[..10], 2))), (4, 3));
    answer(&r.run(about(&images[..9], 2)));
    answer(&r.run(about(&images, 2)));
    assert_eq!(counted(&r)[0], 12);
    assert_eq!(emitted_tokens(&stream.collect_blocking()).len(), 60);
    assert_ne!(r.engine.health(), Health::Failed);

    // A request that looks nothing up finds nothing, whatever there is.
    let cold = GenerateRequest { cache: sparkplug_core::CachePolicy::Bypass, ..about(&images[..4], 2) };
    assert_eq!(refused(&r.run(cold)), (4, 3));
}

/// Pixels that are in a file, and how often somebody asked for them.
struct Counted {
    pixels: Result<Vec<f32>, String>,
    asked: Arc<AtomicU64>,
}

impl PictureFile for Counted {
    fn pixels(&self) -> Result<Vec<f32>, String> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        self.pixels.clone()
    }
}

/// A conversation whose pictures stay in their files gets the answers of one that has their pixels, and the files are
/// read for the encoder only: none of a picture that the slot has, or whose rows are kept.
#[test]
fn a_picture_in_a_file_is_read_when_the_encoder_wants_it() {
    let images: Vec<_> = (0..6).map(|n| picture(n, 2, 3)).collect();
    let asked = Arc::new(AtomicU64::new(0));
    let filed = |image: &Arc<PictureInput>, pixels| {
        let file = Counted { pixels, asked: asked.clone() };
        Arc::new(PictureInput::in_file(*image.digest(), (image.width(), image.height()), Arc::new(file)))
    };
    let in_files: Vec<_> = images.iter().map(|i| filed(i, Ok(i.chw().to_vec()))).collect();
    for picture_cache in [RigOptions::default().picture_cache, 0] {
        let r = rig_with(RigOptions { slots: 2, picture_cache, ..options() });
        asked.store(0, Ordering::SeqCst);
        // With a stream beside it, and without.
        let stream = r.engine.submit(fixed(&[1, 40, 41], 60)).unwrap();
        for n in 1..=6 {
            let want = answer(&rig_with(options()).run(about(&images[..n], 3)));
            assert_eq!(answer(&r.run(about(&in_files[..n], 3))), want, "{n} pictures");
            assert_eq!((counted(&r)[0], asked.load(Ordering::SeqCst)), (n as u64, n as u64));
        }
        assert_eq!(emitted_tokens(&stream.collect_blocking()).len(), 60);
    }

    // A file that gives nothing any more, or another picture, ends the request that has it.
    let r = rig_with(RigOptions { slots: 2, ..options() });
    for (pixels, why) in [(Err("gone".to_string()), "gone"), (Ok(images[1].chw().to_vec()), "other pixels")] {
        let bad = [in_files[2].clone(), filed(&images[0], pixels)];
        let events = r.run(about(&bad, 3));
        assert!(matches!(events.last(), Some(Event::Failed(EngineError::Config(e))) if e.contains(why)), "{events:?}");
        assert_ne!(r.engine.health(), Health::Failed);
    }
    let good = about(&images[2..4], 3);
    assert_eq!(answer(&r.run(good.clone())), answer(&rig_with(options()).run(good)));
}

/// Requests take turns at the encoder: one with a single picture has it after one more of a request with many, not after
/// all of them.
#[test]
fn a_single_picture_does_not_wait_for_all_of_a_long_conversation() {
    let many: Vec<_> = (0..10).map(|n| picture(n, 2, 3)).collect();
    let requests = [about(&many, 3), about(&[picture(50, 2, 3)], 3)];
    let want = requests.each_ref().map(|q| answer(&rig_with(options()).run(q.clone())));
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { slots: 2, pause_on: Some(armed(&on, prefill_start())), ..options() });
    let long = r.engine.submit(requests[0].clone()).unwrap();
    r.gate.wait_paused();
    let short = r.engine.submit(requests[1].clone()).unwrap();
    on.store(false, Ordering::SeqCst);
    // The long one is paused at a pass over its first picture. What the encoder has read when the short one is answered:
    r.gate.release();
    let got = answer(&short.collect_blocking());
    let read = r.engine.stats().pictures_encoded;
    assert_eq!(got, want[1]);
    assert_eq!(answer(&long.collect_blocking()), want[0]);
    assert!(read < 9, "{read} pictures were read when the single one was answered");
    assert_eq!(counted(&r)[0], 11);
}

/// Of ten pictures the rows of six are kept. A prompt that reads all ten again has four encoded: what it still needs is not
/// pushed out by what it has read.
#[test]
fn a_conversation_larger_than_the_budget_is_not_encoded_all_over_again() {
    let images: Vec<_> = (0..10).map(|n| picture(n, 2, 3)).collect();
    let rows = rows_bytes(&images[0]);
    let request = about(&images, 3);
    let want = answer(&rig_with(options()).run(request.clone()));
    for (room, again) in [(10, 0), (6, 4), (1, 9), (0, 10)] {
        let r = rig_with(RigOptions { slots: 2, picture_cache: room * rows, ..options() });
        // Behind another text, so that the prefix is of no use.
        let other = GenerateRequest { prompt: [&[1, 77][..], &request.prompt[2..]].concat(), ..request.clone() };
        r.run(other);
        assert_eq!(answer(&r.run(request.clone())), want, "room for {room}");
        assert_eq!(counted(&r)[0], 10 + again, "room for {room}");
        assert_eq!(r.engine.stats().picture_cache_bytes, room * rows);
    }
}

/// B and C fill the cache. A repeats either after both of them or at once.
#[test]
fn repeated_pictures_do_not_evict_those_needed_sooner() {
    for (columns, order) in [(2, [0, 1, 2, 0, 1, 2]), (3, [0, 1, 2, 0, 1, 2]), (2, [0, 0, 0, 0, 1, 2])] {
        let images = [picture(1, 1, 2), picture(2, 1, 2), picture(3, 1, columns)];
        let room = rows_bytes(&images[1]) + rows_bytes(&images[2]);
        let script = DraftScript::default();
        let r =
            rig_with(RigOptions { slots: 1, max_new_pictures: 1, picture_cache: room, picture_cache_next_use: true, after: Some(script.hook()), ..options() });
        for image in &images[1..] {
            answer(&r.run(ask(&[text(7, 5), text(8, 5)], std::slice::from_ref(image), 2)));
        }
        assert_eq!(counted(&r), [2, 0, 2, room]);
        let request = GenerateRequest { k: Some(2), ..about(&order.map(|n| images[n].clone()), 4) };
        let events = r.run(request.clone());
        assert!(usage_of(&events).cached_tokens <= 1);
        let (want, rows) = alone(&request);
        assert_eq!(answer(&events), want);
        assert!(rows_in(&r, &script, 0, &request) == rows);
        assert_eq!(counted(&r), [4, 4, 4, room]);
    }
}

#[test]
fn the_default_picture_cache_policy_allows_repeat_evictions() {
    let (a, b, c) = (picture(1, 1, 2), picture(2, 1, 2), picture(3, 1, 2));
    let room = rows_bytes(&b) + rows_bytes(&c);
    let r = rig_with(RigOptions { slots: 1, max_new_pictures: 1, picture_cache: room, ..options() });
    for image in [&b, &c] {
        answer(&r.run(ask(&[text(7, 5), text(8, 5)], std::slice::from_ref(image), 2)));
    }
    assert_eq!(counted(&r), [2, 0, 2, room]);

    // Only A is missing at admission. The default policy evicts B and C as their earlier uses come up.
    let request = GenerateRequest { k: Some(2), ..about(&[a.clone(), b.clone(), c.clone(), a, b, c], 4) };
    assert_eq!(answer(&r.run(request.clone())), alone(&request).0);
    assert_eq!(counted(&r), [6, 2, 6, room]);
}

#[test]
fn repetition_and_next_use_are_independent_with_a_live_picture_cache() {
    let (a, b, c) = (picture(1, 1, 2), picture(2, 1, 2), picture(3, 1, 2));
    let room = rows_bytes(&b) + rows_bytes(&c);
    let mut request = GenerateRequest { k: Some(2), ..about(&[a.clone(), b.clone(), c.clone(), a, b.clone(), c.clone()], 4) };
    request.sampling.repetition_penalty = 2.0;
    request.sampling.logit_bias = vec![(IMG, 100.0), (43, 75.0)];
    assert!(!request.prompt.contains(&43));
    for repetition in [false, true] {
        let mut baseline = None;
        for next_use in [false, true] {
            let script = DraftScript::default();
            let r = rig_with(RigOptions {
                slots: 1,
                max_new_pictures: 1,
                picture_cache: room,
                picture_cache_next_use: next_use,
                picture_repetition: repetition,
                after: Some(script.hook()),
                ..options()
            });
            for image in [&b, &c] {
                answer(&r.run(ask(&[text(7, 5), text(8, 5)], std::slice::from_ref(image), 2)));
            }
            assert_eq!(counted(&r), [2, 0, 2, room]);
            let events = r.run(request.clone());
            let got = answer(&events);
            assert_eq!(got[0].0, if repetition { 43 } else { IMG });
            assert_eq!(counted(&r), if next_use { [4, 4, 4, room] } else { [6, 2, 6, room] });
            let answer_and_rows = (got, rows_in(&r, &script, 0, &request));
            assert!(answer_and_rows == *baseline.get_or_insert_with(|| answer_and_rows.clone()), "eviction changed the answer or prompt rows");
            let mut neutral = request.clone();
            neutral.sampling.repetition_penalty = 1.0;
            let events = r.run(neutral);
            assert_eq!(answer(&events)[0].0, IMG);
        }
    }
}

#[test]
fn a_picture_fork_uses_its_own_history_and_leaves_no_penalty_for_the_next_request() {
    let mut parent = ask(&[vec![], vec![42; 80]], &[picture(1, 1, 1)], 4);
    parent.retention = CacheRetention { key: Some(CacheKey(1)), ttl: Some(Duration::from_secs(30)), ..Default::default() };
    parent.sampling.logit_bias = vec![(IMG, 100.0), (43, 75.0)];
    let r = rig_with(RigOptions { slots: 2, picture_cache: 0, picture_repetition: true, ..options() });
    assert_eq!(answer(&r.run(parent.clone()))[0].0, IMG);
    let mut child = GenerateRequest { fork_parent: true, retention: CacheRetention { key: Some(CacheKey(2)), ..Default::default() }, ..parent.clone() };
    child.sampling.repetition_penalty = 2.0;
    let events = r.run(child);
    assert!(usage_of(&events).cached_tokens >= 3);
    assert_eq!(answer(&events)[0].0, 43);
    assert_eq!(r.pool.stats().forks, 1);
    assert_eq!(r.engine.stats().pictures_encoded, 1);

    let mut text = fixed(&vec![42; parent.prompt.len()], 128);
    text.retention.key = Some(CacheKey(3));
    text.sampling = parent.sampling;
    text.sampling.repetition_penalty = 2.0;
    let got = emitted_tokens(&r.run(text.clone()));
    let baseline = rig_with(options());
    assert_eq!(got.len(), 128);
    assert_eq!(got[0], IMG);
    assert_eq!(got, emitted_tokens(&baseline.run(text)));
}

/// The next use in another prompt matters even when the new picture repeats at once.
#[test]
fn another_reader_keeps_its_turn_at_the_rows() {
    let (a, b, c) = (picture(1, 1, 2), picture(2, 1, 2), picture(3, 1, 2));
    let on = Arc::new(AtomicBool::new(false));
    let room = rows_bytes(&b) + rows_bytes(&c);
    let r = rig_with(RigOptions {
        slots: 3,
        max_prefill_rows: 2,
        picture_cache: room,
        picture_cache_next_use: true,
        pause_on: Some(armed(&on, decode_start())),
        ..options()
    });
    answer(&r.run(about(&[b.clone(), c.clone()], 2)));
    let asked = Arc::new(AtomicU64::new(0));
    let file = Counted { pixels: Ok(b.chw().to_vec()), asked: asked.clone() };
    let kept = PictureInput::in_file(*b.digest(), (b.width(), b.height()), Arc::new(file));
    on.store(true, Ordering::SeqCst);
    let stream = r.engine.submit(fixed(&[1, 40, 41], 10)).unwrap();
    r.gate.wait_paused();
    let writer = r.engine.submit(about(&[a.clone(), a], 2)).unwrap();
    let reader =
        r.engine.submit(GenerateRequest { cache: sparkplug_core::CachePolicy::UseOnly, ..about(&[c.clone(), c.clone(), c, Arc::new(kept)], 2) }).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    answer(&writer.collect_blocking());
    answer(&reader.collect_blocking());
    assert_eq!(emitted_tokens(&stream.collect_blocking()).len(), 10);
    assert_eq!(asked.load(Ordering::SeqCst), 0);
    assert_eq!(counted(&r), [4, 4, 4, room]);
}

/// What the engine takes for pictures beside the encoder, to the byte: `VisionArgs::memory` of the command line counts the
/// rows of the largest picture in BF16, and a number for each.
#[test]
fn the_buffers_for_pictures_are_what_the_plan_counts() {
    let taken = |o: RigOptions| {
        let r = rig_with(o);
        r.run(fixed(&[1, 40, 41], 2));
        let backend = r.backend.0.lock().unwrap();
        backend.mem().allocated_bytes()
    };
    let (tokens, width) = (256 / 4, D as u64);
    // The encoder of the reference backend has one buffer there, for its rows in FP32: a part of the scratch.
    let encoder = tokens * 4 * width;
    assert_eq!(taken(options()) - taken(RigOptions { pictures: None, ..options() }), encoder + tokens * (2 * width + 4));
}

/// ADR-017: all of the above with one pool of KV pages for all slots, where a slot finds its rows through its page table.
#[test]
fn all_of_it_holds_with_one_pool_of_pages_for_all_slots() {
    common::again_with_pages("all_of_it_holds_with_one_pool_of_pages_for_all_slots", 17);
}

const PAGE: usize = KvPoolConfig::PAGE as usize;

/// What [`answer`] tells of one.
type Answer = Vec<(TokenId, Vec<(TokenId, u32)>)>;
/// KV rows and indexer keys, layer by layer.
type Rows = Vec<(Vec<u8>, Vec<u8>)>;

/// One pool of `pages` pages for all slots, and nothing is kept of what the encoder makes: a picture that comes out of
/// the prefix cache comes out of the pages.
fn paged(pages: u64, slots: u32) -> RigOptions {
    RigOptions { slots, kv_pool: Some(KvPoolConfig::of(pages * KvPoolConfig::PAGE)), picture_cache: 0, ..options() }
}

/// A slot with memory of its own and nothing in it: the answer to `q`, and the KV rows of its prompt in the trunk and,
/// with drafts, in the drafter.
fn alone(q: &GenerateRequest) -> (Answer, Rows) {
    let script = DraftScript::default();
    let r = rig_with(RigOptions { after: Some(script.hook()), picture_cache: 0, ..options() });
    (answer(&r.run(q.clone())), rows_in(&r, &script, 0, q))
}

/// The KV rows that `slot` has for the prompt of `q`.
fn rows_in(r: &Rig, script: &DraftScript, slot: SlotId, q: &GenerateRequest) -> Rows {
    (0..=(q.k > Some(0)) as usize).map(|layer| r.kv(&script.view_of(slot), layer, q.prompt.len() as u64 - 1)).collect()
}

/// Three questions about one picture that lies across the end of a page. They have the pages of what they have in common
/// once between them, the one it ends in each for itself, and every slot reads the rows it would have written alone.
#[test]
fn questions_about_one_picture_have_its_pages_in_common() {
    let image = picture(1, 6, 8);
    let about = |n: u32, k: u8| GenerateRequest {
        k: Some(k),
        ..ask(&[text(1, PAGE - 26), [text(5, 300), text(20 + n, 40)].concat()], std::slice::from_ref(&image), 12)
    };
    let picture_at = about(0, 0).pictures[0].at;
    assert!(picture_at < PAGE && picture_at + 54 > PAGE, "across the end of the first page: {picture_at}");
    for k in [0, 2] {
        let on = Arc::new(AtomicBool::new(true));
        let script = DraftScript::default();
        let r = rig_with(RigOptions { pause_on: Some(armed(&on, prefill_start())), after: Some(script.hook()), ..paged(12, 3) });
        let requests = [0, 1, 2].map(|n| about(n, k));
        let running = start_together(&r, &on, &requests);
        let got: Vec<_> = running.into_iter().map(|g| answer(&g.collect_blocking())).collect();
        let mut held: Vec<_> = (0..3).map(|slot| script.view_of(slot).page_table).collect();
        held.dedup();
        assert_eq!(held.len(), 3, "a table for each slot");
        for (n, q) in requests.iter().enumerate() {
            let (want, rows) = alone(q);
            assert_eq!(got[n], want, "question {n}, K = {k}");
            assert!((0..3).any(|slot| rows_in(&r, &script, slot, q) == rows), "question {n}, K = {k}: no slot has its rows");
        }
        let (stats, pages) = (r.engine.stats(), r.engine.stats().kv_pages);
        assert_eq!(stats.pictures_encoded, 1, "K = {k}");
        // The first 585 tokens are alike, and the last checkpoint in them is at 576: two whole pages and a part of the third.
        assert_eq!((pages.shared, pages.copies), (2, 2), "K = {k}: {pages:?}");
        assert_eq!((pages.reserved, pages.idle, stats.waited_for_pages), (0, pages.total - pages.free, 0), "K = {k}: {pages:?}");
    }
}

/// One slot. Another conversation with a picture of the same size at the same place takes it, and the first goes on
/// where it was, out of its pages and its last checkpoint. In a pool without room for both it begins again, picture and
/// all, and says the same.
#[test]
fn a_conversation_with_a_picture_goes_on_from_its_pages_without_its_slot() {
    let turn = |id: u32| GenerateRequest { k: Some(2), ..ask(&[text(1, 230), text(2, 90)], &[picture(id, 6, 8)], 12) };
    let next = |of: &GenerateRequest, said: &[TokenId]| GenerateRequest { prompt: [&of.prompt[..], said, &text(9, 30)].concat(), ..of.clone() };
    let (first, second) = (turn(1), turn(2));
    let (want, other) = (alone(&first).0, alone(&second).0);
    let said: Vec<TokenId> = want.iter().map(|t| t.0).collect();
    let goes_on = next(&first, &said);
    let (then, rows) = alone(&goes_on);
    for (pages, stays) in [(6, true), (3, false)] {
        let script = DraftScript::default();
        let r = rig_with(RigOptions { after: Some(script.hook()), ..paged(pages, 1) });
        assert_eq!(answer(&r.run(first.clone())), want, "{pages} pages");
        // Its prompt differs in the picture alone.
        assert_eq!(answer(&r.run(second.clone())), other, "{pages} pages");
        assert_eq!(r.engine.stats().pictures_encoded, 2, "{pages} pages");
        let cached = r.engine.stats().cached_tokens;
        assert!(cached <= 231, "nothing behind the place of the picture is common to both: {cached}");
        let ev = r.run(goes_on.clone());
        assert_eq!(answer(&ev), then, "{pages} pages");
        assert!(rows_in(&r, &script, 0, &goes_on) == rows, "{pages} pages: other KV rows");
        // The last checkpoint is on the grid of 64, in front of the last token, which no step has read.
        let resumed = (first.prompt.len() + said.len() - 1) / 64 * 64;
        assert!(resumed > first.prompt.len());
        assert_eq!(usage_of(&ev).cached_tokens as usize == resumed, stays, "{pages} pages: {} of {resumed}", usage_of(&ev).cached_tokens);
        let stats = r.engine.stats();
        assert_eq!((stats.pictures_encoded, stats.kv_pages.evicted > 0), (if stays { 2 } else { 3 }, !stays), "{pages} pages: {:?}", stats.kv_pages);
    }
}

/// More questions with pictures than the pool has room for. They wait for pages, conversations that have ended give
/// theirs up, a part of a picture may be read when another request gets a slot, and every answer is the one it is alone.
#[test]
fn slots_with_pictures_wait_for_pages_and_answer_as_they_do_alone() {
    for (max_prefill_rows, picture_cache) in [(8_192, 0), (64, 0), (40, 1 << 20)] {
        let on = Arc::new(AtomicBool::new(true));
        let o = RigOptions { max_prefill_rows, picture_cache, pause_on: Some(armed(&on, prefill_start())), ..paged(7, 4) };
        let r = rig_with(RigOptions { queue_capacity: 16, step_batch: 4, ..o });
        let one = |n: u32| {
            let images = [picture(n, 6, 8), picture(n % 3, 3 + n % 4, 5)];
            GenerateRequest { k: Some(n as u8 % 3), ..ask(&[text(n, 100 + 37 * n as usize), text(n + 1, 40), text(n + 2, 60)], &images, 10 + 3 * n) }
        };
        let requests: Vec<_> = (0..9).map(one).collect();
        let running = start_together(&r, &on, &requests);
        for (n, (g, q)) in running.into_iter().zip(&requests).enumerate() {
            assert_eq!(answer(&g.collect_blocking()), alone(q).0, "request {n}, passes of {max_prefill_rows}");
        }
        let stats = r.engine.stats();
        assert!(stats.waited_for_pages > 0 && stats.kv_pages.evicted > 0, "passes of {max_prefill_rows}: {stats:?}");
        assert_eq!((stats.failed, stats.ended_for_pages, stats.kv_pages.reserved), (0, 0, 0), "passes of {max_prefill_rows}: {stats:?}");
        assert_eq!(stats.kv_pages.idle, stats.kv_pages.total - stats.kv_pages.free, "nobody runs: {:?}", stats.kv_pages);
    }
}

/// When the pages run out, a conversation with a picture that its client called important stays, and those that came
/// after it go. Without a hint the oldest goes, which is that one.
#[test]
fn the_pool_keeps_the_picture_that_a_hint_asks_it_to_keep() {
    let turn = |id: u32, priority| GenerateRequest {
        retention: CacheRetention { priority, ..Default::default() },
        ..ask(&[text(id, 230), text(id + 1, 150)], &[picture(id, 6, 8)], 12)
    };
    for (priority, stays) in [(CachePriority::High, true), (CachePriority::Normal, false)] {
        // Two pages for each, and room for three of them.
        let r = rig_with(paged(6, 1));
        let first = turn(1, priority);
        let want = answer(&r.run(first.clone()));
        for id in [3, 5, 7] {
            r.run(turn(id, CachePriority::Normal));
        }
        assert!(r.engine.stats().kv_pages.evicted > 0, "{priority:?}");
        let ev = r.run(first.clone());
        assert_eq!(answer(&ev), want, "{priority:?}");
        let cached = usage_of(&ev).cached_tokens as usize;
        assert_eq!((cached == first.prompt.len() - 1, r.engine.stats().pictures_encoded), (stays, if stays { 4 } else { 5 }), "{priority:?}: {cached} cached");
    }
}
