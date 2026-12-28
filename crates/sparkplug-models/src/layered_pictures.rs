//! Prefill passes that are cut beside an image encoder, and who leaves in the middle of one.
//! The rig is that of the integration tests, and the prompts are made as in `tests/pictures.rs`.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use sparkplug_core::engine::{emitted_tokens, finish_reason, Event, FinishReason, GenerateRequest, Health, TokenLogprobs};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::picture::{Picture, PictureInput};
use sparkplug_core::reference::vision::VisionEncoderWeights;
use sparkplug_core::state::StatePool;
use sparkplug_core::telemetry::SpanKind;
use sparkplug_format::fixture::vision::{config, BREAK, END, IMG};

use crate::common::{self, armed, decode_start, fixed, rig_with, Rig, RigOptions};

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

/// What [`answer`] tells of one.
type Answer = Vec<(TokenId, Vec<(TokenId, u32)>)>;

/// The tokens and the bits of the log-probabilities.
fn answer(events: &[Event]) -> Vec<(TokenId, Vec<(TokenId, u32)>)> {
    assert_eq!(finish_reason(events), Some(FinishReason::Length), "{events:?}");
    let bits = |l: &TokenLogprobs| (l.token, [(l.token, l.logprob)].iter().chain(&l.top).map(|&(t, p)| (t, p.to_bits())).collect());
    events.iter().flat_map(|e| if let Event::Tokens { logprobs, .. } = e { logprobs.iter().flatten().map(bits).collect() } else { vec![] }).collect()
}

/// A six-block trunk, with the same weights and limits whether the encoder is open or closed.
fn layered_pictures(open: bool) -> RigOptions {
    let mut o = options();
    if !open {
        o.pictures = None;
    }
    RigOptions {
        slots: 4,
        step_batch: 4,
        interleaved_prefill_rows: Some(48),
        layered_prefill_rows: 512,
        artifact: Some(common::six_blocks(RecipeId::MXFP4)),
        ..o
    }
}

fn checked_answer(events: &[Event], count: usize) -> Answer {
    let got = answer(events);
    assert_eq!(got.len(), count);
    assert_eq!(got.iter().map(|x| x.0).collect::<Vec<_>>(), emitted_tokens(events));
    assert!(got.iter().all(|x| x.1.len() == 6));
    got
}

/// For each step of the first stream, the prompt segments that preceded it (request, first row, rows committed).
fn prompt_rounds(r: &Rig, stream: u64) -> Vec<Vec<(u64, u64, u64)>> {
    let mut spans = vec![];
    assert_eq!(r.engine.telemetry().ring.read_from(&mut 0, &mut spans), 0);
    let mut rounds = vec![];
    let mut current = vec![];
    for s in spans {
        match s.kind {
            SpanKind::PrefillChunk if s.request != stream => current.push((s.request, s.args[0], s.args[1])),
            SpanKind::FirstToken | SpanKind::DecodeStep if s.request == stream => rounds.push(std::mem::take(&mut current)),
            _ => {}
        }
    }
    assert!(current.is_empty(), "the stream ended before the last pass: {current:?}");
    while rounds.last().is_some_and(Vec::is_empty) {
        rounds.pop();
    }
    rounds
}

#[test]
fn layered_text_beside_a_stream_with_and_without_an_encoder() {
    let run = |open| {
        let on = Arc::new(AtomicBool::new(true));
        let r = rig_with(RigOptions { pause_on: Some(armed(&on, decode_start())), ..layered_pictures(open) });
        let stream = r.engine.submit(ask(&[text(7, 3)], &[], 24)).unwrap();
        r.gate.wait_paused();
        let a = r.engine.submit(ask(&[text(8, 199)], &[], 6)).unwrap();
        let b = r.engine.submit(ask(&[text(9, 59)], &[], 6)).unwrap();
        on.store(false, Ordering::SeqCst);
        r.gate.release();
        let id = stream.id.0;
        let got = [checked_answer(&stream.collect_blocking(), 24), checked_answer(&a.collect_blocking(), 6), checked_answer(&b.collect_blocking(), 6)];
        let rounds = prompt_rounds(&r, id);
        eprintln!("text open={open} rounds={rounds:?}");
        eprintln!("text open={open} answers={got:?}");
        assert_eq!(r.engine.stats().picture_turns, 0);
        (got, rounds)
    };
    let (closed, parts) = run(false);
    let (open, passes) = run(true);
    assert_eq!(open, closed);
    assert!(parts[0].is_empty());
    assert_eq!(parts[1..6], vec![vec![(3, 0, 0), (2, 0, 0)]; 5]);
    assert_eq!(parts[6..], [vec![(3, 0, 59), (2, 0, 199)]]);
    assert_eq!(passes, parts);
}

/// Submit the picture at the first stream step after part one, before the next part can start.
#[test]
fn layered_picture_arriving_mid_pass_waits_for_the_last_part() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { pause_on: Some(armed(&on, decode_start())), ..layered_pictures(true) });
    let first = ask(&[text(7, 3)], &[], 24);
    let plain = ask(&[text(8, 240)], &[], 6);
    let image = ask(&[text(9, 3), text(10, 5)], &[picture(4, 2, 3)], 6);
    let stream = r.engine.submit(first.clone()).unwrap();
    r.gate.wait_paused();
    let a = r.engine.submit(plain.clone()).unwrap();
    r.gate.release();
    r.gate.wait_paused();
    let b = r.engine.submit(image.clone()).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (id, t, p) = (stream.id.0, a.id.0, b.id.0);
    let events = [stream.collect_blocking(), a.collect_blocking(), b.collect_blocking()];
    let rounds = prompt_rounds(&r, id);
    eprintln!("arrival rounds={rounds:?}");
    assert_eq!(rounds[1..5], vec![vec![(t, 0, 0)]; 4], "encoder interrupted a cut pass");
    assert_eq!(rounds[5..], [vec![(t, 0, 240)], vec![(p, 0, 0)], vec![(p, 0, 0)], vec![(p, 0, 16)]]);
    assert_eq!((r.engine.stats().pictures_encoded, r.engine.stats().picture_turns), (1, 2));
    for ((q, n), got) in [(first, 24), (plain, 6), (image, 6)].into_iter().zip(events) {
        let want = rig_with(layered_pictures(true)).run(q);
        assert_eq!(checked_answer(&got, n), checked_answer(&want, n));
    }
}

/// After the first picture is consumed, the encoder yields a turn with an empty buffer. The second picture
/// is still ahead, with enough intervening text to start a cut if we checked the buffer alone.
#[test]
fn layered_unread_picture_blocks_a_cut_even_when_the_buffer_is_empty() {
    let on = Arc::new(AtomicBool::new(true));
    let r = rig_with(RigOptions { pause_on: Some(armed(&on, decode_start())), ..layered_pictures(true) });
    let first = ask(&[text(7, 3)], &[], 24);
    let both = ask(&[text(11, 3), text(12, 300), text(13, 5)], &[picture(4, 2, 3), picture(5, 2, 3)], 6);
    let stream = r.engine.submit(first.clone()).unwrap();
    r.gate.wait_paused();
    let reader = r.engine.submit(both.clone()).unwrap();
    on.store(false, Ordering::SeqCst);
    r.gate.release();
    let (id, p) = (stream.id.0, reader.id.0);
    let (left, right) = (stream.collect_blocking(), reader.collect_blocking());
    let rounds = prompt_rounds(&r, id);
    eprintln!("unread rounds={rounds:?}");
    assert_eq!(rounds[1..4], [vec![(p, 0, 0)], vec![(p, 0, 0)], vec![(p, 0, 48)]]);
    assert_eq!(rounds[4], [(p, 48, 48)], "cut started with the next picture unread");
    assert_eq!(r.engine.stats().pictures_encoded, 2);
    assert_eq!(r.engine.stats().picture_turns, 4);
    assert_eq!(rounds.iter().flatten().filter(|x| x.2 == 0).count(), 4);
    assert_eq!(checked_answer(&left, 24), checked_answer(&rig_with(layered_pictures(true)).run(first), 24));
    assert_eq!(checked_answer(&right, 6), checked_answer(&rig_with(layered_pictures(true)).run(both), 6));
}

/// A text leaves in the middle of a cut pass while a picture and one more request wait. The pass runs to its end
/// for whoever is left, the encoder begins behind it, and the slot goes on to the next. Nobody else's answer changes.
#[test]
fn layered_text_cancelled_mid_pass_leaves_a_pending_picture_to_the_encoder() {
    let first = ask(&[text(7, 3)], &[], 24);
    let image = ask(&[text(9, 3), text(10, 5)], &[picture(4, 2, 3)], 6);
    let next = ask(&[text(14, 30)], &[], 6);
    let alone = |q: &GenerateRequest, n| checked_answer(&rig_with(layered_pictures(true)).run(q.clone()), n);
    let truth = [alone(&first, 24), alone(&image, 6), alone(&next, 6)];
    // The texts of the pass, which of them leaves, and the parts there are.
    for (texts, leaves, parts) in [(vec![240], 0, 5), (vec![199, 59], 0, 6), (vec![199, 59], 1, 6)] {
        let texts: Vec<_> = texts.into_iter().zip([8, 13]).map(|(n, id)| ask(&[text(id, n)], &[], 6)).collect();
        let want: Vec<_> = texts.iter().map(|q| alone(q, 6)).collect();
        for after in [1, parts - 1] {
            let what = format!("{} texts, {leaves} leaves after part {after}", texts.len());
            let on = Arc::new(AtomicBool::new(true));
            // One slot less than there are requests: the last waits for the slot of the one that leaves.
            let slots = texts.len() as u32 + 2;
            let r = rig_with(RigOptions { slots, pause_on: Some(armed(&on, decode_start())), ..layered_pictures(true) });
            let stream = r.engine.submit(first.clone()).unwrap();
            r.gate.wait_paused();
            let readers: Vec<_> = texts.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
            for _ in 0..after {
                r.gate.release();
                r.gate.wait_paused();
            }
            let pending = r.engine.submit(image.clone()).unwrap();
            let waits = r.engine.submit(next.clone()).unwrap();
            readers[leaves].cancel();
            assert_eq!(r.engine.stats().picture_turns, 0, "{what}");
            on.store(false, Ordering::SeqCst);
            r.gate.release();

            let (id, gone, p, w) = (stream.id.0, readers[leaves].id.0, pending.id.0, waits.id.0);
            let ids: Vec<u64> = readers.iter().map(|g| g.id.0).collect();
            let got =
                [checked_answer(&stream.collect_blocking(), 24), checked_answer(&pending.collect_blocking(), 6), checked_answer(&waits.collect_blocking(), 6)];
            assert_eq!(got, truth, "{what}: a survivor's bits");
            for (i, g) in readers.into_iter().enumerate() {
                let events = g.collect_blocking();
                if i == leaves {
                    assert_eq!(finish_reason(&events), Some(FinishReason::Cancelled), "{what}");
                    let said = emitted_tokens(&events);
                    eprintln!("cancel {what}: emitted {said:?}");
                    assert!(said.is_empty(), "{what}: a step for a client that had left {said:?}");
                } else {
                    assert_eq!(checked_answer(&events, 6), want[i], "{what}: the other reader's bits");
                }
            }

            let rounds = prompt_rounds(&r, id);
            eprintln!("cancel {what}: gone={gone} picture={p} next={w} rounds={rounds:?}");
            let sorted = |round: &Vec<(u64, u64, u64)>| {
                let mut round = round.clone();
                round.sort_unstable();
                round
            };
            let unread: Vec<_> = ids.iter().map(|&i| (i, 0, 0)).collect();
            let read: Vec<_> = ids.iter().zip(&texts).map(|(&i, q)| (i, 0, q.prompt.len() as u64 - 1)).collect();
            for round in &rounds[1..parts] {
                assert_eq!(sorted(round), unread, "{what}: something ran between two parts");
            }
            assert_eq!(sorted(&rounds[parts]), read, "{what}: the pass did not end whole");
            let then: Vec<_> = rounds[parts + 1..].iter().flatten().copied().collect();
            assert!(then.iter().all(|s| !ids.contains(&s.0)), "{what}: a late read {then:?}");
            // The encoder has the very next turn, one more, and then its rows are read.
            assert_eq!(rounds[parts + 1], [(p, 0, 0)], "{what}: the encoder did not go on");
            let of_picture: Vec<_> = then.iter().filter(|s| s.0 == p).copied().collect();
            assert_eq!(of_picture, [(p, 0, 0), (p, 0, 0), (p, 0, 16)], "{what}");
            assert_eq!(then.iter().filter(|s| s.0 == w).map(|s| s.2).sum::<u64>(), next.prompt.len() as u64 - 1, "{what}");

            let mut spans = vec![];
            assert_eq!(r.engine.telemetry().ring.read_from(&mut 0, &mut spans), 0);
            let slot = |id| spans.iter().find(|s| s.request == id && s.kind == SpanKind::PrefillChunk).unwrap().slot;
            assert_eq!(slot(w), slot(gone), "{what}: the slot went to somebody else");
            let s = r.engine.stats();
            assert_eq!((s.pictures_encoded, s.picture_turns, s.cancelled, s.failed), (1, 2, 1, 0), "{what}");
            assert_eq!(r.pool.stats().slots_leased, 0, "{what}");

            // The engine still cuts passes, encodes, and answers the text that left.
            assert_eq!(checked_answer(&r.run(texts[leaves].clone()), 6), want[leaves], "{what}: asked again");
            let other = ask(&[text(9, 3), text(10, 5)], &[picture(6, 2, 3)], 6);
            assert_eq!(checked_answer(&r.run(other.clone()), 6), alone(&other, 6), "{what}: another picture");
            assert_eq!(r.engine.stats().pictures_encoded, 2, "{what}");
            assert_ne!(r.engine.health(), Health::Failed, "{what}");
        }
    }
}

/// Whether an open encoder that owes nobody a picture lets a pass be cut.
const OPEN_CUTS: bool = true;

/// The prompt segments of all requests but `stream`, each with the steps the stream had had by then.
fn by_round(r: &Rig, stream: u64) -> Vec<(usize, u64, u64, u64)> {
    let mut spans = vec![];
    assert_eq!(r.engine.telemetry().ring.read_from(&mut 0, &mut spans), 0);
    let (mut round, mut read) = (0, vec![]);
    for s in spans {
        match s.kind {
            SpanKind::PrefillChunk if s.request != stream => read.push((round, s.request, s.args[0], s.args[1])),
            SpanKind::FirstToken | SpanKind::DecodeStep if s.request == stream => round += 1,
            _ => {}
        }
    }
    read
}

/// A text leaves beside a stream, up to the very step that emits its first token. Whether its pass was cut or not,
/// the encoder has its turns within a bounded number of steps, nothing of the text is read late, and its slot goes on.
#[test]
fn layered_text_cancelled_up_to_its_last_token_never_leaves_the_encoder_stuck() {
    let first = ask(&[text(7, 3)], &[], 24);
    let image = ask(&[text(9, 3), text(10, 5)], &[picture(4, 2, 3)], 6);
    let other = ask(&[text(9, 3), text(10, 5)], &[picture(6, 2, 3)], 6);
    let next = ask(&[text(14, 30)], &[], 6);
    for open in [false, true] {
        let alone = |q: &GenerateRequest, n| checked_answer(&rig_with(layered_pictures(open)).run(q.clone()), n);
        let truth = [alone(&first, 24), alone(&next, 6)];
        let shown = open.then(|| [alone(&image, 6), alone(&other, 6)]);
        eprintln!("ER18 answers open={open} {truth:?} {shown:?}");
        let cuts = !open || OPEN_CUTS;
        for (texts, leaves, parts) in [(vec![240], 0, 5), (vec![199, 59], 0, 6), (vec![199, 59], 1, 6)] {
            let texts: Vec<_> = texts.into_iter().zip([8, 13]).map(|(n, id)| ask(&[text(id, n)], &[], 6)).collect();
            let want: Vec<_> = texts.iter().map(|q| alone(q, 6)).collect();
            for after in [1, parts - 1, parts] {
                let what = format!("open={open} texts={} leaves={leaves} after={after}", texts.len());
                let on = Arc::new(AtomicBool::new(true));
                // One slot less than there are requests: the last waits for the slot of the one that leaves.
                let slots = texts.len() as u32 + 1 + open as u32;
                let r = rig_with(RigOptions { slots, pause_on: Some(armed(&on, decode_start())), ..layered_pictures(open) });
                let stream = r.engine.submit(first.clone()).unwrap();
                r.gate.wait_paused();
                let mut readers: Vec<_> = texts.iter().map(|q| r.engine.submit(q.clone()).unwrap()).collect();
                for _ in 0..after {
                    r.gate.release();
                    r.gate.wait_paused();
                }
                let (id, gone) = (stream.id.0, readers[leaves].id.0);
                let cancelled_in = by_round(&r, id).last().unwrap().0;
                assert_eq!(cancelled_in, after, "{what}: a pause is not a round");
                let pending = open.then(|| r.engine.submit(image.clone()).unwrap());
                let waits = r.engine.submit(next.clone()).unwrap();
                readers[leaves].cancel();
                on.store(false, Ordering::SeqCst);
                r.gate.release();

                // The stream is the clock: it ends whatever the encoder does.
                let streamed = checked_answer(&stream.collect_blocking(), 24);
                let w = waits.id.0;
                let mut turns = (None, None);
                if let Some(pending) = pending {
                    let p = pending.id.0;
                    let read = by_round(&r, id);
                    let turn = read.iter().find(|s| s.1 == p).map(|s| s.0);
                    let rows = read.iter().find(|s| s.1 == p && s.3 > 0).map(|s| s.0);
                    if turn.is_none_or(|t| t > parts + 2) || rows.is_none_or(|t| t > parts + 8) {
                        // Whoever waits for the encoder leaves, and then the others must still end.
                        pending.cancel();
                        let _ = pending.collect_blocking();
                        let same = checked_answer(&waits.collect_blocking(), 6) == truth[1];
                        readers.drain(..).for_each(|g| drop(g.collect_blocking()));
                        let leased = r.pool.stats().slots_leased;
                        panic!("encoder stuck: {what}: first turn {turn:?}, rows {rows:?}; without it next={same} leased={leased}");
                    }
                    turns = (turn, rows);
                    assert_eq!(checked_answer(&pending.collect_blocking(), 6), shown.as_ref().unwrap()[0], "{what}: the picture's bits");
                }
                assert_eq!([streamed, checked_answer(&waits.collect_blocking(), 6)], truth, "{what}: a survivor's bits");
                let mut said = vec![];
                for (i, g) in readers.into_iter().enumerate() {
                    let events = g.collect_blocking();
                    if i == leaves {
                        assert_eq!(finish_reason(&events), Some(FinishReason::Cancelled), "{what}");
                        said = emitted_tokens(&events);
                        assert!(said.len() < 6 && said.iter().zip(&want[i]).all(|(a, b)| *a == b.0), "{what}: {said:?}");
                    } else {
                        assert_eq!(checked_answer(&events, 6), want[i], "{what}: the other reader's bits");
                    }
                }
                let read = by_round(&r, id);
                eprintln!("ER18 case {what} emitted={} encoder={turns:?} gone={gone} next={w} read={read:?}", said.len());
                if cuts || leaves == 0 {
                    // Beside an encoder only the step in flight, without one also that of the round the pass ends in.
                    assert_eq!(said.len(), usize::from(!open || after == parts), "{what}: tokens after the cancel");
                }
                let until = if cuts { parts } else { after };
                assert!(read.iter().all(|s| s.1 != gone || s.0 <= until), "{what}: a late read");

                let mut spans = vec![];
                assert_eq!(r.engine.telemetry().ring.read_from(&mut 0, &mut spans), 0);
                let slot = |id| spans.iter().find(|s| s.request == id && s.kind == SpanKind::PrefillChunk).map(|s| s.slot);
                // One that left before its first pass has no span: then it is the slot that nobody else had.
                let taken = slot(gone).map_or_else(|| (1..w).all(|i| slot(i) != slot(w)), |s| slot(w) == Some(s));
                assert!(slot(w).is_some() && taken, "{what}: the slot went to somebody else");
                let s = r.engine.stats();
                let pictures = if open { (1, 2) } else { (0, 0) };
                assert_eq!(((s.pictures_encoded, s.picture_turns), s.cancelled, s.failed), (pictures, 1, 0), "{what}");
                assert_eq!(r.pool.stats().slots_leased, 0, "{what}: a lost lease");

                // The engine goes on: with the text that left, and with another picture.
                assert_eq!(checked_answer(&r.run(texts[leaves].clone()), 6), want[leaves], "{what}: asked again");
                if let Some([_, again]) = &shown {
                    assert_eq!(checked_answer(&r.run(other.clone()), 6), *again, "{what}: another picture");
                    assert_eq!(r.engine.stats().pictures_encoded, 2, "{what}");
                }
                assert_eq!(r.pool.stats().slots_leased, 0, "{what}: a lost lease at the end");
                assert_ne!(r.engine.health(), Health::Failed, "{what}");
            }
        }
    }
}
