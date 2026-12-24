//! The pass of the image encoder as a list of launches, without a device: over the reference backend it has the bits of
//! `encode_images_traced` at every stage. tests/vision.rs holds the kernels to the same launches.
use std::sync::{Arc, Mutex};

use sparkplug_core::backend::Backend;
use sparkplug_core::error::BackendError;
use sparkplug_core::reference::vision::{encode_images, encode_images_traced, VisionEncoderConfig, VisionStage};
use sparkplug_core::reference::ReferenceBackend;
use sparkplug_cuda::vision::{VisionEncoder, VisionMemory};

#[path = "vision/fixture.rs"]
mod fixture;
use fixture::{open, pictures, tiny, weights};

type Seen = Vec<(VisionStage, Vec<f32>)>;

#[test]
fn a_pass_has_the_bits_of_the_reference_at_every_stage() {
    for gelu in [true, false] {
        let cfg = VisionEncoderConfig { projector_gelu_tanh_approximate: gelu, ..tiny() };
        let w = weights(&cfg, 260);
        let images = pictures(&cfg, &[(1, 2), (1, 1), (2, 3), (4, 4), (4, 1)]);
        let mut b = ReferenceBackend::new();
        // One encoder for all of them: what a larger picture left in the scratch must not matter.
        let encoder = open(&mut b, &cfg, &w, 64).unwrap();
        let mut one_by_one = vec![];
        for image in images.iter().rev() {
            let (mut want, mut got) = (Seen::new(), Seen::new());
            encode_images_traced(&cfg, &w.reference, std::slice::from_ref(image), &mut |stage, rows| want.push((stage, rows.to_vec()))).unwrap();
            let rows = encoder.encode_traced(&mut b, image, &mut |stage, rows| got.push((stage, rows.to_vec()))).unwrap();
            assert_eq!(got.len(), cfg.num_hidden_layers + 5);
            assert!(got == want, "{} by {}: {:?}", image.width, image.height, got.iter().zip(&want).find(|(g, w)| g != w).map(|(g, _)| g.0));
            assert_eq!((rows.rows, rows.width), (want.last().unwrap().1.len() / cfg.text_hidden_size, cfg.text_hidden_size));
            let untraced = encoder.encode(&mut b, image).unwrap().read(&mut b).unwrap();
            assert!(untraced == got.last().unwrap().1);
            one_by_one.splice(0..0, untraced);
        }
        // Pictures one at a time are the batch, which the reference keeps apart with a mask.
        assert!(one_by_one == encode_images(&cfg, &w.reference, &images).unwrap());
        encoder.close(&mut b);
    }
}

/// Wherever a pass is stopped, and whatever the budget is, it goes on to the same bits.
#[test]
fn a_pass_in_pieces_has_the_same_bits() {
    let (cfg, mut b) = (tiny(), ReferenceBackend::new());
    let w = weights(&cfg, 296);
    let encoder = open(&mut b, &cfg, &w, 64).unwrap();
    for image in &pictures(&cfg, &[(2, 3), (4, 4)]) {
        let whole = encoder.encode(&mut b, image).unwrap().read(&mut b).unwrap();
        let pieces = [0, 100, 500, u64::MAX].map(|nanos| {
            let mut pass = encoder.begin(&mut b, image).unwrap();
            let mut pieces = 1;
            let rows = loop {
                if let Some(rows) = encoder.advance(&mut b, &mut pass, nanos).unwrap() {
                    break rows;
                }
                pieces += 1;
            };
            assert!(rows.read(&mut b).unwrap() == whole, "{nanos} ns");
            pieces
        });
        // One launch a piece at the most, all of them in one at the least, and in between what the budget is.
        let launches = 9 * cfg.num_hidden_layers + 8;
        assert!(pieces[0] <= launches && pieces.is_sorted_by(|a, b| a > b) && pieces[3] == 1, "{pieces:?} of {launches}");
        // A pass that was given up leaves nothing behind that the next one could read.
        let mut dropped = encoder.begin(&mut b, &pictures(&cfg, &[(4, 4)])[0]).unwrap();
        assert!(encoder.advance(&mut b, &mut dropped, 0).unwrap().is_none());
        assert!(encoder.encode(&mut b, image).unwrap().read(&mut b).unwrap() == whole);
    }
}

#[test]
fn what_an_encoder_cannot_take_is_refused() {
    let (cfg, mut b) = (tiny(), ReferenceBackend::new());
    let w = weights(&cfg, 1);
    let opened = |cfg: &VisionEncoderConfig, patches, b: &mut ReferenceBackend| open(b, cfg, &w, patches).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(opened(&cfg, 0, &mut b).contains("0 patches"));
    assert!(opened(&cfg, 65, &mut b).contains("65 patches"));
    assert!(opened(&VisionEncoderConfig { num_attention_heads: 8, ..cfg }, 4, &mut b).contains("heads of 4"));
    assert!(opened(&VisionEncoderConfig { text_hidden_size: 20, ..cfg }, 4, &mut b).contains("20"));

    let encoder = open(&mut b, &cfg, &w, 8).unwrap();
    let encode = |encoder: &VisionEncoder, b: &mut ReferenceBackend, cells| encoder.encode(b, &pictures(&cfg, &[cells])[0]);
    assert!(encode(&encoder, &mut b, (1, 2)).is_ok());
    let e = encode(&encoder, &mut b, (3, 1)).unwrap_err().to_string();
    assert!(e.contains("12 patches for an encoder of 8"), "{e}");
}

/// An encoder that could not be filled gives back what it had allocated, and so does one that is closed.
#[test]
fn an_encoder_leaves_no_memory_behind() {
    let (cfg, w) = (tiny(), weights(&tiny(), 1));
    let live = |b: &mut ReferenceBackend, dev| b.read(dev, &mut [0u8]).is_ok();
    let mut b = ReferenceBackend::new();
    let encoder = open(&mut b, &cfg, &w, 16).unwrap();
    assert_eq!(encoder.memory(), VisionMemory::of(&cfg, 16));
    assert_eq!(b.mem().allocated_bytes(), encoder.memory().total(), "what the plan of `serve --vision` counts is what it takes");
    let rows = encoder.encode(&mut b, &pictures(&cfg, &[(1, 1)])[0]).unwrap();
    assert!(live(&mut b, rows.dev));
    encoder.close(&mut b);
    assert!(!live(&mut b, rows.dev));

    let asked = Arc::new(Mutex::new(vec![]));
    for (at, short) in [(0, false), (7, false), (7, true)] {
        let mut left = at;
        let failed = VisionEncoder::open(&mut b, &cfg, 16, &mut |name, _| {
            asked.lock().unwrap().push(name.to_owned());
            left -= 1;
            match (left < 0, short) {
                (false, _) => Ok(w.bytes[(at - left - 1) as usize].clone()),
                (true, true) => Ok(vec![0; 2]),
                (true, false) => Err(BackendError::Invalid("no such tensor".into())),
            }
        });
        let e = failed.err().expect("a tensor is missing").to_string();
        assert!(e.contains(if short { "2 bytes, not the" } else { "no such tensor" }), "{e}");
    }
    assert_eq!(asked.lock().unwrap().len(), 1 + 8 + 8);
}
