//! Files of pictures as a stranger writes them (API_AND_CLI.md §6.16): PNG files of any size, depth, colour and order of
//! their pixels, written here byte by byte, and JPEG files whose segments say something else than they did. A file is
//! refused, or it is the picture of the size that it says, with the pixels that were written and the tokens that the
//! published rule gives it. The decoder ends, and what it takes is in proportion to the pixels that a file may have.
//!
//! `PICTURE_FUZZ=n` tries n times as many files, and `PICTURE_SEED` others.
mod common;
#[path = "common/fuzz.rs"]
mod fuzz;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::StatusCode;
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use common::*;
use fuzz::*;
use serde_json::{json, Value};
use sparkplug_core::picture::PictureSpec;
use sparkplug_core::reference::vision_preprocess::{preprocess_rgb, preprocess_rgba, VisionPreprocessConfig};
use sparkplug_server::template::{read_picture, PicturePart};

/// The system's allocator. It counts the bytes that are in use, and the most that there were.
struct Counting;

static IN_USE: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

fn more(bytes: usize) {
    MOST.fetch_max(IN_USE.fetch_add(bytes, Relaxed) + bytes, Relaxed);
}

// SAFETY: every call goes on to `System` as it came.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        more(l.size());
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        more(l.size());
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        more(size);
        IN_USE.fetch_sub(l.size(), Relaxed);
        System.realloc(p, l, size)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        IN_USE.fetch_sub(l.size(), Relaxed);
        System.dealloc(p, l)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// One test at a time: they share the count of the memory.
static ALONE: Mutex<()> = Mutex::new(());

/// The encoder of the published model.
const SPEC: PictureSpec = PictureSpec { width: 64, stride: 28, max_side: 1540, max_tokens: 1369, image: 10, image_break: 12, image_end: 13 };
const MOST_PIXELS: u64 = 4096 * 4096;
const RESPONSES: &str = "/v1/responses";

/// The columns and rows of tokens that a picture of this size may have by the published rule: at the longest side, a
/// multiple of the stride, that gives no more tokens than the encoder takes. More than one where a side is on a tie.
fn tokens(spec: &PictureSpec, width: u64, height: u64) -> Vec<(u32, u32)> {
    let (stride, longer) = (u64::from(spec.stride), width.max(height));
    let mut may = vec![];
    for most in (1..=u64::from(spec.max_side) / stride).rev().map(|n| n * stride) {
        // Half a pixel up or down is the same distance from a tie.
        let scaled = |side: u64| match longer <= most {
            true => vec![side],
            false => {
                let (n, d) = (2 * side * most, 2 * longer);
                let (whole, rest) = (n / d, n % d);
                if rest == longer {
                    vec![whole, whole + 1]
                } else {
                    vec![whole + u64::from(rest > longer)]
                }
            }
        };
        let of = |side: u64| (side.max(1) - 1) / stride + 1;
        let all: Vec<(u64, u64)> = scaled(width).iter().flat_map(|&w| scaled(height).into_iter().map(move |h| (of(w), of(h)))).collect();
        let fits = |&(w, h): &(u64, u64)| w * h <= u64::from(spec.max_tokens);
        may.extend(all.iter().filter(|a| fits(a)).map(|&(w, h)| (w as u32, h as u32)));
        if all.iter().all(fits) {
            break;
        }
    }
    may
}

/// That `part` is a picture of this size.
fn has_size(part: &PicturePart, width: u64, height: u64) -> Result<(), String> {
    let (of, may) = ((part.columns, part.rows), tokens(&SPEC, width, height));
    if !may.contains(&of) || (part.image.width(), part.image.height()) != (of.0 * SPEC.stride, of.1 * SPEC.stride) {
        return Err(format!("{of:?} tokens for {width} by {height} pixels and not one of {may:?}"));
    }
    Ok(())
}

/// Runs `test` on a thread of its own. `test` leaves the file that it is at in the place that it gets: when one takes
/// longer than half a minute, that is the one.
fn watched(test: impl FnOnce(&dyn Fn(&[u8])) + Send + 'static) {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let (at, (beat, beats)) = (Arc::new(Mutex::new(vec![])), channel());
    let mine = at.clone();
    let thread = std::thread::spawn(move || {
        test(&|file| {
            mine.lock().unwrap().splice(.., file.iter().copied());
            let _ = beat.send(());
        })
    });
    loop {
        match beats.recv_timeout(Duration::from_secs(30)) {
            Ok(()) => {}
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {
                let file = at.lock().unwrap().clone();
                panic!("a file of {} bytes takes more than 30 s: {}", file.len(), STANDARD.encode(&file[..file.len().min(4096)]));
            }
        }
    }
    thread.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
}

/// Reads a file and counts what that takes beyond the file: no more than `allowed` bytes.
fn read(file: &[u8], allowed: usize) -> Result<PicturePart, String> {
    let before = IN_USE.load(Relaxed);
    MOST.store(before, Relaxed);
    let part = read_picture(SPEC, file).map_err(|e| e.message);
    let took = MOST.load(Relaxed) - before;
    assert!(took <= allowed, "{took} bytes for {part:.80?}, not {allowed}: {}", STANDARD.encode(&file[..file.len().min(4096)]));
    part
}

/// What a picture may take: a few bytes for a pixel, one more line of the widest pixels, and what the encoder reads.
fn allowance(width: u64, height: u64) -> usize {
    let pixels = width.saturating_mul(height);
    let read = if (1..=MOST_PIXELS).contains(&pixels) { pixels as usize * 24 + width as usize * 8 } else { 0 };
    read + 48 * 1540 * 1540 / 2 + (1 << 20)
}

// ---------------------------------------------------------------------------------------------
// PNG.
// ---------------------------------------------------------------------------------------------

fn crc(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |mut c, b| {
        c ^= u32::from(*b);
        for _ in 0..8 {
            c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
        }
        c
    })
}

fn chunk(name: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let named = [name, data].concat();
    [&(data.len() as u32).to_be_bytes()[..], &named, &crc(&named).to_be_bytes()].concat()
}

/// A zlib stream that holds these bytes as they are.
fn stored(bytes: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut blocks = bytes.chunks(65_535).peekable();
    if blocks.peek().is_none() {
        out.extend([1, 0, 0, 0xff, 0xff]);
    }
    while let Some(block) = blocks.next() {
        out.push(u8::from(blocks.peek().is_none()));
        out.extend((block.len() as u16).to_le_bytes());
        out.extend((!(block.len() as u16)).to_le_bytes());
        out.extend(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for x in bytes {
        a = (a + u32::from(*x)) % 65_521;
        b = (b + a) % 65_521;
    }
    out.extend((b << 16 | a).to_be_bytes());
    out
}

/// What a PNG file says it is, and its samples of `depth` bits, a pixel's one after the other.
#[derive(Debug, Clone)]
struct Png {
    width: u32,
    height: u32,
    depth: u8,
    colour: u8,
    interlaced: bool,
    samples: Vec<u16>,
    palette: Vec<[u8; 3]>,
    /// The `tRNS` chunk: an alpha for each colour of the palette, or the samples of the colour that is not there.
    clear: Option<Vec<u16>>,
}

/// The samples of a pixel for each kind of colour there is.
fn channels(colour: u8) -> usize {
    [1, 0, 3, 1, 2, 0, 4][usize::from(colour)]
}

impl Png {
    fn random(rng: &mut Rng) -> Png {
        let kinds: [(u8, &[u8]); 5] = [(0, &[1, 2, 4, 8, 16]), (2, &[8, 16]), (3, &[1, 2, 4, 8]), (4, &[8, 16]), (6, &[8, 16])];
        let (colour, depths) = *rng.pick(&kinds);
        let depth = *rng.pick(depths);
        let side = |rng: &mut Rng| 1 + if rng.one_in(12) { rng.below(1700) } else { rng.below(70) } as u32;
        let (width, height) = (side(rng), if rng.one_in(20) { 1 } else { 1 + rng.below(70) as u32 });
        let (width, height) = if rng.one_in(2) { (width, height) } else { (height, width) };
        let most = (1u32 << depth) as usize;
        let colours = 1 + rng.below(most.min(256));
        let palette = if colour == 3 { (0..colours).map(|_| [rng.next() as u8, rng.next() as u8, rng.next() as u8]).collect() } else { vec![] };
        // Few values, so that a colour that is not there is met.
        let few = rng.one_in(2);
        let sample = |rng: &mut Rng| match colour {
            3 => rng.below(colours) as u16,
            _ if few => (rng.below(3) * (most - 1) / 2) as u16,
            _ => rng.below(most) as u16,
        };
        let samples: Vec<u16> = (0..width as usize * height as usize * channels(colour)).map(|_| sample(rng)).collect();
        let clear = match colour {
            _ if !rng.one_in(3) => None,
            0 | 2 => Some((0..channels(colour)).map(|_| sample(rng)).collect()),
            3 => Some((0..1 + rng.below(colours)).map(|_| rng.next() as u8 as u16).collect()),
            _ => None,
        };
        Png { width, height, depth, colour, interlaced: rng.one_in(3), samples, palette, clear }
    }

    /// The bytes before they are compressed: the lines of the whole picture, or of each of its seven passes.
    fn lines(&self) -> Vec<u8> {
        let passes: &[[usize; 4]] = match self.interlaced {
            true => &[[0, 0, 8, 8], [4, 0, 8, 8], [0, 4, 4, 8], [2, 0, 4, 4], [0, 2, 2, 4], [1, 0, 2, 2], [0, 1, 1, 2]],
            false => &[[0, 0, 1, 1]],
        };
        let (width, height, n) = (self.width as usize, self.height as usize, channels(self.colour));
        let mut out = vec![];
        for &[x0, y0, dx, dy] in passes.iter().filter(|p| p[0] < width) {
            for y in (y0..height).step_by(dy) {
                out.push(0);
                let line = (x0..width).step_by(dx).flat_map(|x| &self.samples[(y * width + x) * n..][..n]);
                match self.depth {
                    16 => line.for_each(|s| out.extend(s.to_be_bytes())),
                    8 => line.for_each(|s| out.push(*s as u8)),
                    depth => {
                        let line: Vec<u16> = line.copied().collect();
                        let a_byte = usize::from(8 / depth);
                        out.extend(line.chunks(a_byte).map(|c| (0..a_byte).fold(0, |b, i| b << depth | c.get(i).map_or(0, |s| *s as u8))));
                    }
                }
            }
        }
        out
    }

    fn head(&self) -> Vec<u8> {
        [&self.width.to_be_bytes()[..], &self.height.to_be_bytes(), &[self.depth, self.colour, 0, 0, u8::from(self.interlaced)]].concat()
    }

    /// Its chunks, the pixels in `pieces` of them.
    fn chunks(&self, pieces: usize) -> Vec<(&'static [u8; 4], Vec<u8>)> {
        let mut all = vec![(b"IHDR", self.head())];
        if self.colour == 3 {
            all.push((b"PLTE", self.palette.concat()));
        }
        if let Some(clear) = &self.clear {
            let bytes = if self.colour == 3 { clear.iter().map(|a| *a as u8).collect() } else { clear.iter().flat_map(|s| s.to_be_bytes()).collect() };
            all.push((b"tRNS", bytes));
        }
        let pixels = stored(&self.lines());
        all.extend(pixels.chunks(pixels.len().div_ceil(pieces)).map(|some| (b"IDAT", some.to_vec())));
        all.push((b"IEND", vec![]));
        all
    }

    /// Eight bits a sample, with the alpha if there is one.
    fn pixels(&self) -> (Vec<u8>, bool) {
        let to8 = |s: u16| match self.depth {
            16 => (s >> 8) as u8,
            depth => (u32::from(s) * 255 / ((1 << depth) - 1)) as u8,
        };
        let alpha = self.clear.is_some() || self.colour >= 4;
        let mut out = vec![];
        for p in self.samples.chunks(channels(self.colour)) {
            let (rgb, a) = match self.colour {
                3 => (self.palette[usize::from(p[0])], self.clear.as_ref().map_or(255, |c| c.get(usize::from(p[0])).map_or(255, |a| *a as u8))),
                0 | 4 => ([to8(p[0]); 3], p.get(1).map_or(255, |a| to8(*a))),
                _ => ([to8(p[0]), to8(p[1]), to8(p[2])], p.get(3).map_or(255, |a| to8(*a))),
            };
            let gone = self.colour < 3 && self.clear.as_deref() == Some(p);
            out.extend(rgb);
            out.extend(alpha.then_some(if gone { 0 } else { a }));
        }
        (out, alpha)
    }
}

fn png_file(chunks: &[(&'static [u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
    chunks.iter().for_each(|(name, data)| file.extend(chunk(name, data)));
    file
}

/// What the encoder reads of these pixels, which other tests check.
fn encoded(part: &PicturePart, pixels: &[u8], alpha: bool, width: usize, height: usize) -> Vec<f32> {
    let made = |side: usize| {
        let config = VisionPreprocessConfig { max_image_size: side, ..VisionPreprocessConfig::nemochonk_nano() };
        let made = if alpha { preprocess_rgba(&config, pixels, width, height) } else { preprocess_rgb(&config, pixels, width, height) };
        made.unwrap()
    };
    let mut sides = (1..=55).rev().map(|n| made(n * 28));
    sides.find(|p| (p.width as u32, p.height as u32) == (part.image.width(), part.image.height())).expect("one of the sides").chw
}

#[test]
fn a_png_file_is_the_picture_that_was_written() {
    let mut rng = Rng(setting("PICTURE_SEED", 1));
    let count = 1200 * setting("PICTURE_FUZZ", 1);
    watched(move |at| {
        for _ in 0..count {
            let png = Png::random(&mut rng);
            let file = png_file(&png.chunks(1 + rng.below(4)));
            at(&file);
            let (width, height) = (u64::from(png.width), u64::from(png.height));
            let shown = || format!("{:?}", Png { samples: vec![], ..png.clone() });
            let part = read(&file, allowance(width, height)).unwrap_or_else(|why| panic!("{}: {why}", shown()));
            has_size(&part, width, height).unwrap_or_else(|why| panic!("{}: {why}", shown()));
            let (pixels, alpha) = png.pixels();
            assert!(part.image.chw() == encoded(&part, &pixels, alpha, png.width as usize, png.height as usize), "other pixels: {}", shown());
        }
    });
}

/// Numbers next to those that something ends at.
fn odd(rng: &mut Rng) -> u32 {
    match rng.below(6) {
        0 => *rng.pick(&[0, 1, 4095, 4096, 4097, 65_535, 65_536, MOST_PIXELS as u32, MOST_PIXELS as u32 + 1, i32::MAX as u32, 1 << 31, u32::MAX]),
        1 => 1 << rng.below(32),
        2 => rng.next() as u32,
        _ => 1 + rng.below(300) as u32,
    }
}

#[test]
fn a_png_file_that_says_something_else_is_refused_or_has_that_size() {
    let mut rng = Rng(setting("PICTURE_SEED", 1) ^ 2);
    let count = 6000 * setting("PICTURE_FUZZ", 1);
    watched(move |at| {
        let (mut refused, mut taken) = (0u64, 0u64);
        for _ in 0..count {
            let png = Png::random(&mut rng);
            let mut chunks = png.chunks(1 + rng.below(4));
            for _ in 0..1 + rng.below(2) {
                let n = rng.below(chunks.len());
                match rng.below(9) {
                    0 | 1 if chunks[0].1.len() >= 8 => {
                        let place = 4 * rng.below(2);
                        chunks[0].1.splice(place..place + 4, odd(&mut rng).to_be_bytes());
                    }
                    2 => {
                        if let Some(b) = chunks[0].1.get_mut(8 + rng.below(5)) {
                            *b = *rng.pick(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 255]);
                        }
                    }
                    3 => {
                        let len = rng.below(chunks[n].1.len() + 1);
                        chunks[n].1.truncate(len);
                    }
                    4 => {
                        let more = rng.below(9);
                        chunks[n].1.extend((0..more).map(|i| i as u8));
                    }
                    5 if n > 0 => drop(chunks.remove(n)),
                    6 if n > 0 => {
                        let to = 1 + rng.below(chunks.len() - 1);
                        let some = chunks[n].clone();
                        chunks.insert(to, some);
                    }
                    // A file with a moving picture, whose first one may be smaller and lie anywhere.
                    7 => {
                        chunks.insert(1, (b"acTL", [0, 0, 0, 1, 0, 0, 0, 0].to_vec()));
                        let sides = [0, odd(&mut rng), odd(&mut rng), odd(&mut rng), odd(&mut rng)];
                        chunks.insert(2, (b"fcTL", [sides.map(u32::to_be_bytes).concat(), vec![0, 1, 0, 1, 0, 0]].concat()));
                    }
                    _ => {
                        let data = &mut chunks[n].1;
                        if !data.is_empty() {
                            let place = rng.below(data.len());
                            data[place] = rng.next() as u8;
                        }
                    }
                }
            }
            let mut file = png_file(&chunks);
            // One in ten has a checksum that is wrong, or a length.
            if rng.one_in(10) {
                let place = 8 + rng.below(file.len() - 8);
                file[place] ^= 1 << rng.below(8);
            }
            at(&file);
            let says = |at: usize| file.get(at..at + 4).map_or(0, |b| u64::from(u32::from_be_bytes(b.try_into().unwrap())));
            let (width, height) = (says(16), says(20));
            match read(&file, allowance(width, height)) {
                Ok(part) => {
                    assert!(width * height <= MOST_PIXELS, "{width} by {height}");
                    has_size(&part, width, height).unwrap_or_else(|why| panic!("{why}: {}", STANDARD.encode(&file)));
                    taken += 1;
                }
                Err(_) => refused += 1,
            }
        }
        println!("PNG: {refused} refused, {taken} taken");
        assert!(refused > count / 4 && taken > count / 20, "{refused}, {taken}");
    });
}

// ---------------------------------------------------------------------------------------------
// JPEG.
// ---------------------------------------------------------------------------------------------

/// 16 by 16 pixels as other programs write them: with the colours halved, in several scans, in grey, and in the four
/// colours of print.
const SAMPLES: [&str; 4] = [
    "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",
];

/// A marker, what its segment says, and the bytes behind it up to the next one.
#[derive(Clone)]
struct Segment(u8, Vec<u8>, Vec<u8>);

fn segments(file: &[u8]) -> Vec<Segment> {
    let (mut at, mut all) = (2, vec![]);
    while file[at + 1] != 0xD9 {
        let len = usize::from(file[at + 2]) << 8 | usize::from(file[at + 3]);
        let behind = at + 2 + len;
        let next = (behind..).find(|&i| file[i] == 0xFF && file[i + 1] != 0 && !(0xD0..=0xD7).contains(&file[i + 1])).unwrap();
        all.push(Segment(file[at + 1], file[at + 4..behind].to_vec(), file[behind..next].to_vec()));
        at = next;
    }
    all
}

fn jpeg_file(segments: &[Segment]) -> Vec<u8> {
    let mut file = vec![0xFF, 0xD8];
    for Segment(marker, says, behind) in segments {
        file.extend([0xFF, *marker]);
        // The end, a restart and the beginning stand alone.
        if !(0xD0..=0xD9).contains(marker) {
            file.extend((says.len() as u16 + 2).to_be_bytes());
        }
        file.extend(says);
        file.extend(behind);
    }
    file.extend([0xFF, 0xD9]);
    file
}

#[test]
fn a_jpeg_file_that_says_something_else_is_refused_or_has_that_size() {
    let mut rng = Rng(setting("PICTURE_SEED", 1) ^ 3);
    let count = 12_000 * setting("PICTURE_FUZZ", 1);
    watched(move |at| {
        let samples = SAMPLES.map(|s| segments(&STANDARD.decode(s).unwrap()));
        let (mut refused, mut taken) = (0u64, 0u64);
        for _ in 0..count {
            let mut all = rng.pick(&samples).clone();
            for _ in 0..1 + rng.below(3) {
                let n = rng.below(all.len());
                let frame = all.iter().position(|s| (0xC0..=0xC2).contains(&s.0)).unwrap_or(n);
                let scans: Vec<usize> = (0..all.len()).filter(|&i| all[i].0 == 0xDA).collect();
                match rng.below(14) {
                    0 | 1 => {
                        let side = match rng.below(3) {
                            0 => *rng.pick(&[0, 1, 7, 8, 9, 15, 17, 4096, 65_535]),
                            1 => rng.next() as u16,
                            _ => 1 + rng.below(200) as u16,
                        };
                        let place = 1 + 2 * rng.below(2);
                        if all[frame].1.len() > 4 {
                            all[frame].1.splice(place..place + 2, side.to_be_bytes());
                        }
                    }
                    // How many samples of a colour there are, across and down.
                    2 | 3 => {
                        let (of, by) = (rng.below(4), *rng.pick(&[0x11, 0x12, 0x21, 0x22, 0x14, 0x41, 0x44, 0x18, 0x81, 0x88, 0x10, 0x31, 0xFF]));
                        if let Some(b) = all[frame].1.get_mut(7 + 3 * of) {
                            *b = by;
                        }
                    }
                    4 => all[frame].0 = *rng.pick(&[0xC0, 0xC1, 0xC2, 0xC3, 0xC9]),
                    5 => {
                        // Which coefficients a scan has, and which bits of them.
                        let scan = *rng.pick(&scans);
                        if let Some(at) = all[scan].1.len().checked_sub(1 + rng.below(3)) {
                            all[scan].1[at] = *rng.pick(&[0, 1, 5, 6, 63, 64, 0x01, 0x10, 0x21, 0x32, 0xD0, 0xFF]);
                        }
                    }
                    6 => {
                        let (some, to) = (all[n].clone(), rng.below(all.len() + 1));
                        all.insert(to, some);
                    }
                    7 if all.len() > 3 && n != frame && scans != [n] => drop(all.remove(n)),
                    8 => {
                        let to = rng.below(all.len());
                        all.swap(n, to);
                    }
                    9 => all.insert(n, Segment(0xDD, (rng.below(5) as u16).to_be_bytes().to_vec(), vec![])),
                    10 => all.insert(rng.below(all.len() + 1), Segment(0xD0 + rng.below(9) as u8, vec![], vec![])),
                    // An end that is none.
                    11 => all.insert(rng.below(all.len() + 1), Segment(0xFE, vec![0xFF, 0xD9], vec![0xFF, 0xD0])),
                    12 => {
                        let data = &mut all[*rng.pick(&scans)].2;
                        let len = rng.below(data.len() + 1);
                        data.truncate(len);
                    }
                    _ => {
                        let of = if rng.one_in(2) { &mut all[n].1 } else { &mut all[*rng.pick(&scans)].2 };
                        if !of.is_empty() {
                            let place = rng.below(of.len());
                            of[place] = rng.next() as u8;
                        }
                    }
                }
                if !all.iter().any(|s| s.0 == 0xDA) {
                    break;
                }
            }
            let mut file = jpeg_file(&all);
            if rng.one_in(12) {
                file.truncate(rng.below(file.len()));
            }
            at(&file);
            // The last frame that the file has says the size.
            let sizes: Vec<(u64, u64)> = all
                .iter()
                .filter(|s| (0xC0..=0xC2).contains(&s.0) && s.1.len() > 4)
                .map(|s| (u64::from(s.1[3]) << 8 | u64::from(s.1[4]), u64::from(s.1[1]) << 8 | u64::from(s.1[2])))
                .collect();
            let allowed = sizes.iter().map(|&(w, h)| allowance(w, h)).max().unwrap_or(allowance(0, 0));
            match read(&file, allowed) {
                Ok(part) => {
                    let one = sizes.iter().any(|&(w, h)| w * h > 0 && w * h <= MOST_PIXELS && has_size(&part, w, h).is_ok());
                    assert!(one, "{} by {} tokens for one of {sizes:?}: {}", part.columns, part.rows, STANDARD.encode(&file));
                    taken += 1;
                }
                Err(_) => refused += 1,
            }
        }
        println!("JPEG: {refused} refused, {taken} taken");
        assert!(refused > count / 4 && taken > count / 20, "{refused}, {taken}");
    });
}

/// 4096 by 4096 pixels in a file of 100 KB, in as many scans as the decoder reads: each but the first ones goes over all
/// blocks and says nothing about them.
fn many_scans() -> Vec<u8> {
    let table = |class: u8, symbol: u8| Segment(0xC4, [vec![class], vec![1], vec![0; 15], vec![symbol]].concat(), vec![]);
    let frame = [vec![8, 16, 0, 16, 0, 3], (1..=3).flat_map(|c| [c, 0x11, 0]).collect()].concat();
    let mut all = vec![Segment(0xDB, [vec![0], vec![1; 64]].concat(), vec![]), Segment(0xC2, frame, vec![]), table(0, 0), table(0x10, 0xE0)];
    // A bit for each of 512 by 512 blocks, and fifteen for each 16,384 blocks without a coefficient.
    all.extend((1..=3).map(|c| Segment(0xDA, vec![1, c, 0, 0, 0, 0], vec![0; 32_768])));
    all.extend((1..=3).map(|c| Segment(0xDA, vec![1, c, 0, 1, 63, 0x01], vec![0; 30])));
    all.extend((0..94).map(|s| Segment(0xDA, vec![1, 1 + s % 3, 0, 1, 63, 0x10], vec![0; 30])));
    jpeg_file(&all)
}

#[test]
fn the_largest_pictures_take_memory_in_proportion_to_their_pixels() {
    let blank = |width: u32, height: u32| {
        let mut file = vec![];
        let mut encoder = png::Encoder::new(&mut file, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Sixteen);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&vec![7; width as usize * height as usize * 8]).unwrap();
        writer.finish().unwrap();
        file
    };
    watched(move |at| {
        for (width, height, file) in [(4096, 4096, blank(4096, 4096)), (1 << 24, 1, blank(1 << 24, 1)), (4096, 4096, many_scans())] {
            at(&file);
            let part = read(&file, allowance(width, height)).unwrap_or_else(|why| panic!("{width} by {height}: {why}"));
            has_size(&part, width, height).unwrap();
        }
        at(&[]);
        let one_more = blank((1 << 24) + 1, 1);
        at(&one_more);
        assert!(read(&one_more, 1 << 20).unwrap_err().contains("16777216 pixels are the most"));
    });
}

// ---------------------------------------------------------------------------------------------
// Requests.
// ---------------------------------------------------------------------------------------------

/// The base64 of a file with its size, or something that is none.
fn some_file(rng: &mut Rng) -> (String, Option<(u64, u64)>) {
    let png = Png::random(rng);
    let file = STANDARD.encode(png_file(&png.chunks(1)));
    let size = (u64::from(png.width), u64::from(png.height));
    match rng.below(24) {
        0 => (String::new(), None),
        // Less than half of it: a file whose pixels are all there is read without the bytes behind them.
        1 => (file[..rng.below(file.len() / 8) * 4].to_owned(), None),
        2 => (format!("{}!{}", &file[..8], &file[9..]), None),
        3 => (format!("{}\n{}", &file[..8], &file[8..]), None),
        4 => (STANDARD.encode(b"GIF89a, which is no kind that is read"), None),
        5..=9 => (rng.pick(&SAMPLES).to_string(), Some((16, 16))),
        _ => (file, Some(size)),
    }
}

/// A picture as a part of a chat message, and whether it is one.
fn chat_part(rng: &mut Rng) -> (Value, Option<(u64, u64)>) {
    let (file, size) = some_file(rng);
    let url = |head: &str| json!({"type": "image_url", "image_url": {"url": format!("{head}{file}")}});
    match rng.below(16) {
        0 => (url("data:image/png,"), None),
        1 => (url("data:base64,"), None),
        2 => (url(""), None),
        3 => (json!({"type": "image_url", "image_url": {"url": "https://127.0.0.1/a.png"}}), None),
        4 => (json!({"type": "image_url", "image_url": rng.pick(&[json!(null), json!(7), json!([]), json!({}), json!({"url": 7})])}), None),
        5 => (json!({"type": "image", "image": rng.pick(&[json!(null), json!(7), json!({"url": "x"}), json!("file:///etc/passwd")])}), None),
        6 => (url("DATA:text/plain;charset=x;BASE64,"), size),
        7 => (url("data:;base64,"), size),
        8 => (json!({"type": "image_url", "image_url": format!("data:image/jpeg;base64,{file}")}), size),
        9 => (json!({"type": "image_url", "image_url": {"detail": "low", "url": format!("data:image/png;base64,{file}")}}), size),
        10 | 11 => (json!({"type": "image", "image": file}), size),
        12 => (json!({"type": "image", "image": format!("data:image/png;base64,{file}")}), size),
        _ => (url("data:image/png;base64,"), size),
    }
}

/// The same as a block of `/v1/messages`.
fn block(rng: &mut Rng) -> (Value, Option<(u64, u64)>) {
    let (file, size) = some_file(rng);
    let source = |kind: &str| json!({"type": "image", "source": {"type": kind, "media_type": "image/png", "data": file}});
    match rng.below(12) {
        0 => (source("url"), None),
        1 => (json!({"type": "image"}), None),
        2 => (
            json!({"type": "image", "source": rng.pick(&[json!(null), json!("x"), json!({}), json!({"type": "base64"}), json!({"type": "base64", "data": 7})])}),
            None,
        ),
        3 => (json!({"type": "image", "source": {"type": "base64", "media_type": "no/kind", "data": file}}), size),
        _ => (source("base64"), size),
    }
}

/// The same as a part of `/v1/responses`.
fn input(rng: &mut Rng) -> (Value, Option<(u64, u64)>) {
    let (file, size) = some_file(rng);
    let url = format!("data:image/png;base64,{file}");
    match rng.below(12) {
        0 => (json!({"type": "input_image", "image_url": {"url": url}}), None),
        1 => (json!({"type": "input_image", "file_id": "file-1", "detail": "auto"}), None),
        2 => {
            (json!({"type": "input_image", "image_url": rng.pick(&[json!(null), json!(7), json!([url]), json!(file), json!("https://127.0.0.1/a.png")])}), None)
        }
        3 => (json!({"type": "image_url", "image_url": {"url": url}}), None),
        _ => (json!({"type": "input_image", "image_url": url, "detail": "high"}), size),
    }
}

/// A request of `path` with these parts: as what the user says, or as what a tool gave back.
fn request(path: &str, parts: Vec<Value>, of_a_tool: bool) -> String {
    let user = |content: Value| json!({"role": "user", "content": content});
    let body = match (path, of_a_tool) {
        (RESPONSES, false) => json!({"input": [user(json!(parts))]}),
        (RESPONSES, true) => json!({"input": [
            user(json!("hi")),
            {"type": "function_call", "call_id": "call00001", "name": "look", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call00001", "output": parts}
        ]}),
        (_, false) => json!({"messages": [user(json!(parts))]}),
        (MESSAGES, true) => json!({"messages": [
            user(json!("hi")),
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "look", "input": {}}]},
            user(json!([{"type": "tool_result", "tool_use_id": "toolu_1", "content": parts}]))
        ]}),
        (_, true) => json!({"messages": [
            user(json!("hi")),
            {"role": "assistant", "tool_calls": [{"id": "call00001", "type": "function", "function": {"name": "look", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call00001", "content": parts}
        ]}),
    };
    // Only `/v1/messages` cannot do without `max_tokens`.
    body.to_string().replacen('{', if path == MESSAGES { r#"{"model":"spark","max_tokens":4,"# } else { r#"{"model":"spark","# }, 1)
}

#[test]
fn a_request_with_pictures_has_their_tokens_or_is_refused() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(requests_with_pictures());
}

async fn requests_with_pictures() {
    let rig = scripted_over(server_config(), EngineOptions { pictures: Some(256), max_context: 4096, ..Default::default() });
    let spec = rig.engine.info().pictures.unwrap();
    let mut rng = Rng(setting("PICTURE_SEED", 1) ^ 4);
    let (mut refused, mut answered, mut pictures) = (0u64, 0u64, 0u64);
    let count = 1500 * setting("PICTURE_FUZZ", 1);
    for i in 0..count {
        let (path, text, make): (_, _, fn(&mut Rng) -> _) = match i % 3 {
            0 => (CHAT, "text", chat_part),
            1 => (MESSAGES, "text", block),
            _ => (RESPONSES, "input_text", input),
        };
        let many = if rng.one_in(16) { 7 + rng.below(4) } else { rng.below(4) };
        let (mut parts, sizes): (Vec<Value>, Vec<_>) = (0..many).map(|_| make(&mut rng)).unzip();
        for _ in 0..1 + rng.below(2) {
            parts.insert(rng.below(parts.len() + 1), json!({"type": text, "text": "hi"}));
        }
        let body = request(path, parts, rng.one_in(3));
        let (status, _, text) = call(&rig.app, sent(path, body.as_bytes())).await;
        let v: Value = serde_json::from_str(&text).unwrap();
        let shown = || format!("{:.3000}\n{text}", body);
        let wanted: Option<Vec<_>> = sizes.into_iter().collect();
        match wanted.filter(|w| w.len() <= 8) {
            None => {
                assert_eq!(status, StatusCode::BAD_REQUEST, "{}", shown());
                refused += 1;
            }
            Some(sizes) => {
                assert_eq!(status, StatusCode::OK, "{}", shown());
                answered += 1;
                pictures += sizes.len() as u64;
                let request = rig.source.last();
                assert_eq!(request.pictures.len(), sizes.len(), "{}", shown());
                for (picture, (width, height)) in request.pictures.iter().zip(sizes) {
                    // A line of `[IMG]` ends with `[IMG_BREAK]`, and the last with `[IMG_END]`.
                    let run = &request.prompt[picture.at..];
                    let columns = run.iter().take_while(|id| **id == spec.image).count();
                    let end = run.iter().position(|id| *id == spec.image_end).unwrap() + 1;
                    let rows = end / (columns + 1);
                    assert!(tokens(&spec, width, height).contains(&(columns as u32, rows as u32)), "{width} by {height}: {columns} by {rows}: {}", shown());
                    let of = |row| [vec![spec.image; columns], vec![if row == rows { spec.image_end } else { spec.image_break }]].concat();
                    assert_eq!(run[..end], (1..=rows).flat_map(of).collect::<Vec<_>>(), "{}", shown());
                }
                let all = request.prompt.iter().filter(|id| [spec.image, spec.image_break, spec.image_end].contains(id)).count();
                if path == CHAT {
                    let said = &v["usage"]["prompt_tokens_details"]["image_tokens"];
                    assert_eq!(said.as_u64().unwrap_or(0), all as u64, "{}", shown());
                } else if path == MESSAGES {
                    let (status, _, counted) = call(&rig.app, sent(COUNT, body.replace(r#""max_tokens":4,"#, "").as_bytes())).await;
                    assert_eq!(status, StatusCode::OK, "{counted}");
                    let counted: Value = serde_json::from_str(&counted).unwrap();
                    assert_eq!(counted["input_tokens"], request.prompt.len(), "{}", shown());
                }
            }
        }
    }
    println!("requests: {refused} refused, {answered} answered, {pictures} pictures");
    assert!(refused > count / 8 && answered > count / 8 && pictures > count / 8, "{refused}, {answered}, {pictures}");
}
