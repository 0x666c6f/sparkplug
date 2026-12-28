//! Pictures in a request (API_AND_CLI.md §6.16): from the base64 of a file to what the image encoder reads. Only for
//! an engine that has one open.
//!
//! A picture comes with the request. The server never fetches one: what a URL points to is the client's to read.
//! Whatever limits the work is checked before the work it limits: how many are new and how large all are before the first
//! is decoded, the size of the file before its base64 is, and the pixels, which the file says at its beginning, before
//! any of them.
//!
//! An agent sends all pictures of its conversation with every turn. One that was read before is known by its text, so
//! that it is not decoded again: the engine has its rows, or reads the file once more in the rare case that it has lost
//! them.
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Cursor;
use std::iter::repeat_n;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use sparkplug_core::ids::TokenId;
use sparkplug_core::picture::{PictureDigest, PictureFile, PictureInput, PictureSpec};
use sparkplug_core::reference::vision_preprocess::{
    image_token_counts, preprocess_rgb, preprocess_rgba, ImageTokenCounts, PreprocessedImage, VisionPreprocessConfig,
};
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

use crate::template::pyjson::Value;
use crate::template::{ErrorKind, TemplateError};

/// Bytes of the file of one.
const MAX_FILE_BYTES: usize = 10 << 20;
/// Pixels of one as it comes, before it is scaled down.
const MAX_PIXELS: u64 = 4096 * 4096;
/// How many files the server knows again. Each takes some 200 bytes.
const KNOWN: usize = 16_384;

/// `--vision-request-budget` if nothing else is said: the largest requests of a server with 16 places have 384 MiB of
/// files in 32 MiB of base64 each.
pub const DEFAULT_PICTURE_BUDGET: u64 = 512 << 20;

type Result<T> = std::result::Result<T, TemplateError>;

fn refuse<T>(kind: ErrorKind, why: impl Into<String>) -> Result<T> {
    Err(TemplateError { kind, message: why.into() })
}

/// A picture of a message, and the tokens it is in the prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PicturePart {
    pub image: Arc<PictureInput>,
    pub rows: u32,
    pub columns: u32,
}

impl PicturePart {
    /// Its run in the prompt, from the ids of `[IMG]`, `[IMG_BREAK]` and `[IMG_END]`.
    pub fn run(&self, [image, end_of_row, end]: [TokenId; 3]) -> impl Iterator<Item = TokenId> {
        let (rows, columns) = (self.rows, self.columns as usize);
        (1..=rows).flat_map(move |row| repeat_n(image, columns).chain([if row == rows { end } else { end_of_row }]))
    }
}

/// The picture in a PNG or JPEG file, for a program that has read it itself. The limits are those of a request.
pub fn read_picture(spec: PictureSpec, file: &[u8]) -> Result<PicturePart> {
    Pictures::new(spec, u64::MAX, u32::MAX).of_file(file.to_vec())
}

/// What a picture is known by before anything of it is decoded: a digest of its base64.
type Name = [u8; 32];

/// Reads the pictures of requests for an encoder of `spec`.
#[derive(Debug)]
pub(crate) struct Pictures {
    spec: PictureSpec,
    /// Bytes that all requests may hold for their pictures (`--vision-request-budget`).
    budget: u64,
    /// The pictures of one request that may be new (`--vision-max-new-pictures`).
    max_new: u32,
    /// Those of requests that are not done with them, and the bytes of each.
    held: Mutex<Vec<(Weak<PictureInput>, u64)>>,
    known: Mutex<Known>,
}

/// The pictures that were read last.
#[derive(Debug, Default)]
struct Known {
    seen: HashMap<Name, Seen>,
    order: VecDeque<Name>,
}

/// A picture that was read, without its pixels.
#[derive(Debug, Clone)]
struct Seen {
    /// The picture itself, while a request still has it.
    image: Weak<PictureInput>,
    digest: PictureDigest,
    size: (u32, u32),
    rows: u32,
    columns: u32,
    config: VisionPreprocessConfig,
}

/// The file of a picture that was decoded before, for the engine to do it again.
struct File {
    bytes: Vec<u8>,
    config: VisionPreprocessConfig,
}

impl PictureFile for File {
    fn pixels(&self) -> std::result::Result<Vec<f32>, String> {
        let pixels = pixels(&self.bytes, |_, _| Ok(())).map_err(|e| e.message)?;
        Ok(scaled(&self.config, &pixels)?.chw)
    }
}

/// What the encoder reads of the pixels of a file.
fn scaled(config: &VisionPreprocessConfig, p: &Pixels) -> std::result::Result<PreprocessedImage, String> {
    if p.alpha {
        preprocess_rgba(config, &p.bytes, p.width, p.height)
    } else {
        preprocess_rgb(config, &p.bytes, p.width, p.height)
    }
}

/// Pixels of a file, row by row.
struct Pixels {
    bytes: Vec<u8>,
    width: usize,
    height: usize,
    /// Four bytes a pixel and not three.
    alpha: bool,
}

fn too_large<T>() -> Result<T> {
    refuse(ErrorKind::Malformed, format!("a picture of more than {MAX_FILE_BYTES} bytes"))
}

/// The kinds of a content part that hold a picture.
fn is_picture(part: &Value) -> bool {
    matches!(part.get("type").and_then(Value::as_str), Some("image_url" | "image"))
}

/// The base64 of a content part: OpenAI's `image_url`, or Mistral's `image`, whose value is that alone.
fn base64_of(part: &Value) -> Result<&str> {
    let kind = part.get("type").and_then(Value::as_str).unwrap_or_default();
    let value = part.get(kind);
    let text = match value {
        // `detail` is there too, and says nothing to this encoder, which has one way to look.
        Some(object @ Value::Object(_)) if kind == "image_url" => object.get("url"),
        value => value,
    };
    let Some(text) = text.and_then(Value::as_str) else {
        let wants = if kind == "image_url" { "an `image_url` with a string `url`" } else { "a string `image`" };
        return refuse(ErrorKind::Malformed, format!("a content part of type {kind:?} needs {wants}"));
    };
    data(text, kind == "image_url")
}

/// The digest that the base64 of a file is known by.
fn name(base64: &str) -> Name {
    *blake3::hash(base64.as_bytes()).as_bytes()
}

/// What a request hears that has too many new pictures, of the server or of the engine.
pub(crate) fn too_many_new(new: u32, most: u32) -> String {
    format!("the image encoder would have to read {new} pictures for this request, and {most} are the most: `--vision-max-new-pictures` sets that")
}

impl Known {
    fn note(&mut self, name: Name, seen: Seen) {
        if self.seen.insert(name, seen).is_none() {
            self.order.push_back(name);
        }
        if self.order.len() > KNOWN {
            self.order.pop_front().map(|oldest| self.seen.remove(&oldest));
        }
    }
}

impl Pictures {
    pub fn new(spec: PictureSpec, budget: u64, max_new: u32) -> Pictures {
        Pictures { spec, budget, max_new, held: Mutex::default(), known: Mutex::default() }
    }

    fn held(&self) -> MutexGuard<'_, Vec<(Weak<PictureInput>, u64)>> {
        self.held.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn known(&self) -> MutexGuard<'_, Known> {
        self.known.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The bytes that requests hold now, and those they may.
    pub fn bytes(&self) -> (u64, u64) {
        (live(&mut self.held()), self.budget)
    }

    /// Holds a conversation to its limits before one of its pictures is read. How many it has in all is up to the
    /// context, which each of them takes tokens of.
    pub fn check(&self, messages: &[Value]) -> Result<()> {
        let parts = messages.iter().filter_map(|m| m.get("content")?.as_array()).flatten().filter(|part| is_picture(part));
        // What is wrong with a part is said where it is read.
        let files: Vec<&str> = parts.filter_map(|part| base64_of(part).ok()).collect();
        let padding = |base64: &str| base64.bytes().rev().take(2).filter(|&b| b == b'=').count();
        let bytes: u64 = files.iter().map(|base64| (base64.len() / 4 * 3).saturating_sub(padding(base64)) as u64).sum();
        // Pixels take no more than the other half. So a request that is alone always finds room, and one that is told to
        // come again does not do so in vain.
        let most = self.budget / 2;
        if bytes > most {
            let why = format!(
                "the pictures of this request are {bytes} bytes of files, and {most} are the most for one: half of what `--vision-request-budget` sets"
            );
            return refuse(ErrorKind::Malformed, why);
        }
        if files.len() > self.max_new as usize {
            let names: HashSet<Name> = files.iter().map(|base64| name(base64)).collect();
            let known = self.known();
            let new = names.iter().filter(|name| !known.seen.contains_key(*name)).count();
            if new > self.max_new as usize {
                return refuse(ErrorKind::Malformed, too_many_new(new as u32, self.max_new));
            }
        }
        Ok(())
    }

    /// The picture of a content part.
    pub fn read(&self, part: &Value) -> Result<PicturePart> {
        self.decode(base64_of(part)?)
    }

    /// The picture in the base64 of a file.
    fn decode(&self, base64: &str) -> Result<PicturePart> {
        if base64.len() > MAX_FILE_BYTES.div_ceil(3) * 4 {
            return too_large();
        }
        let name = name(base64);
        let seen = self.known().seen.get(&name).cloned();
        if let Some((seen, image)) = seen.as_ref().and_then(|seen| Some((seen, seen.image.upgrade()?))) {
            // Another request has it, or this one has it twice.
            return Ok(PicturePart { image, rows: seen.rows, columns: seen.columns });
        }
        let bytes = STANDARD.decode(base64).map_err(|e| TemplateError { kind: ErrorKind::Malformed, message: format!("a picture that is not base64: {e}") })?;
        let Some(seen) = seen else {
            let (part, config) = self.of_new_file(bytes)?;
            self.note(name, &part, config);
            return Ok(part);
        };
        let part = PicturePart { image: self.in_file(seen.digest, seen.size, seen.config, bytes)?, rows: seen.rows, columns: seen.columns };
        self.note(name, &part, seen.config);
        Ok(part)
    }

    fn note(&self, name: Name, part: &PicturePart, config: VisionPreprocessConfig) {
        let PicturePart { image, rows, columns } = part;
        let (digest, size) = (*image.digest(), (image.width(), image.height()));
        self.known().note(name, Seen { image: Arc::downgrade(image), digest, size, rows: *rows, columns: *columns, config });
    }

    /// From a file to the encoder's input.
    fn of_file(&self, file: Vec<u8>) -> Result<PicturePart> {
        self.of_new_file(file).map(|(part, _)| part)
    }

    /// The same, and how it was scaled.
    fn of_new_file(&self, file: Vec<u8>) -> Result<(PicturePart, VisionPreprocessConfig)> {
        if file.len() > MAX_FILE_BYTES {
            return too_large();
        }
        let pixels = pixels(&file, |width, height| self.room(width, height, file.len() as u64))?;
        let (config, _) = self.size(pixels.width, pixels.height)?;
        let made = scaled(&config, &pixels).and_then(|p| Ok((PictureInput::new(p.chw, p.width as u32, p.height as u32)?, p.counts)));
        let (image, counts) = made.map_err(|why| TemplateError { kind: ErrorKind::Malformed, message: why })?;
        let (digest, size) = (*image.digest(), (image.width(), image.height()));
        // The encoder is about to ask for the pixels. They stay as long as that leaves half of the room to files, which
        // are what a request cannot do without.
        let image = match self.hold(image, size.0 as u64 * size.1 as u64 * 12, self.budget / 2) {
            Some(image) => image,
            None => self.in_file(digest, size, config, file)?,
        };
        Ok((PicturePart { image, rows: counts.height_tokens as u32, columns: counts.width_tokens as u32 }, config))
    }

    /// A picture that stays in its file.
    fn in_file(&self, digest: PictureDigest, size: (u32, u32), config: VisionPreprocessConfig, bytes: Vec<u8>) -> Result<Arc<PictureInput>> {
        let held = bytes.len() as u64;
        let image = PictureInput::in_file(digest, size, Arc::new(File { bytes, config }));
        self.hold(image, held, self.budget).map_or_else(|| self.busy(), Ok)
    }

    /// Counts a picture of so many bytes among those that are held, until nobody has it any more. `None` if all of them
    /// would then take more than `most`.
    fn hold(&self, image: PictureInput, bytes: u64, most: u64) -> Option<Arc<PictureInput>> {
        let mut held = self.held();
        if live(&mut held) + bytes > most {
            return None;
        }
        let image = Arc::new(image);
        held.push((Arc::downgrade(&image), bytes));
        Some(image)
    }

    fn busy<T>(&self) -> Result<T> {
        let why = format!("the pictures of other requests take the {} bytes that there are for them: `--vision-request-budget` sets that", self.budget);
        refuse(ErrorKind::Busy, why)
    }

    /// How the published preprocessing scales a picture of this size, with the longest side at which it has no more
    /// tokens than the encoder is open for.
    fn size(&self, width: usize, height: usize) -> Result<(VisionPreprocessConfig, ImageTokenCounts)> {
        let (stride, most) = (self.spec.stride as usize, self.spec.max_tokens as usize);
        let mut config = VisionPreprocessConfig { patch_size: stride, spatial_merge_size: 1, max_image_size: 0, ..VisionPreprocessConfig::nemochonk_nano() };
        for sides in (1..=self.spec.max_side as usize / stride).rev() {
            config.max_image_size = sides * stride;
            let counts = image_token_counts(&config, width, height).map_err(|why| TemplateError { kind: ErrorKind::Malformed, message: why })?;
            if counts.num_img_tokens <= most {
                return Ok((config, counts));
            }
        }
        refuse(ErrorKind::Malformed, format!("a picture of {width} by {height} pixels does not fit into {most} tokens"))
    }

    /// Whether a picture of this size, in a file of so many bytes, may be decoded.
    fn room(&self, width: usize, height: usize, file: u64) -> Result<()> {
        if width as u64 * height as u64 > MAX_PIXELS {
            return refuse(ErrorKind::Malformed, format!("a picture of {width} by {height} pixels: {MAX_PIXELS} pixels are the most"));
        }
        self.size(width, height)?;
        if live(&mut self.held()).saturating_add(file) > self.budget {
            return self.busy();
        }
        Ok(())
    }
}

/// Forgets the pictures that nobody has any more, and says how many bytes the others are.
fn live(held: &mut Vec<(Weak<PictureInput>, u64)>) -> u64 {
    held.retain(|(image, _)| image.strong_count() > 0);
    held.iter().map(|(_, bytes)| bytes).sum()
}

/// The base64 in `text`: behind the head of a `data:` URL, which an `image_url` has to be.
fn data(text: &str, url: bool) -> Result<&str> {
    let scheme = |name: &str| text.get(..name.len()).is_some_and(|head| head.eq_ignore_ascii_case(name));
    if scheme("data:") {
        let Some((head, base64)) = text.split_once(',') else { return refuse(ErrorKind::Malformed, "a data URL without a comma") };
        let last = head.rsplit(';').next().filter(|last| last.len() < head.len());
        return match last.is_some_and(|last| last.eq_ignore_ascii_case("base64")) {
            true => Ok(base64),
            false => refuse(ErrorKind::Malformed, "a data URL that is not base64"),
        };
    }
    if url || scheme("http:") || scheme("https:") || scheme("file:") {
        return refuse(ErrorKind::Unsupported, "a picture has to come with the request, as a `data:` URL in base64: this server fetches nothing");
    }
    Ok(text)
}

/// Runs a step of a decoder, and nothing else. One that panics refuses the picture, and is no panic of the server's:
/// png 0.17 does at a palette with a part of a colour, and zune-jpeg 0.4 at numbers of samples that do not go together.
/// A build with overflow checks has more such files.
fn library<T, E>(step: impl FnOnce() -> std::result::Result<T, E>, bad: impl FnOnce(E) -> TemplateError) -> Result<T> {
    match sparkplug_core::panics::excused(step) {
        Some(made) => made.map_err(bad),
        None => refuse(ErrorKind::Malformed, "a picture that cannot be read: its file is damaged"),
    }
}

/// Decodes a file, by what it is and not by what it is called. `room` is asked once the size is known.
fn pixels(file: &[u8], room: impl Fn(usize, usize) -> Result<()>) -> Result<Pixels> {
    if file.starts_with(b"\x89PNG\r\n\x1a\n") {
        png(file, room)
    } else if file.starts_with(b"\xff\xd8\xff") {
        jpeg(file, room)
    } else {
        refuse(ErrorKind::Unsupported, "a picture that is neither a PNG nor a JPEG file")
    }
}

fn png(file: &[u8], room: impl Fn(usize, usize) -> Result<()>) -> Result<Pixels> {
    let bad = |e: png::DecodingError| TemplateError { kind: ErrorKind::Malformed, message: format!("a PNG file that cannot be read: {e}") };
    // What lies beside the pixels, such as a text or a colour profile, may not grow without end.
    let mut decoder = png::Decoder::new_with_limits(Cursor::new(file), png::Limits { bytes: 4 * MAX_PIXELS as usize });
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    decoder.set_ignore_text_chunk(true);
    let (width, height) = library(|| decoder.read_header_info().map(|i| (i.width as usize, i.height as usize)), bad)?;
    room(width, height)?;
    let mut reader = library(|| decoder.read_info(), bad)?;
    let mut bytes = vec![0; reader.output_buffer_size()];
    let frame = library(|| reader.next_frame(&mut bytes), bad)?;
    if (frame.width as usize, frame.height as usize) != (width, height) {
        return refuse(ErrorKind::Malformed, "a PNG file whose first frame is not the whole picture");
    }
    bytes.truncate(frame.buffer_size());
    let (bytes, alpha) = match frame.color_type {
        png::ColorType::Rgb => (bytes, false),
        png::ColorType::Rgba => (bytes, true),
        png::ColorType::Grayscale => (bytes.iter().flat_map(|&g| [g; 3]).collect(), false),
        png::ColorType::GrayscaleAlpha => (bytes.chunks_exact(2).flat_map(|p| [p[0], p[0], p[0], p[1]]).collect(), true),
        png::ColorType::Indexed => return refuse(ErrorKind::Malformed, "a PNG file whose palette was not resolved"),
    };
    Ok(Pixels { bytes, width, height, alpha })
}

fn jpeg(file: &[u8], room: impl Fn(usize, usize) -> Result<()>) -> Result<Pixels> {
    let bad = |e: &dyn std::fmt::Debug| TemplateError { kind: ErrorKind::Malformed, message: format!("a JPEG file that cannot be read: {e:?}") };
    // The decoder paints what is missing at the end of a file grey, and the model would describe that.
    let end = file.iter().rposition(|&b| b != 0).unwrap_or(0);
    if !file[..=end].ends_with(b"\xff\xd9") && !file.windows(2).skip(file.len() / 2).any(|w| w == b"\xff\xd9") {
        return refuse(ErrorKind::Malformed, "a JPEG file that is cut off");
    }
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(file, options);
    library(|| decoder.decode_headers(), |e| bad(&e))?;
    let Some((width, height)) = decoder.dimensions() else { return refuse(ErrorKind::Malformed, "a JPEG file without a size") };
    room(width, height)?;
    let mut bytes = library(|| decoder.decode(), |e| bad(&e))?;
    // A grey file stays grey, whatever is asked for.
    if decoder.get_output_colorspace() == Some(ColorSpace::Luma) {
        bytes = bytes.iter().flat_map(|&grey| [grey; 3]).collect();
    }
    if bytes.len() != width * height * 3 {
        return refuse(ErrorKind::Malformed, "a JPEG file in colours that this server does not read");
    }
    Ok(Pixels { bytes, width, height, alpha: false })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::{pyjson, ChatRequest, MistralV15, SettingsBuilder};
    use sparkplug_format::tekken::Tekken;
    use sparkplug_format::toktab::TokTab;

    const SPEC: PictureSpec = PictureSpec { width: 64, stride: 28, max_side: 1540, max_tokens: 1369, image: 10, image_break: 12, image_end: 13 };

    /// 16 by 16 pixels, red from left to right, green from top to bottom, blue 128: as Pillow 10.2 writes it with its
    /// colours halved, in several scans, in grey, and in the four colours of print.
    const BASELINE: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAQABADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD5e8I/CT7n7n9K9s8IfCT7n7n9K9o8IfCThP3P6V7Z4Q+EnKfuf0p51xnv7weGPiD/AA/f7H//2Q==";
    const PROGRESSIVE: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wgARCAAQABADAREAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAABgf/xAAYAQACAwAAAAAAAAAAAAAAAAAFBwQGCP/aAAwDAQACEAMQAAABl1tjtgLbaAcsNgLb/8QAFhAAAwAAAAAAAAAAAAAAAAAAAAQF/9oACAEBAAEFAlJIpJFJIpJP/8QAFxEBAAMAAAAAAAAAAAAAAAAABQAhMf/aAAgBAwEBPwExDLhiGXDEMuGIZc//xAAWEQADAAAAAAAAAAAAAAAAAAAAAwT/2gAIAQIBAT8BdaOtHWjrT//EABUQAQEAAAAAAAAAAAAAAAAAAAAx/9oACAEBAAY/AoiI/8QAFRABAQAAAAAAAAAAAAAAAAAAADH/2gAIAQEAAT8hmzZs3//aAAwDAQACAAMAAAAQ99//xAAUEQEAAAAAAAAAAAAAAAAAAAAg/9oACAEDAQE/EBEZn//EABYRAAMAAAAAAAAAAAAAAAAAAAAhMf/aAAgBAgEBPxCzLMsyzP/EABcQAQADAAAAAAAAAAAAAAAAAAAhwfH/2gAIAQEAAT8QxmcjqT1P/9k=";
    const GREY: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/wAALCAAQABABAREA/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/9oACAEBAAA/APl7wj8JPufuf0r2zwh8JPufuf0r2jwh8JOE/c/pXtnhD4Scp+5/Sv/Z";
    const CMYK: &str = "/9j/7gAOQWRvYmUAZAAAAAAA/9sAQwADAgIDAgIDAwMDBAMDBAUIBQUEBAUKBwcGCAwKDAwLCgsLDQ4SEA0OEQ4LCxAWEBETFBUVFQwPFxgWFBgSFBUU/8AAFAgAEAAQBEMRAE0RAFkRAEsRAP/EAB8AAAEFAQEBAQEBAAAAAAAAAAABAgMEBQYHCAkKC//EALUQAAIBAwMCBAMFBQQEAAABfQECAwAEEQUSITFBBhNRYQcicRQygZGhCCNCscEVUtHwJDNicoIJChYXGBkaJSYnKCkqNDU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6g4SFhoeIiYqSk5SVlpeYmZqio6Slpqeoqaqys7S1tre4ubrCw8TFxsfIycrS09TV1tfY2drh4uPk5ebn6Onq8fLz9PX29/j5+v/aAA4EQwBNAFkASwAAPwD5I/Zk/wCXT8K+SP8AhmT/AKdP/HaK/VOv1r/Zk/5dPwo/4Zk/6dP/AB2iivyU/Zk/5dPwr9a/+GZP+nT/AMdoor9a/wBmT/l0/Cj/AIZk/wCnT/x2iiv/2Q==";

    fn of(base64: &str) -> Vec<u8> {
        STANDARD.decode(base64).unwrap()
    }

    /// A PNG file of these samples.
    fn png_of(width: u32, height: u32, color: png::ColorType, depth: png::BitDepth, samples: &[u8]) -> Vec<u8> {
        let mut file = vec![];
        let mut e = png::Encoder::new(&mut file, width, height);
        e.set_color(color);
        e.set_depth(depth);
        if color == png::ColorType::Indexed {
            e.set_palette(vec![9, 8, 7, 200, 100, 50]);
            e.set_trns(vec![255, 0]);
        }
        let mut w = e.write_header().unwrap();
        w.write_image_data(samples).unwrap();
        w.finish().unwrap();
        file
    }

    /// A PNG file that says it has this size, and has no pixels.
    fn png_head(width: u32, height: u32) -> Vec<u8> {
        let mut file = vec![];
        drop(png::Encoder::new(&mut file, width, height).write_header().unwrap());
        file
    }

    fn open(spec: PictureSpec) -> Pictures {
        Pictures::new(spec, DEFAULT_PICTURE_BUDGET, 8)
    }

    fn all(_: usize, _: usize) -> Result<()> {
        assert!(!sparkplug_core::panics::take_excuse(), "a panic between the steps of a decoder is the server's");
        Ok(())
    }

    fn refusal<T>(r: Result<T>) -> (ErrorKind, String) {
        r.err().map(|e| (e.kind, e.message)).expect("a refusal")
    }

    #[test]
    fn a_png_of_every_kind_becomes_rgb_or_rgba() {
        use png::BitDepth::{Eight, One, Sixteen};
        use png::ColorType::*;
        let read = |file: Vec<u8>| {
            let p = pixels(&file, all).unwrap();
            assert_eq!((p.width, p.height), (2, 1));
            (p.bytes, p.alpha)
        };
        assert_eq!(read(png_of(2, 1, Rgb, Eight, &[1, 2, 3, 4, 5, 6])), (vec![1, 2, 3, 4, 5, 6], false));
        assert_eq!(read(png_of(2, 1, Rgba, Eight, &[1, 2, 3, 4, 5, 6, 7, 8])), (vec![1, 2, 3, 4, 5, 6, 7, 8], true));
        assert_eq!(read(png_of(2, 1, Grayscale, Eight, &[1, 200])), (vec![1, 1, 1, 200, 200, 200], false));
        assert_eq!(read(png_of(2, 1, GrayscaleAlpha, Eight, &[1, 2, 200, 9])), (vec![1, 1, 1, 2, 200, 200, 200, 9], true));
        assert_eq!(read(png_of(2, 1, Grayscale, One, &[0b0100_0000])), (vec![0, 0, 0, 255, 255, 255], false));
        assert_eq!(read(png_of(2, 1, Rgb, Sixteen, &[1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0])), (vec![1, 2, 3, 4, 5, 6], false));
        // A palette with a transparent colour.
        assert_eq!(read(png_of(2, 1, Indexed, Eight, &[0, 1])), (vec![9, 8, 7, 255, 200, 100, 50, 0], true));
    }

    #[test]
    fn a_jpeg_of_every_kind_becomes_rgb() {
        // As Pillow 10.2 reads them, with room for another way to round and to scale the colours up.
        let corners = [(0, 0), (15, 0), (0, 15), (15, 15), (8, 8)];
        let cases = [
            (BASELINE, [[0, 5, 119], [245, 6, 125], [10, 249, 132], [255, 251, 139], [139, 136, 129]]),
            (PROGRESSIVE, [[2, 1, 129], [255, 1, 126], [0, 255, 129], [254, 255, 128], [137, 137, 129]]),
            (GREY, [[16; 3], [91; 3], [164; 3], [240; 3], [136; 3]]),
            (CMYK, [[0, 0, 128], [255, 0, 128], [0, 255, 128], [255, 255, 128], [136, 136, 128]]),
        ];
        for (n, (file, want)) in cases.into_iter().enumerate() {
            let p = pixels(&of(file), all).unwrap();
            assert_eq!((p.width, p.height, p.alpha, p.bytes.len()), (16, 16, false, 768), "file {n}");
            for ((x, y), want) in corners.into_iter().zip(want) {
                let got = &p.bytes[3 * (y * 16 + x)..][..3];
                assert!(got.iter().zip(want).all(|(&g, w)| (g as i32 - w).abs() <= 6), "file {n} at {x}, {y}: {got:?}, not {want:?}");
            }
        }
    }

    #[test]
    fn a_file_that_is_no_picture_is_refused_by_what_is_wrong_with_it() {
        let good = png_of(2, 1, png::ColorType::Rgb, png::BitDepth::Eight, &[1, 2, 3, 4, 5, 6]);
        let bad = |file: &[u8]| refusal(pixels(file, all));
        assert_eq!(bad(b"").0, ErrorKind::Unsupported);
        assert_eq!(bad(b"GIF89a").0, ErrorKind::Unsupported);
        assert_eq!(bad(b"RIFF\x10\0\0\0WEBPVP8 ").0, ErrorKind::Unsupported);
        for n in [8, 20, 40, good.len() - 20] {
            assert_eq!(bad(&good[..n]).0, ErrorKind::Malformed, "{n} bytes of {}", good.len());
        }
        let jpeg = of(BASELINE);
        for n in [3, 200, jpeg.len() - 40, jpeg.len() - 2] {
            assert_eq!(bad(&jpeg[..n]).0, ErrorKind::Malformed, "{n} bytes of {}", jpeg.len());
        }
    }

    /// Whatever the bytes are, a picture comes out or a refusal, and nobody asks for more pixels than were allowed.
    #[test]
    fn damaged_files_never_stop_the_decoder() {
        let gradient: Vec<u8> = (0..32 * 32 * 3).map(|i| (i * 7 % 256) as u8).collect();
        let files = [png_of(32, 32, png::ColorType::Rgb, png::BitDepth::Eight, &gradient), of(BASELINE), of(PROGRESSIVE), of(GREY), of(CMYK)];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % below as u64) as usize
        };
        let small = |w: usize, h: usize| if w * h > 1 << 20 { refuse(ErrorKind::Malformed, "large") } else { Ok(()) };
        let mut read = [0; 2];
        for round in 0..4_000 {
            let mut file = files[round % files.len()].clone();
            for _ in 0..1 + random(4) {
                let at = random(file.len());
                file[at] = random(256) as u8;
            }
            if random(8) == 0 {
                file.truncate(random(file.len()));
            }
            match pixels(&file, small) {
                Ok(p) => {
                    assert_eq!(p.bytes.len(), p.width * p.height * if p.alpha { 4 } else { 3 });
                    read[0] += 1;
                }
                Err(_) => read[1] += 1,
            }
        }
        assert!(read.iter().all(|&n| n > 100), "{read:?}: both have to happen for this to say anything");
    }

    #[test]
    fn only_what_comes_with_the_request_is_read() {
        assert_eq!(data("data:image/png;base64,AAAA", true), Ok("AAAA"));
        assert_eq!(data("DATA:;BASE64,AAAA", true), Ok("AAAA"));
        assert_eq!(data("AAAA", false), Ok("AAAA"));
        assert_eq!(data("data:image/png;base64,AAAA", false), Ok("AAAA"));
        for url in ["http://a/b.png", "https://a/b.png", "HTTPS://a", "file:///etc/passwd", "ftp://a", "/etc/passwd", "AAAA", ""] {
            assert_eq!(refusal(data(url, true)).0, ErrorKind::Unsupported, "{url}");
        }
        for url in ["http://a/b.png", "https://a", "file:///a"] {
            assert_eq!(refusal(data(url, false)).0, ErrorKind::Unsupported, "{url}");
        }
        for text in ["data:image/png;base64", "data:image/png,AAAA", "data:,"] {
            assert_eq!(refusal(data(text, true)).0, ErrorKind::Malformed, "{text}");
        }
        // Characters of several bytes, where a name is looked for.
        assert_eq!(refusal(data("dat\u{e9}\u{e9}", true)).0, ErrorKind::Unsupported);
        assert_eq!(refusal(data("data:\u{e9}\u{e9}\u{e9}\u{e9},A", true)).0, ErrorKind::Malformed);
    }

    #[test]
    fn a_picture_is_scaled_down_to_what_the_encoder_is_open_for() {
        let shape = |spec: PictureSpec, w, h| open(spec).size(w, h).map(|(_, c)| (c.width_tokens, c.height_tokens));
        // As the published preprocessing has them, as long as they fit.
        assert_eq!(shape(SPEC, 1036, 1036), Ok((37, 37)));
        assert_eq!(shape(SPEC, 1540, 672), Ok((55, 24)));
        assert_eq!(shape(SPEC, 1, 1), Ok((1, 1)));
        assert_eq!(shape(PictureSpec { max_tokens: 3025, ..SPEC }, 4096, 4096), Ok((55, 55)));
        for (w, h) in [(4096, 4096), (1540, 1540), (3000, 1000), (16_777_216, 1), (1037, 1036)] {
            let (columns, rows) = shape(SPEC, w, h).unwrap();
            assert!(columns * rows <= 1369 && columns.max(rows) <= 55, "{w} by {h}: {columns} by {rows}");
            // One step more would not have fitted.
            let next =
                VisionPreprocessConfig { max_image_size: open(SPEC).size(w, h).unwrap().0.max_image_size + 28, ..VisionPreprocessConfig::nemochonk_nano() };
            assert!(next.max_image_size > 1540 || image_token_counts(&next, w, h).unwrap().num_img_tokens > 1369, "{w} by {h}");
        }
        assert_eq!(shape(PictureSpec { max_tokens: 1, ..SPEC }, 500, 400), Ok((1, 1)));
    }

    #[test]
    fn what_is_too_large_is_refused_before_it_is_decoded() {
        let pictures = open(SPEC);
        let read = |base64: &str| refusal(pictures.decode(base64)).1;
        // Not base64, but nobody looks at that.
        assert!(read(&"!".repeat(MAX_FILE_BYTES / 3 * 4 + 100)).contains("more than 10485760 bytes"));
        assert!(read(&STANDARD.encode(vec![0; MAX_FILE_BYTES + 1])).contains("more than 10485760 bytes"));
        assert!(read("AAA").contains("not base64"));
        assert!(read("AAA=\n").contains("not base64"));
        // Files of a few bytes that ask for gigabytes.
        for (w, h) in [(4097, 4096), (100_000, 100_000), (i32::MAX as u32, i32::MAX as u32)] {
            assert!(read(&STANDARD.encode(png_head(w, h))).contains("16777216 pixels are the most"), "{w} by {h}");
        }
        assert!(read(&STANDARD.encode(png_head(4096, 4096))).contains("cannot be read"));
    }

    fn conversation(files: &[String]) -> Value {
        let part = |file: &String| format!(r#"{{"type": "image", "image": "{file}"}}, {{"type": "text", "text": "a"}}"#);
        let message = |file: &String| format!(r#"{{"role": "user", "content": [{}]}}"#, part(file));
        let messages: Vec<String> = files.iter().map(message).chain([r#"{"content": "image"}"#.into()]).collect();
        pyjson::parse(&format!("[{}]", messages.join(","))).unwrap()
    }

    /// Files of pictures of 28 by 28 pixels, each with a grey of its own.
    fn greys(n: u8) -> Vec<String> {
        (0..n).map(|grey| STANDARD.encode(png_of(28, 28, png::ColorType::Grayscale, png::BitDepth::Eight, &[grey; 28 * 28]))).collect()
    }

    /// Only pictures that the server has not seen before are new, and one that is there twice is one.
    #[test]
    fn a_conversation_may_have_any_number_of_pictures_and_so_many_new_ones() {
        let pictures = Pictures::new(SPEC, DEFAULT_PICTURE_BUDGET, 3);
        let files = greys(40);
        let check = |files: &[String]| pictures.check(conversation(files).as_array().unwrap());
        assert_eq!(check(&files[..3]), Ok(()));
        assert_eq!(check(&vec![files[0].clone(); 50]), Ok(()));
        let (kind, why) = refusal(check(&files[..4]));
        assert_eq!(kind, ErrorKind::Malformed);
        assert!(why.contains("would have to read 4 pictures") && why.contains("3 are the most: `--vision-max-new-pictures`"), "{why}");
        for (n, file) in files.iter().enumerate() {
            assert_eq!(check(&files[..n + 1]), Ok(()), "turn {n}");
            pictures.decode(file).unwrap();
        }
        assert!(check(&files).is_ok() && check(&[&files[..], &greys(44)[40..]].concat()).is_err());
        // What cannot be read is for the one who reads it to refuse.
        assert_eq!(check(&vec!["https://example.com/a.png".into(); 4]), Ok(()));
    }

    #[test]
    fn a_picture_that_was_read_before_is_known_by_its_file() {
        let pictures = Pictures::new(SPEC, DEFAULT_PICTURE_BUDGET, 8);
        let [file, other] = [0, 1].map(|n| greys(2)[n].clone());
        let first = pictures.decode(&file).unwrap();
        assert!(!first.image.is_in_file());
        let shared = pictures.decode(&file).unwrap();
        assert!(Arc::ptr_eq(&first.image, &shared.image), "one that a request still has");
        let pixels = first.image.chw().to_vec();
        let shape = (first.rows, first.columns, *first.image.digest());
        drop((first, shared));
        assert_eq!(pictures.bytes(), (0, DEFAULT_PICTURE_BUDGET));

        let again = pictures.decode(&file).unwrap();
        assert!(again.image.is_in_file(), "nobody has looked at its pixels");
        assert_eq!((again.rows, again.columns, *again.image.digest()), shape);
        assert_eq!(pictures.bytes().0, STANDARD.decode(&file).unwrap().len() as u64);
        assert_eq!(again.image.with_pixels().unwrap().chw(), pixels);
        assert_ne!(pictures.decode(&other).unwrap().image.digest(), again.image.digest());
    }

    #[test]
    fn the_server_forgets_the_oldest_of_the_files_it_knows() {
        let mut known = Known::default();
        let image = PictureInput::new(vec![0.0; 3 * 28 * 28], 28, 28).unwrap();
        let config = VisionPreprocessConfig::nemochonk_nano();
        let seen = Seen { image: Weak::new(), digest: *image.digest(), size: (28, 28), rows: 1, columns: 1, config };
        let name = |n: usize| *blake3::hash(&n.to_le_bytes()).as_bytes();
        for n in (0..KNOWN).chain([1, 1, KNOWN, KNOWN + 1]) {
            known.note(name(n), seen.clone());
        }
        assert_eq!((known.seen.len(), known.order.len()), (KNOWN, KNOWN));
        assert_eq!([0, 1, 2, KNOWN + 1].map(|n| known.seen.contains_key(&name(n))), [false, false, true, true]);
    }

    /// What requests hold counts until they let go of it: pixels, as long as there is much room, and else the files.
    #[test]
    fn requests_hold_so_many_bytes_of_pictures_and_no_more() {
        const PIXELS: u64 = 12 * 28 * 28;
        let files = greys(100);
        let size = |file: &String| STANDARD.decode(file).unwrap().len() as u64;
        let all: u64 = files.iter().map(size).sum();
        // Half of it is room for three with their pixels, and the other half for the files of 60 or so.
        let budget = 7 * PIXELS;
        assert!(all < budget && all > PIXELS, "{all} bytes of files");
        let pictures = Pictures::new(SPEC, budget, 100);
        let mut held = vec![];
        for file in &files {
            held.push(pictures.decode(file).unwrap());
            assert!(pictures.bytes().0 <= budget);
        }
        assert_eq!(held.iter().filter(|p| !p.image.is_in_file()).count(), 3);
        assert_eq!(pictures.bytes().0, 3 * PIXELS + files[3..].iter().map(size).sum::<u64>());
        // Each is what it would be with its pixels.
        let alone = Pictures::new(SPEC, DEFAULT_PICTURE_BUDGET, 100);
        for (file, p) in files.iter().zip(&held).skip(3).step_by(20) {
            let want = alone.decode(file).unwrap();
            assert_eq!((p, p.image.with_pixels().unwrap().chw()), (&want, want.image.chw()));
        }

        // Others wait their turn, and hear which option it is.
        let rest = budget - pictures.bytes().0;
        let filler = Arc::new(PictureInput::new(vec![0.0; 3 * 28 * 28], 28, 28).unwrap());
        pictures.held().push((Arc::downgrade(&filler), rest));
        let late = greys(101).pop().unwrap();
        // One that is there takes nothing.
        assert!(pictures.decode(&files[50]).is_ok());
        let (kind, why) = refusal(pictures.decode(&late));
        assert!(kind == ErrorKind::Busy && why.contains(&format!("{budget} bytes")) && why.contains("`--vision-request-budget`"), "{why}");
        drop(filler);
        assert!(pictures.decode(&late).is_ok());
        drop(held);
        assert_eq!(pictures.bytes(), (0, budget));

        // A request that could never be served hears that, and does not try again.
        let small = Pictures::new(SPEC, 2 * all - 1, 100);
        let (kind, why) = refusal(small.check(conversation(&files).as_array().unwrap()));
        assert!(kind == ErrorKind::Malformed && why.contains("`--vision-request-budget`"), "{why}");
        assert_eq!(small.check(conversation(&files[..50]).as_array().unwrap()), Ok(()));
        // And one that is not refused there is not told to come again where nobody else is.
        for budget in [2 * all, 2 * all + PIXELS] {
            let enough = Pictures::new(SPEC, budget, 100);
            assert_eq!(enough.check(conversation(&files).as_array().unwrap()), Ok(()));
            for _ in 0..2 {
                let held: Vec<_> = files.iter().map(|file| enough.decode(file).unwrap()).collect();
                assert!(held.len() == 100 && enough.bytes().0 <= budget);
            }
        }
    }

    /// Any number of requests at a time.
    #[test]
    fn threads_that_read_pictures_hold_no_more_than_the_budget() {
        let files = greys(64);
        let budget = 30_000;
        let pictures = Pictures::new(SPEC, budget, 64);
        std::thread::scope(|s| {
            for t in 0..8 {
                let (pictures, files) = (&pictures, &files);
                s.spawn(move || {
                    for round in 0..40 {
                        let read = (0..8).map(|i| pictures.decode(&files[(t * 8 + round * 5 + i) % 64]));
                        let held: Vec<_> = read.filter_map(|p| p.map_err(|e| assert_eq!(e.kind, ErrorKind::Busy)).ok()).collect();
                        assert!(pictures.bytes().0 <= budget);
                        assert!(held.iter().all(|p| p.image.with_pixels().is_ok()));
                    }
                });
            }
        });
        assert_eq!(pictures.bytes().0, 0);
    }

    #[test]
    fn a_part_is_read_in_both_of_its_forms() {
        let pictures = open(SPEC);
        let one = STANDARD.encode(png_of(2, 1, png::ColorType::Rgba, png::BitDepth::Eight, &[1, 2, 3, 255, 9, 9, 9, 0]));
        let read = |part: String| pictures.read(&pyjson::parse(&part).unwrap());
        let url = format!("data:image/png;base64,{one}");
        let want = read(format!(r#"{{"type": "image", "image": "{one}"}}"#)).unwrap();
        assert_eq!(read(format!(r#"{{"type": "image_url", "image_url": {{"url": "{url}", "detail": "high"}}}}"#)).unwrap(), want);
        assert_eq!(read(format!(r#"{{"type": "image_url", "image_url": "{url}"}}"#)).unwrap(), want);
        // White shows where the picture lets it.
        let n = want.image.chw().len() / 3;
        assert!(want.image.chw()[27] > 1.9 && want.image.chw()[0] < -1.7 && n == 28 * 28);
        for part in [
            r#"{"type": "image_url"}"#,
            r#"{"type": "image_url", "image_url": {}}"#,
            r#"{"type": "image", "image": {"url": "x"}}"#,
            r#"{"type": "image", "image": 7}"#,
        ] {
            assert_eq!(refusal(read(part.into())).0, ErrorKind::Malformed, "{part}");
        }
    }

    /// `tests/golden/ttok/pictures.jsonl`: the token ids that `mistral_common` gives a conversation with pictures.
    #[test]
    fn the_prompt_is_the_references() {
        let golden = |name| std::fs::read(format!("{}/../../tests/golden/ttok/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
        let tokenizer = Tekken::from_toktab(TokTab::from_tekken_json(&golden("tekken_mini.json")).unwrap()).unwrap();
        let template = MistralV15::reference(SettingsBuilder::nemochonk());
        let pictures = open(PictureSpec { width: 4, stride: 8, max_side: 64, max_tokens: 64, ..SPEC });
        // A picture is written as its size. What is in it does not matter here.
        fn sent(v: &mut serde_json::Value) {
            if v["type"] == "picture" {
                let [w, h] = [0, 1].map(|i| v["size"][i].as_u64().unwrap() as u32);
                let file = STANDARD.encode(png_of(w, h, png::ColorType::Grayscale, png::BitDepth::Eight, &vec![7; (w * h) as usize]));
                *v = serde_json::json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{file}")}});
            } else if let Some(parts) = v.as_array_mut() {
                parts.iter_mut().for_each(sent);
            } else if let Some(content) = v.get_mut("content") {
                sent(content);
            }
        }
        let lines = String::from_utf8(golden("pictures.jsonl")).unwrap();
        assert_eq!(lines.lines().count(), 34);
        for line in lines.lines() {
            let mut case: serde_json::Value = serde_json::from_str(line).unwrap();
            sent(&mut case["messages"]);
            let request = pyjson::parse(&serde_json::json!({"messages": case["messages"]}).to_string()).unwrap();
            let tokens = ChatRequest::with_pictures(&request, Some(&pictures)).and_then(|r| template.render(&r)?.tokens(&tokenizer));
            let want: Option<Vec<TokenId>> = serde_json::from_value(case["tokens"].clone()).unwrap();
            assert_eq!(tokens.as_ref().ok(), want.as_ref(), "{}: {tokens:?}", case["id"]);
        }
    }

    // The tiny tokenizer has one token per byte. Build the expected prompt without invoking
    // the renderer or the image sizing code, including every row separator and final marker.
    async fn at_context_limit(rig: &crate::test_rig::Rig, parts: &[serde_json::Value], prefix: &[TokenId], positions: &[usize]) {
        use crate::test_rig::body;
        use serde_json::json;
        use sparkplug_format::fixture::vision::{BREAK, END, IMG};

        let images = prefix.iter().filter(|id| [IMG, BREAK, END].contains(id)).count();
        let submitted = || rig.source.requests.lock().unwrap().len();
        let before = submitted();
        for n in [127, 128, 129] {
            // BOS, [INST], prefix, padding, [/INST]. Only the first leaves a slot for an answer.
            let padding = n - 3 - prefix.len();
            let mut content = parts.to_vec();
            content.push(json!({"type": "text", "text": "x".repeat(padding)}));
            let ask = body(json!({"messages": [{"role": "user", "content": content}], "max_tokens": 16}));
            let mut expected = rig.ids(&["<s>", "[INST]"]);
            expected.extend_from_slice(prefix);
            expected.extend(repeat_n(rig.byte(b'x'), padding));
            expected.push(rig.tok_id("[/INST]"));
            assert_eq!(expected.len(), n);

            // Counting is allowed even when the prompt is too long to answer.
            let counted = rig.answer("/tokenize", &ask).await;
            assert_eq!(counted["max_model_len"], 128);
            assert_eq!(counted["count"], n);
            assert_eq!(counted["tokens"], json!(expected));
            if n == 127 {
                let v = rig.complete(&ask).await;
                let request = rig.source.last();
                assert_eq!(request.prompt, expected);
                assert_eq!(request.max_new_tokens, 1);
                assert_eq!(request.pictures.iter().map(|p| p.at).collect::<Vec<_>>(), positions);
                let usage = &v["usage"];
                assert_eq!(usage["prompt_tokens"], n);
                assert_eq!(usage["completion_tokens"], 1);
                assert_eq!(usage["total_tokens"], 128);
                let mut details = json!({"cached_tokens": 0});
                if images > 0 {
                    details["image_tokens"] = json!(images);
                }
                assert_eq!(usage["prompt_tokens_details"], details);
            } else {
                let (status, v) = rig.post(&ask).await;
                assert_eq!(status.as_u16(), 400, "{v}");
                assert_eq!(v["error"]["code"], "context_length_exceeded");
                assert_eq!(v["error"]["param"], "messages");
                assert_eq!(v["error"]["message"], format!("prompt is {n} tokens; the context limit is 128"));
            }
            assert_eq!(submitted(), before + 1);
        }
    }

    #[tokio::test]
    async fn picture_positions_and_usage_at_the_context_limit() {
        use crate::test_rig::{scripted_over, server_config, EngineOptions};
        use serde_json::json;
        use sparkplug_format::fixture::vision::{BREAK, END, IMG};

        let rig = scripted_over(server_config(), EngineOptions { pictures: Some(256), max_context: 128, ..Default::default() });
        let file = png_of(24, 16, png::ColorType::Grayscale, png::BitDepth::Eight, &[7; 24 * 16]);
        let picture = json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", STANDARD.encode(file))}});
        let text = json!({"type": "text", "text": "hi"});
        // Eight pixels a side per image token. Two rows of three occupy eight prompt positions.
        let run = [IMG, IMG, IMG, BREAK, IMG, IMG, IMG, END];
        at_context_limit(&rig, std::slice::from_ref(&picture), &run, &[2]).await;
        let hi = [rig.byte(b'h'), rig.byte(b'i')];
        at_context_limit(&rig, &[text.clone(), picture.clone()], &[&hi[..], &run].concat(), &[4]).await;
        // The last possible inline placement with one byte still following the picture.
        let late = json!({"type": "text", "text": "x".repeat(115)});
        at_context_limit(&rig, &[late, picture.clone()], &[&[rig.byte(b'x'); 115][..], &run].concat(), &[117]).await;
        // A repeated file may be read once, but both occurrences count against the context.
        at_context_limit(&rig, &[picture.clone(), text, picture], &[&run[..], &hi, &run].concat(), &[2, 12]).await;
    }

    #[tokio::test]
    async fn text_only_usage_at_the_context_limit() {
        use crate::test_rig::{scripted_over, server_config, EngineOptions};

        let rig = scripted_over(server_config(), EngineOptions { pictures: Some(256), max_context: 128, ..Default::default() });
        at_context_limit(&rig, &[], &[], &[]).await;
    }
}
