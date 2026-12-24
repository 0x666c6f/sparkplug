//! Pictures in a request (API_AND_CLI.md §6.15): from the base64 of a file to what the image encoder reads. Only for
//! an engine that has one open.
//!
//! A picture comes with the request. The server never fetches one: what a URL points to is the client's to read.
//! Whatever limits the work is checked before the work it limits: how many there are before the first is decoded, the
//! size of the file before its base64 is, and the pixels, which the file says at its beginning, before any of them.
use std::io::Cursor;
use std::iter::repeat_n;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, Weak};

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use sparkplug_core::ids::TokenId;
use sparkplug_core::picture::{PictureInput, PictureSpec};
use sparkplug_core::reference::vision_preprocess::{image_token_counts, preprocess_rgb, preprocess_rgba, ImageTokenCounts, VisionPreprocessConfig};
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

use crate::template::pyjson::Value;
use crate::template::{ErrorKind, TemplateError};

/// Pictures in one request.
const MAX_PICTURES: usize = 8;
/// Bytes of the file of one.
const MAX_FILE_BYTES: usize = 10 << 20;
/// Pixels of one as it comes, before it is scaled down.
const MAX_PIXELS: u64 = 4096 * 4096;
/// Bytes of the pictures that all requests hold until their prompts are read, as the encoder takes them: 12 for a
/// pixel. A queue of requests with eight each would take many times that.
const MAX_HELD_BYTES: u64 = 1 << 30;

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
    Pictures::new(spec).of_file(file)
}

/// Reads the pictures of requests for an encoder of `spec`.
#[derive(Debug)]
pub(crate) struct Pictures {
    spec: PictureSpec,
    /// Those of requests that are not done with them.
    held: Mutex<Vec<Weak<PictureInput>>>,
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

impl Pictures {
    pub fn new(spec: PictureSpec) -> Pictures {
        Pictures { spec, held: Mutex::default() }
    }

    /// Refuses a conversation with too many of them, before one is read.
    pub fn count(&self, messages: &[Value]) -> Result<()> {
        let parts = messages.iter().filter_map(|m| m.get("content")?.as_array()).flatten();
        match parts.filter(|part| is_picture(part)).count() {
            n if n > MAX_PICTURES => refuse(ErrorKind::Malformed, format!("{n} pictures in one request: {MAX_PICTURES} are the most")),
            _ => Ok(()),
        }
    }

    /// The picture of a content part: OpenAI's `image_url`, or Mistral's `image`, whose value is the base64 alone.
    pub fn read(&self, part: &Value) -> Result<PicturePart> {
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
        self.decode(data(text, kind == "image_url")?)
    }

    /// The picture in the base64 of a file.
    fn decode(&self, base64: &str) -> Result<PicturePart> {
        if base64.len() > MAX_FILE_BYTES.div_ceil(3) * 4 {
            return too_large();
        }
        match STANDARD.decode(base64) {
            Ok(file) => self.of_file(&file),
            Err(e) => refuse(ErrorKind::Malformed, format!("a picture that is not base64: {e}")),
        }
    }

    /// From a file to the encoder's input.
    fn of_file(&self, file: &[u8]) -> Result<PicturePart> {
        if file.len() > MAX_FILE_BYTES {
            return too_large();
        }
        let pixels = pixels(file, |width, height| self.room(width, height))?;
        let (width, height) = (pixels.width, pixels.height);
        let (config, _) = self.size(width, height)?;
        let made = if pixels.alpha { preprocess_rgba(&config, &pixels.bytes, width, height) } else { preprocess_rgb(&config, &pixels.bytes, width, height) };
        let made = made.and_then(|p| Ok((PictureInput::new(p.chw, p.width as u32, p.height as u32)?, p.counts)));
        let (image, counts) = made.map_err(|why| TemplateError { kind: ErrorKind::Malformed, message: why })?;
        let image = Arc::new(image);
        self.held.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&image));
        Ok(PicturePart { image, rows: counts.height_tokens as u32, columns: counts.width_tokens as u32 })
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

    /// Whether a picture of this size may be decoded.
    fn room(&self, width: usize, height: usize) -> Result<()> {
        if width as u64 * height as u64 > MAX_PIXELS {
            return refuse(ErrorKind::Malformed, format!("a picture of {width} by {height} pixels: {MAX_PIXELS} pixels are the most"));
        }
        let (_, counts) = self.size(width, height)?;
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        held.retain(|p| p.strong_count() > 0);
        let bytes: u64 = held.iter().filter_map(Weak::upgrade).map(|p| p.chw().len() as u64 * 4).sum();
        if bytes + (counts.resized_width * counts.resized_height * 12) as u64 > MAX_HELD_BYTES {
            return refuse(ErrorKind::Busy, "the pictures of other requests take all the room there is for them");
        }
        Ok(())
    }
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

/// Decodes a file, by what it is and not by what it is called. `room` is asked once the size is known.
///
/// A decoder that panics refuses the picture: a damaged JPEG file overflows a sum of zune-jpeg's portable transform,
/// which stops a build with overflow checks.
fn pixels(file: &[u8], room: impl Fn(usize, usize) -> Result<()>) -> Result<Pixels> {
    catch_unwind(AssertUnwindSafe(|| decoded(file, room)))
        .unwrap_or_else(|_| refuse(ErrorKind::Malformed, "a picture that cannot be read: its file is damaged"))
}

fn decoded(file: &[u8], room: impl Fn(usize, usize) -> Result<()>) -> Result<Pixels> {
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
    let (width, height) = decoder.read_header_info().map(|i| (i.width as usize, i.height as usize)).map_err(bad)?;
    room(width, height)?;
    let mut reader = decoder.read_info().map_err(bad)?;
    let mut bytes = vec![0; reader.output_buffer_size()];
    let frame = reader.next_frame(&mut bytes).map_err(bad)?;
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
    decoder.decode_headers().map_err(|e| bad(&e))?;
    let Some((width, height)) = decoder.dimensions() else { return refuse(ErrorKind::Malformed, "a JPEG file without a size") };
    room(width, height)?;
    let mut bytes = decoder.decode().map_err(|e| bad(&e))?;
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

    fn all(_: usize, _: usize) -> Result<()> {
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
        let shape = |spec: PictureSpec, w, h| Pictures::new(spec).size(w, h).map(|(_, c)| (c.width_tokens, c.height_tokens));
        // As the published preprocessing has them, as long as they fit.
        assert_eq!(shape(SPEC, 1036, 1036), Ok((37, 37)));
        assert_eq!(shape(SPEC, 1540, 672), Ok((55, 24)));
        assert_eq!(shape(SPEC, 1, 1), Ok((1, 1)));
        assert_eq!(shape(PictureSpec { max_tokens: 3025, ..SPEC }, 4096, 4096), Ok((55, 55)));
        for (w, h) in [(4096, 4096), (1540, 1540), (3000, 1000), (16_777_216, 1), (1037, 1036)] {
            let (columns, rows) = shape(SPEC, w, h).unwrap();
            assert!(columns * rows <= 1369 && columns.max(rows) <= 55, "{w} by {h}: {columns} by {rows}");
            // One step more would not have fitted.
            let next = VisionPreprocessConfig {
                max_image_size: Pictures::new(SPEC).size(w, h).unwrap().0.max_image_size + 28,
                ..VisionPreprocessConfig::nemochonk_nano()
            };
            assert!(next.max_image_size > 1540 || image_token_counts(&next, w, h).unwrap().num_img_tokens > 1369, "{w} by {h}");
        }
        assert_eq!(shape(PictureSpec { max_tokens: 1, ..SPEC }, 500, 400), Ok((1, 1)));
    }

    #[test]
    fn what_is_too_large_is_refused_before_it_is_decoded() {
        let pictures = Pictures::new(SPEC);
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

    #[test]
    fn a_request_has_a_number_of_pictures_at_most_and_all_of_them_a_size() {
        let pictures = Pictures::new(SPEC);
        let messages = |n: usize| {
            let part = r#"{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "a"}"#;
            let message = format!(r#"{{"role": "user", "content": [{}]}}"#, vec![part; n / 2].join(","));
            pyjson::parse(&format!("[{message}, {{\"content\": \"image\"}}, {message}]")).unwrap()
        };
        assert_eq!(pictures.count(messages(8).as_array().unwrap()), Ok(()));
        assert!(refusal(pictures.count(messages(10).as_array().unwrap())).1.contains("10 pictures"));

        // What requests hold counts until they let go of it.
        let one = STANDARD.encode(png_of(1, 1, png::ColorType::Rgb, png::BitDepth::Eight, &[1, 2, 3]));
        let held = pictures.decode(&one).unwrap();
        assert_eq!((held.rows, held.columns, held.image.width(), held.image.height()), (1, 1, 28, 28));
        let large = Arc::new(PictureInput::new(vec![0.0; 3 * 28 * 28 * 100], 28 * 100, 28).unwrap());
        pictures.held.lock().unwrap().extend(repeat_n(Arc::downgrade(&large), MAX_HELD_BYTES as usize / (12 * 28 * 28 * 100)));
        assert_eq!(pictures.decode(&one).err().map(|e| e.kind), None, "there is a little room left");
        pictures.held.lock().unwrap().push(Arc::downgrade(&large));
        assert_eq!(refusal(pictures.decode(&one)).0, ErrorKind::Busy);
        drop(large);
        assert!(pictures.decode(&one).is_ok());
        assert_eq!(pictures.held.lock().unwrap().len(), 2, "the one still held, and the last, which is gone by now");
    }

    #[test]
    fn a_part_is_read_in_both_of_its_forms() {
        let pictures = Pictures::new(SPEC);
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
        let pictures = Pictures::new(PictureSpec { width: 4, stride: 8, max_side: 64, max_tokens: 64, ..SPEC });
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
        assert_eq!(lines.lines().count(), 24);
        for line in lines.lines() {
            let mut case: serde_json::Value = serde_json::from_str(line).unwrap();
            sent(&mut case["messages"]);
            let request = pyjson::parse(&serde_json::json!({"messages": case["messages"]}).to_string()).unwrap();
            let tokens = ChatRequest::with_pictures(&request, Some(&pictures)).and_then(|r| template.render(&r)?.tokens(&tokenizer));
            let want: Option<Vec<TokenId>> = serde_json::from_value(case["tokens"].clone()).unwrap();
            assert_eq!(tokens.as_ref().ok(), want.as_ref(), "{}: {tokens:?}", case["id"]);
        }
    }
}
