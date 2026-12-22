//! What the frames said: ten minutes by the second, a day by the minute.
//!
//! A column has the value that a frame had at that second, over the frame's own window, so a page that begins with the history and
//! goes on with frames draws one line. The memory is allocated once.
use std::fmt::Write as _;

/// Which of the two.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    /// The last 600 seconds.
    Second,
    /// The last 1,440 minutes.
    Minute,
}

/// How a minute comes out of its seconds.
#[derive(Clone, Copy, PartialEq)]
enum Of {
    /// Their mean, of those that are known.
    Mean,
    /// The last one: it is a percentile over a window of a minute or more, and a mean of percentiles is none.
    Last,
}

macro_rules! columns {
    ($($name:ident $of:ident),* $(,)?) => {
        /// One value for every column; `None` where nothing is known.
        #[derive(Debug, Clone, Copy, Default, PartialEq)]
        pub(crate) struct Second {
            $(pub $name: Option<f64>,)*
        }

        pub(crate) const NAMES: [&str; COLUMNS] = [$(stringify!($name)),*];
        const OF: [Of; COLUMNS] = [$(Of::$of),*];

        impl Second {
            fn values(&self) -> [f32; COLUMNS] {
                [$(self.$name.map_or(f32::NAN, |v| v as f32)),*]
            }
        }
    };
}

const COLUMNS: usize = 24;
columns! {
    decode_tokens_per_s Mean,
    prefill_tokens_per_s Mean,
    restored_tokens_per_s Mean,
    decode_busy_ratio Mean,
    prefill_busy_ratio Mean,
    acceptance Mean,
    tokens_per_step Mean,
    streams_per_step Mean,
    active Mean,
    queued Mean,
    ttft_p50_us Last,
    ttft_p95_us Last,
    itl_p50_us Last,
    itl_p95_us Last,
    itl_p99_us Last,
    available_bytes Mean,
    kv_used_bytes Mean,
    host_anon_bytes Mean,
    page_cache_bytes Mean,
    bandwidth_bytes_per_s Mean,
    temperature_c Mean,
    power_w Mean,
    sm_clock_mhz Mean,
    utilization Mean,
}

/// One of the two rings: `len` rows of all columns, not a number where nothing is known.
struct Ring {
    values: Box<[[f32; COLUMNS]]>,
    written: usize,
    end_unix_ms: u64,
}

impl Ring {
    fn new(len: usize) -> Ring {
        Ring { values: vec![[f32::NAN; COLUMNS]; len].into(), written: 0, end_unix_ms: 0 }
    }

    fn push(&mut self, row: [f32; COLUMNS], unix_ms: u64) {
        self.values[self.written % self.values.len()] = row;
        self.written += 1;
        self.end_unix_ms = unix_ms;
    }

    /// The rows, oldest first.
    fn rows(&self) -> Vec<[f32; COLUMNS]> {
        let n = self.values.len();
        (self.written.saturating_sub(n)..self.written).map(|i| self.values[i % n]).collect()
    }
}

pub(crate) struct History {
    seconds: Ring,
    minutes: Ring,
    /// The minute under way: sum, count and last value of what is known.
    sum: [(f64, u32, f32); COLUMNS],
    in_minute: u32,
    /// The second of the last row.
    at: Option<u64>,
}

impl Default for History {
    fn default() -> Self {
        History { seconds: Ring::new(600), minutes: Ring::new(1440), sum: [(0.0, 0, f32::NAN); COLUMNS], in_minute: 0, at: None }
    }
}

/// A copy of one ring, to be written as JSON without holding up the sampler.
pub(crate) struct Past {
    res_s: u32,
    end_unix_ms: u64,
    rows: Vec<[f32; COLUMNS]>,
}

impl History {
    /// Appends the second `unix_ms / 1000`. Seconds that nobody took down, because the sampler slept, are rows without values; a clock
    /// that was set back counts on.
    pub fn push(&mut self, s: &Second, unix_ms: u64) {
        let second = unix_ms / 1000;
        let missed = self.at.map_or(0, |at| second.saturating_sub(at + 1)).min(self.minutes.values.len() as u64 * 60);
        for i in (0..missed).rev() {
            self.row([f32::NAN; COLUMNS], unix_ms - (i + 1) * 1000);
        }
        self.row(s.values(), unix_ms);
        self.at = Some(second);
    }

    fn row(&mut self, row: [f32; COLUMNS], unix_ms: u64) {
        self.seconds.push(row, unix_ms);
        for ((sum, n, last), v) in self.sum.iter_mut().zip(row).filter(|(_, v)| v.is_finite()) {
            (*sum, *n, *last) = (*sum + v as f64, *n + 1, v);
        }
        self.in_minute += 1;
        if self.in_minute == 60 {
            let of = |i: usize| match (OF[i], self.sum[i]) {
                (Of::Last, (_, _, last)) => last,
                (Of::Mean, (_, 0, _)) => f32::NAN,
                (Of::Mean, (sum, n, _)) => (sum / n as f64) as f32,
            };
            self.minutes.push(std::array::from_fn(of), unix_ms);
            (self.sum, self.in_minute) = ([(0.0, 0, f32::NAN); COLUMNS], 0);
        }
    }

    pub fn past(&self, res: Resolution) -> Past {
        let (ring, res_s) = match res {
            Resolution::Second => (&self.seconds, 1),
            Resolution::Minute => (&self.minutes, 60),
        };
        Past { res_s, end_unix_ms: ring.end_unix_ms, rows: ring.rows() }
    }
}

impl Past {
    /// `{"schema": 1, "res_s": 1, "end_unix_ms": …, "columns": {"decode_tokens_per_s": [0, 101.2], …}}`, oldest first.
    pub fn json(&self) -> String {
        let mut out = String::with_capacity(self.rows.len() * COLUMNS * 7 + 1024);
        let _ = write!(out, "{{\"schema\":{},\"res_s\":{},\"end_unix_ms\":{},\"columns\":{{", crate::schema::SCHEMA, self.res_s, self.end_unix_ms);
        for (c, name) in NAMES.iter().enumerate() {
            let _ = write!(out, "{}\"{name}\":[", if c > 0 { "," } else { "" });
            for (i, row) in self.rows.iter().enumerate() {
                out.push_str(if i > 0 { "," } else { "" });
                match row[c] {
                    v if v.is_finite() => _ = write!(out, "{v}"),
                    _ => out.push_str("null"),
                }
            }
            out.push(']');
        }
        out.push_str("}}");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    const T: u64 = 1_797_926_400_000;

    fn read(h: &History, res: Resolution) -> Value {
        serde_json::from_str(&h.past(res).json()).unwrap()
    }

    #[test]
    fn the_columns_are_the_24_of_the_contract() {
        assert_eq!(NAMES.len(), 24);
        assert_eq!((NAMES[0], NAMES[12], NAMES[23]), ("decode_tokens_per_s", "itl_p50_us", "utilization"));
        assert_eq!(std::mem::size_of::<[f32; COLUMNS]>() * (600 + 1440), 195_840);
        let v = read(&History::default(), Resolution::Second);
        assert_eq!((&v["schema"], &v["res_s"], v["columns"].as_object().unwrap().len()), (&json!(1), &json!(1), 24));
        assert_eq!(v["columns"]["active"], json!([]));
    }

    #[test]
    fn the_last_ten_minutes_are_there_by_the_second() {
        let mut h = History::default();
        for i in 0..700u64 {
            let itl = (i % 2 == 1).then_some(18_200.0);
            h.push(&Second { decode_tokens_per_s: Some(i as f64 + 0.5), itl_p50_us: itl, ..Default::default() }, T + i * 1000 + 13);
        }
        let v = read(&h, Resolution::Second);
        assert_eq!(v["end_unix_ms"], T + 699_013);
        let tok = v["columns"]["decode_tokens_per_s"].as_array().unwrap();
        assert_eq!((tok.len(), &tok[0], &tok[599]), (600, &json!(100.5), &json!(699.5)));
        assert_eq!(v["columns"]["itl_p50_us"].as_array().unwrap()[..3], [Value::Null, json!(18200), Value::Null]);
        assert_eq!(v["columns"]["power_w"][599], Value::Null);
    }

    /// A minute has the mean of what is known of a rate, and the last value of a percentile.
    #[test]
    fn a_minute_comes_out_of_its_seconds() {
        let mut h = History::default();
        for i in 0..150u64 {
            let acceptance = (i % 60 >= 30).then_some((i % 60) as f64);
            h.push(&Second { active: Some((i % 4) as f64), itl_p99_us: Some(i as f64), acceptance, ..Default::default() }, T + i * 1000);
        }
        let v = read(&h, Resolution::Minute);
        assert_eq!((&v["res_s"], &v["end_unix_ms"]), (&json!(60), &json!(T + 119_000)));
        let c = &v["columns"];
        assert_eq!(
            (&c["active"], &c["itl_p99_us"], &c["acceptance"], &c["power_w"]),
            (&json!([1.5, 1.5]), &json!([59, 119]), &json!([44.5, 44.5]), &json!([null, null]))
        );
    }

    /// The line has a gap where the sampler slept, and the time axis stays right.
    #[test]
    fn seconds_that_nobody_took_down_are_unknown() {
        let mut h = History::default();
        let one = Second { queued: Some(1.0), ..Default::default() };
        h.push(&one, T);
        h.push(&one, T + 4000);
        h.push(&one, T + 4900); // twice in a second, and
        h.push(&one, T + 3000); // a clock that was set back
        let v = read(&h, Resolution::Second);
        assert_eq!(v["columns"]["queued"], json!([1, null, null, null, 1, 1, 1]));
        // A day and a half asleep costs a day.
        h.push(&one, T + 129_600_000);
        let v = read(&h, Resolution::Minute);
        assert_eq!(v["columns"]["queued"].as_array().unwrap().iter().filter(|v| v.is_null()).count(), 1439);
    }
}
