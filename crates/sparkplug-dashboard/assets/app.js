// The page: reads the server's numbers as they come, keeps the last of them, and shows one of five views.
//
// Everything above "The page" runs in node too, and the rest with a document that assets/test/page.js makes for it. The
// numbers are those of /v1/telemetry: `null` means "cannot be known here" and is shown as a dash.
import {
  BYTE_AXIS, SHARES, TIMES, UNKNOWN, ColumnChart, DotChart, ExpertChart, LineChart, SpanChart, bars, bucketQuantile, bytes, bytesParts, clock, counts,
  duration, fixed, hideTip, last, mean, memoryBars, meter, ms, msParts, patch, percent, rate, segments, short, sparkline, table, tipsFor, trailing, us, when,
} from './charts.js';

// ----------------------------------------------------------------------------------------- The stream of events

/** Reads server-sent events out of bytes that may be cut anywhere, also within a character or a line break. */
export class EventReader {
  constructor() {
    this.decoder = new TextDecoder();
    this.rest = '';
    this.afterCr = false;
    this.name = '';
    this.data = [];
  }

  /** The events that are complete with these bytes: {name, data} each. */
  push(piece) {
    let text = this.decoder.decode(piece, { stream: true });
    if (!text) return [];
    if (this.afterCr && text[0] === '\n') text = text.slice(1);
    this.afterCr = text.endsWith('\r');
    const lines = (this.rest + text).split(/\r\n|\r|\n/);
    this.rest = lines.pop();
    return lines.map(line => this.line(line)).filter(Boolean);
  }

  line(line) {
    if (line === '') {
      const { name, data } = this;
      [this.name, this.data] = ['', []];
      return data.length ? { name: name || 'message', data: data.join('\n') } : null;
    }
    const at = line.indexOf(':');
    const field = at < 0 ? line : line.slice(0, at);
    const value = at < 0 ? '' : line.slice(at + (line[at + 1] === ' ' ? 2 : 1));
    // A line that begins with a colon is a comment, and an `id` is of no use: a new stream begins with everything.
    if (field === 'event') this.name = value;
    else if (field === 'data') this.data.push(value);
    return null;
  }
}

/** The longest pause that the page makes of its own accord. A stream that has lasted as long as that was a good one. */
const LONGEST = 15_000;

/** How long to wait before the next try: 1, 2, 4, 8 and from then on 15 s, or as long as the server asks for if that is
 *  longer. And up to a quarter more, so that the pages that lost a server together do not come back together. */
export class Backoff {
  constructor(chance = Math.random) {
    this.chance = chance;
    this.reset();
  }

  reset() {
    this.tries = 0;
  }

  next(asked = 0) {
    return this.about(Math.max(asked, Math.min(LONGEST, 1_000 * 2 ** this.tries++)));
  }

  /** That time, and up to a quarter more. */
  about(time) {
    return time * (1 + this.chance() / 4);
  }
}

/** How long an answer asks to be left alone: `Retry-After`, in seconds as this server has it. Nobody who looks at the page
 *  is kept waiting for more than a minute. */
const retryAfter = answer => Math.min(MINUTE, 1_000 * answer.headers.get('retry-after') || 0);

/** Sends requests to the server, with the key if there is one. The addresses are relative, so a proxy may put the page
 *  anywhere. A request without a signal of its own ends after `patience`, also if only a part of the answer has come: one
 *  that hangs would be the last of its kind, and holds one of the few connections that a browser opens to a server. */
export const asker = (key, patience = MINUTE) => async (path, signal = AbortSignal.timeout(patience)) => {
  const secret = key();
  // No server has a key with other characters. A browser does not send most of them, and fails as if the server were down.
  if (secret && !/^[ -~]+$/.test(secret)) return new Response(null, { status: 401 });
  return fetch(path, { signal, cache: 'no-store', headers: secret ? { Authorization: `Bearer ${secret}` } : {} });
};

/** Waits, but not for a signal that has been aborted. */
const pause = (time, signal) => new Promise(done => {
  const end = () => {
    clearTimeout(timer);
    signal.removeEventListener('abort', end);
    done();
  };
  const timer = setTimeout(end, time);
  signal.addEventListener('abort', end);
  if (signal.aborted) end();
});

/** What `promise` brings, unless that takes longer than `time`. */
function within(time, promise) {
  let timer;
  const late = new Promise((_, fail) => {
    timer = setTimeout(() => fail(new Error('nothing came')), time);
  });
  return Promise.race([promise, late]).finally(() => clearTimeout(timer));
}

/** An engine in one of these states serves nobody any more. */
const OVER = ['draining', 'stopped', 'failed'];

/** The connection to the server: one stream, opened again whenever it breaks.
 *
 *  It hands on each event, and says how it stands: `connecting`, `live`, `lost` {wait, why, garbled} with a reason in the
 *  words of the server or because what came cannot be read, `gone` {reason} after the server said goodbye, `full` if as
 *  many watch as may, `key` if the server wants one, `closed`. */
export class Link {
  /** get(path, signal) sends a request, with the key if there is one. check(name, what) says whether the page can work
   *  with an event. silence: after so long without a byte the connection counts as broken; frames come at least once a
   *  second. */
  constructor({ get, event, state, check = legible, wait = pause, silence = 15_000, chance = Math.random, clock = () => performance.now() }) {
    Object.assign(this, { get, event, tell: state, check, wait, silence, chance, clock, state: 'closed', control: null });
  }

  open() {
    if (this.control) return;
    this.control = new AbortController();
    this.run(this.control.signal);
  }

  close() {
    this.control?.abort();
    this.control = null;
    this.is('closed');
  }

  is(state, more = {}) {
    this.state = state;
    this.safely(() => this.tell(state, more));
  }

  async run(signal) {
    const backoff = new Backoff(this.chance);
    while (!signal.aborted) {
      if (this.state !== 'full') this.is('connecting');
      const end = await this.follow(signal, backoff);
      if (signal.aborted) return;
      if (end.how === 'key') {
        this.control = null;
        this.is('key');
        return;
      }
      if (end.how === 'full') {
        this.is('full');
        await this.look(signal);
        await this.wait(backoff.about(Math.max(5_000, end.asked)), signal);
      } else if (end.how === 'bye') {
        this.failed = end.reason === 'failed';
        this.is('gone', { reason: end.reason });
        // Until a server answers whose engine is not over. If that one wants a key or cannot be read, `follow` will find out.
        do await this.wait(backoff.about(2_000), signal);
        while (!signal.aborted && !(await this.look(signal)));
      } else {
        const { why, garbled } = end;
        const wait = backoff.next(end.asked);
        this.is('lost', { wait, why, garbled });
        await this.wait(wait, signal);
      }
    }
  }

  /** Reads one stream to its end, and says how it ended. */
  async follow(signal, backoff) {
    const own = new AbortController();
    let reader = null;
    const stop = () => {
      own.abort();
      reader?.cancel().catch(() => {});
    };
    signal.addEventListener('abort', stop);
    try {
      const answer = await within(this.silence, this.get('v1/telemetry/stream', own.signal));
      if (answer.status === 401) return { how: 'key' };
      if (!answer.ok) {
        const error = (await within(this.silence, answer.json()).catch(() => null))?.error;
        return { how: error?.code === 'too_many_viewers' ? 'full' : 'lost', why: error?.message, asked: retryAfter(answer) };
      }
      reader = answer.body.getReader();
      const events = new EventReader();
      let since = Infinity;
      for (;;) {
        const { done, value } = await within(this.silence, reader.read());
        // The server begins with a hello. Whoever ends without one is somebody else, such as a proxy that asks for a password.
        if (done || signal.aborted) return { how: 'lost', garbled: since === Infinity };
        for (const { name, data } of events.push(value)) {
          const what = JSON.parse(data);
          if (!this.check(name, what)) return { how: 'lost', garbled: true };
          if (name === 'bye') return { how: 'bye', reason: what.reason };
          if (name === 'hello') {
            since = Math.min(since, this.clock());
            this.is('live');
          }
          this.hand(name, what);
        }
        // Not with the hello: a stream that breaks right after it is no better than none, and costs the server far more.
        if (this.clock() - since >= LONGEST) backoff.reset();
      }
    } catch (e) {
      // This is how JSON fails, and no connection does.
      return { how: 'lost', garbled: e instanceof SyntaxError };
    } finally {
      // Also ends a request that has been given up.
      stop();
      signal.removeEventListener('abort', stop);
    }
  }

  /** Asks for the snapshot once and hands it on. Says whether it is worth trying the stream again. */
  async look(signal) {
    try {
      // It has to begin sooner than that, but the rest may take its time on a slow line. Then the request ends.
      const late = AbortSignal.timeout(4 * this.silence);
      const answer = await within(this.silence, this.get('v1/telemetry/snapshot', AbortSignal.any([signal, late])));
      if (answer.status === 401) return true;
      if (!answer.ok) return false;
      const snapshot = await answer.json();
      if (signal.aborted) return false;
      if (!this.check('hello', snapshot)) return true;
      this.failed = snapshot.frame.state === 'failed';
      this.hand('hello', snapshot);
      return !OVER.includes(snapshot.frame.state);
    } catch {
      // A missed poll can confirm a stop, but cannot clear a reported failure.
      if (this.state === 'gone' && !this.failed && !signal.aborted) this.is('gone', { reason: 'stopped' });
      return false;
    }
  }

  hand(name, what) {
    this.safely(() => this.event(name, what));
  }

  /** A mistake of the page is not one of the connection. */
  safely(work) {
    try {
      work();
    } catch (e) {
      console.error(e);
    }
  }
}

// ------------------------------------------------------------------------------------------------ What is kept

const known = v => typeof v === 'number' && Number.isFinite(v);
const ratio = (a, b) => (known(a) && known(b) && b > 0 ? a / b : null);
const rowOf = (frame, id) => frame.memory.rows.find(r => r.id === id);

/** The columns of /v1/telemetry/history, and where a frame has them. `before` is the frame of a second earlier. */
const COLUMNS = {
  decode_tokens_per_s: f => f.decode.tokens_per_s.now,
  prefill_tokens_per_s: f => f.prefill.tokens_per_s.now,
  restored_tokens_per_s: (f, before) => before && ratio(1_000 * (f.prefill.restored_total - before.prefill.restored_total), f.unix_ms - before.unix_ms),
  decode_busy_ratio: f => f.decode.busy_ratio,
  prefill_busy_ratio: f => f.prefill.busy_ratio,
  acceptance: f => f.decode.acceptance,
  tokens_per_step: f => f.decode.tokens_per_step,
  streams_per_step: f => f.load.streams_per_step,
  active: f => f.load.active,
  queued: f => f.load.queued,
  ttft_p50_us: f => f.latency.ttft_us.all?.p50,
  ttft_p95_us: f => f.latency.ttft_us.all?.p95,
  itl_p50_us: f => f.latency.itl_us?.p50,
  itl_p95_us: f => f.latency.itl_us?.p95,
  itl_p99_us: f => f.latency.itl_us?.p99,
  available_bytes: f => f.memory.available_bytes,
  kv_used_bytes: f => rowOf(f, 'kv')?.used_bytes,
  host_anon_bytes: f => rowOf(f, 'host_anon')?.used_bytes,
  page_cache_bytes: f => f.memory.page_cache_bytes,
  bandwidth_bytes_per_s: f => f.bandwidth?.bytes_per_s,
  temperature_c: f => f.gpu?.temperature_c,
  power_w: f => f.gpu?.power_w,
  sm_clock_mhz: f => f.gpu?.sm_clock_mhz,
  utilization: f => f.gpu?.utilization,
};

/** One row of the history out of a frame. */
export const sample = (frame, before) => Object.fromEntries(Object.entries(COLUMNS).map(([name, read]) => [name, read(frame, before) ?? null]));

/** Whether the page can work with an event. All it shows hangs on the last frame: with something else in its place it would
 *  draw nothing any more, and not even say that the connection is lost. */
export function legible(name, what) {
  if (name !== 'hello' && name !== 'frame') return true;
  try {
    if (name === 'hello' && !(what.build && what.engine && what.series && Array.isArray(what.recent) && Array.isArray(what.anomalies))) return false;
    const f = name === 'hello' ? what.frame : what;
    sample(f);
    return known(f.unix_ms) && typeof f.state === 'string';
  } catch {
    return false;
  }
}

/** Past values: a row every `every` ms, the last `size` of them. */
export class Past {
  constructor(every, size, names = Object.keys(COLUMNS)) {
    Object.assign(this, { every, size, names });
    this.clear();
  }

  clear() {
    this.t = [];
    this.columns = Object.fromEntries(this.names.map(name => [name, []]));
    this.answered = -Infinity;
  }

  /** The same rows, for whoever wants to keep them: here there will be others. */
  copy() {
    return Object.assign(new Past(this.every, this.size, this.names), this.between(-Infinity, Infinity), { answered: this.answered });
  }

  /** Whether the server has a row by the time `t` that its last answer did not have. */
  lags(t) {
    return t - this.answered >= this.every;
  }

  /** An answer of /v1/telemetry/history. It takes the place of all that is not newer. */
  fill({ res_s, end_unix_ms, columns }) {
    this.answered = end_unix_ms;
    const newer = this.t.filter(t => t > end_unix_ms + this.every / 2).length;
    const kept = list => (newer ? list.slice(-newer) : []);
    const n = Math.max(0, ...this.names.map(name => columns[name]?.length ?? 0));
    this.t = [...Array.from({ length: n }, (_, i) => end_unix_ms - (n - 1 - i) * res_s * 1_000), ...kept(this.t)];
    for (const name of this.names) this.columns[name] = [...(columns[name] ?? new Array(n).fill(null)), ...kept(this.columns[name])];
    this.trim();
  }

  /** One more row, unless there is one for this step already; says whether it was taken. */
  add(t, row) {
    const last = this.t[this.t.length - 1];
    // A clock that was set back makes everything before it useless.
    if (t < last - 60_000) this.clear();
    else if (Math.floor(t / this.every) <= Math.floor(last / this.every)) return false;
    // What was in between is not known: a gap, not a line across it.
    else if (t - last > 3 * this.every) this.push(last + this.every, {});
    this.push(t, row);
    this.trim();
    return true;
  }

  push(t, row) {
    this.t.push(t);
    for (const name of this.names) this.columns[name].push(row[name] ?? null);
  }

  trim() {
    const over = this.t.length - this.size;
    if (over <= 0) return;
    this.t.splice(0, over);
    for (const name of this.names) this.columns[name].splice(0, over);
  }

  /** What there is from one time to another, both included. */
  between(from, to, names = this.names) {
    const first = this.t.findIndex(t => t >= from);
    const beyond = this.t.findIndex(t => t > to);
    const cut = list => (first < 0 ? [] : list.slice(first, beyond < 0 ? undefined : beyond));
    return { t: cut(this.t), columns: Object.fromEntries(names.map(name => [name, cut(this.columns[name])])) };
  }

  /** That time as one row, as the server makes a minute out of its seconds: the mean, and of a percentile the last value,
   *  which is over a minute or more already. A mean of percentiles is none. */
  row(from, to) {
    const { columns } = this.between(from, to);
    return Object.fromEntries(this.names.map(name => [name, (/_p\d\d_us$/.test(name) ? last : mean)(columns[name])]));
  }
}

const MINUTE = 60_000;

/** The counters of /metrics that the page shows as rates. */
const COUNTED = /^sparkplug_(sse_event_gap_seconds_bucket|prefill_chunk_seconds_bucket|prefix_cache_\w+_total|ram_tier_\w+_total|ssd_prefix_cache_\w+_total|head_\w+_total|sampler_steps_total|constraint_\w+_total|telemetry_\w+_total|trace_export_\w+_total)/;

/** What the counters were in the last minute. */
export class Counters {
  constructor(over = MINUTE) {
    this.over = over;
    this.kept = [];
  }

  clear() {
    this.kept = [];
  }

  add(t, series) {
    const gap = t - this.kept[this.kept.length - 1]?.t;
    // The page was away for a while, or the clock was set back: as if it had just been opened.
    if (gap < 0 || gap > this.over / 2) this.clear();
    this.kept.push({ t, values: Object.fromEntries(Object.entries(series).filter(([key]) => COUNTED.test(key))) });
    // One that is a minute old, and all since.
    while (this.kept.length > 2 && this.kept[1].t <= t - this.over) this.kept.shift();
  }

  /** What has happened since then: by how much a counter rose, and how many times a second. Null before there are
   *  two values to compare, a second or more apart. */
  since() {
    const [a, b] = [this.kept[0], this.kept[this.kept.length - 1]];
    const seconds = a && b.t - a.t >= 1_000 ? (b.t - a.t) / 1_000 : null;
    const rise = key => (seconds && key in b.values ? Math.max(0, b.values[key] - (a.values[key] ?? 0)) : null);
    return { seconds, rise, rate: key => ratio(rise(key), seconds), keys: b ? Object.keys(b.values) : [] };
  }
}

/** What a share `q` of the last minute's values in a histogram of the server stayed below, in µs. */
export function below(q, histogram, { rise, keys }) {
  const bucket = new RegExp(`^sparkplug_${histogram}_bucket\\{le="([^"]+)"\\}$`);
  const buckets = keys.map(key => [bucket.exec(key)?.[1], key]).filter(([le]) => le);
  const seconds = bucketQuantile(q, buckets.map(([le, key]) => [le === '+Inf' ? Infinity : Number(le), rise(key) ?? 0]));
  return seconds === null ? null : seconds * 1e6;
}

/** How a request ended, in three kinds. Null for one whose end the server has missed. */
export const ending = finish => (finish ? { cancelled: 'cancelled', rejected: 'failed', failed: 'failed' }[finish] ?? 'answered' : null);

const endOf = r => r.submitted_unix_ms + r.age_ms;

/** How many finished requests there are, and refused ones among them, as in the server: a client that tries again and again
 *  does not push out all others. */
const [KEPT, REFUSED] = [256, 64];
const refused = r => r.finish === 'rejected';

/** How many requests ended in each minute of the last day, and how. */
export class Endings {
  constructor() {
    this.clear();
  }

  clear() {
    this.minutes = new Map();
    this.since = null;
  }

  /** As it is now, for whoever wants to keep that. */
  copy() {
    return Object.assign(new Endings(), { minutes: new Map(this.minutes), since: this.since });
  }

  /** The finished requests of a snapshot, some of which the page `had` before. What was before the oldest ones of a full list is
   *  not known, unless the list goes back to one that the page had. */
  begin(recent, started, had = []) {
    const before = new Set(had.map(r => r.id));
    const since = (list, most) => (list.length < most || list.some(r => before.has(r.id)) ? started : Math.min(...list.map(endOf)));
    this.since = Math.max(this.since ?? started, since(recent, KEPT), since(recent.filter(refused), REFUSED));
    recent.filter(r => !before.has(r.id)).forEach(r => this.add(r));
  }

  add(r) {
    if (!ending(r.finish)) return;
    const minute = Math.floor(endOf(r) / MINUTE);
    // A new one each time: a copy may have the last.
    const n = { answered: 0, cancelled: 0, failed: 0, ...this.minutes.get(minute) };
    n[ending(r.finish)]++;
    this.minutes.set(minute, n);
    for (const old of this.minutes.keys()) if (old < minute - 1_440) this.minutes.delete(old);
  }

  /** `n` columns of `step` minutes each, the last with the time `to`. Null where nothing is known. */
  columns(to, step, n) {
    const end = (Math.floor(to / MINUTE / step) + 1) * step;
    const t = Array.from({ length: n }, (_, i) => (end - (n - i) * step) * MINUTE);
    const sum = (from, kind) => {
      if (from + step * MINUTE <= this.since) return null;
      let all = 0;
      for (let m = from / MINUTE; m < from / MINUTE + step; m++) all += this.minutes.get(m)?.[kind] ?? 0;
      return all;
    };
    return { t, columns: Object.fromEntries(['answered', 'cancelled', 'failed'].map(kind => [kind, t.map(from => sum(from, kind))])) };
  }
}

/** Finished requests, the last to end first. The server has those that ended in the same moment in the order they came in. */
export const byEnd = list => list.slice().sort((a, b) => endOf(b) - endOf(a));

/** Puts a request among the finished ones, once. */
export function withFinished(list, r) {
  let n = 0;
  return byEnd([r, ...list.filter(other => other.id !== r.id)]).filter(r => !refused(r) || ++n <= REFUSED).slice(0, KEPT);
}

/** Where the time of a request went, in ms; the parts add up to its age. A prompt is read in passes, and between them the
 *  engine works for others: that counts as reading here, and `prefill_ms` is the time of the passes alone. */
export function phases(r) {
  const before = r.queue_ms + r.restore_ms;
  return { queue: r.queue_ms, restore: r.restore_ms, read: Math.max(r.prefill_ms, (r.ttft_ms ?? r.age_ms) - before), decode: r.decode_ms };
}

/** The finished requests and those in the server, each once: one that has just ended is still in the newest frame. */
export const everyRequest = (finished, open) => [...finished, ...open.filter(r => !finished.some(f => f.id === r.id))];

/** Anomalies as they are shown: open ones first, then the last 64 that ended, each with the newest first. */
export function inOrder(list) {
  const newest = (key, of) => of.sort((x, y) => y[key] - x[key]);
  return [...newest('since_unix_ms', list.filter(a => a.ended_unix_ms === null)), ...newest('ended_unix_ms', list.filter(a => a.ended_unix_ms !== null)).slice(0, 64)];
}

/** Puts an anomaly in its place. The same one comes again when it ends. */
export function withAnomaly(list, a) {
  const same = b => b.kind === a.kind && b.since_unix_ms === a.since_unix_ms && b.request === a.request;
  return inOrder([a, ...list.filter(b => !same(b))]);
}

/** The pool of KV memory that all slots share (`--kv-pool`), in bytes but for its counts. Null where each slot has memory
 *  of its own. */
export function sharedPool(engine, series) {
  const at = key => series[`sparkplug_kv_pool_${key}`] ?? 0;
  const pages = key => at(`pages${key}`) * 256 * engine.kv_bytes_per_token;
  if (!at('pages')) return null;
  return {
    total: pages(''), used: pages('_used'), shared: pages('_shared'), idle: pages('_idle'),
    evicted: at('evictions_total'), waits: at('waits_total'), ended: at('ended_total'),
  };
}

/** What one more slot costs, and how many would fit if a twentieth of the memory stays free. One that shares a `pool` has
 *  only its state. */
export function roomForSlots(engine, m, pool = null) {
  const cost = (pool ? 0 : engine.kv_bytes_per_slot) + engine.ring_bytes_per_slot;
  const [total, free] = m.vram ? [m.vram.total_bytes, m.vram.free_bytes] : [m.total_bytes, m.available_bytes];
  return { cost, more: cost > 0 ? Math.max(0, Math.floor((free - total / 20) / cost)) : null };
}

/** The server sets all it needs aside when it starts, so what is short later went to one of four others. This is the
 *  largest of them: [who, bytes]. Null if none is known to have anything. */
export function tookMost(m) {
  const [host, graphs] = ['host_anon', 'step_graphs'].map(id => m.rows.find(r => r.id === id)?.used_bytes);
  const all = [['other programs, CUDA and the driver', m.unexplained_bytes], ['the work of this process on the host', host], ['captured step graphs', graphs], ['files that still have to be written to the disk', m.dirty_bytes]];
  return all.filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1])[0] ?? null;
}

/** What the prefix cache gives back, and which place does it. `n` says what a counter counted. The first counter has the
 *  tokens of all places; the RAM tier and the SSD each count what they add to the places before them, so the slots gave
 *  the rest. Null for a place that this server does not have. */
export function restoredBy(n) {
  const at = key => n(`sparkplug_${key}`) ?? null;
  const [all, ram, ssd] = ['prefix_cache', 'ram_tier', 'ssd_prefix_cache'].map(place => at(`${place}_restored_tokens_total`));
  return { all, ram, ssd, slots: all === null ? null : Math.max(0, all - (ram ?? 0) - (ssd ?? 0)), computed: at('prefix_cache_recomputed_tokens_total') };
}

/** The work of the LM head and the sampler out of their counters; `n` says what a counter counted. */
export function headFigures(n) {
  const sum = (...keys) => keys.reduce((all, key) => (known(n(key)) ? (all ?? 0) + n(key) : all), null);
  const screen = sum('sparkplug_head_steps_total{mode="screen"}');
  const again = sum('sparkplug_head_screen_fallback_total{reason="overflow"}', 'sparkplug_head_screen_fallback_total{reason="audit"}');
  const host = sum('sparkplug_sampler_steps_total{site="host"}');
  return {
    redone: ratio(again, screen + again),
    candidates: ratio(sum('sparkplug_head_rescore_candidates_total'), screen),
    host: ratio(host, sum('sparkplug_sampler_steps_total{site="graph"}') + host),
    audits: sum('sparkplug_head_audits_total'),
    wrong: sum('sparkplug_head_audit_disagreements_total'),
  };
}

/** The parts of a finding as those of a bar. `whole` is the time that they share, in ms. */
export const partsOf = (finding, whole, names = LIMITS) => finding.parts.map(({ id, share }) => {
  const [name, color] = names[id] ?? [id, 'c-grey'];
  return { name, color, value: share, text: ms(share * whole) };
});

/** Whose wait for the first token the server speaks of. */
export function whose({ requests, waiting, refused }) {
  const all = requests ? `Over ${many(requests, 'request')} in the last 5 min${waiting ? `, ${fixed(waiting)} of them still in the queue` : ''}.` : '';
  const more = refused ? `${requests ? `${fixed(refused)} more` : many(refused, 'request')} ${refused === 1 ? 'was' : 'were'} refused.` : '';
  return [all, more].filter(Boolean).join(' ');
}

/** How many of the first, second, … drafts were right: [{source, position, drafted, share}]. */
export function draftsByPosition(series) {
  const all = new Map();
  for (const [key, v] of Object.entries(series)) {
    const [, accepted, labels] = /^sparkplug_draft_tokens(_accepted)?_total\{(.*)\}$/.exec(key) ?? [];
    if (labels === undefined) continue;
    const label = name => new RegExp(`(?:^|,)${name}="([^"]*)"`).exec(labels)?.[1] ?? '';
    const [source, position] = [label('source'), label('position')];
    const id = `${source} ${position}`;
    const n = all.get(id) ?? { source, position: Number(position), drafted: 0, right: 0 };
    n[accepted ? 'right' : 'drafted'] += v;
    all.set(id, n);
  }
  return [...all.values()].filter(n => n.drafted > 0).map(({ right, ...n }) => ({ ...n, share: right / n.drafted }))
    .sort((a, b) => a.source.localeCompare(b.source) || a.position - b.position);
}

// ---------------------------------------------------------------------------------------------------- In words

const STATES = {
  starting: ['wait', 'Starting', ''],
  ready: ['good', 'Ready', 'good'],
  busy: ['good', 'Busy', 'good'],
  draining: ['wait', 'Stopping', 'warning'],
  stopped: ['stop', 'Stopped', 'serious'],
  failed: ['critical', 'Failed', 'critical'],
};
const LEVELS = { critical: 'Critical', serious: 'Serious', warning: 'Warning', info: 'Note' };
const PHASES = [['queue', 'Waiting', 'c-grey'], ['restore', 'Restoring', 'c-aqua'], ['read', 'Reading', 'c-orange'], ['decode', 'Writing', 'c-blue']];
/** What can hold the server back: the parts of its findings (src/bottlenecks.rs). What a request does has its colour above. */
const LIMITS = {
  idle: ['No request', 'c-free'], host: ['Between programs', 'c-grey'], prompts: ['Reading prompts', 'c-orange'],
  memory: ['Steps, reading memory', 'c-blue'], compute: ['Steps, computing', 'c-p50'], steps: ['Steps', 'c-blue'],
  queue: ['In the queue', 'c-grey'], restore: ['Restoring', 'c-aqua'], prompt: ['Reading the prompt', 'c-orange'], others: ['First step, turns of others', 'c-violet'],
};
/** What the engine did while a stream stood still (`sparkplug_stream_pauses_total`). */
const CAUSES = {
  prompt: ['Prompts of others', 'c-orange'], slot: ['Giving out a slot', 'c-slots'], restore_ram: ['Restoring from RAM', 'c-ram'], restore_ssd: ['Restoring from the SSD', 'c-ssd'],
  graph: ['Capturing a graph', 'c-violet'], slow_step: ['A slow step', 'c-red'], other_steps: ['Steps of others', 'c-blue'], client: ['The client did not read', 'c-aqua'], unknown: ['Not known', 'c-grey'],
};
/** Why tokens of a prompt were read and not restored (`sparkplug_prefix_cache_read_tokens_total`). */
const LOSSES = {
  no_checkpoint: 'cached, after the last point to resume from', evicted_slot: 'evicted from a slot', evicted_ram: 'evicted from RAM', evicted_ssd: 'evicted from the SSD',
  differs: 'not what the cached text goes on with', unknown: 'may have been cached once', never_seen: 'new text',
};
const WORK = { queued: 'waiting', restoring: 'restoring', prefilling: 'reading', decoding: 'writing', finalizing: 'finishing', done: 'done' };
const ENDED = { stop: 'answered', tool_calls: 'answered', length: 'length limit', cancelled: 'cancelled', rejected: 'refused', failed: 'failed' };
const CACHE = { miss: 'a new prompt', repeat: 'a prompt seen before', continuation: 'the next turn of a conversation' };
const FLAGS = {
  stream: 'streamed', constrained: 'fixed form', logprobs: 'with probabilities', ignore_eos: 'runs to its limit', stalled: 'reader is slow', repeats: 'repeats itself',
};
const SOURCES = { none: 'no drafts', mtp: 'draft model', lookup: 'text seen before', prediction: 'predicted answer', forced: 'fixed form' };
const ROWS = {
  weights: 'Weights', kv: 'Conversations (KV)', rings: 'Recurrent state', checkpoints: 'Checkpoints of prompts', pass_records: 'Records of a prompt pass',
  scratch: 'Working space', control: 'Control blocks', staging: 'Read-back buffer', shim: 'CUDA helper', host_anon: 'Host memory of this process', step_graphs: 'Captured step graphs, in host memory',
  artifact_cache: 'Weights file, in the page cache', ngram_table: 'N-gram table, in the page cache', prefix_ram: 'Prefix cache in RAM',
  image_encoder: 'Image encoder', picture_rows: 'Kept rows of pictures, in host memory', picture_requests: 'Pictures of requests, in host memory',
};
const COMPONENTS = {
  experts: 'Routed experts', drafter_experts: 'Experts of the drafter', embedding: 'Embedding', gdp: 'GDP mixers', lm_head: 'LM head', shared_experts: 'Shared experts',
  head_screen: 'Screen of the LM head', dsa: 'DSA mixers', dense_mlp: 'Dense MLP blocks', drafter: 'Drafter without its experts', drafter_dflash: 'DFlash drafter', latent: 'Latent projections',
  routers: 'Routers', norms: 'Residuals and norms', residual: 'Residual mixes', attention: 'Attention', ngram: 'N-gram layer', ngram_table: 'N-gram table', image_encoder: 'Image encoder',
};
/** Bits that a format takes for one weight (docs/WEIGHT_FORMAT.md, section 6). */
const FORMATS = {
  W25Q2: 2.25, MXFP4: 4.25, MXFP4_S2: 4.33, INT4G32_T16: 4.625, PACKED_INT4G256: 4.125, MXFP8_T16: 8.25, FP8B128: 8.01, NVFP4: 4.5, RAW_E4M3: 8, RAW_BF16: 16, RAW_F32: 32, Q2G64_CODES: 2, Q2G64_PARAMS: 0.5,
};
const THROTTLES = {
  sw_power_cap: 'power limit', hw_slowdown: 'slowed by the hardware', sw_thermal: 'too warm', hw_thermal: 'too hot', power_brake: 'power brake',
  low_clock: 'clock is low while busy',
};
const PARTS = [
  ['weights', 'Weights', 'c-blue'], ['state', 'State of conversations', 'c-orange'], ['scratch', 'Working space', 'c-aqua'],
  ['other', 'Other host memory', 'c-violet'], ['page_cache', 'Page cache', 'c-grey'], ['free', 'Free', 'c-free'],
];
const SOURCE_OF_PROMPTS = [['slots', 'From the slots', 'c-slots'], ['ram', 'From RAM', 'c-ram'], ['ssd', 'From the SSD', 'c-ssd'], ['computed', 'Computed', 'c-orange']];
/** An id that has no name here is shown as it is. */
const named = (names, id) => names[id] ?? String(id).replaceAll('_', ' ');
/** The same at the beginning of a line. */
const titled = (names, id) => named(names, id).replace(/^./, c => c.toUpperCase());
/** The time that the rates out of the counters are over: a minute, or since the page was opened. */
const lastMinute = d => (d.counted.seconds === null || d.counted.seconds > 55 ? 'the last minute' : `the last ${duration(d.counted.seconds)}`);
const many = (n, one, more = `${one}s`) => `${fixed(n)} ${n === 1 ? one : more}`;
/** Whether the server records what it does. One with `--no-telemetry` does not, and some of its numbers are 0 because nobody counts. */
const records = d => d.snap.series.sparkplug_telemetry_enabled !== 0;
/** What stands where there is nothing: `text`, if the server can know that. */
export const absent = (d, text, unknown = 'Not recorded.') => (records(d) ? text : unknown);

// ---------------------------------------------------------------------------------------------------- The page

const $ = id => document.getElementById(id);
const put = (id, ...specs) => patch($(id), specs);
const icon = (name, level = '') => ['svg', { class: `icon ${level}`, width: 16, height: 16, 'aria-hidden': 'true' }, ['use', { href: `#i-${name}` }]];
const GIB = 2 ** 30;
const MIB = 2 ** 20;
/** The memory of a machine, by the number its owner knows. */
const whole = v => `${fixed(v / GIB, 1)} GiB`;
const perSecond = v => (known(v) ? `${rate(v)} tok/s` : UNKNOWN);

/** All that the page knows. What the views read is replaced, not changed, but for those that grow: the pasts and the endings. */
const now = {
  snap: null, frame: null, series: {}, finished: [], anomalies: [], counted: new Counters().since(),
  seconds: new Past(1_000, 600), minutes: new Past(MINUTE, 1_440), slowest: new Past(2_000, 1_800, ['stream_p99_us', 'engine_p99_us']),
  endings: new Endings(),
};
/** The same as it is at this moment, for as long as the page is paused. */
const copyOfNow = () => ({ ...now, seconds: now.seconds.copy(), minutes: now.minutes.copy(), slowest: now.slowest.copy(), endings: now.endings.copy() });
const counters = new Counters();
const choice = { range: '10', weights: 'component', counts: 'share', phase: 'decode', window: '60s', ending: 'all', theme: 'auto' };
const charts = {};
let link = null;
let paused = null;
/** The view and, for a request's own card, its id. */
let place = { view: 'overview', request: null };
/** Rises when the charts have something new to show. */
let turn = 0;
let drawn = '';
let queued = false;
let stood = { state: 'closed', more: {}, at: 0, heard: 0 };
let experts = { off: false, data: null };
let findings = { off: false, data: null };
let detail = { id: null, data: null, missing: null };

/** A chart of the page, made when it is shown for the first time. */
function chart(id, Kind, options) {
  const c = (charts[id] ??= new Kind($(id), options));
  c.o.nothing = absent(now, options.nothing);
  return c;
}

function soon() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    const d = paused ?? now;
    if (!d.snap) return;
    header(d);
    const key = [turn, place.view, place.request, paused ? 'paused' : '', ...Object.values(choice)].join();
    const fresh = key !== drawn;
    drawn = key;
    VIEWS[place.view](d, fresh);
  });
}

/** The past values of the time that is chosen: by the second for ten minutes, by the minute for more. */
function past(d, names, convert = v => v) {
  const minutes = Number(choice.range);
  const to = d.frame.unix_ms;
  const from = to - minutes * MINUTE;
  const { t, columns } = (minutes > 10 ? d.minutes : d.seconds).between(from, to, names);
  if (minutes > 10 && !(to - t[t.length - 1] < 2_000)) {
    // Each point is the minute before it. So is this last one, with which the line reaches the present.
    const minute = d.seconds.row(to - MINUTE, to);
    t.push(to);
    for (const name of names) columns[name].push(minute[name]);
  }
  for (const name of names) columns[name] = columns[name].map(v => (v === null ? null : convert(v)));
  return { from, to, every: minutes > 10 ? MINUTE : 1_000, t, columns };
}

const tile = (name, [value, unit], note, { big = false, level = '', tip = null } = {}) => ['div', { class: `tile${big ? ' big' : ''}`, key: name, 'data-tip': tip, tabindex: tip && 0 },
  ['h3', null, name],
  ['p', { class: 'value' }, level && icon(level, level), ['b', null, value], value !== UNKNOWN && ['span', null, unit]],
  ['p', { class: 'note' }, note]];

/** The one large number of a view. */
const hero = ([value, unit], after = '') => ['p', { class: 'hero' }, ['b', { class: value === UNKNOWN ? 'none' : null }, value], value !== UNKNOWN && ['span', null, unit + after]];

/** Names and what they stand for: [name, value, note]. */
const facts = rows => ['dl', { class: 'facts' }, ...rows.filter(Boolean).map(([name, value, note]) => ['div', { key: name }, ['dt', null, name],
  ['dd', null, ...(Array.isArray(value) ? [value] : [String(value)]), note ? ['small', null, note] : null]])];

/** The icon, the word and the colour for the state of the engine. */
const stateOf = f => STATES[f.state] ?? ['info', f.state, ''];
const requestLink = id => ['a', { href: `#requests/${id}` }, `#${id}`];
const nothing = text => ['p', { class: 'nothing' }, text];
/** What kind of request it is. One in the mode `lossy` had a server that leaves more out than the recipe of its model does. */
const kindOf = r => [...r.flags.map(id => named(FLAGS, id)), r.mode === 'lossy' && 'approximate'].filter(Boolean).join(', ') || UNKNOWN;
/** Those that wait and are not in the list above: the frame has 64 requests at most, and not every engine tells of one that it
 *  has not begun. */
const andMore = (n, listed) => n > 0 && ['p', { class: 'note' }, listed ? `and ${many(n, 'more request')} waiting` : `${many(n, 'request')} waiting`];

/** Where the time of a request went, as a bar over `width` percent of the row. */
function phaseBar(r, width = 100) {
  const time = phases(r);
  // Less than half a percent would be wider in the bar than it was in time.
  const all = PHASES.filter(([key]) => time[key] > r.age_ms / 200);
  const label = all.map(([key, name]) => `${name} ${ms(time[key])}`).join(', ');
  const tip = (key, name) => `${name}|${ms(time[key])}|${r.state === 'done' ? 'of' : 'so far, of'} ${ms(r.age_ms)}${key === 'read' && turns(r) ? `|${ms(r.prefill_ms)}|without the turns of others` : ''}`;
  return ['div', { class: 'phases', role: 'img', 'aria-label': label || 'Nothing yet', style: { width: `${width}%` } },
    ...all.map(([key, name, color]) => ['i', { key, class: color, 'data-tip': tip(key, name), style: { 'flex-grow': String(time[key]) } }])];
}
/** Whether others had their turn while its prompt was read. */
const turns = r => phases(r).read > 1.1 * r.prefill_ms;

/** How the engine is, at the top of the page. Without a connection or its key nobody knows, and while the page tries to connect
 *  it says what it said before. */
function condition() {
  if (!now.frame || stood.state === 'connecting') return;
  const [name, word, level] = { lost: ['warning', 'No connection', 'warning'], key: [] }[stood.state] ?? stateOf(now.frame);
  put('state', word && icon(name, level), word && ['b', null, word]);
}

function header(d) {
  const { snap } = d;
  condition();
  put('model', snap.engine.model);
  put('recipe', snap.engine.recipe);
  put('about', ['span', null, `up ${duration(now.frame.uptime_s)}`], snap.build.version && ['span', null, `version ${snap.build.version}`],
    snap.build.git_sha && ['span', null, 'commit ', ['code', null, snap.build.git_sha.slice(0, 7)]]);
  put('missing', !records(d) && ['p', null, 'This server was started with ', ['code', null, '--no-telemetry'],
    '. It does not record speeds, times or requests, so those stay empty here. State, memory and sensors are shown.']);
  $('missing').hidden = records(d);
}

/** The title of the tab: how fast the server writes, or how it is. One in the background has no connection and does not know. */
function title() {
  if (!now.snap || stood.state === 'connecting') return;
  const { frame: f, snap: { engine } } = now;
  const speed = f.decode.tokens_per_s.now;
  const writes = f.load.active && speed > 0 && !OVER.includes(f.state);
  const how = { lost: 'No connection', closed: '', key: '' }[stood.state] ?? (writes ? perSecond(speed) : stateOf(f)[1]);
  const text = how ? `${how} · ${engine.model}` : engine.model;
  if (document.title !== text) document.title = text;
}

/** How the connection stands, in the line below the header. Runs every second, because it counts. */
function banner() {
  condition();
  title();
  const { state, more, at, heard } = stood;
  const t = performance.now();
  const age = heard ? duration((t - heard) / 1_000) : null;
  const left = Math.max(0, Math.ceil((more.wait - (t - at)) / 1_000));
  const old = age ? ` What you see is ${age} old.` : '';
  const failed = state === 'gone' && now.frame?.state === 'failed';
  const lost = more.garbled
    ? 'What the server sends is nothing that this page can read. Reload the page if that goes on.'
    : `No connection to the server.${more.why ? ` It says: ${more.why}` : ''}`;
  const [name, level, text] = {
    connecting: ['wait', '', `Connecting to the server …${old}`],
    lost: ['warning', 'warning', `${lost}${old} Next try in ${left} s.`],
    gone: failed
      ? ['critical', 'critical', 'The engine has failed and answers no request until the server is started again. This page comes back with it.']
      : ['stop', 'serious', `The server ${now.frame?.state === 'draining' ? 'is stopping' : 'has stopped'}. This page comes back with it.${old}`],
    full: ['info', '', 'As many pages are watching as this server allows. This one gets new values about every 5 s.'],
  }[state] ?? [];
  // A first connection that is there at once needs no word.
  const hide = !text || (state === 'connecting' && t - at < 500);
  $('banner').hidden = hide;
  if (!hide) put('banner', icon(name, level), ['span', null, text]);
  $('key').hidden = state !== 'key';
  $('main').hidden = !now.snap || state === 'key';
  $('main').classList.toggle('stale', Boolean(now.snap) && ['lost', 'gone', 'connecting'].includes(state) && !failed);
  const button = $('pause');
  button.setAttribute('aria-pressed', String(Boolean(paused)));
  patch(button, [paused ? 'Resume' : 'Pause']);
  put('paused', paused && `Paused at ${clock(paused.frame.unix_ms)}. New values are still collected.`);
}

// ------------------------------------------------------------------------------------------------------- Views

function overview(d, fresh) {
  const { frame: f, snap } = d;
  const { decode, prefill, latency, load, memory: m } = f;
  const [first, between] = [latency.ttft_us.all, latency.itl_us];
  const reads = known(prefill.tokens_per_s.now);
  const speed = reads ? prefill.tokens_per_s.now : prefill.tokens_per_s.ewma10;
  const low = m.available_bytes < m.total_bytes / 50 ? 'critical' : m.available_bytes < m.total_bytes / 20 ? 'warning' : '';
  const pass = [0.5, 0.95].map(q => below(q, 'prefill_chunk_seconds', d.counted));
  const { mean60 } = decode.tokens_per_s;
  const note = text => absent(d, text, 'not recorded');
  put('o-tiles',
    tile('Decode', [rate(decode.tokens_per_s.now), 'tok/s'], note(`written for all requests together${known(mean60) ? `; ${rate(mean60)} over the last minute` : ''}`), { big: true }),
    tile('Prefill', [rate(speed), 'tok/s'], note(reads ? `while it reads prompts, ${percent(prefill.busy_ratio)} of the time` : known(speed) ? 'when it last read a prompt' : 'no prompt has been read yet'),
      { tip: known(pass[0]) ? `One pass over a prompt|${us(pass[0])}|half took less|${us(pass[1])}|95 of 100 took less` : null }),
    tile('First token, p95', msParts(first && first.p95 / 1_000), note(first ? '95 of 100 requests waited less' : 'no request in the last 5 min')),
    tile('Between tokens, p99', msParts(between && between.p99 / 1_000), note(between ? '99 of 100 pauses were shorter' : 'nothing written in the last minute')),
    tile('Streams', [fixed(load.active), `of ${load.max_concurrency}`], load.queued ? `${fixed(load.queued)} waiting` : 'nobody waits'),
    tile('Free memory', bytesParts(m.available_bytes), `of ${whole(m.total_bytes)}`, { level: low }));
  attention(d);
  limits(d);
  streams(d);
  if (!fresh) return;
  for (const [id, name, color] of [['o-decode', 'decode_tokens_per_s', 'c-blue'], ['o-prefill', 'prefill_tokens_per_s', 'c-orange']]) {
    chart(id, LineChart, { series: [{ key: name, name: 'Tokens per second', color }], format: perSecond, height: 140 }).update(past(d, [name]));
  }
}

function attention(d) {
  const at = d.frame.unix_ms;
  const open = d.anomalies.filter(a => a.ended_unix_ms === null);
  const over = d.anomalies.filter(a => a.ended_unix_ms !== null && at - a.ended_unix_ms < 1_440 * MINUTE).slice(0, 3);
  const order = Object.keys(LEVELS);
  open.sort((a, b) => order.indexOf(a.severity) - order.indexOf(b.severity));
  const line = (key, severity, text, ...more) => ['li', { key }, icon(severity, severity), ['p', null, ['b', null, LEVELS[severity]], ` ${text} `, more.length > 0 && ['small', null, ...more]]];
  const lines = open.map(a => line(`${a.kind} ${a.since_unix_ms} ${a.request}`, a.severity, a.text,
    `For ${duration((at - a.since_unix_ms) / 1_000)}`, ...(a.request === null ? [] : [', request ', requestLink(a.request)])));
  // The server does not warn of a queue. A few that wait are nothing special; more than there are slots will wait for long.
  const { load, requests } = d.frame;
  if (load.queued > load.slots) {
    const ages = requests.filter(r => r.slot === null).map(r => r.age_ms);
    lines.push(line('queue', 'info', `${many(load.queued, 'request')} wait for a free slot${sharedPool(d.snap.engine, d.series) ? ', or for room in the KV pool' : ''}.`, ...(ages.length ? [`The first of them for ${ms(Math.max(...ages))}`] : [])));
  }
  put('o-attention', lines.length ? ['ul', { class: 'attention' }, ...lines] : ['p', { class: 'well' }, icon('good', 'good'), absent(d, 'Nothing is wrong.', 'Nothing is wrong, as far as this server can tell.')],
  ...(over.length ? [['h4', null, 'Over by now'], ['ul', { class: 'past' }, ...over.map(a => ['li', { key: `${a.kind} ${a.since_unix_ms} ${a.request}` },
    ['span', null, when(a.since_unix_ms, at, false)], ['span', null, a.text]])]] : []));
}

/** What holds the server back, as it has worked it out itself. */
function limits(d) {
  const { off, data } = findings;
  $('o-limits').hidden = off;
  if (off) return;
  if (!data || !records(d)) {
    put('o-throughput', nothing(absent(d, 'Asking the server …')));
    put('o-first');
    return put('o-pauses');
  }
  const finding = (id, title, f, whole, note, names) => {
    const parts = partsOf(f, whole, names);
    put(id, ['h4', null, title], f.limit === null ? nothing(f.text) : ['p', null, f.text],
      ...(parts.length ? [segments(parts, $(id).clientWidth),
        ['ul', { class: 'legend' }, ...parts.map(p => ['li', { key: p.name }, ['i', { class: `key ${p.color}` }], `${p.name} `, ['b', null, percent(p.value)]])]] : []),
      f.advice && ['p', null, f.advice], note && ['p', { class: 'note' }, note]);
  };
  const { throughput, first_token: first, pauses } = data;
  finding('o-throughput', 'The time of the engine', throughput, throughput.window_s * 1_000);
  finding('o-first', 'The wait for the first token', first, first.mean_ms, whose(first));
  // A server of an earlier version does not say.
  $('o-pauses').hidden = !pauses;
  if (pauses) finding('o-pauses', 'Where streams stood still', pauses, pauses.lost_ms, 'Over the last 60 s: gaps of 0.1 s or more between two tokens of a stream.', CAUSES);
}

/** One row for each slot, the bars side by side in time, and then who waits. */
function streams(d) {
  const f = d.frame;
  if (!records(d)) return put('o-streams', nothing(absent(d)));
  const at = new Map(f.requests.filter(r => r.slot !== null).map(r => [r.slot, r]));
  const slots = Array.from({ length: f.load.slots }, (_, slot) => ({ slot, r: at.get(slot), held: f.memory.slots[slot]?.kv_bytes ?? 0 }));
  const waiting = f.requests.filter(r => r.slot === null);
  const listed = waiting.slice(0, 8);
  // Of many slots, those that are of no use to anybody are one line.
  const shown = slots.length > 8 ? slots.filter(s => s.r || s.held) : slots;
  const oldest = Math.max(1_000, ...f.requests.map(r => r.age_ms));
  const span = [2_000, 5_000, 10_000, 30_000].find(s => s >= oldest) ?? MINUTE;
  const row = (key, slot, r, rest) => ['li', { key, class: r ? '' : 'idle' }, ['span', { class: 'slot' }, slot],
    ...(r ? [
      ['span', { class: 'who' }, requestLink(r.id), ` ${WORK[r.state] ?? r.state}`],
      ['span', { class: 'when' }, phaseBar(r, (100 * r.age_ms) / span)],
      ['span', { class: 'much' }, `${fixed(r.prompt_tokens)} in`, ` · ${fixed(r.output_tokens)} out`],
      ['span', { class: 'fast' }, perSecond(r.tokens_per_s)],
    ] : [['span', { class: 'rest' }, rest]])];
  put('o-streams',
    ['div', { class: 'scale', 'aria-hidden': 'true' }, ['span', null, `${duration(span / 1_000)} ago`], ['span', null, 'now']],
    ['ol', { class: 'streams' },
      ...shown.map(({ slot, r, held }) => row(`slot ${slot}`, `Slot ${slot}`, r, held ? `keeps ${bytes(held)} of a conversation for its next turn` : 'free')),
      ...listed.map(r => row(`request ${r.id}`, 'Queue', r))],
    andMore(Math.max(waiting.length, f.load.queued) - listed.length, listed.length),
    slots.length > shown.length && ['p', { class: 'note' }, `${many(slots.length - shown.length, 'more slot')} ${slots.length - shown.length === 1 ? 'is' : 'are'} free`]);
}

function memory(d, fresh) {
  const { frame: { memory: m }, snap: { engine } } = d;
  const share = m.available_bytes / m.total_bytes;
  const level = share < 0.02 ? 'critical' : share < 0.05 ? 'warning' : '';
  const most = level && tookMost(m);
  put('m-free',
    hero(bytesParts(m.available_bytes), ' free'),
    ['p', null, `${percent(share)} of ${whole(m.total_bytes)}`, ...(level ? [' ', icon(level, level), ['b', null, level === 'critical' ? ' Almost nothing is left' : ' That is little']] : [])],
    most && ['p', null, `Since the server started, most went to ${most[0]}: ${bytes(most[1])}.`],
    ['p', { class: 'note' }, `With swap, ${bytes(m.available_bytes + m.swap_free_bytes)} could be had.`,
      !known(m.pressure_avg10) ? '' : m.pressure_avg10 ? ` Programs waited for memory ${percent(m.pressure_avg10 / 100)} of the last 10 s.` : ' No program had to wait for memory in the last 10 s.']);
  const width = $('m-where').clientWidth;
  put('m-where', ...memoryBars(m).flatMap(({ title, total, parts }) => {
    const all = PARTS.filter(([id]) => parts.some(([part]) => part === id)).map(([id, name, color]) => ({
      name: id === 'other' && title === 'GPU' ? 'Other GPU memory' : name, color, value: parts.find(([part]) => part === id)[1],
    }));
    return [
      title && ['h4', null, title],
      segments(all.map(p => ({ ...p, text: bytes(p.value) })), width),
      ['ul', { class: 'legend parts' }, ...all.map(p => ['li', { key: p.name }, ['i', { class: `key ${p.color}` }], ['span', null, p.name], ['b', null, bytes(p.value)], ['small', null, percent(p.value / total)]])],
    ];
  }), ['p', { class: 'note' }, 'The page cache holds files that were read before. A program that needs the memory gets it.']);
  const rows = m.rows.filter(r => r.place !== 'ssd').map(r => ({ name: titled(ROWS, r.id), value: r.used_bytes, of: r.reserved_bytes }));
  rows.sort((a, b) => Math.max(b.of, b.value) - Math.max(a.of, a.value));
  const [graphs, held] = ['sparkplug_step_graphs', 'sparkplug_step_graph_host_bytes'].map(key => d.series[key] ?? 0);
  const use = (value, of) => (!of ? `${value} used` : value === UNKNOWN ? `up to ${of}` : value === of ? `${of}, all used` : `${value} of ${of}`);
  put('m-rows', ['div', { class: 'bars' }, ...bars(rows.map(r => ({ ...r, text: use(bytes(r.value), r.of && bytes(r.of)) })))], known(m.unexplained_bytes) && ['p', { class: 'note' }, m.unexplained_bytes >= 0
    ? `Another ${bytes(m.unexplained_bytes)} went since the start: to CUDA, its graphs and the driver, and to whatever other programs took.`
    : `Other programs have given back ${bytes(-m.unexplained_bytes)} since the start.`],
  graphs > 0 && held > 0 && ['p', { class: 'note' }, `${many(graphs, 'step graph')} ${graphs === 1 ? 'takes' : 'take'} about ${bytes(held)}, by what the process grew while capturing. There is at most one for each shape of a step that ran, and all are kept until the end.`]);
  const pool = sharedPool(engine, d.series);
  const room = roomForSlots(engine, m, pool);
  const slot = (s, i) => {
    const share = ratio(s.kv_bytes, engine.kv_bytes_per_slot);
    // A conversation that reaches the end of its slot ends there.
    const level = share >= 0.9 ? 'warning' : '';
    return ['li', { key: i }, ['span', null, `Slot ${i}`], meter(share, { level, label: `Slot ${i}` }), ['span', { class: 'n' }, bytes(s.kv_bytes)],
      ['small', null, level && icon(level, level), level && ' nearly full, ', ...(s.active ? s.request === null ? ['in use'] : ['request ', requestLink(s.request)] : [s.kv_bytes ? 'kept for its next turn' : 'free'])]];
  };
  put('m-slots', ...(pool ? [
    ['p', null, `The slots share one pool of ${bytes(pool.total)}: ${bytes(pool.used)} of it are in use. Of these, several conversations have ${bytes(pool.shared)} in common, and ${bytes(pool.idle)} are kept for next turns.`],
    ['p', { class: 'note' }, `Since the start, ${many(pool.evicted, 'conversation')} ${pool.evicted === 1 ? 'was' : 'were'} given up for the room, ${many(pool.waits, 'request')} waited for it, and ${many(pool.ended, 'answer')} ended because there was none left.`],
  ] : []), records(d) ? ['ol', { class: 'slots' }, ...m.slots.map(slot)] : nothing(absent(d)),
  ['p', { class: 'note' }, `Each ${pool ? 'can have up to' : 'has room for'} ${bytes(engine.kv_bytes_per_slot)}, which is ${fixed(engine.max_context)} tokens. One more slot costs ${bytes(room.cost)}; ${
    room.more ? `${fixed(room.more)} more would fit and leave 5 % of the memory free` : 'there is no room for one that leaves 5 % of the memory free'}.`]);
  tiers(d);
  pictures(d);
  const trend = m.host_trend_bytes_per_h;
  put('m-trend', !known(trend) ? 'Its trend is known after half an hour.' : Math.abs(trend) < MIB ? 'It stays the same.' : `It ${trend > 0 ? 'grows' : 'shrinks'} by ${bytes(Math.abs(trend))} an hour.`);
  if (!fresh) return;
  const amount = { format: v => bytes(v), axis: BYTE_AXIS, height: 150 };
  chart('m-available', LineChart, { ...amount, series: [{ key: 'available_bytes', name: 'Available', color: 'c-blue' }] })
    .update({ ...past(d, ['available_bytes']), limits: [{ name: 'Low below', value: m.total_bytes / 20 }], max: m.total_bytes });
  chart('m-host', LineChart, { ...amount, series: [{ key: 'host_anon_bytes', name: 'Host memory', color: 'c-blue' }] }).update(past(d, ['host_anon_bytes']));
}

/** What the prefix cache holds and gives back, in each place it has. */
function tiers(d) {
  const at = key => d.series[`sparkplug_${key}`] ?? null;
  /** The same for what the engine records. */
  const recorded = key => absent(d, at(key), null);
  const [ram, ssd] = [at('ram_tier_budget_bytes') !== null, at('ssd_prefix_cache_budget_bytes') !== null];
  // Where the server does not count them itself, the engine has the two sums.
  const { restored_total, computed_total } = d.frame.prefill;
  const sums = { sparkplug_prefix_cache_restored_tokens_total: restored_total, sparkplug_prefix_cache_recomputed_tokens_total: computed_total };
  const [ever, lately] = [restoredBy(key => d.series[key] ?? sums[key] ?? null), restoredBy(d.counted.rate)];
  const count = v => ({ n: fixed(v) });
  const row = (name, holds, most, hits, misses, evicted, restored) => [name, { n: bytes(holds) }, { n: bytes(most) }, count(hits), count(misses), count(evicted), { n: rate(restored) }];
  const found = ['repeat', 'continuation'].map(result => recorded(`prefix_cache_lookups_total{result="${result}"}`));
  const [hits, misses] = [found.every(n => n === null) ? null : found[0] + found[1], recorded('prefix_cache_lookups_total{result="miss"}')];
  // One request may be helped by several places, so what the slots did alone is only known if there is no other.
  const alone = !ram && !ssd;
  const rows = [
    row('In the slots', recorded('state_bytes{kind="checkpoints"}'), d.snap.engine.checkpoint_bytes, alone ? hits : null, alone ? misses : null, null, lately.slots),
    ram && row('In RAM', at('ram_tier_used_bytes'), at('ram_tier_budget_bytes'), at('ram_tier_restores_total'), null, at('ram_tier_evicted_total'), lately.ram),
    ssd && row('On the SSD', at('ssd_prefix_cache_live_bytes'), at('ssd_prefix_cache_budget_bytes'), at('ssd_prefix_cache_restores_total'),
      known(at('ssd_prefix_cache_lookups_total')) ? at('ssd_prefix_cache_lookups_total') - at('ssd_prefix_cache_lookup_hits_total') : null, at('ssd_prefix_cache_evicted_checkpoints_total'), lately.ssd),
    !alone && hits !== null && ['Together', '', '', count(hits), count(misses), '', { n: rate(lately.all) }],
  ].filter(Boolean);
  const parts = SOURCE_OF_PROMPTS.map(([id, name, color]) => ({ name, color, value: ever[id] })).filter(p => p.value !== null);
  const sum = parts.reduce((n, p) => n + p.value, 0);
  const read = Object.entries(LOSSES).map(([id, name]) => [name, ...['read_tokens', 'losses'].map(what => at(`prefix_cache_${what}_total{reason="${id}"}`))]).filter(([, tokens]) => tokens > 0);
  const reads = read.reduce((n, [, tokens]) => n + tokens, 0);
  put('m-cache',
    ['h4', null, 'Where all prompt tokens came from'],
    ...(sum ? [segments(parts.map(p => ({ ...p, text: many(p.value, 'token') })), $('m-cache').clientWidth),
      ['ul', { class: 'legend' }, ...parts.map(p => ['li', { key: p.name }, ['i', { class: `key ${p.color}` }], `${p.name} `, ['b', null, percent(p.value / sum)]])]] : [nothing('No prompt has been read yet.')]),
    ['div', { class: 'scroll inner' }, table(['Where', 'Holds', 'May hold', 'Hits', 'Misses', 'Evicted', 'Restored, tok/s'], rows)],
    ...(reads ? [['h4', null, 'Why the others were read'], ['div', { class: 'scroll inner' }, table(['Tokens that were', 'Tokens', 'Share', 'Requests, mostly for this'],
      read.map(([name, tokens, requests]) => [name, { n: fixed(tokens) }, { n: percent(tokens / reads) }, { n: known(requests) ? fixed(requests) : '' }]))]] : []),
    ['p', { class: 'note' }, `“Restored” is over ${lastMinute(d)}, all else since the start.`, !ram || !ssd ? ` The cache ${!ram && !ssd ? 'in RAM and the one on the SSD are' : ram ? 'on the SSD is' : 'in RAM is'} not switched on.` : '']);
}

/** What a server with `--vision` holds of pictures and may hold, and what it was started with. No other has such a card. */
function pictures(d) {
  const at = key => d.series[`sparkplug_${key}`] ?? null;
  const pixels = at('picture_max_pixels');
  $('m-pictures-card').hidden = pixels === null;
  if (pixels === null) return;
  const encoder = d.frame.memory.rows.find(r => r.id === 'image_encoder')?.reserved_bytes;
  const [read, hits, misses] = ['pictures_encoded_total', 'picture_cache_hits_total', 'picture_cache_misses_total'].map(at);
  const row = (name, holds, most, flag) => [name, { n: bytes(holds) }, { n: bytes(most) }, ['code', null, flag]];
  put('m-pictures',
    ['div', { class: 'scroll inner' }, table(['Where', 'Holds', 'May hold', 'Set by'], [
      row('Image encoder', encoder, encoder, '--vision'),
      row('Rows of pictures seen before', at('picture_cache_bytes'), at('picture_cache_budget_bytes'), '--vision-cache-budget'),
      row('Pictures of requests', at('picture_request_bytes'), at('picture_request_budget_bytes'), '--vision-request-budget'),
    ])],
    ['p', null, `The encoder has read ${many(read, 'picture')} since the start.`,
      hits + misses > 0 && ` Of ${many(hits + misses, 'picture')} that a prompt needed, ${percent(hits / (hits + misses))} had their rows kept.`],
    ['p', { class: 'note' }, `One request may have ${many(at('picture_max_new'), 'new picture')} (`, ['code', null, '--vision-max-new-pictures'],
      `), and any number that the server still has. A picture of more than ${fixed(pixels)} pixels is scaled down (`, ['code', null, '--vision-max-pixels'], ').']);
}

function weights(d, fresh) {
  const { frame: f, snap: { engine, weights: w } } = d;
  const b = f.bandwidth;
  const peak = engine.peak_bytes_per_s;
  const gb = v => (known(v) ? `${fixed(v / 1e9, v < 1e10 ? 2 : 0)} GB` : UNKNOWN);
  put('w-bandwidth',
    hero([fixed(b && b.bytes_per_s / 1e9), 'GB/s']),
    ['p', null, !b ? absent(d, f.decode.tokens_per_s.now > 0 ? 'What a step of this model has to read is not known.' : 'Nothing is being written.') : known(b.of_peak) ? `${percent(b.of_peak)} of the ${fixed(peak / 1e9)} GB/s that the memory can do` : 'The peak of this memory is not known.'],
    known(peak) && meter(b?.of_peak, { mark: known(engine.sustained_bytes_per_s) ? engine.sustained_bytes_per_s / peak : null, label: 'Share of the peak' }),
    known(peak) && known(engine.sustained_bytes_per_s) && ['p', { class: 'note' }, ['i', { class: 'tick-key' }], `The mark is at ${fixed(engine.sustained_bytes_per_s / 1e9)} GB/s, the most that was measured.`],
    ['p', { class: 'note' }, `Not measured but worked out: what a step has to read${b ? ` (${gb(b.step_bytes)})` : ''}, divided by how long it takes. ${
      !b || !engine.moe ? '' : b.basis === 'counted' ? 'The experts in it were counted.' : 'How many experts it uses is an estimate.'}`]);
  sensors(d, fresh);
  const groups = new Map();
  for (const p of w.parts) {
    const id = choice.weights === 'block' ? p.block ?? '' : p[choice.weights];
    const place = p.component.startsWith('drafter') ? 'Drafter' : id === '' ? 'In no block' : `Block ${id}`;
    const format = id in FORMATS ? `${id}, ${FORMATS[id]} bits a weight` : id;
    const name = { component: titled(COMPONENTS, id), format, block: place }[choice.weights];
    const g = groups.get(name) ?? { name, order: id === '' ? -1 : Number(id), value: 0 };
    g.value += p.bytes;
    groups.set(name, g);
  }
  const [stays, sees] = ['ngram_table', 'image_encoder'].map(id => w.parts.filter(p => p.component === id).reduce((n, p) => n + p.bytes, 0));
  const all = [...groups.values()].sort(choice.weights === 'block' ? (a, b) => a.order - b.order : (a, b) => b.value - a.value);
  put('w-parts', ['div', { class: `bars ${choice.weights}` }, ...bars(all.map(g => ({ ...g, text: `${bytes(g.value)}, ${percent(g.value / w.bytes, g.value < w.bytes / 10 ? 1 : 0)}` })))],
    ['p', { class: 'note' }, `${many(w.tensors, 'tensor')}, ${bytes(w.bytes - stays - sees)} in memory; the file has ${bytes(w.file_bytes)}.${stays ? ' The n-gram table is not copied: the server reads it there.' : ''}${sees ? ' The image encoder is copied with --vision only.' : ''}`]);
  const i = w.integrity;
  put('w-integrity', ['p', { class: 'well' }, ...(i.mismatches ? [icon('critical', 'critical'), `${many(i.mismatches, 'tensor')} did not match ${i.mismatches === 1 ? 'its' : 'their'} checksum.`]
    : i.matched_at_start === w.tensors ? [icon('good', 'good'), `All ${many(w.tensors, 'tensor')} matched their checksums at the start.`]
      : [icon('info'), i.matched_at_start ? `${fixed(i.matched_at_start)} of ${many(w.tensors, 'tensor')} matched their checksums at the start.` : 'The checksums were not compared at the start.'])],
  ['p', { class: 'note' }, i.last_pass_unix_ms === null ? 'They have not been checked again since.' : `Checked again while idle ${many(i.passes, 'time')}, last ${when(i.last_pass_unix_ms, f.unix_ms)}.`]);
  $('w-experts-card').hidden = !engine.moe;
  if (engine.moe) expertPanel(engine.moe);
}

let trends = {};

function sensors(d, fresh) {
  const g = d.frame.gpu;
  put('w-gpu-name', g?.name);
  if (!g) return put('w-gpu', nothing('This server cannot read the sensors of its GPU.'));
  if (fresh) {
    const { t, columns, from, to } = past(d, ['temperature_c', 'power_w', 'sm_clock_mhz', 'utilization']);
    trends = Object.fromEntries(Object.entries(columns).map(([name, values]) => [name, values.some(known) ? sparkline(t, values, from, to) : null]));
  }
  const line = name => trends[name];
  const cell = (name, value, note, spark) => ['div', { key: name }, ['dt', null, name], ['dd', null, value, note && ['small', null, note]], ['dd', { class: 'trend' }, spark]];
  const slow = g.throttle ?? [];
  put('w-gpu', ['dl', { class: 'facts sensors' },
    cell('Temperature', known(g.temperature_c) ? `${fixed(g.temperature_c)} °C` : UNKNOWN, null, line('temperature_c')),
    cell('Power', known(g.power_w) ? `${short(g.power_w)} W` : UNKNOWN, null, line('power_w')),
    cell('Clock', known(g.sm_clock_mhz) ? `${fixed(g.sm_clock_mhz)} MHz` : UNKNOWN, known(g.sm_clock_max_mhz) && `of ${fixed(g.sm_clock_max_mhz)}`, line('sm_clock_mhz')),
    cell('Busy', percent(g.utilization), known(g.utilization) && 'of the time', line('utilization')),
    ['div', { key: 'slowed' }, ['dt', null, 'Slowed down'], ['dd', null, ...(slow.length ? [icon('serious', 'serious'), ` ${slow.map(id => named(THROTTLES, id)).join(', ')}`]
      : [g.throttle ? 'no' : UNKNOWN, !g.throttle && ['small', null, 'this GPU does not say']])]],
    known(g.other_processes) && ['div', { key: 'others' }, ['dt', null, 'Other programs on it'], ['dd', null, g.other_processes ? fixed(g.other_processes) : 'none']]]);
}

function expertPanel(moe) {
  const { off, data } = experts;
  $('w-experts-off').hidden = !off;
  $('w-experts').hidden = off;
  if (off) return;
  if (!data) return put('w-experts-note', 'Asking the server …');
  const seen = Math.max(...data.rows);
  const silent = data.counts.reduce((n, routes) => n + (routes === 0), 0);
  put('w-experts-note', ...(!data.counts.some(Boolean) ? [] : [
    `${many(seen, 'position')} seen, with ${moe.top_k} experts each. A step uses ${short(ratio(data.distinct.reduce((a, b) => a + b, 0), data.launches.reduce((a, b) => a + b, 0)))} different ones of the ${fixed(data.experts)} in a block. `,
    data.experts === 512 && ['span', { class: 'in-chart' }, 'The dashed line is at 92, as many as share the work within one conversation in the baseline study. '],
    // From then on one with a hundredth of an even share would be missed less than once in a thousand times.
    seen < 41_800 ? 'An expert without a route in so few positions is not a useless one.'
      : silent ? `${fixed(silent)} of all ${fixed(data.counts.length)} had no route in that time; other texts may still need them.` : 'Every one of them had a route in that time.']));
  const against = choice.counts === 'against';
  const chosen = `${data.key} ${against}`;
  const map = chart('w-experts-card', ExpertChart, { nothing: 'No step has been counted in this time.' });
  if (map.shown === chosen) return;
  map.shown = chosen;
  map.update({ blocks: data.blocks, experts: data.experts, counts: data.counts, against, usual: data.experts === 512 ? 92 : null });
}

function speed(d, fresh) {
  const { frame: f } = d;
  const { latency: l, decode } = f;
  put('s-median',
    hero(msParts(l.itl_us && l.itl_us.p50 / 1_000)),
    ['p', null, l.itl_us ? 'Half of all pauses between two pieces of text were shorter.' : absent(d, 'Nothing was written in the last minute.')],
    facts([
      ['95 of 100 below', us(l.itl_us?.p95)], ['99 of 100 below', us(l.itl_us?.p99)], ['Longest', us(l.itl_us?.max)],
      ['Tokens in each piece', known(decode.tokens_per_step) ? fixed(decode.tokens_per_step, 2) : UNKNOWN],
      ['Time for a token', us(l.tpot_us?.p50), l.tpot_us && 'median'],
    ]));
  byStreams(d);
  stability(d);
  shapes(d);
  drafts(d);
  masks(d);
  if (!fresh) return;
  const times = { format: ms, axis: TIMES, height: 220 };
  chart('s-between', LineChart, { ...times, nothing: 'Nothing was written in this time.', series: [{ key: 'itl_p50_us', name: 'p50', color: 'c-p50' }, { key: 'itl_p95_us', name: 'p95', color: 'c-p95' }, { key: 'itl_p99_us', name: 'p99', color: 'c-p99' }] })
    .update(past(d, ['itl_p50_us', 'itl_p95_us', 'itl_p99_us'], v => v / 1_000));
  const span = past(d, []);
  const slowest = d.slowest.between(span.from, span.to);
  for (const name in slowest.columns) slowest.columns[name] = slowest.columns[name].map(v => (v === null ? null : v / 1_000));
  chart('s-slowest', LineChart, { ...times, nothing: 'The first values come after a few seconds of writing.', series: [{ key: 'engine_p99_us', name: 'Engine', color: 'c-blue' }, { key: 'stream_p99_us', name: 'Sent', color: 'c-orange' }] }).update({ ...slowest, from: span.from, to: span.to, every: d.slowest.every });
  const c = l.itl_columns;
  /** Where column `i` begins. */
  const edge = i => TIMES.text((c.from_us + i * c.width_us) / 1_000, (c.from_us + c.n.length * c.width_us) / 1_000);
  const every = c ? Math.ceil(c.n.length / 6) : 1;
  chart('s-distribution', ColumnChart, { series: [{ key: 'n', name: 'pauses', color: 'c-blue' }], format: v => fixed(v), what: 'Length', nothing: 'Nothing was written in the last minute.', least: 3, height: 220 }).update(c ? {
    names: c.n.map((_, i) => (i === c.n.length - 1 ? `${edge(i)} and longer` : `${edge(i)} to ${edge(i + 1)}`)),
    labels: c.n.map((_, i) => [i, edge(i)]).filter(([i]) => i % every === 0),
    columns: { n: c.n },
  } : { names: [], labels: [], columns: { n: [] } });
  const answered = everyRequest(d.finished, f.requests).filter(r => known(r.ttft_ms));
  for (const kind of ['miss', 'repeat', 'continuation']) {
    const points = answered.filter(r => r.cache === kind)
      .map(r => ({ t: r.submitted_unix_ms + r.ttft_ms, v: r.ttft_ms, name: `request #${r.id}, ${many(r.prompt_tokens, 'token')}`, cells: [`#${r.id}`, { n: fixed(r.prompt_tokens) }] }))
      .filter(p => p.t >= span.from && p.t <= span.to).sort((a, b) => a.t - b.t);
    const p95 = l.ttft_us[kind]?.p95;
    chart(`s-first-${kind}`, DotChart, { color: 'c-blue', format: ms, axis: TIMES, head: ['Request', 'Prompt'], what: 'First token after', nothing: 'No such request in this time.', height: 170 })
      .update({ points, from: span.from, to: span.to, limits: known(p95) ? [{ name: 'p95', value: p95 / 1_000 }] : [] });
  }
  chart('s-drafts', LineChart, { series: [{ key: 'acceptance', name: 'Accepted', color: 'c-blue' }], format: v => percent(v), axis: SHARES, height: 180, nothing: 'Nothing was drafted in this time.' })
    .update({ ...past(d, ['acceptance']), max: 1, limits: known(decode.pays_above) ? [{ name: 'Pays above', value: decode.pays_above }] : [] });
  chart('s-streams', LineChart, { series: [{ key: 'streams_per_step', name: 'Streams per step', color: 'c-blue' }], format: v => short(v), height: 180 })
    .update({ ...past(d, ['streams_per_step']), max: f.load.max_concurrency });
  const waiting = past(d, ['queued']);
  chart('s-waiting', LineChart, { series: [{ key: 'queued', name: 'Waiting', color: 'c-blue' }], format: v => fixed(v), height: 180 }).update({ ...waiting, max: Math.max(4, ...waiting.columns.queued) });
  const prompt = past(d, ['restored_tokens_per_s', 'prefill_tokens_per_s', 'prefill_busy_ratio']);
  if (!records(d)) for (const name in prompt.columns) prompt.columns[name] = [];
  // A restore gives thousands of tokens at once.
  if (choice.range === '10') prompt.columns.restored_tokens_per_s = trailing(prompt.columns.restored_tokens_per_s, 10);
  put('s-prompt-over', choice.range === '10' ? 'ten seconds' : 'a minute');
  prompt.columns.computed = prompt.columns.prefill_busy_ratio.map((busy, i) => (busy === null ? null : busy * (prompt.columns.prefill_tokens_per_s[i] ?? 0)));
  chart('s-prompt', LineChart, { series: [{ key: 'restored_tokens_per_s', name: 'Restored', color: 'c-aqua' }, { key: 'computed', name: 'Computed', color: 'c-orange' }], format: perSecond, height: 180 }).update(prompt);
}

/** A server of an earlier version does not say. */
function byStreams(d) {
  const rows = d.frame.latency.by_streams ?? [];
  $('s-by-streams-card').hidden = !rows.length;
  put('s-by-streams', rows.length > 0 && table(['Streams', 'Pauses', 'p50', 'p95', 'p99', 'Longest', 'Tokens in each piece', 'Slowest to median'], rows.map(s => [
    { n: fixed(s.streams) }, { n: fixed(s.us.n) }, { n: us(s.us.p50) }, { n: us(s.us.p95) }, { n: us(s.us.p99) }, { n: us(s.us.max) },
    { n: fixed(s.tokens_per_piece, 2) }, { n: s.streams > 1 ? percent(s.fairness) : 'alone' }])));
}

/** Nothing to compare in the first twenty minutes, and never on a server of an earlier version. */
function stability(d) {
  const rows = d.frame.latency.stability ?? [];
  $('s-stability-card').hidden = !rows.length;
  const change = v => (v > 0 ? '+' : '') + percent(v, 1);
  const course = (c, format) => [{ n: format(c.first) }, { n: format(c.now) }, { n: change(c.change) }, { n: percent(c.spread, 1) }];
  put('s-stability', rows.length > 0 && table(['Streams', 'Drafts', 'Periods', 'Tokens a second at first', 'now', 'Change', 'Spread', 'Pause p99 at first', 'now', 'Change', 'Spread'], rows.map(s => [
    { n: fixed(s.streams) }, { n: fixed(s.k) }, { n: fixed(s.periods) }, ...course(s.tokens_per_s, rate), ...course(s.pause_p99_us, us)])));
}

function shapes(d) {
  const rows = d.frame.latency.steps.slice().sort((a, b) => b.us.n - a.us.n).map(s => [
    { n: fixed(s.streams) }, { n: fixed(s.k) }, named(SOURCES, s.source), { n: fixed(s.us.n) }, { n: us(s.mean_us) }, { n: us(s.us.p50) }, { n: us(s.us.p95) },
    { n: us(s.best_p50_us) }, { n: fixed(s.tokens_per_step, 2) }, { n: percent(s.acceptance) }]);
  put('s-shapes', rows.length ? table(['Streams', 'Drafts', 'Drafts from', 'Steps', 'Mean', 'p50', 'p95', 'Best p50 so far', 'Tokens per step', 'Accepted'], rows) : nothing(absent(d, 'No step in the last minute.')));
}

function drafts(d) {
  const by = Object.entries(d.frame.decode.by_source).map(([source, n]) => [named(SOURCES, source), { n: fixed(n.drafted) }, { n: percent(ratio(n.accepted, n.drafted)) }]);
  // Counted from 0.
  const position = ['First', 'Second', 'Third', 'Fourth', 'Fifth', 'Sixth', 'Seventh'];
  const all = draftsByPosition(d.series);
  const several = new Set(all.map(p => p.source)).size > 1;
  const each = all.map(p => [`${position[p.position] ?? p.position + 1} token${several ? `, ${named(SOURCES, p.source)}` : ''}`, { n: fixed(p.drafted) }, { n: percent(p.share) }]);
  // A model that has no drafter and never drafted does without the card.
  $('s-drafts').hidden = !d.snap.engine.mtp_k && !by.length && !each.length;
  $('s-drafts-pays').hidden = !known(d.frame.decode.pays_above);
  put('s-drafts-by',
    by.length > 0 && ['div', null, ['h4', null, 'In the last minute'], table(['Drafts from', 'Drafted', 'Accepted'], by)],
    each.length > 0 && ['div', null, ['h4', null, 'Since the start'], table(['Place in the draft', 'Drafted', 'Accepted'], each)]);
}

function masks(d) {
  const at = key => d.series[`sparkplug_constraint_${key}`];
  // Each count has its rows, and a server has the card for the ones that it reports: the tokens drawn again are counted
  // from the start, 0 of them too, and the masks only where there were some. Where nobody counts, a 0 says nothing.
  const [masked, redrawn] = [known(at('masks_total')), known(at('redrawn_total')) && (records(d) || at('redrawn_total') > 0)];
  $('s-masks-card').hidden = !(redrawn || at('masks_total') > 0);
  if ($('s-masks-card').hidden) return;
  const per = d.counted.rise('sparkplug_constraint_masks_total') > 0 ? key => d.counted.rise(`sparkplug_constraint_${key}`) : at;
  const each = ratio(per('mask_seconds_total'), per('masks_total'));
  put('s-masks', facts([
    masked && ['Time for a token', us(each && 1e6 * each)],
    masked && ['Tokens with a fixed form', fixed(at('masks_total')), 'since the start'],
    redrawn && ['Drawn again', fixed(at('redrawn_total')), 'since the start'],
  ]));
}

function requests(d, fresh) {
  const { frame: f } = d;
  const waiting = f.requests.filter(r => r.state === 'queued').length;
  put('r-now', f.requests.length ? table(['Request', 'State', 'Slot', 'Age', 'Prompt', 'Restored', 'Written', 'tok/s', 'Drafts accepted', 'Memory', 'Kind', 'Time went to'], f.requests.map(r => ({
    attrs: { key: r.id }, cells: [requestLink(r.id), WORK[r.state] ?? r.state, { n: fixed(r.slot) }, { n: ms(r.age_ms) }, { n: fixed(r.prompt_tokens) }, { n: r.cache === null ? UNKNOWN : fixed(r.cached_tokens) },
      { n: r.max_new_tokens ? `${fixed(r.output_tokens)} of ${fixed(r.max_new_tokens)}` : fixed(r.output_tokens) }, { n: rate(r.tokens_per_s) }, { n: percent(r.acceptance) }, { n: r.kv_bytes + r.ring_bytes ? bytes(r.kv_bytes + r.ring_bytes) : UNKNOWN }, kindOf(r), phaseBar(r)] })), { class: 'wide' }) : nothing(absent(d, 'No request is in the server now.')), andMore(f.load.queued - waiting, waiting));
  requestCard(d);
  put('r-spans-lost', f.spans_lost ? `${many(f.spans_lost, 'record')} lost` : '');
  if (!fresh) return;
  finished(d);
  const [step, n] = { 10: [1, 10], 60: [5, 12], 1440: [60, 24] }[choice.range];
  const { t, columns } = records(d) ? d.endings.columns(f.unix_ms, step, n) : { t: [], columns: {} };
  const kinds = [{ key: 'answered', name: 'Answered', color: 'c-blue' }, { key: 'cancelled', name: 'Cancelled', color: 'c-grey' }, { key: 'failed', name: 'Refused or failed', color: 'c-red' }];
  chart('r-endings', ColumnChart, { series: kinds, format: v => fixed(v), what: 'From', newest: true, least: 3, height: 180 })
    .update({ names: t.map(from => `${clock(from, false)} to ${clock(from + step * MINUTE, false)}`), labels: t.map((from, i) => [i, clock(from, false)]).filter(([i]) => i % Math.ceil(n / 5) === 0), columns });
  put('r-endings-note', `Requests ${step === 1 ? 'per minute' : step === 60 ? 'per hour' : `per ${step} minutes`}, by how they ended${d.endings.since > t[0] + step * MINUTE ? `. Known since ${when(d.endings.since, f.unix_ms, false)}` : ''}`);
  const seen = d.anomalies.map(a => ({ attrs: { key: `${a.kind} ${a.since_unix_ms} ${a.request}` }, cells: [
    ['span', { class: 'level' }, icon(a.severity, a.severity), ` ${LEVELS[a.severity]}`], a.text, { n: when(a.since_unix_ms, f.unix_ms) },
    { n: a.ended_unix_ms === null ? 'still open' : duration((a.ended_unix_ms - a.since_unix_ms) / 1_000) }, a.request === null ? UNKNOWN : requestLink(a.request)] }));
  put('r-anomalies', seen.length ? table(['How bad', 'What', 'Since', 'For', 'Request'], seen) : ['p', { class: 'well' }, icon('good', 'good'), 'Nothing out of the ordinary has been seen.']);
  const [recent, all] = [headFigures(d.counted.rise), headFigures(key => d.series[key] ?? null)];
  // What this model or server does not have is not in the table.
  const both = (name, note, key, text) => all[key] !== null && [['span', null, name, ['small', null, note]], { n: text(recent[key]) }, { n: text(all[key]) }];
  const head = [
    both('Head steps done twice', 'the quick screen was not sure', 'redone', v => percent(v, 1)),
    both('Candidates per step', 'tokens that the screen let through', 'candidates', short),
    both('Sampled on the CPU', 'instead of in the graph', 'host', v => percent(v, 1)),
    both('Audits', 'the screen compared with the whole head', 'audits', v => fixed(v)),
    both('Audits that disagreed', 'should be 0', 'wrong', v => fixed(v))].filter(Boolean);
  put('r-head', head.length && records(d) ? table(['', lastMinute(d).replace('the last', 'Last'), 'Since the start'], head) : nothing(absent(d, 'No step has been counted yet.')));
  const at = key => d.series[`sparkplug_${key}`] ?? null;
  const sent = result => at(`trace_export_spans_total{result="${result}"}`);
  put('r-telemetry', facts([
    ['Recording', absent(d, 'on', 'off')],
    ['Records made', fixed(at('telemetry_spans_total'))],
    ['Records lost', fixed(at('telemetry_records_dropped_total') ?? f.spans_lost)],
    sent('accepted') === null ? ['Records sent elsewhere', 'not switched on'] : ['Records sent elsewhere', fixed(sent('accepted')), `${fixed(sent('rejected') ?? 0)} refused, ${fixed(sent('dropped') ?? 0)} dropped`],
    ['Pages watching', fixed(at('dashboard_viewers'))],
    ['Frames left out for slow pages', fixed(at('dashboard_frames_skipped_total'))],
  ]));
  samples(d);
}

function finished(d) {
  const list = d.finished.filter(r => choice.ending === 'all' || ending(r.finish) === choice.ending);
  put('r-finished', list.length ? table(['Request', 'Ended', 'How', 'Prompt', 'From the cache', 'Written', 'First token', 'Between tokens, p95', 'tok/s', 'Took', 'Time went to'], list.map(r => ({
    attrs: { key: r.id }, cells: [requestLink(r.id), { n: when(endOf(r), d.frame.unix_ms) }, r.finish ? named(ENDED, r.finish) : UNKNOWN, { n: fixed(r.prompt_tokens) }, { n: r.cache === null ? UNKNOWN : fixed(r.cached_tokens) },
      { n: fixed(r.output_tokens) }, { n: ms(r.ttft_ms) }, { n: us(r.itl_p95_us) }, { n: rate(r.tokens_per_s) }, { n: ms(r.age_ms) }, phaseBar(r)] })), { class: 'wide' }) : nothing(d.finished.length ? 'None of the last requests ended like this.' : absent(d, 'No request has ended yet.')));
}

/** A long pause of a stream: how long it was, and what took how much of it, the most first. */
export function pauseText(p) {
  const parts = Object.entries(p.lost_ms).sort((a, b) => b[1] - a[1]).map(([id, lost]) => {
    const name = (CAUSES[id]?.[0] ?? id.replaceAll('_', ' ')).replace(/^[A-Z](?=[a-z ])/, c => c.toLowerCase());
    return `${name} ${ms(lost)}${id === 'prompt' ? ` (${many(p.rows, 'row')})` : ''}`;
  });
  return `${ms(p.ms)}: ${parts.join(', ')}`;
}

/** What the server writes down about a request that is no work on it. */
const MARKS = new Set(['submitted', 'finished', 'trace_parent', 'batch_step']);

/** One request with its passes and steps, if the address names one. */
function requestCard(d) {
  $('r-one-card').hidden = place.request === null;
  if (place.request === null) return;
  const r = d.frame.requests.find(r => r.id === place.request) ?? d.finished.find(r => r.id === place.request) ?? detail.data?.request;
  const spans = (detail.data?.spans ?? []).filter(s => !MARKS.has(s.kind));
  $('r-one').hidden = !spans.length;
  put('r-one-title', `Request #${place.request}`);
  put('r-one-note', detail.data && !spans.length ? 'Its passes and steps are no longer kept: only those of about the last minute are.' : '');
  if (!r) put('r-one-pauses');
  if (!r) return put('r-one-facts', nothing(detail.missing ?? 'Asking the server …'));
  const over = r.state === 'done';
  const time = phases(r);
  put('r-one-facts', facts([
    ['State', r.finish ? named(ENDED, r.finish) : WORK[r.state] ?? r.state, over && !r.finish && 'how it ended is not known'], ['Came at', when(r.submitted_unix_ms, d.frame.unix_ms)], [over ? 'Took' : 'Age', ms(r.age_ms)],
    ['Prompt', many(r.prompt_tokens, 'token'), r.cache && named(CACHE, r.cache)], ['From the cache', r.cache ? many(r.cached_tokens, 'token') : UNKNOWN],
    ...(r.cache_loss ? [['Read all the same', many(r.cache_loss.tokens, 'token'), `${named(LOSSES, r.cache_loss.reason)}; the cache has the first ${fixed(r.cache_loss.at)}`]] : []),
    ['Written', many(r.output_tokens, 'token'), r.max_new_tokens > 0 && `at most ${fixed(r.max_new_tokens)}`], ['First token after', ms(r.ttft_ms)], ['Speed', perSecond(r.tokens_per_s)],
    ['Between tokens, p95', us(r.itl_p95_us)], ['Drafts', r.k ? `up to ${r.k} a step` : 'none', r.acceptance === null ? null : `${percent(r.acceptance)} accepted`], ['Memory', bytes(r.kv_bytes + r.ring_bytes)],
    ['Kind', kindOf(r)]]),
  ['ul', { class: 'legend' }, ...PHASES.filter(([key]) => time[key] > 0).map(([key, name, color]) => ['li', { key }, ['i', { class: `key ${color}` }], `${name} `, ['b', null, ms(time[key])],
    key === 'read' && turns(r) && `(${ms(r.prefill_ms)} without the turns of others)`])], phaseBar(r));
  put('r-one-pauses', ...(r.pauses?.length ? [['h4', null, 'Longest pauses while it wrote'], ['ul', { class: 'past' }, ...r.pauses.map(p => ['li', { key: p.at_ms }, ['span', null, `after ${ms(p.at_ms)}`], ['span', null, pauseText(p)]])]] : []));
  if (!spans.length) return;
  const all = chart('r-one', SpanChart, {});
  if (all.shown === detail.data) return;
  all.shown = detail.data;
  all.update({ spans, total: Math.max(...spans.map(s => s.at_ms + s.ms)) });
}

/** Every sample of /metrics whose name has all the words that were typed. */
function samples(d) {
  const words = $('r-search').value.toLowerCase().split(/\s+/).filter(Boolean);
  const all = Object.keys(d.series).filter(key => words.every(w => key.toLowerCase().includes(w))).sort();
  const most = 100;
  put('r-series', table(['Name', 'Value'], all.slice(0, most).map(key => ({ attrs: { key }, cells: [['code', null, key], { n: compactValue(d.series[key]) }] }))));
  put('r-series-note', all.length > most ? `The first ${most} of ${many(all.length, 'sample')}. Type a part of a name to see fewer.` : many(all.length, 'sample'));
}
const compactValue = v => (Number.isInteger(v) || Math.abs(v) >= 1e5 ? fixed(v) : known(v) ? String(Number(v.toPrecision(6))) : UNKNOWN);

const VIEWS = { overview, memory, weights, speed, requests };

// ------------------------------------------------------------------------------------------------ What happens

/** Something the browser remembers for the page: `value` sets it, null removes it. A browser may be told to remember
 *  nothing, and then the page does without. */
function remembered(store, name, value) {
  try {
    if (value === null) window[store].removeItem(name);
    else if (value !== undefined) window[store].setItem(name, value);
    return window[store].getItem(name);
  } catch {
    return value ?? null;
  }
}

const KEY = 'sparkplug-key';
/** The key of the server: kept until the tab is closed. */
let secret = null;

const get = asker(() => secret);

function heard(name, what) {
  stood.heard = performance.now();
  if (name === 'hello') hello(what);
  else if (!now.snap) return;
  else if (name === 'frame') frame(what);
  else if (name === 'series') series(what);
  else if (name === 'anomaly') now.anomalies = withAnomaly(now.anomalies, what);
  else if (name === 'done') {
    if (!now.finished.some(r => r.id === what.id)) now.endings.add(what);
    now.finished = withFinished(now.finished, what);
  }
  if (name === 'anomaly' || name === 'done') turn++;
  if (!paused) soon();
}

function hello(snap) {
  const before = now.snap?.build;
  const same = before?.started_unix_ms === snap.build.started_unix_ms;
  // A server that was started again may be another program, with another page. Only its commit says that it is not, and it may
  // take a moment to know that.
  if (before && !same && !(before.git_sha && before.git_sha === snap.build.git_sha)) return location.reload();
  if (!same) {
    for (const all of [now.seconds, now.minutes, now.slowest, now.endings, counters]) all.clear();
    experts = { off: false, data: null };
    findings = { off: false, data: null };
    // It counts its requests from 1 again.
    detail = { id: null, data: null, missing: null };
    now.finished = [];
    now.sampled = null;
    paused = null;
  }
  now.endings.begin(snap.recent, snap.build.started_unix_ms, now.finished);
  Object.assign(now, { snap, finished: byEnd(snap.recent), anomalies: inOrder(snap.anomalies), series: {} });
  // First the frame: it says of when the series are.
  frame(snap.frame);
  series(snap.series);
  turn++;
  // After a goodbye the past does not change any more.
  if (link.state !== 'gone') history();
  askFindings();
  askExperts();
  askRequest();
  banner();
}

function frame(f) {
  now.frame = f;
  if (!now.seconds.add(f.unix_ms, sample(f, now.sampled))) return;
  now.sampled = f;
  // A minute has ended. A page that has just been opened knows nothing of it until it has the past.
  const minute = Math.floor(f.unix_ms / MINUTE) * MINUTE;
  const [from, to] = [minute - MINUTE, minute - 1];
  if (now.seconds.between(from, to, []).t.length) now.minutes.add(minute, now.seconds.row(from, to));
  turn++;
}

function series(changed) {
  now.series = { ...now.series, ...changed };
  const t = now.frame.unix_ms;
  counters.add(t, now.series);
  now.counted = counters.since();
  now.slowest.add(t, { stream_p99_us: below(0.99, 'sse_event_gap_seconds', now.counted), engine_p99_us: now.frame.latency.itl_us?.p99 });
}

async function history() {
  const { snap } = now;
  let missed = false;
  for (const [res, all] of [['1s', now.seconds], ['1m', now.minutes]]) {
    // A page that begins again soon has the minutes of the day already, and they are the longest answer that there is.
    if (!all.lags(now.frame.unix_ms)) continue;
    const past = await get(`v1/telemetry/history?res=${res}`).then(answer => (answer.ok ? answer.json() : null)).catch(() => null);
    // Another server answers by now, and has been asked for its own.
    if (now.snap.build.started_unix_ms !== snap.build.started_unix_ms) return;
    if (!past) {
      missed = true;
      continue;
    }
    all.fill(past);
    turn++;
    if (!paused) soon();
  }
  // The next hello asks again, but there is none for as long as the connection stands.
  if (missed) setTimeout(() => now.snap === snap && link.state === 'live' && history(), LONGEST);
}

/** Whether somebody looks at the page, and the server lets them. */
const watched = () => !['closed', 'key'].includes(link.state);

/** Asks what holds the server back, while somebody looks at it. A page that is paused keeps the answer it has, if that is
 *  as old as the rest of it. */
async function askFindings() {
  const kept = paused && findings.data?.unix_ms > paused.frame.unix_ms - 5_000;
  if (place.view !== 'overview' || !['live', 'full', 'gone'].includes(link.state) || !now.snap || !records(now) || findings.asking || findings.off || kept) return;
  findings.asking = true;
  try {
    const answer = await get('v1/telemetry/bottlenecks');
    // The server cannot read its own numbers. It says so in its log each time, so once is enough.
    if (answer.status === 500) findings = { off: true, data: null };
    else if (answer.ok) findings = { off: false, data: await answer.json() };
    soon();
  } catch {
    // The connection says what is wrong with it.
  } finally {
    findings.asking = false;
  }
}

/** Asks how often each expert was used, while somebody looks at it: again and again if the counts can change, and once if
 *  the page is paused or the engine is over. */
async function askExperts() {
  const asked = `${choice.phase} ${choice.window}`;
  const change = !paused && ['live', 'full'].includes(link.state);
  if (place.view !== 'weights' || !watched() || !now.snap?.engine.moe || experts.asking || experts.off || (!change && experts.data?.asked === asked)) return;
  experts.asking = true;
  try {
    const answer = await get(`v1/telemetry/experts?phase=${choice.phase}${choice.window === 'all' ? '' : `&window=${choice.window}`}`);
    if (answer.status === 404) experts = { off: true, data: null };
    else if (answer.ok) {
      const { counts_b64, ...data } = await answer.json();
      experts = { off: false, data: { ...data, counts: counts(counts_b64), asked, key: `${asked} ${performance.now()}` } };
    }
    soon();
  } catch {
    // As above.
  } finally {
    experts.asking = false;
  }
  // Somebody chose other counts while these were on their way.
  if (asked !== `${choice.phase} ${choice.window}`) askExperts();
}

/** Asks for the passes and steps of the request that is looked at, again and again until it has ended, and once if the page is
 *  paused. */
async function askRequest() {
  const id = place.request;
  if (id === null || place.view !== 'requests' || !watched()) return;
  if (detail.id !== id) detail = { id, data: null, missing: null };
  const mine = detail;
  if (mine.asking || mine.missing || (mine.data && (paused || mine.data.request.state === 'done'))) return;
  mine.asking = true;
  try {
    const answer = await get(`debug/requests/${id}`);
    // If somebody wants to see another one by now, or another server answers, nobody reads these any more.
    if (answer.ok) mine.data = await answer.json();
    // What the server said of it before is no longer so.
    else if (answer.status === 404) Object.assign(mine, { data: null, missing: 'The server does not know this request any more. It keeps the last 256.' });
    soon();
  } catch {
    // As above.
  } finally {
    mine.asking = false;
  }
}

/** Runs what a button is for, and says in its place how that went. */
async function busy(button, work) {
  const note = $('r-action');
  button.disabled = true;
  try {
    note.textContent = await work();
  } catch (e) {
    note.textContent = e.message || 'That did not work.';
  }
  button.disabled = false;
}

async function wellAnswered(path, signal) {
  const answer = await get(path, signal).catch(() => {
    throw new Error('The server does not answer.');
  });
  if (answer.ok) return answer;
  const said = (await answer.json().catch(() => null))?.error;
  throw new Error(said?.code === 'bundle_in_progress' ? 'Somebody else is fetching a bundle right now. Try again in a moment.' : `The server refused: ${said?.message ?? answer.status}`);
}

async function download() {
  $('r-action').textContent = 'The server puts the bundle together …';
  // However long that takes.
  const answer = await wellAnswered('debug/bundle', null);
  const name = /filename="([^"]+)"/.exec(answer.headers.get('content-disposition') ?? '')?.[1] ?? 'sparkplug-bundle.tar.gz';
  const address = URL.createObjectURL(await answer.blob());
  const a = document.createElement('a');
  Object.assign(a, { href: address, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(address), MINUTE);
  return `Saved as ${name}.`;
}

async function copy() {
  const text = JSON.stringify(await (await wellAnswered('v1/telemetry/snapshot')).json(), null, 2);
  const copied = await navigator.clipboard?.writeText(text).then(() => true, () => false);
  if (!copied) {
    // A page that came over plain HTTP from another machine has no such clipboard, and some browsers keep it from a page
    // that had to ask its server first.
    const area = document.createElement('textarea');
    area.value = text;
    document.body.append(area);
    area.select();
    const done = document.execCommand('copy');
    area.remove();
    if (!done) throw new Error('This browser does not let the page copy.');
  }
  return `Copied ${bytes(text.length)}.`;
}

function choose(name, value) {
  choice[name] = value;
  for (const b of document.querySelectorAll(`button[data-set="${name}"]`)) b.setAttribute('aria-pressed', String(b.dataset.value === value));
  if (name === 'theme') {
    if (value === 'auto') delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = value;
    charts['w-experts-card']?.draw();
  }
  if (name === 'range' || name === 'theme') remembered('localStorage', `sparkplug-${name}`, value);
  if (name === 'phase' || name === 'window') askExperts();
}

/** Shows what the address names: `#memory`, or `#requests/812`. */
function go() {
  const [view, id] = location.hash.slice(1).split('/');
  const shown = Object.hasOwn(VIEWS, view) ? view : 'overview';
  const moved = shown !== place.view || !drawn;
  place = { view: shown, request: shown === 'requests' && /^\d+$/.test(id ?? '') ? Number(id) : null };
  for (const name in VIEWS) $(name).hidden = name !== shown;
  for (const a of document.querySelectorAll('nav a')) {
    if (a.hash === `#${shown}`) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
  if (moved || place.request !== null) scrollTo(0, 0);
  hideTip();
  askFindings();
  askExperts();
  askRequest();
  soon();
}

function start() {
  link = new Link({
    get,
    event: heard,
    state(state, more) {
      stood = { ...stood, state, more, at: performance.now() };
      if (state === 'key') {
        // One that was sent was wrong.
        $('key-wrong').hidden = !secret;
        secret = remembered('sessionStorage', KEY, null);
      }
      // The goodbye ends the stream at once, so the last frame is often one from before it.
      if (state === 'gone' && now.frame && OVER.includes(more.reason)) {
        now.frame = { ...now.frame, state: more.reason };
        soon();
      }
      banner();
      if (state === 'key') $('key-field').focus();
    },
  });
  secret = remembered('sessionStorage', KEY);
  for (const name of ['range', 'theme']) {
    const value = remembered('localStorage', `sparkplug-${name}`);
    if (value && document.querySelector(`button[data-set="${name}"][data-value="${CSS.escape(value)}"]`)) choice[name] = value;
  }
  for (const name in choice) choose(name, choice[name]);
  document.addEventListener('click', e => {
    const button = e.target.closest('button[data-set]');
    if (button) {
      choose(button.dataset.set, button.dataset.value);
      soon();
    }
    // A row of the requests is as good as the link in it.
    const row = e.target.closest('#r-now tbody tr, #r-finished tbody tr');
    if (row && !e.target.closest('a') && !String(getSelection())) row.querySelector('a').click();
  });
  $('pause').addEventListener('click', () => {
    paused = paused ? null : now.snap && copyOfNow();
    banner();
    soon();
  });
  $('key').addEventListener('submit', e => {
    e.preventDefault();
    const field = $('key-field');
    secret = remembered('sessionStorage', KEY, field.value.trim());
    field.value = '';
    link.open();
  });
  $('r-bundle').addEventListener('click', e => busy(e.currentTarget, download));
  $('r-copy').addEventListener('click', e => busy(e.currentTarget, copy));
  $('r-search').addEventListener('input', () => samples(paused ?? now));
  addEventListener('hashchange', go);
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => charts['w-experts-card']?.draw());
  document.addEventListener('visibilitychange', () => (document.hidden ? link.close() : link.open()));
  for (const id of ['o-tiles', 'o-throughput', 'o-first', 'o-pauses', 'o-streams', 'm-where', 'm-cache', 'r-now', 'r-finished', 'r-one-facts']) tipsFor($(id));
  setInterval(banner, 1_000);
  setInterval(askFindings, 2_000);
  setInterval(askExperts, 2_000);
  setInterval(askRequest, 2_000);
  go();
  if (!document.hidden) link.open();
}

if (typeof document !== 'undefined') start();
