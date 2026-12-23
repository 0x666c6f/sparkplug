// The page's drawing: numbers as text, scales, and charts in SVG and canvas. Everything above "Drawing" is a pure
// function and runs in node too (assets/test/).
//
// `null` in the data means "cannot be known here". It is drawn as a gap and written as a dash, never as zero.

// ---------------------------------------------------------------------------------------------------- numbers

export const UNKNOWN = '–';
const known = v => typeof v === 'number' && Number.isFinite(v);

/** 1234567.8 as "1,234,568", with `digits` decimals. */
export function fixed(v, digits = 0) {
  if (!known(v)) return UNKNOWN;
  const [whole, part] = Math.abs(v).toFixed(digits).split('.');
  const text = whole.replace(/\B(?=(\d{3})+$)/g, ',') + (part ? '.' + part : '');
  return (v < 0 && /[1-9]/.test(text) ? '−' : '') + text;
}

/** A number as short as it can be without saying something else: 3 digits that count, or all before the point. */
export function short(v) {
  if (!known(v)) return UNKNOWN;
  const a = Math.abs(v);
  return fixed(v, a === 0 || a >= 100 ? 0 : a >= 10 ? 1 : a >= 1 ? 2 : 3);
}

/** A number for an axis: "0", "250", "1,500", "20K", "1.5M". `like` has the unit of the largest one on the axis, so
 *  that all of them are written alike. */
export function compact(v, like = v) {
  if (!known(v)) return UNKNOWN;
  const a = Math.abs(like);
  const [unit, name] = a >= 1e9 ? [1e9, 'B'] : a >= 1e6 ? [1e6, 'M'] : a >= 1e4 ? [1e3, 'K'] : [1, ''];
  return trim(v / unit) + (v ? name : '');
}

const trim = v => fixed(v, 3).replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');

/** Tokens a second: whole numbers from 100 on. */
export const rate = v => (known(v) ? fixed(v, Math.abs(v) >= 100 || v === 0 ? 0 : 1) : UNKNOWN);

/** A share of one as a percentage. Little is not nothing: "< 1 %", and "0 %" only for none at all. */
export function percent(v, digits = 0) {
  if (!known(v)) return UNKNOWN;
  const least = 10 ** -digits;
  return v === 0 ? '0 %' : v > 0 && v * 100 < least / 2 ? `< ${least} %` : fixed(v * 100, digits) + ' %';
}

const BYTES = [[2 ** 40, 'TiB'], [2 ** 30, 'GiB'], [2 ** 20, 'MiB'], [2 ** 10, 'KiB'], [1, 'B']];

const unitOf = v => BYTES.find(([size]) => Math.abs(v) >= size) ?? BYTES[4];

/** Bytes as [number, unit]. `like` has the unit of another amount, so that two can be compared. */
export function bytesParts(v, like = v) {
  if (!known(v)) return [UNKNOWN, ''];
  const [size, unit] = unitOf(like);
  const n = v / size;
  return [size === 1 || n === 0 ? fixed(n) : fixed(n, Math.abs(n) >= 100 ? 0 : Math.abs(n) >= 10 ? 1 : 2), unit];
}
export const bytes = (v, like) => bytesParts(v, like).join(' ').trim();

/** Milliseconds as [number, unit] for a large number: 18.2 ms, 1.41 s, 3.3 min. */
export function msParts(v) {
  if (!known(v)) return [UNKNOWN, ''];
  if (Math.abs(v) < 999.5) return [short(v), 'ms'];
  if (v < 59_950) return [fixed(v / 1000, v < 9_995 ? 2 : 1), 's'];
  const [size, unit] = v < 3_570_000 ? [60_000, 'min'] : [3_600_000, 'h'];
  return [fixed(v / size, v < 9.95 * size ? 1 : 0), unit];
}
/** Milliseconds in a line: 18.2 ms, 1.41 s, 3 min 20 s. */
export const ms = v => (v >= 59_950 ? duration(Math.round(v / 1000)) : msParts(v).join(' ').trim());
export const us = v => ms(known(v) ? v / 1000 : v);

/** Seconds in words, by the two largest units: "45 s", "3 min 20 s", "2 h 5 min", "3 d 4 h". */
export function duration(s) {
  if (!known(s)) return UNKNOWN;
  s = Math.max(0, Math.floor(s));
  const units = [[86_400, 'd'], [3_600, 'h'], [60, 'min'], [1, 's']];
  const at = units.findIndex(([size]) => s >= size);
  if (at < 0) return '0 s';
  const [size, name] = units[at];
  const next = units[at + 1];
  const rest = next ? Math.floor((s % size) / next[0]) : 0;
  return `${Math.floor(s / size)} ${name}` + (rest ? ` ${rest} ${next[1]}` : '');
}

/** Axes whose numbers say their unit, all of them the same: "0", "5 s", "10 s" of times in ms, "0", "50 GiB", "100 GiB" of
 *  bytes. `top` is the largest value on the axis, `size` how much one of the unit is: the ticks are round in it. */
const timeUnit = top => [[3_600_000, 'h'], [60_000, 'min'], [1_000, 's']].find(([size]) => top >= (size > 1_000 ? 2 * size : size)) ?? [1, 'ms'];
export const TIMES = { size: top => timeUnit(top)[0], text: (v, top) => (v ? `${trim(v / timeUnit(top)[0])} ${timeUnit(top)[1]}` : '0') };
export const BYTE_AXIS = { size: top => unitOf(top)[0], text: (v, top) => (v ? `${trim(v / unitOf(top)[0])} ${unitOf(top)[1]}` : '0') };
export const NUMBERS = { size: () => 1, text: compact };
export const SHARES = { size: () => 0.01, text: v => percent(v) };

const two = n => String(n).padStart(2, '0');

/** A time of day as the clock on the wall has it. */
export function clock(unixMs, seconds = true) {
  if (!known(unixMs)) return UNKNOWN;
  const d = new Date(unixMs);
  return `${two(d.getHours())}:${two(d.getMinutes())}` + (seconds ? ':' + two(d.getSeconds()) : '');
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** A time that may be days ago, seen from `now`: "10:38:47" on the same day, "21 Dec 10:38" on another. */
export function when(unixMs, now, seconds = true) {
  if (!known(unixMs)) return UNKNOWN;
  const [d, today] = [new Date(unixMs), new Date(now)];
  return d.toDateString() === today.toDateString() ? clock(unixMs, seconds) : `${d.getDate()} ${MONTHS[d.getMonth()]} ${clock(unixMs, false)}`;
}

// ----------------------------------------------------------------------------------------------------- scales

/** Round numbers from 0 (or `min`) to at least `max`, in at most `n` steps. */
export function ticks(max, n = 4, min = 0) {
  if (!known(max) || !(max > min)) max = min + 1;
  const raw = (max - min) / n;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map(m => m * power).find(s => s >= raw * (1 - 1e-9));
  const first = Math.floor(min / step + 1e-9);
  const last = Math.ceil(max / step - 1e-9);
  // Multiplied, not added up: 0.1 + 0.2 is not 0.3.
  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12)));
}

const MINUTE = 60_000;
const SPANS = [10, 30, 60, 120, 300, 600, 900, 1_800, 3_600, 7_200, 10_800, 14_400, 21_600, 43_200].map(s => s * 1000);

/** Round times of day between two times, at most `n`, and a minute or more apart: a chart writes them without seconds.
 *  `offset` is the time zone's distance from UTC in minutes. */
export function timeTicks(from, to, n, offset = -new Date(to).getTimezoneOffset()) {
  const step = SPANS.find(s => s >= MINUTE && (to - from) / s <= n) ?? 86_400_000;
  const shift = offset * MINUTE;
  const out = [];
  for (let t = Math.ceil((from + shift) / step) * step - shift; t <= to; t += step) out.push(t);
  return out;
}

/** Which values over time a table shows: [the step from one row to the next, the index of the first value of each step, the
 *  newest first]. `every` is how far apart the values are: a table does not promise more rows than there are. */
export function roundTimes(t, from, to, every = 0) {
  const step = SPANS.find(s => s >= every && (to - from) / s <= 120) ?? 86_400_000;
  const rows = new Map();
  t.forEach((at, i) => {
    const slot = Math.floor(at / step);
    // Not later than one value after the round time. A server counts its minutes from its start, so they end at any second.
    if (at % step < Math.max(2_000, every) && !rows.has(slot)) rows.set(slot, i);
  });
  return [step, [...rows.values()].reverse()];
}

/** Maps a range onto another, without leaving it. */
export function scale(d0, d1, r0, r1) {
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
  return v => r0 + (Math.min(Math.max(v, Math.min(d0, d1)), Math.max(d0, d1)) - d0) * k;
}

/** The path of a line that has gaps where nothing is known. A value between two gaps becomes a dot. */
export function linePath(xs, ys, x, y) {
  let d = '';
  let open = false;
  let alone = false;
  for (let i = 0; i < xs.length; i++) {
    if (!known(ys[i])) {
      if (alone) d += 'h0';
      open = alone = false;
      continue;
    }
    d += `${open ? 'L' : 'M'}${round(x(xs[i]))} ${round(y(ys[i]))}`;
    alone = !open;
    open = true;
  }
  return alone ? d + 'h0' : d;
}
const round = v => Math.round(v * 10) / 10;

/** The index of the value nearest to `v` in a list that only grows. */
export function nearest(sorted, v) {
  let lo = 0;
  let hi = sorted.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] <= v) lo = mid;
    else hi = mid;
  }
  return hi > lo && sorted[hi] - v < v - sorted[lo] ? hi : lo;
}

/** The last known value of a list, or null. */
export function last(values) {
  for (let i = values.length - 1; i >= 0; i--) if (known(values[i])) return values[i];
  return null;
}

/** Each value as the mean of itself and the `n - 1` before it, for what comes in bursts. */
export const trailing = (values, n) => values.map((v, i) => (known(v) ? mean(values.slice(Math.max(0, i - n + 1), i + 1)) : null));

/** The mean of what is known in a list, or null. */
export function mean(values) {
  const all = values.filter(known);
  return all.length ? all.reduce((a, b) => a + b, 0) / all.length : null;
}

export const largest = lists => lists.reduce((m, list) => list.reduce((m, v) => (known(v) && v > m ? v : m), m), 0);

/** Moves labels apart that would lie on each other: at least `gap` between two, all within [lo, hi]. */
export function spread(ys, gap, lo, hi) {
  const order = ys.map((y, i) => [y, i]).sort((a, b) => a[0] - b[0]);
  const out = ys.slice();
  let y = lo - gap;
  for (const e of order) y = e[0] = Math.max(e[0], y + gap);
  y = hi + gap;
  for (const e of order.reverse()) y = out[e[1]] = Math.min(e[0], y - gap);
  return out;
}

/** The quantile of a histogram whose buckets are [upper bound, count up to it], as Prometheus computes it. */
export function bucketQuantile(q, buckets) {
  const b = buckets.slice().sort((x, y) => x[0] - y[0]);
  const total = b.length ? b[b.length - 1][1] : 0;
  if (!(total > 0)) return null;
  const rank = q * total;
  const i = b.findIndex(([, n]) => n >= rank);
  if (b[i][0] === Infinity) return i ? b[i - 1][0] : null;
  const [lo, below] = i ? b[i - 1] : [0, 0];
  const n = b[i][1] - below;
  return n > 0 ? lo + ((b[i][0] - lo) * (rank - below)) / n : b[i][0];
}

// ---------------------------------------------------------------------------------------------------- experts

/** Base64 of 32-bit little-endian numbers. */
export function counts(b64) {
  const raw = atob(b64);
  const out = new Uint32Array(raw.length >> 2);
  for (let i = 0; i < out.length; i++) {
    const at = 4 * i;
    out[i] = (raw.charCodeAt(at) | (raw.charCodeAt(at + 1) << 8) | (raw.charCodeAt(at + 2) << 16) | (raw.charCodeAt(at + 3) << 24)) >>> 0;
  }
  return out;
}

/** What the counts of one block say: the routes, how many equally used experts would be as spread out (e^H), how
 *  many had none, and the most used one against an even share. */
export function expertUse(row) {
  let sum = 0;
  let silent = 0;
  let max = 0;
  for (const n of row) {
    sum += n;
    if (n === 0) silent++;
    if (n > max) max = n;
  }
  if (!sum) return { sum, effective: null, silent, load: null };
  let h = 0;
  for (const n of row) if (n) h -= (n / sum) * Math.log(n / sum);
  return { sum, effective: Math.exp(h), silent, load: (max * row.length) / sum };
}

/** How many of the busiest experts of a block take a share `q` of its routes; null if it has none. */
export function busiest(row, q) {
  const sum = row.reduce((a, b) => a + b, 0);
  if (!sum) return null;
  let n = 0;
  let got = 0;
  for (const v of Array.from(row).sort((a, b) => b - a)) {
    if (got >= q * sum) break;
    got += v;
    n++;
  }
  return n;
}

const hex = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16));

/** The colour at `t` (0 to 1) of a ramp of hex colours, as [r, g, b]. */
export function ramp(stops, t) {
  const at = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const i = Math.min(Math.floor(at), stops.length - 2);
  const [a, b] = [hex(stops[i]), hex(stops[i + 1])];
  return a.map((v, k) => Math.round(v + (b[k] - v) * (at - i)));
}

// ----------------------------------------------------------------------------------------------------- memory

/** The cache in RAM is among them where its pool has the place of the slots. */
const STATE = ['kv', 'rings', 'checkpoints', 'pass_records', 'prefix_ram'];

/** Splits a machine's memory into the parts of the bar "Where the memory is": [id, bytes] each. They add up to the
 *  total. On a discrete GPU the device has a memory, and a bar, of its own. */
export function memoryBars(m) {
  const reserved = ids => m.rows.filter(r => r.place === 'device' && ids(r.id)).reduce((n, r) => n + r.reserved_bytes, 0);
  const weights = reserved(id => id === 'weights');
  const state = reserved(id => STATE.includes(id));
  const scratch = reserved(id => id !== 'weights' && !STATE.includes(id));
  const bar = (total, taken, cache, ours) => {
    const other = Math.max(0, taken - ours.reduce((n, [, b]) => n + b, 0));
    const free = Math.max(0, total - taken - cache);
    return { total, parts: [...ours, ['other', other], ...(cache ? [['page_cache', cache]] : []), ['free', free]] };
  };
  const cache = Math.min(m.page_cache_bytes, m.available_bytes);
  const taken = m.total_bytes - m.available_bytes;
  const device = [['weights', weights], ['state', state], ['scratch', scratch]];
  if (!m.vram) return [{ title: null, ...bar(m.total_bytes, taken, cache, device) }];
  return [
    { title: 'GPU', ...bar(m.vram.total_bytes, m.vram.used_bytes, 0, device) },
    { title: 'Host', ...bar(m.total_bytes, taken, cache, []) },
  ];
}

// --------------------------------------------------------------------------------------------------- Drawing

/** The name space of SVG, from the element that is in the page. */
const svgSpace = () => document.getElementById('icons').namespaceURI;
const SVG = new Set(['svg', 'g', 'path', 'line', 'rect', 'circle', 'text', 'use', 'title']);

/** Makes the children of `parent` what `specs` say, and touches only what is different. A spec is a text, or
 *  [tag, attributes, ...children]. Texts go in as text: names from the server cannot become markup. `style` is an
 *  object, set property by property, which the page's policy allows. A `key` keeps an element with its row. */
export function patch(parent, specs) {
  specs = specs.filter(s => s !== null && s !== undefined && s !== false && s !== '');
  let keyed = null;
  let node = parent.firstChild;
  for (const spec of specs) {
    if (typeof spec !== 'object') {
      const text = String(spec);
      if (node && node.nodeType === 3) {
        if (node.data !== text) node.data = text;
      } else {
        node = parent.insertBefore(document.createTextNode(text), node);
      }
      node = node.nextSibling;
      continue;
    }
    const [tag, attrs, ...children] = spec;
    const key = attrs?.key;
    if (key !== undefined && node?.spec?.key !== key) {
      keyed ??= new Map(Array.from(parent.children, c => [c.spec?.key, c]));
      const known = keyed.get(key);
      if (known) node = parent.insertBefore(known, node);
      else node = parent.insertBefore(make(tag), node);
    } else if (!node || node.nodeType !== 1 || node.localName !== tag || node.spec?.key !== key) {
      node = parent.insertBefore(make(tag), node);
    }
    dress(node, attrs ?? {});
    patch(node, children);
    node = node.nextSibling;
  }
  while (node) {
    const next = node.nextSibling;
    node.remove();
    node = next;
  }
}

function make(tag) {
  return SVG.has(tag) ? document.createElementNS(svgSpace(), tag) : document.createElement(tag);
}

function dress(node, attrs) {
  const before = node.spec ?? {};
  for (const name in before) if (!(name in attrs) && name !== 'key') node.removeAttribute(name);
  for (const name in attrs) {
    const v = attrs[name];
    if (name === 'key' || v === before[name]) continue;
    if (name === 'style') for (const p in v) node.style.setProperty(p, v[p]);
    else if (v === null || v === undefined || v === false) node.removeAttribute(name);
    else node.setAttribute(name, v === true ? '' : v);
  }
  node.spec = attrs;
}

/** The one tooltip of the page. It belongs to whom the reader points at, or to whom the last key went. */
const tip = {
  box: null,
  owner: null,
  /** Shows `rows` ([colour class or null, value, name]) under `title`, beside the point (x, y) of the window. */
  show(owner, x, y, title, rows) {
    this.owner = owner;
    const box = (this.box ??= document.getElementById('tip'));
    patch(box, [
      ['p', { class: 'tip-title' }, title],
      ...rows.map(([key, value, name]) => ['p', { class: 'tip-row' }, ['i', { class: key ? `key ${key}` : 'key' }], ['b', null, value], ['span', null, name]]),
    ]);
    box.hidden = false;
    const { offsetWidth: w, offsetHeight: h } = box;
    const left = x + 14 + w > innerWidth - 8 ? x - 14 - w : x + 14;
    box.style.setProperty('left', `${Math.max(8, Math.min(left, innerWidth - w - 8))}px`);
    box.style.setProperty('top', `${Math.max(8, Math.min(y - h / 2, innerHeight - h - 8))}px`);
  },
  hide() {
    this.owner = null;
    if (this.box) this.box.hidden = true;
  },
  /** For whoever does not see it. */
  say(title, rows) {
    document.getElementById('spoken').textContent = `${title}: ` + rows.map(([, value, name]) => `${name} ${value}`).join(', ');
  },
};
export const hideTip = () => tip.hide();

/** Whether the page is dark, by the reader's choice or the system's. */
function isDark() {
  const chosen = document.documentElement.dataset.theme;
  return chosen ? chosen === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
}

let ruler = null;
/** How wide a text is in the font of the charts. */
function textWidth(text) {
  ruler ??= document.createElement('canvas').getContext('2d');
  ruler.font = '12px system-ui, sans-serif';
  return ruler.measureText(text).width;
}

/** A chart in a card: draws when there is something new and the card can be seen, again when its size changes, and
 *  as a table when asked to. Subclasses have `paint(width, height)`, `at(x, y)` and `table()`, `bare()` if they may
 *  have nothing to draw, and `times()` if their values are over time. With the option `height` the chart is at least
 *  that high and takes what its card has. */
class Chart {
  constructor(card, options) {
    this.card = card;
    this.o = options;
    this.data = null;
    this.index = null;
    this.byKeys = false;
    this.tabled = false;
    this.name = card.querySelector('h3').textContent;
    this.plot = card.querySelector('.plot');
    this.plot.tabIndex = 0;
    this.plot.setAttribute('role', 'img');
    if (options.height) {
      this.plot.classList.add('fills');
      this.plot.style.setProperty('--least', `${options.height}px`);
    }
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'quiet';
    button.textContent = 'Table';
    button.setAttribute('aria-pressed', 'false');
    button.setAttribute('aria-label', `${this.name}: show as a table`);
    button.addEventListener('click', () => {
      this.tabled = !this.tabled;
      button.setAttribute('aria-pressed', String(this.tabled));
      button.textContent = this.tabled ? 'Chart' : 'Table';
      card.classList.toggle('tabled', this.tabled);
      this.plot.replaceChildren();
      this.plot.setAttribute('role', this.tabled ? 'region' : 'img');
      this.draw();
    });
    card.querySelector('.card-head').append(button);
    new ResizeObserver(() => this.draw()).observe(this.plot);
    const { plot } = this;
    plot.addEventListener('pointermove', e => this.point(e));
    plot.addEventListener('pointerdown', e => this.point(e));
    plot.addEventListener('pointerleave', () => this.leave());
    plot.addEventListener('blur', () => this.leave());
    plot.addEventListener('keydown', e => this.key(e));
  }

  /** Under a pointer the values of a line pass by. What was reached by keys stays marked while they move on, and so
   *  does an event, whose place in the list means nothing. */
  update(data) {
    const held = this.index !== null && (this.byKeys || this.events) ? this.times?.()[this.index] : undefined;
    this.data = data;
    if (held !== undefined) {
      const times = this.times();
      const i = nearest(times, held);
      if (i < times.length && (this.byKeys || times[i] === held)) this.index = i;
      else this.leave();
    }
    this.draw();
  }

  /** Whether it is a picture now, and one with something on it. */
  live() {
    return Boolean(this.data) && !this.tabled && !this.bare?.();
  }

  draw() {
    const { clientWidth: width, clientHeight: height } = this.plot;
    // Nobody points at a chart that is put away.
    if (!width) this.index = null;
    if (!this.data || !width) return;
    if (this.tabled) {
      const { head, rows, note } = this.table();
      patch(this.plot, [['div', { class: 'scroll' }, table(head, rows, { class: head.length > 4 ? null : 'plain' }, note)]]);
      return;
    }
    if (!this.live()) {
      const text = this.o.nothing ?? 'Nothing in this time.';
      this.plot.setAttribute('aria-label', `${this.name}. ${text}`);
      patch(this.plot, [['p', { class: 'nothing' }, text]]);
      if (this.index !== null) this.leave();
      return;
    }
    const summary = this.summary?.() ?? '';
    this.plot.setAttribute('aria-label', `${this.name}. ${summary} Arrow keys read the values.`);
    this.paint(width, height);
    if (this.index !== null) this.show(this.index, null);
  }

  point(e) {
    if (!this.live()) return;
    this.byKeys = false;
    const box = this.plot.getBoundingClientRect();
    const i = this.at(e.clientX - box.left, e.clientY - box.top);
    if (i === null) this.leave();
    else this.show(i, e);
  }

  leave() {
    this.index = null;
    if (tip.owner === this) tip.hide();
    this.mark(null);
  }

  key(e) {
    if (!this.live()) return;
    const n = this.count();
    const steps = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -(this.across ?? 1), ArrowDown: this.across ?? 1, PageUp: -10, PageDown: 10 };
    let i = this.index;
    if (e.key === 'Escape') return this.leave();
    if (e.key === 'Home') i = 0;
    else if (e.key === 'End') i = n - 1;
    else if (e.key in steps) i = i === null ? n - 1 : i + steps[e.key];
    else return;
    e.preventDefault();
    this.byKeys = true;
    if (n) this.show(Math.min(Math.max(i, 0), n - 1), null, true);
  }

  /** Marks value `i` and says what it is, at the pointer or beside the mark. */
  show(i, pointer, aloud = false) {
    this.index = i;
    const at = this.mark(i);
    // There are fewer values than there were.
    if (!at) return this.leave();
    if (!(pointer || aloud || tip.owner === this)) return;
    const [title, rows] = this.read(i);
    const box = this.plot.getBoundingClientRect();
    tip.show(this, pointer?.clientX ?? box.left + at[0], pointer?.clientY ?? box.top + at[1], title, rows);
    if (aloud) tip.say(title, rows);
  }
}

/** A table: texts to the left, numbers (objects {n: "text"}) to the right. On a narrow screen every row becomes a
 *  block in which each value has its column's name before it and what is not known is left out, unless the table is a
 *  `plain` one. A `wide` one needs blocks earlier, with the names above the values. */
export function table(head, rows, attrs = {}, caption = null) {
  const cell = (v, i, tag = 'td') => {
    const number = v !== null && typeof v === 'object' && !Array.isArray(v) && 'n' in v;
    const what = number ? v.n : v;
    return [tag, { class: [number && 'n', what === UNKNOWN && 'none'].filter(Boolean).join(' ') || null, 'data-name': head[i] || null }, what];
  };
  return ['table', attrs, caption && ['caption', null, caption],
    ['thead', null, ['tr', null, ...head.map((h, i) => ['th', { scope: 'col', class: (rows[0]?.cells ?? rows[0])?.[i]?.n !== undefined ? 'n' : null }, h])]],
    ['tbody', null, ...rows.map(r => ['tr', r.attrs ?? null, ...(r.cells ?? r).map((v, i) => cell(v, i))])]];
}

const PAD = { top: 10, right: 12, bottom: 24, left: 8 };
/** The room that a time of day needs below a chart. */
const HOUR = 57;

/** The frame of a chart with values upwards to at least `top`: the lines of the grid, `n` at most, with their numbers. */
function grid(top, n, axis, width, height) {
  const size = axis.size(top);
  const values = ticks(top / size, n).map(v => v * size);
  const labels = values.map(v => axis.text(v, top));
  const left = PAD.left + Math.max(...labels.map(textWidth)) + 8;
  const y = scale(values[0], values[values.length - 1], height - PAD.bottom, PAD.top);
  const marks = values.flatMap((v, i) => [
    ['line', { class: i ? 'grid' : 'base', x1: left, x2: width - PAD.right, y1: y(v), y2: y(v) }],
    ['text', { class: 'tick', x: left - 8, y: y(v) + 4, 'text-anchor': 'end' }, labels[i]],
  ]);
  return { left, y, marks };
}

/** A limit: a dashed line. Its name and number, which go on top of everything, stand above it unless that is the top of
 *  the chart. */
const limitLine = (l, y, x1, x2) => ['line', { class: 'limit', x1, x2, y1: y(l.value), y2: y(l.value) }];
const limitName = (l, y, x, format) => ['text', { class: 'limit-name over', x, y: y(l.value) + (y(l.value) - PAD.top > 14 ? -5 : 14) }, `${l.name} ${format(l.value)}`];

/** Lines over time.
 *  options: series [{key, name, color}], format (of a value), axis (of the numbers at the side), height, nothing
 *  data: {t: [ms], from, to, every (ms from one value to the next), columns: {key: [values]}, limits: [{name, value}], max} */
export class LineChart extends Chart {
  times() {
    return this.data.t;
  }

  count() {
    return this.data.t.length;
  }

  bare() {
    return this.o.series.every(s => last(this.data.columns[s.key]) === null);
  }

  summary() {
    return this.o.series.map(s => `${s.name} now ${this.o.format(last(this.data.columns[s.key]))}.`).join(' ');
  }

  paint(width, height) {
    const { t, from, to, columns, limits = [] } = this.data;
    const { series, axis = NUMBERS, format } = this.o;
    const lists = series.map(s => columns[s.key]);
    const top = this.data.max ?? Math.max(largest(lists), ...limits.map(l => l.value));
    const { left, y, marks } = grid(top, height < 150 ? 3 : 4, axis, width, height);
    // Room for the names at the ends of the lines.
    const named = series.length > 1;
    const right = named ? Math.max(...series.map(s => textWidth(s.name))) + 20 : PAD.right + 4;
    const x = scale(from, to, left, width - right);
    this.x = x;
    this.y = y;
    const ends = series.map((s, i) => ({ s, v: last(lists[i]) })).filter(e => e.v !== null);
    const at = spread(ends.map(e => y(e.v) + 4), 14, PAD.top + 4, height - PAD.bottom);
    const n = Math.max(2, Math.floor((width - left - right) / HOUR));
    const times = timeTicks(from, to, n).filter(t => x(t) - textWidth('00:00') / 2 > left - 20 && x(t) + 18 < width);
    patch(this.plot, [['svg', { width, height, 'aria-hidden': 'true' },
      ['g', null, ...marks.map(m => (m[0] === 'line' ? ['line', { ...m[1], x2: width - right }] : m))],
      ['g', null, ...times.map(t => ['text', { class: 'tick', x: round(x(t)), y: height - 6, 'text-anchor': 'middle' }, clock(t, false)])],
      ['g', null, ...limits.map(l => limitLine(l, y, left, width - right))],
      ['g', null, ...series.map((s, i) => ['path', { class: `line ${s.color}`, d: linePath(t, lists[i], x, y) }])],
      ['g', null, ...ends.flatMap((e, i) => {
        const j = t.length - 1 - [...lists[series.indexOf(e.s)]].reverse().findIndex(known);
        return [
          ['circle', { class: `dot ${e.s.color}`, cx: round(x(t[j])), cy: round(y(e.v)), r: 4 }],
          named && ['text', { class: 'end', x: round(x(t[j])) + 9, y: at[i] }, e.s.name],
        ];
      })],
      ['g', null, ...limits.map(l => limitName(l, y, left + 4, format))],
      ['g', { class: 'cursor' }],
    ]]);
  }

  at(px) {
    const { t, from, to } = this.data;
    if (!t.length) return null;
    const [a, b] = [this.x(from), this.x(to)];
    return px < a - 12 || px > b + 12 ? null : nearest(t, from + ((px - a) / (b - a)) * (to - from));
  }

  mark(i) {
    const cursor = this.plot.querySelector('.cursor');
    if (!cursor) return null;
    if (i === null || i >= this.count()) return patch(cursor, []), null;
    const { t, columns } = this.data;
    const px = round(this.x(t[i]));
    const height = this.plot.clientHeight;
    const dots = this.o.series.filter(s => known(columns[s.key][i]));
    patch(cursor, [
      ['line', { class: 'hair', x1: px, x2: px, y1: PAD.top, y2: height - PAD.bottom }],
      ...dots.map(s => ['circle', { class: `dot ${s.color}`, cx: px, cy: round(this.y(columns[s.key][i])), r: 4 }]),
    ]);
    return [px, height / 2];
  }

  read(i) {
    const { t, columns, limits = [], from, to } = this.data;
    const rows = this.o.series.map(s => [s.color, this.o.format(columns[s.key][i]), s.name]);
    return [when(t[i], to, to - from <= 15 * MINUTE), [...rows, ...limits.map(l => ['limit-key', this.o.format(l.value), l.name])]];
  }

  table() {
    const { t, columns, from, to, every, limits = [] } = this.data;
    const [step, at] = roundTimes(t, from, to, every);
    const rows = at.map(i => [when(t[i], to, step < MINUTE), ...this.o.series.map(s => ({ n: this.o.format(columns[s.key][i]) }))]);
    const note = [`One row every ${duration(step / 1000)}, the newest first.`, ...limits.map(l => `${l.name}: ${this.o.format(l.value)}.`)].join(' ');
    return { head: ['Time', ...this.o.series.map(s => s.name)], rows, note };
  }
}

/** Columns side by side, each one a sum of parts.
 *  options: series [{key, name, color}], format, axis, height, what (the names are), least (for the axis), newest
 *  (first in the table)
 *  data: {names: [texts for the tooltip], labels: [[index, text]], columns: {key: [values]}} */
export class ColumnChart extends Chart {
  count() {
    return this.data.names.length;
  }

  bare() {
    return !this.count();
  }

  paint(width, height) {
    const { names, labels, columns } = this.data;
    const { series, axis = NUMBERS } = this.o;
    const sums = names.map((_, i) => series.reduce((n, s) => n + (columns[s.key][i] ?? 0), 0));
    const { left, y, marks } = grid(Math.max(largest([sums]), this.o.least ?? 0), 3, axis, width, height);
    const band = (width - PAD.right - left) / names.length;
    // Two pixels between neighbours, as long as they have them to give.
    const thick = Math.min(24, Math.max(1, band - Math.min(2, band / 3)));
    this.band = band;
    this.left = left;
    const base = y(0);
    const bars = names.flatMap((_, i) => {
      let from = 0;
      const parts = series.filter(s => columns[s.key][i] > 0);
      return parts.map((s, k) => {
        const [y0, y1] = [y(from), y((from += columns[s.key][i]))];
        const gap = k ? 2 : 0;
        const h = Math.max(1, y0 - y1 - gap);
        return ['path', { class: `fill ${s.color}`, d: bar(left + i * band + (band - thick) / 2, y0 - gap - h, thick, h, k === parts.length - 1) }];
      });
    });
    let end = -Infinity;
    const below = labels.map(([i, text]) => {
      const half = textWidth(text) / 2;
      const x = Math.min(Math.max(left + (i + 0.5) * band, left + half - 8), width - half);
      // One that would run into the one before it is left out.
      if (x - half < end + 8) return null;
      end = x + half;
      return ['text', { class: 'tick', x: round(x), y: height - 6, 'text-anchor': 'middle' }, text];
    });
    patch(this.plot, [['svg', { width, height, 'aria-hidden': 'true' },
      ['g', null, ...marks],
      ['g', null, ...bars],
      ['g', null, ...below],
      ['line', { class: 'base', x1: left, x2: width - PAD.right, y1: base, y2: base }],
      ['g', { class: 'cursor' }],
    ]]);
  }

  at(px) {
    const i = Math.floor((px - this.left) / this.band);
    return i >= 0 && i < this.count() ? i : null;
  }

  mark(i) {
    const cursor = this.plot.querySelector('.cursor');
    if (!cursor) return null;
    if (i === null || i >= this.count()) return patch(cursor, []), null;
    const height = this.plot.clientHeight;
    patch(cursor, [['rect', { class: 'lift', x: this.left + i * this.band, y: PAD.top, width: this.band, height: height - PAD.bottom - PAD.top }]]);
    return [this.left + (i + 0.5) * this.band, height / 2];
  }

  read(i) {
    const { names, columns } = this.data;
    return [names[i], this.o.series.map(s => [s.color, this.o.format(columns[s.key][i]), s.name])];
  }

  table() {
    const { names, columns } = this.data;
    const rows = names.map((name, i) => [name, ...this.o.series.map(s => ({ n: this.o.format(columns[s.key][i]) }))]);
    if (this.o.newest) rows.reverse();
    return { head: [this.o.what, ...this.o.series.map(s => s.name.replace(/^./, c => c.toUpperCase()))], rows, note: this.o.newest ? 'The newest first.' : null };
  }
}

/** A column with round corners at its end and square ones at the base. */
function bar(x, y, w, h, end) {
  const r = end ? Math.min(4, w / 2, h) : 0;
  return `M${round(x)} ${round(y + h)}V${round(y + r)}q0 ${-r} ${r} ${-r}h${round(w - 2 * r)}q${r} 0 ${r} ${r}V${round(y + h)}z`;
}

/** A dot for every event, over time.
 *  data: {points: [{t, v, name, cells}], from, to, limits}. `cells` are for the table, under the names in `head`. */
export class DotChart extends Chart {
  events = true;

  times() {
    return this.data.points.map(p => p.t);
  }

  count() {
    return this.data.points.length;
  }

  bare() {
    return !this.count();
  }

  paint(width, height) {
    const { points, from, to, limits = [] } = this.data;
    const { axis = NUMBERS, color, format } = this.o;
    const top = Math.max(largest([points.map(p => p.v)]), ...limits.map(l => l.value));
    const { left, y, marks } = grid(top, 3, axis, width, height);
    const x = scale(from, to, left + 6, width - PAD.right - 6);
    Object.assign(this, { x, y });
    const n = Math.max(2, Math.floor((width - left) / HOUR));
    patch(this.plot, [['svg', { width, height, 'aria-hidden': 'true' },
      ['g', null, ...marks],
      ['g', null, ...timeTicks(from, to, n).filter(t => x(t) + 18 < width).map(t => ['text', { class: 'tick', x: round(x(t)), y: height - 6, 'text-anchor': 'middle' }, clock(t, false)])],
      ['g', null, ...limits.map(l => limitLine(l, y, left, width - PAD.right))],
      ['g', null, ...points.map(p => ['circle', { class: `dot ${color}`, cx: round(x(p.t)), cy: round(y(p.v)), r: 4 }])],
      ['g', null, ...limits.map(l => limitName(l, y, left + 4, format))],
      ['g', { class: 'cursor' }],
    ]]);
  }

  at(px, py) {
    let best = null;
    let near = 24 * 24;
    this.data.points.forEach((p, i) => {
      const d = (this.x(p.t) - px) ** 2 + (this.y(p.v) - py) ** 2;
      if (d < near) [near, best] = [d, i];
    });
    return best;
  }

  mark(i) {
    const cursor = this.plot.querySelector('.cursor');
    const p = this.data.points[i ?? -1];
    if (!cursor) return null;
    if (!p) return patch(cursor, []), null;
    const [cx, cy] = [round(this.x(p.t)), round(this.y(p.v))];
    patch(cursor, [['circle', { class: `dot ${this.o.color}`, cx, cy, r: 6 }]]);
    return [cx, cy];
  }

  read(i) {
    const p = this.data.points[i];
    return [when(p.t, this.data.to), [[this.o.color, this.o.format(p.v), p.name]]];
  }

  table() {
    const rows = this.data.points.slice().sort((a, b) => b.t - a.t).map(p => [when(p.t, this.data.to), ...p.cells, { n: this.o.format(p.v) }]);
    return { head: ['Time', ...this.o.head, this.o.what], rows, note: rows.length ? null : this.o.nothing };
  }
}

/** Colours for how much: from "nothing" to "most", and from "less than its share" over "even" to "more". */
const MUCH = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'];
const AGAINST = { light: ['#257de0', '#efefef', '#ec4647'], dark: ['#338ced', '#383838', '#eb6263'] };

/** Which expert of which block does how much. A row per block, and beside it (or below, on a narrow screen) how many
 *  experts share the work.
 *  data: {blocks: [names], experts, counts: Uint32Array, against: bool, usual} */
export class ExpertChart extends Chart {
  count() {
    return this.data.blocks.length * this.data.experts;
  }

  bare() {
    return !this.data.counts.some(Boolean);
  }

  paint(width) {
    const { blocks, experts, counts, against, usual } = this.data;
    const narrow = width < 640;
    const [left, top, row, gap] = [34, 20, 12, 24];
    const tall = blocks.length * row;
    const side = narrow ? width - left : 220;
    const across = Math.floor(narrow ? width - left - 1 : width - left - gap - side);
    this.across = experts;
    Object.assign(this, { left, row, w: across, y0: top });
    const use = blocks.map((_, b) => expertUse(counts.subarray(b * experts, (b + 1) * experts)));
    // The second part: where its bars begin.
    const [x0, y0] = narrow ? [left, top + tall + 58] : [left + across + gap, top];
    const height = narrow ? y0 + tall + 24 : top + tall + 24;
    const bars = scale(0, Math.max(...use.map(u => u.effective ?? 0), usual ?? 0, 1), 0, side - 36);
    const line = usual ? x0 + bars(usual) : -1;
    /** Where the number of a bar begins: behind the bar, and not on the dashed line. */
    const number = v => {
      const x = x0 + bars(v) + 6;
      return round(line > x - 3 && line < x + textWidth(fixed(v)) + 3 ? line + 6 : x);
    };
    const names = (x, y) => blocks.map((b, i) => (i % 3 === 0 ? ['text', { class: 'tick', x: x - 6, y: y + i * row + 10, 'text-anchor': 'end' }, b] : null));
    patch(this.plot, [
      ['div', { class: 'heat', style: { height: `${height}px` } },
        ['canvas', { 'aria-hidden': 'true', style: { left: `${left}px`, top: `${top}px`, width: `${across}px`, height: `${tall}px` } }],
        ['svg', { width, height, 'aria-hidden': 'true' },
          ['text', { class: 'tick', x: 0, y: 12 }, 'Block'],
          ...names(left, top),
          ...[0, 0.25, 0.5, 0.75].map(f => ['text', { class: 'tick', x: left + f * across, y: top + tall + 16 }, f ? fixed(f * experts) : 'Expert 0']),
          ['text', { class: 'tick', x: narrow ? 0 : x0, y: y0 - 8 }, 'Experts that share the work'],
          ...(narrow ? names(x0, y0) : []),
          ...use.map((u, i) => u.effective !== null && ['path', { class: 'fill c-blue', d: sideBar(x0, y0 + i * row + 2, Math.max(1, bars(u.effective)), row - 4) }]),
          ...(usual ? [
            ['line', { class: 'limit', x1: line, x2: line, y1: y0 - 2, y2: y0 + tall + 4 }],
            ['text', { class: 'limit-name', x: line, y: y0 + tall + 16, 'text-anchor': 'middle' }, fixed(usual)],
          ] : []),
          ...use.map((u, i) => u.effective !== null && ['text', { class: 'tick over', x: number(u.effective), y: y0 + i * row + 10 }, fixed(u.effective)]),
          ['g', { class: 'cursor' }],
        ],
      ],
      ['p', { class: 'legend' }, ['span', null, against ? 'An eighth of an even share' : 'No route'], ['canvas', { class: 'strip', width: 120, height: 8, 'aria-hidden': 'true' }],
        ['span', null, against ? '8 times an even share' : `${percent(this.most(use), 1)} of the routes of its block`]],
    ]);
    const [map, strip] = this.plot.querySelectorAll('canvas');
    const dark = isDark();
    const colors = against ? AGAINST[dark ? 'dark' : 'light'] : dark ? MUCH.slice().reverse() : MUCH;
    // One pixel for an expert, or for as many as share a pixel of the screen.
    const each = Math.max(1, Math.ceil(experts / (across * devicePixelRatio)));
    const cells = Math.ceil(experts / each);
    [map.width, map.height] = [cells, blocks.length];
    const ink = map.getContext('2d');
    const image = ink.createImageData(cells, blocks.length);
    const most = this.most(use);
    blocks.forEach((_, b) => {
      for (let c = 0; c < cells; c++) {
        let n = 0;
        const end = Math.min(experts, (c + 1) * each);
        for (let e = c * each; e < end; e++) n += counts[b * experts + e];
        const share = use[b].sum ? n / (end - c * each) / use[b].sum : 0;
        const rgb = ramp(colors, against ? 0.5 + Math.log2(Math.max(share * experts, 1e-9)) / 6 : share / most);
        image.data.set([...rgb, 255], 4 * (b * cells + c));
      }
    });
    ink.putImageData(image, 0, 0);
    const legend = strip.getContext('2d');
    for (let i = 0; i < 120; i++) {
      legend.fillStyle = `rgb(${ramp(colors, i / 119).join(' ')})`;
      legend.fillRect(i, 0, 1, 8);
    }
  }

  /** The share that gets the strongest colour: that of the busiest expert of a middling block. */
  most(use) {
    const loads = use.filter(u => u.load).map(u => u.load / this.data.experts).sort((a, b) => a - b);
    return loads.length ? loads[loads.length >> 1] : 1;
  }

  at(px, py) {
    const [e, b] = [Math.floor(((px - this.left) / this.w) * this.data.experts), Math.floor((py - this.y0) / this.row)];
    return e >= 0 && e < this.data.experts && b >= 0 && b < this.data.blocks.length ? b * this.data.experts + e : null;
  }

  mark(i) {
    const cursor = this.plot.querySelector('.cursor');
    if (!cursor) return null;
    if (i === null || i >= this.count()) return patch(cursor, []), null;
    const [b, e] = [Math.floor(i / this.data.experts), i % this.data.experts];
    const x = this.left + ((e + 0.5) / this.data.experts) * this.w;
    patch(cursor, [['rect', { class: 'ring', x: round(x) - 3, y: this.y0 + b * this.row, width: 6, height: this.row }]]);
    return [x, this.y0 + (b + 0.5) * this.row];
  }

  read(i) {
    const { blocks, experts, counts } = this.data;
    const [b, e] = [Math.floor(i / experts), i % experts];
    const u = expertUse(counts.subarray(b * experts, (b + 1) * experts));
    const share = u.sum ? counts[i] / u.sum : null;
    return [`Block ${blocks[b]}, expert ${e}`, [
      [null, percent(share, 2), 'of the routes of its block'],
      [null, share === null ? UNKNOWN : `${short(share * experts)} ×`, 'an even share'],
      [null, fixed(counts[i]), 'routes'],
    ]];
  }

  table() {
    const { blocks, experts, counts } = this.data;
    const rows = blocks.map((name, b) => {
      const row = counts.subarray(b * experts, (b + 1) * experts);
      const u = expertUse(row);
      return [String(name), { n: fixed(u.sum) }, { n: short(u.effective) }, { n: fixed(busiest(row, 0.5)) }, { n: fixed(busiest(row, 0.9)) },
        { n: u.load === null ? UNKNOWN : `${short(u.load)} ×` }, { n: fixed(u.silent) }];
    });
    return { head: ['Block', 'Routes', 'Experts that share the work', 'Half of the routes go to', '90 % go to', 'Busiest, against an even share', 'Without a route'], rows };
  }
}

/** The kinds of work on a request, and the lanes they are drawn in. */
const LANES = [
  ['queue_wait', 'Waiting', 'c-grey'],
  ['restore', 'Restoring', 'c-aqua'],
  ['prefill_chunk', 'Reading', 'c-orange'],
  ['first_token', 'First token', 'c-blue'],
  ['decode_step', 'Writing', 'c-blue'],
];
const laneName = kind => LANES.find(([k]) => k === kind)?.[1] ?? kind.replace(/^./, c => c.toUpperCase()).replaceAll('_', ' ');

/** What happened to one request from its arrival on: a lane for each kind of work. In the lane of the steps a block is
 *  the taller the longer its step took.
 *  data: {spans: [{kind, at_ms, ms, rows, tokens, streams}], total: ms} */
export class SpanChart extends Chart {
  count() {
    return this.data.spans.length;
  }

  paint(width) {
    const { spans, total } = this.data;
    const kinds = new Set(spans.map(s => s.kind));
    const known = LANES.filter(([kind]) => kinds.has(kind));
    const others = [...kinds].filter(kind => !LANES.some(([k]) => k === kind)).map(kind => [kind, laneName(kind), 'c-grey']);
    let y = 4;
    this.lanes = new Map([...known, ...others].map(([kind, name, color]) => {
      const lane = { name, color, y, h: kind === 'decode_step' ? 76 : 18 };
      y += lane.h + 8;
      return [kind, lane];
    }));
    const height = y + 22;
    const left = Math.max(...[...this.lanes.values()].map(l => textWidth(l.name))) + 12;
    const x = scale(0, total || 1, left, width - 12);
    this.x = x;
    const slowest = largest([spans.filter(s => s.kind === 'decode_step').map(s => s.ms)]) || 1;
    const size = s => {
      const lane = this.lanes.get(s.kind);
      const h = s.kind === 'decode_step' ? Math.max(3, (s.ms / slowest) * lane.h) : lane.h;
      const w = Math.max(1.5, x(s.at_ms + s.ms) - x(s.at_ms) - 0.5);
      return { x: round(x(s.at_ms)), y: round(lane.y + lane.h - h), width: round(w), height: round(h) };
    };
    this.size = size;
    const unit = TIMES.size(total);
    const values = ticks(total / unit, Math.max(2, Math.floor((width - left) / 90))).map(v => v * unit).filter(v => v <= total);
    patch(this.plot, [['svg', { width, height, 'aria-hidden': 'true' },
      ...[...this.lanes.values()].flatMap(l => [
        ['line', { class: 'grid', x1: left, x2: width - 12, y1: l.y + l.h + 0.5, y2: l.y + l.h + 0.5 }],
        ['text', { class: 'tick', x: 0, y: l.y + l.h - 5 }, l.name],
      ]),
      ['g', null, ...spans.map(s => ['rect', { class: `fill ${this.lanes.get(s.kind).color}`, ...size(s) }])],
      ['g', null, ...values.map(v => ['text', { class: 'tick', x: round(x(v)), y: height - 4, 'text-anchor': v ? 'middle' : 'start' }, TIMES.text(v, total)])],
      ['g', { class: 'cursor' }],
    ]]);
  }

  /** The nearest one in the lane that the pointer is in. */
  at(px, py) {
    let best = null;
    let near = 24;
    this.data.spans.forEach((s, i) => {
      const lane = this.lanes.get(s.kind);
      if (py < lane.y - 4 || py >= lane.y + lane.h + 4) return;
      const { x, width } = this.size(s);
      const away = Math.max(x - px, px - x - width, 0);
      if (away < near) [near, best] = [away, i];
    });
    return best;
  }

  mark(i) {
    const cursor = this.plot.querySelector('.cursor');
    const s = this.data.spans[i ?? -1];
    if (!cursor) return null;
    if (!s) return patch(cursor, []), null;
    const box = this.size(s);
    patch(cursor, [['rect', { class: 'ring', x: box.x - 2, y: box.y - 2, width: box.width + 4, height: box.height + 4 }]]);
    return [box.x + box.width, box.y + box.height / 2];
  }

  read(i) {
    const s = this.data.spans[i];
    const lane = this.lanes.get(s.kind);
    return [`${lane.name}, ${ms(s.at_ms)} after it came`, [
      [lane.color, ms(s.ms), 'took'],
      ...(s.rows ? [[null, fixed(s.rows), 'positions read']] : []),
      ...(s.tokens ? [[null, fixed(s.tokens), 'tokens written']] : []),
      ...(s.streams ? [[null, fixed(s.streams), 'streams in the step']] : []),
    ]];
  }

  table() {
    return {
      head: ['What', 'After', 'Took', 'Positions read', 'Tokens written', 'Streams'],
      rows: this.data.spans.map(s => [laneName(s.kind), { n: ms(s.at_ms) }, { n: ms(s.ms) }, { n: fixed(s.rows) }, { n: fixed(s.tokens) }, { n: fixed(s.streams) }]),
    };
  }
}

/** A bar to the right, round at its end. */
function sideBar(x, y, w, h) {
  const r = Math.min(4, h / 2, w);
  return `M${round(x)} ${y}h${round(w - r)}q${r} 0 ${r} ${r}v${h - 2 * r}q0 ${r} ${-r} ${r}h${round(r - w)}z`;
}

// ----------------------------------------------------------------------------- Pieces that are plain elements

/** Ranked bars: [{name, title, value, text, of}] with the largest first, or in the order given. `of` is what was set
 *  aside, drawn as a lighter track behind the bar. */
export function bars(rows) {
  const most = largest([rows.map(r => Math.max(r.of ?? 0, r.value ?? 0))]) || 1;
  return rows.map(r => ['div', { class: 'bar-row', title: r.title ?? null },
    ['span', { class: 'bar-name' }, r.name],
    ['span', { class: 'bar-track' },
      r.of ? ['i', { class: 'bar-of', style: { width: `${(100 * r.of) / most}%` } }] : null,
      ['i', { class: 'bar-fill', style: { width: `${(100 * (r.value ?? 0)) / most}%` } }]],
    ['span', { class: 'bar-text' }, r.text]]);
}

/** One bar of parts: [{name, color, value, text}]. A part says its share if that fits. */
export function segments(parts, width) {
  const all = parts.filter(p => p.value > 0);
  const sum = all.reduce((n, p) => n + p.value, 0) || 1;
  return ['div', { class: 'segments' }, ...all.map(p => {
    const share = p.value / sum;
    const text = percent(share);
    return ['span', { class: `segment ${p.color}`, tabindex: 0, 'aria-label': `${p.name}: ${p.text}, ${text}`, 'data-tip': `${p.name}|${p.text}|${text} of all`, style: { 'flex-grow': String(share) } }, share * width > textWidth(text) + 20 ? text : ''];
  })];
}

/** How much of a limit is used: `share` from 0 to 1, a mark at `mark`, and how bad that is. */
export function meter(share, { mark = null, level = '', label }) {
  const at = v => `${Math.min(Math.max(v ?? 0, 0), 1) * 100}%`;
  return ['div', { class: `meter ${level}`, role: 'meter', 'aria-label': label, 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': known(share) ? Math.round(share * 100) : null },
    ['i', { class: 'meter-fill', style: { width: at(share) } }],
    mark === null ? null : ['i', { class: 'meter-mark', style: { left: at(mark) } }]];
}

/** A small line without axes, beside the number it belongs to: 32 means over the time from `from` to `to`. */
export function sparkline(t, values, from, to, width = 96, height = 24) {
  const n = 32;
  const parts = Array.from({ length: n }, () => []);
  t.forEach((at, i) => parts[Math.min(n - 1, Math.max(0, Math.floor(((at - from) / (to - from)) * n)))].push(values[i]));
  const means = parts.map(mean);
  const all = means.filter(known);
  const [lo, hi] = [Math.min(...all), Math.max(...all)];
  const y = hi > lo ? scale(lo, hi, height - 4, 4) : () => height / 2;
  return ['svg', { class: 'spark', width, height, 'aria-hidden': 'true' }, ['path', { class: 'line c-quiet', d: linePath(means.map((_, i) => i), means, scale(0, n - 1, 2, width - 4), y) }]];
}

/** Lets the elements in `host` that have a `data-tip` say it: a title, and then values with their names, "Waiting|1.2 s|of 4 s". */
export function tipsFor(host) {
  const show = (part, x, y, aloud) => {
    const [title, ...rest] = part.dataset.tip.split('|');
    const color = [...part.classList].find(c => c.startsWith('c-'));
    const rows = [];
    for (let i = 0; i < rest.length; i += 2) rows.push([color, rest[i], rest[i + 1]]);
    tip.show(host, x, y, title, rows);
    if (aloud) tip.say(title, rows);
  };
  host.addEventListener('pointermove', e => {
    const part = e.target.closest('[data-tip]');
    if (part) show(part, e.clientX, e.clientY);
    else tip.hide();
  });
  host.addEventListener('pointerleave', () => tip.hide());
  host.addEventListener('focusin', e => {
    if (!e.target.dataset?.tip) return;
    const box = e.target.getBoundingClientRect();
    show(e.target, box.left + box.width / 2, box.bottom, true);
  });
  host.addEventListener('focusout', () => tip.hide());
}
