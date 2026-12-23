// The whole page without a browser: as much of a document as it uses, with index.html in it, and a server that says what
// a test tells it to. Time goes by only when a test lets it.
import { readFileSync } from 'node:fs';

const read = path => readFileSync(new URL(path, import.meta.url), 'utf8');

// ----------------------------------------------------------------------------------------------- The document

class Node {
  parentNode = null;
  childNodes = [];

  get firstChild() {
    return this.childNodes[0] ?? null;
  }

  get nextSibling() {
    const all = this.parentNode?.childNodes;
    return all?.[all.indexOf(this) + 1] ?? null;
  }

  remove() {
    if (this.parentNode) this.parentNode.childNodes.splice(this.parentNode.childNodes.indexOf(this), 1);
    this.parentNode = null;
  }
}

class Text extends Node {
  nodeType = 3;

  constructor(data) {
    super();
    this.data = data;
  }

  get textContent() {
    return this.data;
  }
}

/** A step of a selector: a tag, #id, .class, [attribute] or [attribute="value"], or several of them. */
const PART = /^([a-z][a-z0-9]*)|#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:="([^"]*)")?\]/g;

class Element extends Node {
  nodeType = 1;
  attributes = new Map();
  listeners = [];
  styles = {};
  value = '';

  constructor(localName, namespaceURI = 'html') {
    super();
    Object.assign(this, { localName, namespaceURI });
    this.style = { setProperty: (name, value) => (this.styles[name] = value) };
    this.dataset = new Proxy({}, {
      get: (_, name) => this.getAttribute(`data-${String(name)}`) ?? undefined,
      set: (_, name, value) => (this.setAttribute(`data-${name}`, value), true),
      deleteProperty: (_, name) => (this.removeAttribute(`data-${name}`), true),
    });
    this.classList = {
      [Symbol.iterator]: () => this.className.split(' ').filter(Boolean)[Symbol.iterator](),
      add: name => this.classList.toggle(name, true),
      contains: name => [...this.classList].includes(name),
      toggle: (name, on) => (this.className = [...[...this.classList].filter(c => c !== name), ...(on ? [name] : [])].join(' ')),
    };
  }

  getAttribute(name) {
    return this.attributes.get(name) ?? null;
  }

  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }

  removeAttribute(name) {
    this.attributes.delete(name);
  }

  get hidden() {
    return this.attributes.has('hidden');
  }

  set hidden(on) {
    if (on) this.setAttribute('hidden', '');
    else this.removeAttribute('hidden');
  }

  get className() {
    return this.getAttribute('class') ?? '';
  }

  set className(names) {
    this.setAttribute('class', names);
  }

  get hash() {
    return this.getAttribute('href') ?? '';
  }

  get children() {
    return this.childNodes.filter(n => n.nodeType === 1);
  }

  insertBefore(node, before) {
    if (node === before) return node;
    node.remove();
    this.childNodes.splice(before ? this.childNodes.indexOf(before) : this.childNodes.length, 0, node);
    node.parentNode = this;
    return node;
  }

  append(...nodes) {
    for (const node of nodes) this.insertBefore(node, null);
  }

  replaceChildren(...nodes) {
    for (const node of this.childNodes.slice()) node.remove();
    this.append(...nodes);
  }

  get textContent() {
    return this.childNodes.map(n => n.textContent).join('');
  }

  set textContent(text) {
    this.replaceChildren(new Text(text));
  }

  /** Whether it can be seen, as far as `hidden` goes. */
  get shown() {
    return !this.hidden && (this.parentNode?.shown ?? true);
  }

  // One size for all: a chart draws nothing in an element without a width.
  get clientWidth() {
    return this.shown ? 640 : 0;
  }

  get clientHeight() {
    return this.shown ? 200 : 0;
  }

  getBoundingClientRect() {
    return { left: 0, top: 0, width: this.clientWidth, height: this.clientHeight, bottom: this.clientHeight };
  }

  getContext() {
    return {
      measureText: text => ({ width: 6 * text.length }), createImageData: (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) }), putImageData() {}, fillRect() {},
    };
  }

  focus() {}

  matches(selector) {
    const is = (e, step) => [...step.matchAll(PART)].every(([, tag, id, name, attribute, value]) => (
      tag ? e.localName === tag : id ? e.getAttribute('id') === id : name ? e.classList.contains(name) : value === undefined ? e.attributes.has(attribute) : e.getAttribute(attribute) === value));
    return selector.split(',').some(one => {
      const steps = one.trim().split(/\s+/);
      if (!is(this, steps.pop())) return false;
      for (let e = this.parentNode; e && steps.length; e = e.parentNode) if (e.nodeType === 1 && is(e, steps[steps.length - 1])) steps.pop();
      return !steps.length;
    });
  }

  closest(selector) {
    return this.matches(selector) ? this : this.parentNode?.closest?.(selector) ?? null;
  }

  querySelectorAll(selector) {
    return this.children.flatMap(e => [...(e.matches(selector) ? [e] : []), ...e.querySelectorAll(selector)]);
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }

  addEventListener(type, listener) {
    this.listeners.push([type, listener]);
  }

  /** Something happens to it, and to all that it is in. */
  fire(type, more = {}) {
    for (let e = this; e; e = e.parentNode) {
      for (const [of, listener] of e.listeners) if (of === type) listener({ type, target: this, currentTarget: e, preventDefault() {}, ...more });
    }
  }

  click() {
    this.fire('click');
    if (this.localName === 'a' && this.hash.startsWith('#')) location.go(this.hash);
  }
}

const TAG = /([^<]+)|<(?:!--[\s\S]*?--|!doctype[^>]*|(\/?)([a-z][a-z0-9]*)((?:\s+[\w:-]+(?:="[^"]*")?)*)\s*(\/?))>/gi;
const ALONE = new Set(['meta', 'link', 'input']);

/** A document with this markup in it. */
function parse(html) {
  const document = new Element('#document');
  const plain = text => text.replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&');
  let at = document;
  for (const [, text, closes, tag, attributes, ends] of html.matchAll(TAG)) {
    if (text) at.append(new Text(plain(text)));
    else if (closes) at = at.parentNode;
    else if (tag) {
      const e = new Element(tag, tag === 'svg' ? 'svg' : at.namespaceURI);
      for (const [, name, value = ''] of attributes.matchAll(/([\w:-]+)(?:="([^"]*)")?/g)) e.setAttribute(name, plain(value));
      at.append(e);
      if (!ends && !ALONE.has(tag)) at = e;
    }
  }
  return Object.assign(document, {
    title: 'sparkplug',
    documentElement: document.querySelector('html'),
    body: document.querySelector('body'),
    getElementById: id => document.querySelector(`#${id}`),
    createElement: tag => new Element(tag),
    createElementNS: (space, tag) => new Element(tag, space),
    createTextNode: text => new Text(text),
  });
}

// ------------------------------------------------------------------------------------------------- The server

export const frame = JSON.parse(read('../../tests/common/appendix_a.json'));
const [GB, TOLD] = [2 ** 30, { p50: 25_600, p95: 26_900, p99: 28_300, max: 41_200, n: 4_360, window_s: 60 }];

/** A server that has been up for three hours, with two slots and a sparse model. */
export const snapshot = (more = {}) => ({
  schema: 1,
  build: { version: '0.1.0', git_sha: '6d795e7c0b1d', started_unix_ms: frame.unix_ms - 11_520_400 },
  engine: {
    model: 'test-model', arch: 'test', recipe: 'a recipe', artifact_uuid: '00', backend: 'reference', residency: 'host', runtime_profile: 'auto', slots: 2, max_concurrency: 2,
    queue_capacity: 8, max_context: 32_768, mtp_k: 2, kv_bytes_per_token: 6_336, kv_bytes_per_slot: 207_618_048, ring_bytes_per_slot: 113_639_424, checkpoint_bytes: GB,
    moe: { blocks: [1, 2], experts: 8, top_k: 2, expert_bytes: 1_000_000 }, draft_row_ms: 1.3, peak_bytes_per_s: 273e9, sustained_bytes_per_s: 233e9,
  },
  weights: {
    file_bytes: 30 * GB, bytes: 29 * GB, tensors: 2, integrity: { matched_at_start: 2, mismatches: 0, passes: 1, last_pass_unix_ms: frame.unix_ms - 60_000 },
    parts: [{ component: 'experts', block: 1, format: 'MXFP4', tensors: 1, bytes: 28 * GB }, { component: 'embedding', block: null, format: 'RAW_BF16', tensors: 1, bytes: GB }],
  },
  frame, recent: [], anomalies: [], series: { sparkplug_telemetry_enabled: 1 },
  ...more,
});

/** One of its requests, over at the time `at` after `age_ms`. */
export const ended = (id, at, more = {}) => ({
  ...frame.requests[0], id, state: 'done', slot: null, submitted_unix_ms: at - (more.age_ms ?? 1_000), age_ms: 1_000, ttft_ms: 40, decode_ms: 900, finish: 'stop', ...more,
});

/** What a server answers. A test changes it at any time. */
class Server {
  constructor(more) {
    Object.assign(this, { snapshot: snapshot(), key: null, full: false, past: { '1s': [], '1m': [] }, late: {}, details: {}, experts: null, findings: null, asked: [], ...more });
  }

  answer(path, headers, signal) {
    this.asked.push(path);
    if (signal?.aborted) throw signal.reason;
    // A browser refuses to send what no header can carry.
    const { authorization } = Object.fromEntries(new Headers(headers));
    const json = (what, status = 200) => new Response(JSON.stringify(what), { status });
    const refuse = (status, code) => json({ error: { type: 'x', param: null, code, message: code } }, status);
    if (this.key !== null && authorization !== `Bearer ${this.key}`) return refuse(401, 'invalid_api_key');
    const [, what, id] = /^(?:v1\/telemetry|debug)\/(\w+)(?:\/(\d+))?/.exec(path);
    if (what === 'stream') {
      if (this.full) return refuse(503, 'too_many_viewers');
      const open = c => {
        this.stream = c;
        signal.addEventListener('abort', () => c.error(signal.reason));
        this.write('hello', this.snapshot);
      };
      return new Response(new ReadableStream({ start: open }));
    }
    if (what === 'snapshot') return json(this.snapshot);
    if (what === 'history') return this.past[path.split('res=')[1]] ? json(this.history(path.split('res=')[1])) : refuse(500, 'internal_error');
    if (what === 'requests') return this.details[id] ? json(this.details[id]) : refuse(404, 'not_found');
    const found = this[what === 'bottlenecks' ? 'findings' : what];
    return found ? json(found) : refuse(404, 'not_found');
  }

  /** The values of `past`, the last of them of this moment or as `late` as that says, in the column of the speed. */
  history(res) {
    const [res_s, values] = [res === '1s' ? 1 : 60, this.past[res]];
    return { schema: 1, res_s, end_unix_ms: values.length ? this.snapshot.frame.unix_ms - (this.late[res] ?? 0) : 0, columns: { decode_tokens_per_s: values } };
  }

  write(name, what) {
    this.stream.enqueue(new TextEncoder().encode(`event: ${name}\ndata: ${JSON.stringify(what)}\n\n`));
  }
}

// --------------------------------------------------------------------------------------------------- The page

const { setImmediate } = globalThis;
const storage = kept => ({ getItem: name => kept[name] ?? null, setItem: (name, value) => (kept[name] = String(value)), removeItem: name => delete kept[name] });
let pages = 0;
let last = null;

/** Opens the page at `hash`, in a tab that has `kept` something. */
export async function open(server = {}, { hash = '', kept = {} } = {}) {
  await last?.hide();
  const document = parse(read('../index.html'));
  const page = Object.assign(new Page(document, new Server(server)), { kept });
  const window = { sessionStorage: storage(kept), localStorage: storage({}) };
  const at = (f, ms = 0, every = null) => (page.timers.set(++page.last, { f, at: page.clock + ms, every }), page.last);
  const globals = {
    document, window, innerWidth: 1_280, innerHeight: 800, devicePixelRatio: 1,
    location: { hash, reload: () => page.reloads++, go: to => page.go(to) },
    performance: { now: () => page.clock },
    console: { ...console, error: e => page.errors.push(e) },
    fetch: async (path, { signal, headers }) => page.server.answer(path, headers, signal),
    requestAnimationFrame: f => at(f),
    setTimeout: at, clearTimeout: id => page.timers.delete(id), setInterval: (f, ms) => at(f, ms, ms),
    addEventListener: (type, f) => document.addEventListener(type, f),
    matchMedia: () => ({ matches: false, addEventListener() {} }), scrollTo() {}, getSelection: () => '', CSS: { escape: text => text },
    ResizeObserver: class { observe() {} },
  };
  for (const name in globals) Object.defineProperty(globalThis, name, { value: globals[name], configurable: true, writable: true });
  last = page;
  await import(`../app.js?page=${++pages}`);
  await page.pass(0);
  return page;
}

class Page {
  timers = new Map();
  last = 0;
  clock = 0;
  reloads = 0;
  /** What went wrong in the page without anybody noticing. */
  errors = [];

  constructor(document, server) {
    Object.assign(this, { document, server });
  }

  /** Lets `ms` go by, and all that is due in that time happen. */
  async pass(ms) {
    const end = this.clock + ms;
    for (;;) {
      // Longer than any chain of promises in the page.
      for (let i = 0; i < 12; i++) await new Promise(done => setImmediate(done));
      const [id, timer] = [...this.timers].filter(([, t]) => t.at <= end).sort(([, a], [, b]) => a.at - b.at)[0] ?? [];
      if (!timer) break;
      this.clock = Math.max(this.clock, timer.at);
      if (timer.every === null) this.timers.delete(id);
      else timer.at += timer.every;
      try {
        timer.f();
      } catch (e) {
        this.errors.push(e);
      }
    }
    this.clock = end;
  }

  /** The server says something on the stream. */
  async say(name, what) {
    this.server.write(name, what);
    await this.pass(0);
  }

  /** `n` seconds with a frame each. `more` is what is new in all of them. */
  async live(n, more = {}) {
    for (let i = 0; i < n; i++) {
      await this.pass(1_000);
      this.age(1_000);
      this.server.snapshot.frame = { ...this.server.snapshot.frame, ...more };
      await this.say('frame', this.server.snapshot.frame);
    }
  }

  /** The time of the server goes on, whether or not somebody looks. */
  age(ms) {
    const { snapshot } = this.server;
    const f = snapshot.frame;
    this.server.snapshot = { ...snapshot, frame: { ...f, seq: f.seq + ms / 250, unix_ms: f.unix_ms + ms, uptime_s: f.uptime_s + ms / 1_000 } };
  }

  /** The tab goes to the background, and nobody looks at it for `ms`. */
  async hide(ms = 0) {
    this.document.hidden = true;
    this.document.fire('visibilitychange');
    this.age(ms);
    await this.pass(Math.min(ms, 1_000));
  }

  async show() {
    this.document.hidden = false;
    this.document.fire('visibilitychange');
    await this.pass(0);
  }

  async go(hash) {
    globalThis.location.hash = hash;
    this.document.fire('hashchange');
    await this.pass(0);
  }

  find(selector) {
    return this.document.querySelector(selector);
  }

  async press(selector) {
    this.find(selector).click();
    await this.pass(0);
  }

  /** What can be read there. */
  text(selector) {
    const seen = n => (n.nodeType === 3 ? n.data : n.hidden ? '' : n.childNodes.map(seen).join(''));
    const e = this.find(selector);
    return e?.shown ? seen(e) : '';
  }

  /** The rows of a table, each a list of texts. */
  rows(selector) {
    return this.find(selector).querySelectorAll('tbody tr').map(row => row.children.map(cell => cell.textContent));
  }
}
