// The stream, the reconnecting, and what the page keeps. Run with `node --test crates/sparkplug-dashboard/assets/test/`.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import test from 'node:test';
import * as app from '../app.js';

const bytes = text => new TextEncoder().encode(text);
const frame = JSON.parse(readFileSync(new URL('../../tests/common/appendix_a.json', import.meta.url), 'utf8'));

// ------------------------------------------------------------------------------------------ The stream of events

const STREAM = [
  ': a comment, to keep the connection awake\n',
  'id: 4711\nevent: hello\ndata: {"model":"Čapek 🤖"}\n\n',
  'event: frame\rdata: {"seq":1}\r\r',
  'event: frame\r\ndata: {"a":\r\ndata: 1}\r\n\r\n',
  'data\ndata:\ndata:  two spaces\n\n',
  'event: nothing\n\n',
  'retry: 10\nunknown: field\nevent:bye\ndata:{"reason":"stopped"}\n\n',
  'event: frame\ndata: {"cut": "off',
].join('');
const EVENTS = [
  { name: 'hello', data: '{"model":"Čapek 🤖"}' },
  { name: 'frame', data: '{"seq":1}' },
  { name: 'frame', data: '{"a":\n1}' },
  { name: 'message', data: '\n\n two spaces' },
  { name: 'bye', data: '{"reason":"stopped"}' },
];

test('the events are the same wherever the bytes are cut', () => {
  const all = bytes(STREAM);
  assert.deepEqual(new app.EventReader().push(all), EVENTS, 'in one piece');
  for (let cut = 0; cut <= all.length; cut++) {
    const reader = new app.EventReader();
    assert.deepEqual([...reader.push(all.slice(0, cut)), ...reader.push(all.slice(cut))], EVENTS, `cut at byte ${cut}`);
  }
  for (const size of [1, 2, 3, 7]) {
    const reader = new app.EventReader();
    const got = [];
    for (let i = 0; i < all.length; i += size) got.push(...reader.push(all.slice(i, i + size)));
    assert.deepEqual(got, EVENTS, `in pieces of ${size}`);
  }
});

test('an event comes with its last byte, and not before', () => {
  const reader = new app.EventReader();
  assert.deepEqual(reader.push(bytes('event: frame\ndata: 1\n')), []);
  assert.deepEqual(reader.push(bytes('\n')), [{ name: 'frame', data: '1' }]);
  assert.deepEqual(reader.push(bytes('\ufeffdata: 2\n\n')), [], 'a byte order mark counts only at the beginning');
  assert.deepEqual(new app.EventReader().push(bytes('\ufeffdata: 2\n\n')), [{ name: 'message', data: '2' }]);
});

test('the next try comes after 1, 2, 4, 8 and then always 15 s', () => {
  const backoff = new app.Backoff(() => 0);
  const next = n => Array.from({ length: n }, () => backoff.next() / 1_000);
  assert.deepEqual(next(7), [1, 2, 4, 8, 15, 15, 15]);
  backoff.reset();
  assert.deepEqual(next(2), [1, 2]);
  for (let i = 0; i < 2_000; i++) assert.ok(backoff.next() <= 15_000);
});

test('a try waits for as long as the server asks, and up to a quarter longer', () => {
  const first = (chance, asked) => new app.Backoff(() => chance).next(asked);
  assert.deepEqual([first(0), first(0.5), first(1)], [1_000, 1_125, 1_250]);
  assert.deepEqual([first(0, 5_000), first(1, 5_000), first(0, 200)], [5_000, 6_250, 1_000], 'never less than the server asks for');
  const pages = Array.from({ length: 100 }, () => new app.Backoff().next());
  assert.ok(pages.every(wait => wait >= 1_000 && wait <= 1_250));
  assert.ok(new Set(pages.map(Math.round)).size > 30, 'pages that lost the server together do not come back together');
});

/** A server that plays `answers` one after the other, and a clock that does not wait. An answer is 'down', or
 *  {status, headers, body} in which the body is a text, an object, or a list of texts that end with the connection, or
 *  with 'open' stay. A number among them is so many ms that go by. */
function play(answers, options = {}) {
  const log = [];
  let now = 0;
  const link = new app.Link({
    silence: 40,
    chance: () => 0,
    check: () => true,
    ...options,
    clock: () => now,
    async get(path, signal) {
      log.push(`GET ${path.replace('v1/telemetry/', '')} at ${now / 1_000}`);
      const next = answers.shift();
      if (!next) {
        link.close();
        throw new Error('nothing more is planned');
      }
      if (next === 'down') throw new TypeError('NetworkError');
      const { status = 200, headers, body } = next;
      if (!Array.isArray(body)) return new Response(typeof body === 'string' ? body : JSON.stringify(body), { status, headers });
      const pieces = body.slice();
      return new Response(new ReadableStream({
        pull(c) {
          while (typeof pieces[0] === 'number') now += pieces.shift();
          if (!pieces.length) return c.close();
          if (pieces[0] === 'open') {
            signal.addEventListener('abort', () => c.error(new Error('aborted')));
            return new Promise(() => {});
          }
          c.enqueue(bytes(pieces.shift()));
        },
      }, { highWaterMark: 0 }), { status, headers });
    },
    async wait(time) {
      now += time;
    },
    event(name, data) {
      log.push(`${name} ${data.frame?.seq ?? data.seq ?? ''}`.trim());
    },
    state(state, more) {
      log.push(`-> ${state}${more.garbled ? ' (garbled)' : ''}${more.reason ? ` (${more.reason})` : ''}${more.why ? `: ${more.why}` : ''}${more.wait ? `, ${more.wait / 1_000} s` : ''}`);
    },
  });
  return new Promise(done => {
    const close = link.close.bind(link);
    link.close = () => {
      close();
      done(log);
    };
    link.open();
  });
}

const snapshot = (seq, state = 'busy') => ({ build: { git_sha: 'a' }, frame: { seq, state } });
const hello = (seq, state) => `event: hello\ndata: ${JSON.stringify(snapshot(seq, state))}\n\n`;
const one = seq => `event: frame\ndata: {"seq":${seq}}\n\n`;
const bye = reason => `event: bye\ndata: {"reason":"${reason}"}\n\n`;
const refusal = (code, message) => ({ error: { type: 'x', param: null, code, message } });

/** How long the page waited each time it had lost the connection. */
const waits = log => log.filter(line => line.startsWith('-> lost')).map(line => Number(/([\d.]+) s$/.exec(line)[1]));

test('a connection that breaks is opened again, later each time, and at once again after one that has lasted', async () => {
  const log = await play(['down', 'down', { status: 502, body: 'Bad Gateway' }, { body: [hello(1), 10_000, one(2), 5_000, one(3)] }, 'down', { body: [hello(9)] }]);
  assert.deepEqual(log, [
    '-> connecting', 'GET stream at 0', '-> lost, 1 s',
    '-> connecting', 'GET stream at 1', '-> lost, 2 s',
    '-> connecting', 'GET stream at 3', '-> lost, 4 s',
    '-> connecting', 'GET stream at 7', '-> live', 'hello 1', 'frame 2', 'frame 3', '-> lost, 1 s',
    '-> connecting', 'GET stream at 23', '-> lost, 2 s',
    '-> connecting', 'GET stream at 25', '-> live', 'hello 9', '-> lost, 4 s',
    '-> connecting', 'GET stream at 29', '-> closed',
  ]);
});

test('a stream that breaks soon after its hello counts as one that never came', async () => {
  const streams = (n, ...pieces) => Array.from({ length: n }, (_, i) => ({ body: [hello(i), ...pieces] }));
  assert.deepEqual(waits(await play(streams(7))), [1, 2, 4, 8, 15, 15, 15]);
  assert.deepEqual(waits(await play(streams(7, 14_900, one(1)))), [1, 2, 4, 8, 15, 15, 15]);
  // A second hello is not a new stream.
  assert.deepEqual(waits(await play(streams(3, 14_000, hello(1), 2_000, one(2)))), [1, 1, 1]);
});

test('a server that asks for time gets it, up to a minute', async () => {
  const busy = (after, body = 'busy') => ({ status: 503, headers: { 'retry-after': after }, body });
  assert.deepEqual(waits(await play([busy('20'), busy('soon'), busy('86400'), busy('-7'), busy('3')])), [20, 2, 60, 8, 15]);
  const full = refusal('too_many_viewers', '8 are watching');
  const log = await play([busy('5', full), 'down', busy('12', full), 'down', { status: 503, body: full }, 'down']);
  assert.deepEqual(log.filter(line => line.startsWith('GET stream')), ['GET stream at 0', 'GET stream at 5', 'GET stream at 17', 'GET stream at 22']);
});

test('every pause may be a quarter longer, also those between two looks', async () => {
  const full = { status: 503, body: refusal('too_many_viewers', '8 are watching') };
  const log = await play(['down', full, 'down', { body: [hello(1), bye('draining')] }, 'down', { body: snapshot(3) }], { chance: () => 1 });
  assert.deepEqual(log.filter(line => line.startsWith('GET')), [
    'GET stream at 0', 'GET stream at 1.25', 'GET snapshot at 1.25', 'GET stream at 7.5', 'GET snapshot at 10', 'GET snapshot at 12.5', 'GET stream at 12.5',
  ]);
});

test('a connection that has gone silent counts as broken', async () => {
  assert.deepEqual(await play([{ body: [hello(1), 'open'] }]), [
    '-> connecting', 'GET stream at 0', '-> live', 'hello 1', '-> lost, 1 s', '-> connecting', 'GET stream at 1', '-> closed',
  ]);
});

test('after a goodbye the page asks for the snapshot every two seconds until a server is back', async () => {
  const log = await play([
    { body: [hello(1), bye('draining') + one(99)] },
    'down', { status: 503, body: 'starting' }, { body: snapshot(1, 'draining') }, 'down', { body: snapshot(3, 'starting') },
    { body: [hello(3, 'ready')] },
  ]);
  assert.deepEqual(log, [
    '-> connecting', 'GET stream at 0', '-> live', 'hello 1', '-> gone (draining)',
    // Nobody answers: it has stopped. A proxy that answers for it does not know.
    'GET snapshot at 2', '-> gone (stopped)', 'GET snapshot at 4', 'GET snapshot at 6', 'hello 1', 'GET snapshot at 8', '-> gone (stopped)',
    'GET snapshot at 10', 'hello 3',
    '-> connecting', 'GET stream at 10', '-> live', 'hello 3', '-> lost, 1 s', '-> connecting', 'GET stream at 11', '-> closed',
  ]);
});

test('an engine that has failed is looked at until another one runs', async () => {
  const log = await play([{ body: [hello(1, 'failed') + bye('failed')] }, { body: snapshot(1, 'failed') }, { body: snapshot(5, 'ready') }]);
  assert.deepEqual(log, [
    '-> connecting', 'GET stream at 0', '-> live', 'hello 1', '-> gone (failed)',
    'GET snapshot at 2', 'hello 1', 'GET snapshot at 4', 'hello 5', '-> connecting', 'GET stream at 4', '-> closed',
  ]);
});

test('a server that wants a key is not asked again before there is one', async () => {
  const states = [];
  const asked = [];
  let key = null;
  let open;
  const link = new app.Link({
    check: () => true,
    async get(path) {
      asked.push(key);
      return key === 'right' ? new Response(new ReadableStream({ start: c => c.enqueue(bytes(hello(1))) })) : new Response(JSON.stringify(refusal('invalid_api_key', 'no')), { status: 401 });
    },
    event() {},
    state(state) {
      states.push(state);
      if (state === 'key' || state === 'live') open?.();
    },
  });
  for (key of [null, 'wrong', 'right']) {
    const settled = new Promise(done => (open = done));
    link.open();
    link.open();
    await settled;
  }
  link.close();
  assert.deepEqual([asked, states], [[null, 'wrong', 'right'], ['connecting', 'key', 'connecting', 'key', 'connecting', 'live', 'closed']]);
});

test('a ninth page looks at the snapshot instead, and gets the next place that is free', async () => {
  const full = { status: 503, body: refusal('too_many_viewers', '8 are watching') };
  assert.deepEqual(await play([full, { body: snapshot(4) }, full, 'down', { body: [hello(9)] }]), [
    '-> connecting', 'GET stream at 0', '-> full', 'GET snapshot at 0', 'hello 4',
    'GET stream at 5', '-> full', 'GET snapshot at 5',
    'GET stream at 10', '-> live', 'hello 9', '-> lost, 1 s', '-> connecting', 'GET stream at 11', '-> closed',
  ]);
});

test('a refusal is passed on in the words of the server', async () => {
  const log = await play([{ status: 403, body: refusal('host_not_allowed', 'set --api-key') }]);
  assert.deepEqual(log.slice(0, 3), ['-> connecting', 'GET stream at 0', '-> lost: set --api-key, 1 s']);
});

test('what nobody can read ends the stream, and the page says so', async () => {
  const check = (name, what) => name !== 'frame' || what?.seq > 0;
  for (const data of ['{"seq":', '', 'NaN', '{"seq":Infinity}', '<html>', 'null', '{}', '[]', '"text"']) {
    const log = await play([{ body: [hello(1), one(2), `event: frame\ndata: ${data}\n\n`, one(3)] }, { body: [hello(4)] }], { check });
    assert.deepEqual(log, [
      '-> connecting', 'GET stream at 0', '-> live', 'hello 1', 'frame 2', '-> lost (garbled), 1 s',
      '-> connecting', 'GET stream at 1', '-> live', 'hello 4', '-> lost, 2 s', '-> connecting', 'GET stream at 3', '-> closed',
    ], data);
  }
  // Somebody else answers: a proxy whose user has to sign in again, or one that has nothing to say.
  for (const body of ['<!doctype html>\n<title>Sign in</title>\n', '', [one(1)]]) {
    assert.deepEqual((await play([{ body }], { check })).slice(0, 5).filter(line => line.startsWith('->')), ['-> connecting', '-> lost (garbled), 1 s', '-> connecting']);
  }
});

test('a server that is back and speaks another language is not taken for one that has stopped', async () => {
  const check = name => name !== 'hello';
  assert.deepEqual(await play([{ body: [bye('stopped')] }, { body: snapshot(1) }, { body: [hello(1)] }], { check }), [
    '-> connecting', 'GET stream at 0', '-> gone (stopped)', 'GET snapshot at 2', '-> connecting', 'GET stream at 2', '-> lost (garbled), 1 s',
    '-> connecting', 'GET stream at 3', '-> closed',
  ]);
});

test('the page looks at each frame before it takes the place of the last', async () => {
  const say = (name, what) => `event: ${name}\ndata: ${JSON.stringify(what)}\n\n`;
  const whole = { build: {}, engine: {}, series: {}, recent: [], anomalies: [], frame };
  const pieces = [say('hello', whole), say('frame', { ...frame, seq: 7 }), say('series', {}), say('frame', { ...frame, seq: 8, decode: undefined })];
  // The link is given no other check, as by the page.
  const log = await play([{ body: pieces }], { check: undefined });
  assert.deepEqual(log.slice(2, 7), ['-> live', `hello ${frame.seq}`, 'frame 7', 'series', '-> lost (garbled), 1 s']);
});

/** For tests that would otherwise wait for ever if the page did. */
const STUCK = { timeout: 5_000 };

/** An answer that never comes, or that stops in the middle. It ends with its request, as that of a browser does. */
const never = signal => new Promise((_, fail) => signal.addEventListener('abort', () => fail(signal.reason)));
const half = signal => new Response(new ReadableStream({
  start(c) {
    c.enqueue(bytes('{"frame":'));
    signal.addEventListener('abort', () => c.error(signal.reason));
  },
}));

test('a snapshot that does not come is asked for again, and the request for it ends', STUCK, async t => {
  // Node does not wait for the timers of a signal.
  const awake = setInterval(() => {}, 1_000);
  t.after(() => clearInterval(awake));
  const requests = [];
  await new Promise(done => {
    const link = new app.Link({
      check: () => true,
      silence: 20,
      wait: async () => {},
      async get(path, signal) {
        requests.push({ path, signal });
        if (requests.length === 1) return new Response(hello(1) + bye('stopped'));
        if (requests.length === 2) return never(signal);
        if (requests.length === 3) return half(signal);
        if (path.endsWith('snapshot')) return new Response(JSON.stringify(snapshot(1)));
        link.close();
        done();
        return never(signal);
      },
      event() {},
      state() {},
    });
    link.open();
  });
  assert.deepEqual(requests.map(r => r.path.split('/').pop()), ['stream', 'snapshot', 'snapshot', 'snapshot', 'stream']);
  assert.deepEqual(requests.map(r => r.signal.aborted), [true, true, true, true, true], 'none is left behind');
});

test('a request that gets no answer, or half of one, is given up', STUCK, async t => {
  const closed = new Set();
  const server = createServer((req, res) => {
    res.on('close', () => closed.add(req.url));
    if (req.url === '/half') res.write('{"a":');
    if (req.url === '/key') res.end(JSON.stringify([req.headers.authorization ?? null]));
    if (req.url === '/later') setTimeout(() => res.end('7'), 150);
  });
  await new Promise(done => server.listen(0, 'localhost', done));
  t.after(() => {
    server.closeAllConnections();
    server.close();
  });
  const at = path => `http://localhost:${server.address().port}${path}`;
  const impatient = app.asker(() => null, 50);
  await assert.rejects(impatient(at('/none')), { name: 'TimeoutError' });
  await assert.rejects(impatient(at('/half')).then(answer => answer.json()), { name: 'TimeoutError' });
  // Whoever has a signal of their own, or wants none, waits for as long as it takes.
  assert.equal(await (await impatient(at('/later'), null)).json(), 7);
  assert.equal(await (await impatient(at('/later'), new AbortController().signal)).json(), 7);
  assert.deepEqual([...closed].sort(), ['/half', '/later', '/none'], 'the server knows of it too');
  let key = null;
  const get = app.asker(() => key);
  assert.deepEqual(await (await get(at('/key'))).json(), [null]);
  key = 's3cret';
  assert.deepEqual(await (await get(at('/key'))).json(), ['Bearer s3cret']);
});

test('a key that no request can carry is not sent, and is not the right one', async t => {
  const sent = [];
  t.mock.method(globalThis, 'fetch', async (_, { headers }) => {
    sent.push(new Headers(headers).get('authorization'));
    return new Response('{}');
  });
  const status = async key => (await app.asker(() => key)('v1/telemetry/snapshot')).status;
  for (const key of ['s3crét', 's3cret–', '🔑', 's3\u0000cret', 's3\ncret', '\u007f']) assert.equal(await status(key), 401, JSON.stringify(key));
  assert.deepEqual(sent, []);
  // All that a server takes for a key.
  for (const key of ['s3cret', '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~', 'two words', null, '']) assert.equal(await status(key), 200);
  assert.deepEqual(sent, ['Bearer s3cret', 'Bearer !"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~', 'Bearer two words', null, null]);
});

test('a page that is closed says and asks nothing more', async () => {
  const log = [];
  let ended = null;
  const link = new app.Link({
    check: () => true,
    get: async (path, signal) => {
      log.push(path);
      signal.addEventListener('abort', () => (ended = path));
      return new Response(new ReadableStream({ start: c => c.enqueue(bytes(hello(1))) }));
    },
    event: name => log.push(name),
    state: state => {
      log.push(state);
      if (state === 'live') setTimeout(() => link.close());
    },
  });
  link.open();
  await new Promise(done => setTimeout(done, 60));
  assert.deepEqual(log, ['connecting', 'v1/telemetry/stream', 'live', 'hello', 'closed']);
  assert.equal(ended, 'v1/telemetry/stream', 'the request has been ended too');
});

test('a mistake of the page does not end the connection', async t => {
  const said = t.mock.method(console, 'error', () => {});
  let states = [];
  const link = new app.Link({
    check: () => true,
    get: async () => new Response(new ReadableStream({ start: c => c.enqueue(bytes(hello(1) + one(2))) })),
    event: name => {
      if (name === 'hello') throw new Error('a mistake');
      link.close();
    },
    state: state => states.push(state),
  });
  link.open();
  await new Promise(done => setTimeout(done, 30));
  assert.deepEqual(states, ['connecting', 'live', 'closed']);
  assert.equal(said.mock.callCount(), 1);
});

// ------------------------------------------------------------------------------------------------ What is kept

test('a frame has all 24 columns of the history', () => {
  const before = { ...frame, unix_ms: frame.unix_ms - 1_000, prefill: { ...frame.prefill, restored_total: frame.prefill.restored_total - 6_080 } };
  assert.deepEqual(app.sample(frame, before), {
    decode_tokens_per_s: 165.3, prefill_tokens_per_s: null, restored_tokens_per_s: 6_080, decode_busy_ratio: 0.85, prefill_busy_ratio: 0.14, acceptance: 0.558,
    tokens_per_step: 2.12, streams_per_step: 1.93, active: 2, queued: 1, ttft_p50_us: 43_000, ttft_p95_us: 1_412_000, itl_p50_us: 25_600, itl_p95_us: 26_900,
    itl_p99_us: 28_300, available_bytes: 65_699_999_744, kv_used_bytes: 71_280_000, host_anon_bytes: 412_000_256, page_cache_bytes: 36_099_999_744,
    bandwidth_bytes_per_s: 195e9, temperature_c: 61, power_w: 58.5, sm_clock_mhz: 2_400, utilization: 0.96,
  });
  // Without time between them there is no rate, whatever was counted.
  for (const ms of [0, 5_000]) {
    for (const restored of [0, 6_080]) {
      const later = { ...before, unix_ms: frame.unix_ms + ms, prefill: { ...frame.prefill, restored_total: frame.prefill.restored_total - restored } };
      assert.equal(app.sample(frame, later).restored_tokens_per_s, null, `${restored} tokens in ${-ms} ms`);
    }
  }
  // A server without sensors that has done nothing yet.
  const bare = app.sample({ ...frame, gpu: null, bandwidth: null, latency: { itl_us: null, ttft_us: {}, steps: [] }, memory: { ...frame.memory, rows: [] } }, null);
  for (const name of ['temperature_c', 'bandwidth_bytes_per_s', 'itl_p99_us', 'ttft_p50_us', 'kv_used_bytes', 'restored_tokens_per_s']) assert.equal(bare[name], null, name);
});

test('the page can work with a frame, and with nothing else in its place', () => {
  const whole = { build: { git_sha: 'a' }, engine: { model: 'm' }, series: {}, recent: [], anomalies: [], frame };
  assert.ok(app.legible('frame', frame) && app.legible('hello', whole));
  // What a server cannot know, or would not be a number, is null.
  const bare = {
    ...frame, gpu: null, bandwidth: null, uptime_s: null, latency: { itl_us: null, ttft_us: {}, steps: [] }, memory: { ...frame.memory, rows: [] },
    decode: { ...frame.decode, tokens_per_s: { now: null, ewma10: null, mean60: null } },
  };
  assert.ok(app.legible('frame', bare) && app.legible('hello', { ...whole, frame: bare }));
  const others = [
    undefined, null, 7, 'text', true, [], {}, whole, { ...frame, decode: null }, { ...frame, latency: {} }, { ...frame, memory: { rows: null } },
    { ...frame, unix_ms: null }, { ...frame, unix_ms: String(frame.unix_ms) }, { ...frame, state: null },
  ];
  for (const other of others) {
    assert.equal(app.legible('frame', other), false, JSON.stringify(other)?.slice(0, 80));
    assert.equal(app.legible('hello', { ...whole, frame: other }), false);
  }
  for (const part in whole) assert.equal(app.legible('hello', { ...whole, [part]: null }), false, part);
  for (const other of [null, 7, 'text', [], {}, frame]) assert.equal(app.legible('hello', other), false);
  // On these nothing hangs, and there may be new ones.
  for (const name of ['series', 'anomaly', 'done', 'bye', 'some_day']) assert.ok(app.legible(name, {}));
});

const history = (end_unix_ms, values, res_s = 1) => ({ schema: 1, res_s, end_unix_ms, columns: { a: values } });

test('the past has a row for each second, a gap where nothing is known, and an end', () => {
  const past = new app.Past(1_000, 5, ['a']);
  assert.ok(past.add(10_100, { a: 1 }));
  assert.ok(!past.add(10_900, { a: 2 }), 'one a second');
  assert.ok(past.add(11_050, { a: 3 }) && past.add(12_000, {}));
  assert.deepEqual([past.t, past.columns.a], [[10_100, 11_050, 12_000], [1, 3, null]]);
  past.add(20_000, { a: 7 });
  assert.deepEqual([past.t, past.columns.a], [[10_100, 11_050, 12_000, 13_000, 20_000], [1, 3, null, null, 7]], 'no line across the time that was missed');
  past.add(21_000, { a: 8 });
  assert.deepEqual([past.t.length, past.t[0], past.columns.a], [5, 11_050, [3, null, null, 7, 8]]);
  past.add(21_000 - 3_600_000, { a: 9 });
  assert.deepEqual(past.columns.a, [9], 'a clock that was set back begins again');
});

test('a history takes the place of what is as old, and leaves what is newer', () => {
  const past = new app.Past(1_000, 5, ['a', 'b']);
  for (const [t, a] of [[7_000, 70], [8_000, 80], [9_000, 90], [10_000, 100]]) past.add(t, { a, b: a });
  past.fill(history(8_600, [5, 6, null, 8]));
  assert.deepEqual(past.t, [5_600, 6_600, 7_600, 8_600, 10_000], 'the row of the same second is not there twice');
  assert.deepEqual(past.columns, { a: [5, 6, null, 8, 100], b: [null, null, null, null, 100] });
  past.fill(history(12_000, [1, 2, 3, 4, 5, 6, 7]));
  assert.deepEqual([past.t[0], past.columns.a, past.columns.b], [8_000, [3, 4, 5, 6, 7], [null, null, null, null, null]]);
});

test('the server is asked for a past only once it has more of it', () => {
  const past = new app.Past(60_000, 5, ['a']);
  assert.ok(past.lags(0), 'there was no answer yet');
  past.fill(history(120_000, [1, 2], 60));
  assert.deepEqual([past.lags(119_000), past.lags(179_999), past.lags(180_000)], [false, false, true]);
  // Rows of the page's own do not make up for those of the server.
  past.add(180_000, { a: 3 });
  assert.ok(past.lags(185_000));
  past.fill(history(180_500, [1, 2, 3], 60));
  assert.ok(!past.lags(185_000));
  past.add(180_000 - 3_600_000, { a: 9 });
  assert.ok(past.lags(180_000 - 3_600_000), 'nor is an answer worth anything after the clock was set back');
});

test('a copy of the past stays as it is', () => {
  const past = new app.Past(1_000, 3, ['a']);
  assert.deepEqual(past.copy(), past);
  past.fill(history(3_000, [1, 2, 3]));
  const copy = past.copy();
  assert.deepEqual(copy, past);
  past.add(4_000, { a: 4 });
  assert.deepEqual([copy.t, copy.columns.a], [[1_000, 2_000, 3_000], [1, 2, 3]]);
  assert.deepEqual([past.t, past.columns.a], [[2_000, 3_000, 4_000], [2, 3, 4]]);
  past.clear();
  assert.deepEqual(copy.columns.a, [1, 2, 3]);
});

test('a part of the past, and all of it in one row', () => {
  const past = new app.Past(1_000, 100, ['a', 'b', 'itl_p99_us']);
  for (let s = 1; s <= 10; s++) past.add(s * 1_000, { a: s, b: s % 2 ? null : s, itl_p99_us: s % 2 ? 100 * s : null });
  assert.deepEqual(past.between(3_000, 5_000, ['a']), { t: [3_000, 4_000, 5_000], columns: { a: [3, 4, 5] } });
  assert.deepEqual(past.between(11_000, 12_000, ['a']), { t: [], columns: { a: [] } });
  assert.deepEqual(past.between(0, 99_000).t.length, 10);
  assert.deepEqual(past.row(3_000, 6_000), { a: 4.5, b: 5, itl_p99_us: 500 }, 'the mean, but of a percentile the last');
  assert.deepEqual(past.row(3_000, 3_000), { a: 3, b: null, itl_p99_us: 300 });
  assert.deepEqual(past.row(11_000, 12_000), { a: null, b: null, itl_p99_us: null });
});

test('counters become what happened in the last minute', () => {
  const key = 'sparkplug_head_audits_total';
  const c = new app.Counters();
  assert.deepEqual([c.since().rise(key), c.since().rate(key), c.since().seconds], [null, null, null]);
  c.add(0, { [key]: 100, sparkplug_queue_depth: 3 });
  assert.equal(c.since().rise(key), null, 'one value says nothing about a rate');
  for (let t = 2; t <= 200; t += 2) c.add(t * 1_000, { [key]: 100 + 5 * t, ...(t > 170 ? { sparkplug_head_new_total: t - 170 } : {}) });
  const last = c.since();
  assert.deepEqual([last.seconds, last.rise(key), last.rate(key)], [60, 300, 5]);
  assert.equal(last.rise('sparkplug_head_new_total'), 30, 'one that was not there before began at 0');
  assert.equal(last.rise('sparkplug_queue_depth'), null, 'a gauge is not a counter');
  assert.ok(c.kept.length <= 32);
  c.add(202_000, { [key]: 4 });
  assert.equal(c.since().rise(key), 0, 'never less than nothing');
  // Nobody looked for some minutes, and then the clock is set back.
  for (const t of [600_000, 100_000]) {
    c.add(t, { [key]: 50 });
    assert.deepEqual([c.since().seconds, c.since().rise(key)], [null, null], 'what was before is not of the last minute');
    c.add(t + 2_000, { [key]: 60 });
    assert.deepEqual([c.since().seconds, c.since().rate(key)], [2, 5]);
  }
  const early = new app.Counters();
  for (const [t, v] of [[0, 100], [250, 101]]) early.add(t, { [key]: v });
  assert.deepEqual([early.since().seconds, early.since().rate(key)], [null, null], 'a rate of the first moment is chance');
});

test('the slowest hundredth of the events comes out of the histogram', () => {
  const at = (t, n) => Object.fromEntries([['0.02', n[0]], ['0.04', n[1]], ['+Inf', n[2]]].map(([le, v]) => [`sparkplug_sse_event_gap_seconds_bucket{le="${le}"}`, v]));
  const c = new app.Counters();
  c.add(0, at(0, [1_000, 1_000, 1_000]));
  const p99 = c => app.below(0.99, 'sse_event_gap_seconds', c.since());
  assert.equal(p99(c), null);
  for (const t of [20, 40, 60]) c.add(t * 1_000, at(t, [1_000 + 1.5 * t, 1_000 + t / 0.6, 1_000 + t / 0.6]));
  assert.ok(Math.abs(p99(c) - 38_000) < 1e-6, 'only what came in the last minute');
  assert.equal(p99(new app.Counters()), null);
  assert.equal(app.below(0.99, 'prefill_chunk_seconds', c.since()), null, 'each histogram for itself');
});

test('the slots gave back what neither the RAM tier nor the SSD did', () => {
  const by = values => app.restoredBy(key => values[key]);
  const [all, ram, ssd] = ['prefix_cache', 'ram_tier', 'ssd_prefix_cache'].map(place => `sparkplug_${place}_restored_tokens_total`);
  const computed = 'sparkplug_prefix_cache_recomputed_tokens_total';
  assert.deepEqual(by({ [all]: 100, [ram]: 25, [ssd]: 5, [computed]: 40 }), { all: 100, ram: 25, ssd: 5, slots: 70, computed: 40 });
  assert.deepEqual(by({ [all]: 100, [computed]: 40 }), { all: 100, ram: null, ssd: null, slots: 100, computed: 40 }, 'a server with nothing but its slots');
  assert.deepEqual(by({}), { all: null, ram: null, ssd: null, slots: null, computed: null });
  // Counters are read one after the other: a moment may lie between them.
  assert.equal(by({ [all]: 100, [ram]: 101 }).slots, 0);
});

const ended = (id, at, finish = 'stop') => ({ id, submitted_unix_ms: at - 500, age_ms: 500, finish });

test('requests are counted by the minute they ended in', () => {
  const m = 60_000;
  const e = new app.Endings();
  e.begin([ended(3, 9.5 * m, 'cancelled'), ended(2, 9.1 * m), ended(1, 7 * m, 'length')], 6.5 * m);
  e.add(ended(4, 10.2 * m, 'failed'));
  e.add(ended(5, 10.3 * m, 'rejected'));
  const { t, columns } = e.columns(10.5 * m, 1, 6);
  assert.deepEqual(t.map(t => t / m), [5, 6, 7, 8, 9, 10]);
  assert.deepEqual(columns, { answered: [null, 0, 1, 0, 1, 0], cancelled: [null, 0, 0, 0, 1, 0], failed: [null, 0, 0, 0, 0, 2] });
  assert.deepEqual(e.columns(10.5 * m, 5, 2).columns.answered, [2, 0]);
  // With a full list nobody knows what was before the oldest one.
  e.clear();
  e.begin(Array.from({ length: 256 }, (_, i) => ended(i, 100 * m - i * 1_000)), 0);
  assert.equal(e.since, 100 * m - 255_000);
  // Nor what was before the oldest refused one, if they are as many as the server keeps.
  for (const [n, since] of [[63, 0], [64, 100 * m - 63_000]]) {
    e.clear();
    e.begin(Array.from({ length: n }, (_, i) => ended(i, 100 * m - i * 1_000, 'rejected')), 0);
    assert.equal(e.since, since);
  }
  for (let i = 0; i < 3_000; i++) e.add(ended(i, (200 + i) * m));
  assert.ok(e.minutes.size <= 1_441, `${e.minutes.size} minutes`);
});

test('what a page knows of the requests goes on where it left off', () => {
  const m = 60_000;
  /** The newest first, ten a second. */
  const list = (from, n, at, finish) => Array.from({ length: n }, (_, i) => ended(from + n - 1 - i, at - 100 * i, finish));
  const had = list(1, 10, 4 * m);
  const page = () => {
    const e = new app.Endings();
    e.begin(had, 0);
    return e;
  };
  const answered = e => e.columns(19.9 * m, 5, 4).columns.answered;
  // A few more, and those that it had. They count once.
  const few = page();
  few.begin([...list(11, 5, 19 * m), ...had], 0, had);
  assert.deepEqual([few.since, answered(few)], [0, [10, 0, 0, 5]]);
  // The last one that it had is the oldest one of a full list: none is missing.
  const all = page();
  all.begin([...list(11, 255, 19 * m), had[0]], 0, had);
  assert.deepEqual([all.since, answered(all)], [0, [10, 0, 0, 255]]);
  // One more, and nobody knows how many there were. Nor does anybody after the next look.
  const many = page();
  many.begin(list(11, 256, 19 * m), 0, had);
  for (let looks = 0; looks < 2; looks++) {
    assert.deepEqual([many.since, answered(many)], [19 * m - 25_500, [null, null, null, 256]]);
    many.begin(list(11, 256, 19 * m), 0, list(11, 256, 19 * m));
  }
  // The same for refused ones, of which the server has fewer.
  const refused = page();
  refused.begin([...list(11, 64, 19 * m, 'rejected'), ...had], 0, had);
  assert.equal(refused.since, 19 * m - 6_300);
  // A copy stays as it is.
  const copy = few.copy();
  assert.deepEqual(copy, few);
  few.add(ended(98, 12 * m));
  few.add(ended(99, 19 * m));
  assert.deepEqual([answered(copy), answered(few)], [[10, 0, 0, 5], [10, 0, 1, 6]]);
});

test('a finished request is there once, and the list has an end', () => {
  let list = [];
  for (let id = 0; id < 300; id++) list = app.withFinished(list, ended(id, id));
  assert.deepEqual([list.length, list[0].id, list[255].id], [256, 299, 44]);
  assert.equal(app.withFinished(list, ended(299, 1)).length, 256);
  assert.equal(new Set(app.withFinished(list, ended(100, 1)).map(r => r.id)).size, 256);
  for (let id = 300; id < 1_000; id++) list = app.withFinished(list, ended(id, id, 'rejected'));
  assert.deepEqual([list.length, list[0].id, list[63].id, list[64].id], [256, 999, 936, 299], 'refused ones do not push out all others');
  // Two that ended in the same quarter of a second, and the first of them came later.
  const [short, long] = [ended(8, 5_010), ended(7, 5_200)];
  assert.deepEqual(app.byEnd([short, long, ended(6, 4_000)]).map(r => r.id), [7, 8, 6]);
  assert.deepEqual(app.withFinished(app.withFinished([ended(6, 4_000)], long), short).map(r => r.id), [7, 8, 6]);
});

test('a long pause says what took how much of it, the most first', () => {
  const pause = { at_ms: 1_000, ms: 320, cause: 'prompt', lost_ms: { restore_ram: 12, prompt: 288 }, rows: 4_096, streams: 2 };
  assert.equal(app.pauseText(pause), '320 ms: prompts of others 288 ms (4,096 rows), restoring from RAM 12.0 ms');
  assert.equal(app.pauseText({ ...pause, lost_ms: { some_day: 300 } }), '320 ms: some day 300 ms', 'a cause that has no name here');
});

test('a request whose end the server has missed is not counted as answered', () => {
  assert.equal(app.ending(null), null);
  const e = new app.Endings();
  e.begin([ended(1, 100, null), ended(2, 100)], 0);
  e.add(ended(3, 200, null));
  assert.deepEqual(e.columns(500, 1, 1).columns, { answered: [1], cancelled: [0], failed: [0] });
});

test('the phases of a request add up to its age', () => {
  const r = { age_ms: 9_000, queue_ms: 1_000, restore_ms: 50, prefill_ms: 1_200, decode_ms: 0, ttft_ms: null };
  const sum = r => Object.values(app.phases(r)).reduce((a, b) => a + b, 0);
  // Its first word has come: the passes over its prompt took 1.2 s of 2.95 s, in the rest others had their turn.
  const writes = { ...r, ttft_ms: 4_000, decode_ms: 5_000 };
  assert.deepEqual([app.phases(writes), sum(writes)], [{ queue: 1_000, restore: 50, read: 2_950, decode: 5_000 }, 9_000]);
  // It is still being read.
  assert.deepEqual([app.phases(r).read, sum(r)], [7_950, 9_000]);
  // It waits, or was cancelled while it did.
  const waits = { ...r, queue_ms: 9_000, restore_ms: 0, prefill_ms: 0 };
  assert.deepEqual([app.phases(waits), sum(waits)], [{ queue: 9_000, restore: 0, read: 0, decode: 0 }, 9_000]);
  // Times are rounded one by one. No phase becomes shorter than its own passes, and none is negative.
  assert.equal(app.phases({ ...writes, ttft_ms: 2_249.9 }).read, 1_200);
});

test('a request that has just ended is not counted twice', () => {
  const [finished, open] = [[ended(8, 100), ended(5, 90)], [{ id: 6 }, { id: 8 }, { id: 9 }]];
  assert.deepEqual(app.everyRequest(finished, open).map(r => r.id), [8, 5, 6, 9]);
  assert.equal(app.everyRequest(finished, open)[0], finished[0], 'what is known of its end counts');
  assert.deepEqual(app.everyRequest([], open), open);
});

test('anomalies are in order from the first look on', () => {
  const a = (id, since, end) => ({ id, since_unix_ms: since, ended_unix_ms: end });
  const list = [a('ended early', 1, 2), a('open', 3, null), a('ended late', 0, 9), a('open since shortly', 8, null)];
  assert.deepEqual(app.inOrder(list).map(x => x.id), ['open since shortly', 'open', 'ended late', 'ended early']);
  assert.equal(list[0].id, 'ended early', 'what the server sent is left as it was');
});

test('an anomaly that ends is the same one', () => {
  const a = (kind, since, end = null, request = null) => ({ kind, since_unix_ms: since, ended_unix_ms: end, request });
  let list = [a('memory_low', 5), a('step_slow', 1, 2)];
  list = app.withAnomaly(list, a('stream_stalled', 9));
  assert.deepEqual(list.map(x => x.kind), ['stream_stalled', 'memory_low', 'step_slow']);
  list = app.withAnomaly(list, a('stream_stalled', 9, 12));
  assert.deepEqual(list.map(x => [x.kind, x.ended_unix_ms]), [['memory_low', null], ['stream_stalled', 12], ['step_slow', 2]]);
  list = app.withAnomaly(list, a('stream_stalled', 9, 12));
  assert.equal(list.length, 3, 'one that comes twice is there once');
  assert.equal(app.withAnomaly(list, a('stream_stalled', 9, 12, 7)).length, 4, 'but not for another request');
  for (let i = 0; i < 100; i++) list = app.withAnomaly(list, a('step_stall', 100 + i, 101 + i));
  assert.deepEqual([list.length, list[0].kind, list[1].since_unix_ms], [65, 'memory_low', 199]);
});

test('one more slot costs its KV and its state, and leaves a twentieth free', () => {
  const engine = { kv_bytes_per_slot: 778_567_680, ring_bytes_per_slot: 113_639_424 };
  assert.deepEqual(app.roomForSlots(engine, frame.memory), { cost: 892_207_104, more: 66 });
  assert.equal(app.roomForSlots(engine, { ...frame.memory, available_bytes: 1e9 }).more, 0);
  assert.equal(app.roomForSlots(engine, { ...frame.memory, vram: { total_bytes: 24e9, free_bytes: 3e9 } }).more, 2, 'on a discrete GPU its own memory counts');
  assert.equal(app.roomForSlots({ kv_bytes_per_slot: 0, ring_bytes_per_slot: 0 }, frame.memory).more, null);
  assert.deepEqual(app.roomForSlots(engine, frame.memory, {}), { cost: 113_639_424, more: 520 }, 'one that shares a pool brings no KV of its own');
});

test('who took the memory that is short', () => {
  const m = (unexplained_bytes, host, dirty_bytes) => ({ unexplained_bytes, dirty_bytes, rows: [{ id: 'weights', used_bytes: 9e9 }, { id: 'host_anon', used_bytes: host }] });
  assert.equal(app.tookMost(m(5e10, 4e8, 1e6))[1], 5e10);
  assert.match(app.tookMost(m(5e10, 4e8, 1e6))[0], /other programs/);
  assert.match(app.tookMost(m(9e8, 3e9, 1e6))[0], /this process/);
  assert.match(app.tookMost(m(-2e9, 4e8, 7e9))[0], /written to the disk/);
  assert.match(app.tookMost(m(null, null, 7e9))[0], /written to the disk/, 'what cannot be known here is left out');
  assert.equal(app.tookMost({ ...m(-1, null, 0), rows: [] }), null);
  const graphs = m(9e8, 4e8, 1e6);
  assert.deepEqual(app.tookMost({ ...graphs, rows: [...graphs.rows, { id: 'step_graphs', used_bytes: 1e9 }] }), ['captured step graphs', 1e9]);
});

test('the work of the head', () => {
  const n = {
    'sparkplug_head_steps_total{mode="screen"}': 990, 'sparkplug_head_steps_total{mode="full"}': 10, 'sparkplug_head_screen_fallback_total{reason="overflow"}': 7,
    'sparkplug_head_screen_fallback_total{reason="audit"}': 3, sparkplug_head_rescore_candidates_total: 9_900, 'sparkplug_sampler_steps_total{site="graph"}': 75,
    'sparkplug_sampler_steps_total{site="host"}': 25, sparkplug_head_audits_total: 5, sparkplug_head_audit_disagreements_total: 0,
  };
  assert.deepEqual(app.headFigures(key => n[key] ?? null), { redone: 0.01, candidates: 10, host: 0.25, audits: 5, wrong: 0 });
  assert.deepEqual(app.headFigures(() => null), { redone: null, candidates: null, host: null, audits: null, wrong: null });
});

test('drafts by their position', () => {
  const key = (name, streams, position, source = 'mtp') => `sparkplug_draft_tokens${name}_total{streams="${streams}",k="2",source="${source}",position="${position}"}`;
  const series = {
    [key('', 1, 0)]: 100, [key('', 2, 0)]: 100, [key('_accepted', 1, 0)]: 70, [key('_accepted', 2, 0)]: 72, [key('', 1, 1)]: 100, [key('_accepted', 1, 1)]: 40,
    [key('', 1, 0, 'lookup')]: 10, [key('_accepted', 1, 0, 'lookup')]: 9, [key('', 1, 2)]: 0, sparkplug_queue_depth: 1,
  };
  assert.deepEqual(app.draftsByPosition(series), [
    { source: 'lookup', position: 0, drafted: 10, share: 0.9 }, { source: 'mtp', position: 0, drafted: 200, share: 0.71 }, { source: 'mtp', position: 1, drafted: 100, share: 0.4 },
  ]);
  assert.deepEqual(app.draftsByPosition({}), []);
});

test('a server that records nothing is not said to have done nothing', () => {
  const said = series => app.absent({ snap: { series } }, 'No request has ended yet.');
  assert.equal(said({ sparkplug_telemetry_enabled: 0 }), 'Not recorded.');
  for (const series of [{ sparkplug_telemetry_enabled: 1 }, {}]) assert.equal(said(series), 'No request has ended yet.');
});

test('how a request ended', () => {
  assert.deepEqual(['stop', 'length', 'tool_calls', 'cancelled', 'rejected', 'failed'].map(app.ending), ['answered', 'answered', 'answered', 'cancelled', 'failed', 'failed']);
});

test('a failed goodbye survives missed snapshots until a fresh server answers', async () => {
  const log = await play([
    { body: [hello(1, 'ready'), bye('failed')] },
    'down', 'down', 'down', { body: snapshot(2, 'ready') }, { body: [hello(3, 'ready')] },
  ]);
  assert.deepEqual(log.filter(line => line.startsWith('-> gone')), ['-> gone (failed)']);
  assert.ok(log.includes('hello 2') && log.includes('hello 3'));
});
