// What the page shows, from what the server says to the words on it. Run with `node --test crates/sparkplug-dashboard/assets/test/`.
import assert from 'node:assert/strict';
import test from 'node:test';
import { ended, frame, open, snapshot } from './page.js';

const START = frame.unix_ms;
const HOUR = 3_600_000;
const VIEWS = ['overview', 'memory', 'weights', 'speed', 'requests'];

/** Another process of the server, which has been up for five seconds. */
const restarted = (now, git_sha, more = {}) => snapshot({
  build: { version: '0.1.0', git_sha, started_unix_ms: now - 5_000 },
  frame: { ...frame, seq: 20, unix_ms: now, uptime_s: 5, requests: [], load: { ...frame.load, active: 0, queued: 0 } },
  ...more,
});
const SHA = snapshot().build.git_sha;

/** The series of a server with `--kv-pool`, over the pages of 256 tokens in it. */
const shared = {
  sparkplug_telemetry_enabled: 1, sparkplug_kv_pool_pages: 512, sparkplug_kv_pool_pages_free: 100, sparkplug_kv_pool_pages_used: 412, sparkplug_kv_pool_pages_shared: 12,
  sparkplug_kv_pool_pages_idle: 256, sparkplug_kv_pool_evictions_total: 3, sparkplug_kv_pool_waits_total: 1, sparkplug_kv_pool_ended_total: 0,
};

test('the slots of a shared pool have no memory of their own, and the page says how full the pool is', async () => {
  const page = await open({ snapshot: snapshot({ series: shared, frame: { ...frame, load: { ...frame.load, queued: frame.load.slots + 1 } } }) });
  await page.go('#memory');
  await page.live(1);
  // A page is 256 × 6,336 bytes here.
  const text = page.text('#m-slots');
  assert.match(text, /The slots share one pool of 792 MiB: 637 MiB of it are in use\./);
  assert.match(text, /several conversations have 18\.6 MiB in common, and 396 MiB are kept for next turns\./);
  assert.match(text, /3 conversations were given up for the room, 1 request waited for it, and 0 answers ended because there was none left\./);
  assert.match(text, /Each can have up to 198 MiB, which is 32,768 tokens\. One more slot costs 108 MiB/);
  await page.go('#overview');
  assert.match(page.text('#o-attention'), /requests wait for a free slot, or for room in the KV pool\./);
  // With memory of its own for each slot nothing is said of a pool.
  const own = await open({ snapshot: snapshot({ series: { ...shared, sparkplug_kv_pool_pages: 0 } }) });
  await own.go('#memory');
  await own.live(1);
  assert.match(own.text('#m-slots'), /Each has room for 198 MiB, which is 32,768 tokens\. One more slot costs 306 MiB/);
  assert.doesNotMatch(own.text('#m-slots'), /pool/);
});

test('every view can be drawn, whatever the server knows', async () => {
  const nothing = { p50: 0, p95: 0, p99: 0, max: 0, n: 0, window_s: 60 };
  const bare = {
    ...frame, state: 'starting', uptime_s: 0, bandwidth: null, gpu: null, requests: [], load: { ...frame.load, active: 0, queued: 0, streams_per_step: null },
    decode: { tokens_per_s: { now: null, ewma10: null, mean60: null }, tokens_total: 0, tokens_per_step: null, busy_ratio: 0, acceptance: null, pays_above: null, by_source: {} },
    prefill: { tokens_per_s: { now: null, ewma10: null, mean60: null }, busy_ratio: 0, computed_total: 0, restored_total: 0 },
    latency: { itl_us: null, tpot_us: null, ttft_us: {}, itl_columns: null, steps: [] },
    memory: { ...frame.memory, rows: [], slots: [], pressure_avg10: null, unexplained_bytes: null, host_trend_bytes_per_h: null },
  };
  const engine = { ...snapshot().engine, moe: null, draft_row_ms: null, peak_bytes_per_s: null, sustained_bytes_per_s: null, mtp_k: 0 };
  const zeros = {
    ...frame, latency: { itl_us: nothing, tpot_us: nothing, ttft_us: { all: nothing, miss: nothing }, itl_columns: { from_us: 0, width_us: 1, n: [0] }, steps: [], by_streams: [{ streams: 1, us: { ...nothing, max: 700_000, n: 3 }, tokens_per_piece: 1, fairness: null }, { streams: 4, us: nothing, tokens_per_piece: 2.5, fairness: 0.5 }], stability: [{ streams: 4, k: 2, periods: 3, first_unix_ms: START - 7.2e6, now_unix_ms: START, tokens_per_s: { first: 200, now: 160, change: -0.2, spread: 0.25 }, pause_p50_us: { first: 40_000, now: 50_000, change: 0.25, spread: 0 }, pause_p99_us: { first: 200_000, now: 300_000, change: 0.5, spread: 0.4 } }] },
    memory: { ...frame.memory, total_bytes: 0, available_bytes: 0, page_cache_bytes: 0, swap_free_bytes: 0 },
  };
  const discrete = { ...frame, memory: { ...frame.memory, vram: { total_bytes: 24e9, used_bytes: 20e9, free_bytes: 4e9 } } };
  const servers = {
    'as in the appendix': snapshot({ recent: [ended(3, START - 4_000), ended(2, START - 9_000, { finish: 'rejected', cache: null, ttft_ms: null })] }),
    'just started': snapshot({ frame: bare, engine, series: {}, weights: { ...snapshot().weights, parts: [], bytes: 0, tensors: 0 } }),
    'without telemetry': snapshot({ frame: bare, engine, series: { sparkplug_telemetry_enabled: 0 } }),
    'nothing but zeros': snapshot({ frame: zeros }),
    'with a discrete GPU': snapshot({ frame: discrete }),
    'with a shared pool of KV memory': snapshot({ series: shared }),
  };
  const found = { limit: null, text: 'Nobody can say.', advice: null, window_s: 10, parts: [] };
  const known = { ...found, limit: 'idle', advice: 'Ask for something.', parts: [{ id: 'idle', share: 1 }, { id: 'some_day', share: 0 }] };
  const more = {
    past: { '1s': [1, null, 3], '1m': [null, 2] },
    findings: { schema: 1, unix_ms: START, throughput: known, first_token: { ...found, requests: 0, waiting: 0, refused: 1, mean_ms: null }, pauses: { ...known, limit: 'prompt', advice: null, text: 'Streams lost 5 %.', parts: [{ id: 'prompt', share: 0.75 }, { id: 'moon', share: 0.25 }], pauses: 20, lost_ms: 6_000, of_writing: 0.05 } },
    // Two blocks of eight experts: in one of them two did all the work, and the other had none.
    experts: {
      schema: 1, phase: 'decode', window_s: 60, blocks: [1, 2], experts: 8, rows: [4, 0], launches: [2, 0], distinct: [4, 0],
      counts_b64: Buffer.from(Uint32Array.of(5, 3, ...new Array(14).fill(0)).buffer).toString('base64'),
    },
  };
  for (const [name, s] of Object.entries(servers)) {
    const page = await open({ snapshot: s, ...more });
    for (const range of ['10', '60', '1440']) {
      await page.press(`button[data-set="range"][data-value="${range}"]`);
      for (const view of VIEWS) {
        await page.go(`#${view}`);
        await page.live(1);
        const text = page.text(`#${view}`);
        assert.ok(text.length > 300 && !/NaN|Infinity|undefined|null|\[object/.test(text), `${name}, ${view}, ${range}: ${text}`);
        if (view === 'overview' && name !== 'without telemetry') assert.match(text, /Nobody can say\.100 %No request 100 %some_day 0 %Ask for something\./);
        if (view === 'overview' && name !== 'without telemetry') assert.match(text, /Where streams stood stillStreams lost 5 %\..*Prompts of others 75 %moon 25 %/);
        if (view === 'speed' && s.frame.latency.by_streams) assert.match(page.text('#s-by-streams'), /1.*700 ms1\.00alone4.*2\.5050 %/);
        if (view === 'speed' && s.frame.latency.stability) assert.match(page.text('#s-stability'), /423200160[-−]20\.0 %25\.0 %200 ms300 ms\+50\.0 %40\.0 %/);
        if (view === 'weights' && s.engine.moe) assert.match(text, /4 positions seen, with 2 experts each\. A step uses 2\.00 different ones of the 8 in a block/);
      }
    }
    assert.deepEqual(page.errors, [], name);
  }
});

test('a server that was started again has requests of its own', async () => {
  const step = { kind: 'decode_step', at_ms: 40, ms: 25, rows: 3, tokens: 2, streams: 1 };
  const detail = (at, more) => ({ request: ended(7, at, more), spans: [step] });
  const page = await open({ details: { 7: detail(START - 5_000, { prompt_tokens: 1_111, cache_loss: { reason: 'evicted_slot', at: 500, tokens: 569 }, pauses: [{ at_ms: 1_000, ms: 320, cause: 'prompt', lost_ms: { prompt: 300 }, rows: 4_096, streams: 2 }] }) } }, { hash: '#requests/7' });
  assert.match(page.text('#r-one-facts'), /1,111 tokens.*Read all the same569 tokensevicted from a slot; the cache has the first 500/);
  assert.equal(page.text('#r-one-pauses'), 'Longest pauses while it wroteafter 1.00 s320 ms: prompts of others 300 ms (4,096 rows)');
  assert.match(page.text('#r-one'), /Writing/);

  await page.hide(60_000);
  // The new one has a request 7 too, and it is not over yet.
  page.server.snapshot = restarted(START + 60_000, SHA);
  page.server.details = { 7: detail(START + 60_000, { state: 'decoding', finish: null, prompt_tokens: 2_222 }) };
  await page.show();
  assert.match(page.text('#r-one-facts'), /2,222 tokens/);
  assert.doesNotMatch(page.text('#r-one-facts'), /all the same/);
  assert.equal(page.text('#r-one-pauses'), '');
  page.server.details = {};
  page.server.snapshot = restarted(START + 120_000, SHA);
  await page.hide();
  await page.show();
  assert.doesNotMatch(page.text('#r-one-card'), /2,222|Writing/);
  assert.match(page.text('#r-one-facts'), /does not know this request/);
});

test('a request that the server has forgotten is not said to be written still', async () => {
  const writes = { ...frame.requests[0], id: 5 };
  const page = await open({ details: { 5: { request: writes, spans: [] } } }, { hash: '#requests/5' });
  assert.match(page.text('#r-one-facts'), /writing/);
  // It ended while nobody looked, and hundreds after it.
  await page.hide(HOUR);
  page.server.details = {};
  await page.show();
  assert.doesNotMatch(page.text('#r-one-facts'), /writing/);
  assert.match(page.text('#r-one-facts'), /does not know this request/);
});

test('the passes under the name of a request are its own', async () => {
  const pass = ms => ({ kind: 'prefill_chunk', at_ms: 0, ms, rows: 100, tokens: 0, streams: 1 });
  const detail = (id, more) => ({ request: { ...frame.requests[0], id }, spans: [pass(id)], ...more });
  const page = await open({ details: { 5: detail(5), 6: detail(6) } }, { hash: '#requests/5' });
  const passes = async () => {
    await page.press('#r-one .quiet');
    const rows = page.rows('#r-one .plot').map(([, , took]) => took);
    await page.press('#r-one .quiet');
    return rows;
  };
  assert.deepEqual(await passes(), ['5.00 ms']);
  // The next look at request 5 takes its time, and meanwhile somebody wants to see request 6.
  const { answer } = page.server;
  let late;
  page.server.answer = (path, ...rest) => (path.endsWith('/5') ? new Promise(done => (late = () => done(answer.call(page.server, path, ...rest)))) : answer.call(page.server, path, ...rest));
  await page.live(2);
  await page.go('#requests/6');
  assert.equal(page.text('#r-one-title'), 'Request #6');
  assert.deepEqual(await passes(), ['6.00 ms']);
  late();
  await page.pass(0);
  assert.deepEqual(await passes(), ['6.00 ms'], 'nor does the late answer take its place');

  // Paused, they stay as they are. Another request can still be looked at.
  await page.press('#pause');
  page.server.details = { 6: detail(6, { spans: [pass(6), pass(66)] }), 8: detail(8) };
  await page.live(5);
  assert.deepEqual(await passes(), ['6.00 ms']);
  await page.go('#requests/8');
  assert.deepEqual(await passes(), ['8.00 ms']);
  await page.go('#requests/6');
  await page.press('#pause');
  await page.live(3);
  assert.deepEqual(await passes(), ['6.00 ms', '66.0 ms']);
  assert.deepEqual(page.errors, []);
});

/** The rows of the table "Head and sampling": what is counted of late, and since the start. */
const audits = page => page.rows('#r-head').find(([name]) => name.startsWith('Audits'))?.slice(1);
const counted = n => ({ sparkplug_telemetry_enabled: 1, sparkplug_head_audits_total: n });

test('what happened while nobody looked is not said to be of the last minute', async () => {
  const page = await open({ snapshot: snapshot({ series: counted(1_000) }) }, { hash: '#requests' });
  for (let i = 1; i <= 10; i++) {
    await page.live(2);
    await page.say('series', { sparkplug_head_audits_total: 1_000 + 2 * i });
  }
  await page.live(1);
  assert.deepEqual(audits(page), ['20', '1,020']);
  await page.hide(HOUR);
  page.server.snapshot.series = counted(4_600);
  await page.show();
  assert.deepEqual(audits(page), ['–', '4,600'], 'one value says nothing about a minute');
  await page.live(4);
  await page.say('series', { sparkplug_head_audits_total: 4_604 });
  await page.live(1);
  assert.deepEqual(audits(page), ['4', '4,604']);
});

test('a page that only looks from time to time counts by the same clock', async () => {
  const page = await open({ full: true, snapshot: snapshot({ series: counted(100) }) }, { hash: '#requests' });
  assert.match(page.text('#banner'), /As many pages are watching/);
  for (let i = 1; i <= 3; i++) {
    page.age(6_000);
    page.server.snapshot.series = counted(100 + 6 * i);
    await page.pass(7_000);
  }
  assert.match(page.text('#r-head'), /Last 18 s/);
  assert.deepEqual(audits(page), ['18', '118']);
});

/** The columns of "How requests ended", the newest first: from when to when, and how many of each kind. */
async function endings(page) {
  await page.press('#r-endings .quiet');
  const rows = page.rows('#r-endings .plot').map(([, ...n]) => n.map(Number));
  await page.press('#r-endings .quiet');
  return rows;
}

test('requests that ended while nobody looked, and that the server has forgotten, are not counted as none', async () => {
  const list = (from, n, at, more) => Array.from({ length: n }, (_, i) => ended(from + n - i, at - 100 * i, more));
  const page = await open({ snapshot: snapshot({ recent: list(0, 5, START - 1_000) }) }, { hash: '#requests' });
  await page.press('button[data-set="range"][data-value="60"]');
  assert.deepEqual((await endings(page)).slice(0, 3), [[0, 0, 0], [5, 0, 0], [0, 0, 0]]);
  assert.doesNotMatch(page.text('#r-endings-note'), /Known since/);

  // A few have ended: all of them are still in the list.
  await page.hide(20 * 60_000);
  page.server.snapshot.recent = [...list(100, 3, START + 19 * 60_000), ...list(0, 5, START - 1_000)];
  await page.show();
  assert.deepEqual((await endings(page)).slice(0, 6), [[0, 0, 0], [3, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [5, 0, 0]]);
  assert.doesNotMatch(page.text('#r-endings-note'), /Known since/);

  // Thousands have ended. The server knows the last 256, and nobody the others.
  await page.hide(20 * 60_000);
  page.server.snapshot.recent = list(9_000, 256, START + 40 * 60_000 - 1_000);
  await page.show();
  assert.match(page.text('#r-endings-note'), /Known since/);
  const { length } = (await endings(page)).filter(([answered]) => answered > 0);
  assert.equal(length, 1, 'only the last minute is known');
});

test('nor are refused ones, of which the server keeps fewer', async () => {
  const refused = (from, n, at) => Array.from({ length: n }, (_, i) => ended(from + n - i, at - i, { finish: 'rejected' }));
  const good = ended(1, START - 90_000);
  const page = await open({ snapshot: snapshot({ recent: [...refused(10, 2, START - 1_000), good] }) }, { hash: '#requests' });
  await page.press('button[data-set="range"][data-value="60"]');
  await page.hide(20 * 60_000);
  page.server.snapshot.recent = [...refused(1_000, 64, START + 20 * 60_000 - 1_000), good];
  await page.show();
  assert.match(page.text('#r-endings-note'), /Known since/);
});

test('a key that no request can carry is wrong, and not a server that is down', async () => {
  for (const typed of ['s3cret–', 's3crét', 's3\u0007cret', '🔑']) {
    const kept = {};
    const page = await open({ key: 's3cret' }, { kept });
    assert.ok(page.find('#key').shown && !page.find('#key-wrong').shown, 'nobody has typed one yet');
    page.find('#key-field').value = typed;
    page.find('#key').fire('submit');
    await page.pass(0);
    assert.ok(page.find('#key').shown && page.find('#key-wrong').shown, typed);
    assert.equal(page.text('#banner'), '');
    assert.deepEqual(kept, {}, 'nor does it come back with the next look at the page');
    page.find('#key-field').value = 's3cret';
    page.find('#key').fire('submit');
    await page.pass(0);
    assert.ok(!page.find('#key').shown && page.find('#main').shown);
    assert.deepEqual(page.errors, []);
  }
});

/** So many values, all of them 100. */
const full = n => Array.from({ length: n }, () => 100);
/** The lines of a chart, each a list of the places that it goes through. */
const lines = (page, card) => (page.find(`${card} .line`)?.getAttribute('d') ?? '').split('M').slice(1).map(line => line.split('L'));

test('a page that is paused keeps its past, whatever happens meanwhile', async () => {
  const at = START - 1_000;
  const count = n => Array.from({ length: n }, (_, i) => i);
  const page = await open({ past: { '1s': count(600), '1m': count(1_440) }, snapshot: snapshot({ recent: [ended(1, at)] }) });
  await page.live(5);
  await page.say('series', {});
  /** What can be seen of the past: the speed of ten minutes and of a day, the slowest pauses, and how requests ended. */
  const past = async () => {
    const seen = [];
    for (const [view, range, card] of [['overview', '10', '#o-decode'], ['overview', '1440', '#o-decode'], ['speed', '10', '#s-slowest']]) {
      await page.press(`button[data-set="range"][data-value="${range}"]`);
      await page.go(`#${view}`);
      seen.push(lines(page, card));
    }
    await page.go('#requests');
    return [...seen, await endings(page), page.rows('#r-finished').length];
  };
  const before = await past();
  assert.deepEqual(before.slice(0, 3).map(all => all.map(line => line.length)), [[600], [1_441], [2]], 'those of a day, and this moment');
  await page.press('#pause');
  assert.match(page.text('#paused'), /^Paused at/);
  // The server goes on, and writes twice as fast.
  await page.live(700, { decode: { ...frame.decode, tokens_per_s: { now: 330, ewma10: 330, mean60: 330 } } });
  await page.say('done', ended(2, at));
  assert.deepEqual(await past(), before, 'eleven minutes later');
  // Somebody sets its clock back, and all that the page has collected is of no use any more.
  page.age(-HOUR);
  await page.live(1);
  await page.say('series', {});
  assert.deepEqual(await past(), before, 'after the clock was set back');

  await page.press('#pause');
  await page.live(2);
  await page.press('button[data-set="range"][data-value="10"]');
  await page.go('#overview');
  assert.deepEqual(lines(page, '#o-decode').map(line => line.length), [3], 'what came since then is there after it');
  assert.deepEqual(page.errors, []);
});

test('the time that a mask took is not nothing where it is not known', async () => {
  const masks = more => snapshot({ series: { sparkplug_telemetry_enabled: 1, sparkplug_constraint_masks_total: 40, ...more } });
  const said = async more => (await open({ snapshot: masks(more) }, { hash: '#speed' })).text('#s-masks');
  assert.match(await said({ sparkplug_constraint_mask_seconds_total: 0.002 }), /^Time for a token0\.050 ms/);
  assert.match(await said({}), /^Time for a token–/);
});

test('the tokens that were drawn again are shown as soon as the server counts them', async () => {
  const speed = async series => await open({ snapshot: snapshot({ series: { sparkplug_telemetry_enabled: 1, ...series } }) }, { hash: '#speed' });
  const card = page => (page.document.getElementById('s-masks-card').hidden ? null : page.text('#s-masks'));
  // A server that counts them and has not drawn one again yet: nothing else is known of its fixed forms.
  assert.equal(card(await speed({ sparkplug_constraint_redrawn_total: 0 })), 'Drawn again0since the start');
  assert.equal(card(await speed({ sparkplug_constraint_redrawn_total: 1_234 })), 'Drawn again1,234since the start');
  // With the masks, and without the time that they took.
  assert.equal(card(await speed({ sparkplug_constraint_redrawn_total: 7, sparkplug_constraint_masks_total: 40 })),
    'Time for a token–Tokens with a fixed form40since the startDrawn again7since the start');
  assert.equal(card(await speed({ sparkplug_constraint_redrawn_total: 7, sparkplug_constraint_masks_total: 0, sparkplug_constraint_mask_seconds_total: 0 })),
    'Time for a token–Tokens with a fixed form0since the startDrawn again7since the start');
  // A server from before the count says what it said then.
  assert.equal(card(await speed({ sparkplug_constraint_masks_total: 40, sparkplug_constraint_mask_seconds_total: 0.002 })), 'Time for a token0.050 msTokens with a fixed form40since the start');
  // One that says nothing of fixed forms, or nothing that is a number, has no card.
  for (const series of [{}, { sparkplug_constraint_masks_total: 0 }, { sparkplug_constraint_redrawn_total: null }, { sparkplug_constraint_masks_total: null }]) {
    assert.equal(card(await speed(series)), null, JSON.stringify(series));
  }
  // Without telemetry nobody counts, and that 0 is not a count of anything.
  assert.equal(card(await speed({ sparkplug_telemetry_enabled: 0, sparkplug_constraint_redrawn_total: 0 })), null);
  // The card comes when the count does, and what comes later is on it.
  const page = await speed({});
  assert.equal(card(page), null);
  await page.say('series', { sparkplug_constraint_redrawn_total: 3 });
  assert.equal(card(page), 'Drawn again3since the start');
  await page.say('series', { sparkplug_constraint_redrawn_total: 5 });
  assert.equal(card(page), 'Drawn again5since the start');
  assert.deepEqual(page.errors, []);
});

test('the captured step graphs are in the memory of the process, with their number', async () => {
  const rows = [...frame.memory.rows, { id: 'step_graphs', place: 'host', reserved_bytes: 0, used_bytes: 318 * 2 ** 20 }];
  const says = async (graphs, held) => {
    const page = await open({ snapshot: snapshot({ frame: { ...frame, memory: { ...frame.memory, rows } }, series: { sparkplug_step_graphs: graphs, sparkplug_step_graph_host_bytes: held } }) });
    await page.go('#memory');
    assert.deepEqual(page.errors, []);
    return page.text('#m-rows');
  };
  const many = await says(56, 318 * 2 ** 20);
  assert.match(many, /Captured step graphs, in host memory318(\.0+)? MiB used/);
  assert.match(many, /56 step graphs take about 318(\.0+)? MiB, by what the process grew while capturing\./);
  assert.match(await says(1, 7 * 2 ** 20), /1 step graph takes about 7(\.\d+)? MiB/);
  // One that captures nothing, or does not know what it takes, says nothing.
  for (const [graphs, held] of [[0, 0], [56, 0], [undefined, undefined]]) assert.doesNotMatch(await says(graphs, held), /step graphs? takes?/);
});

test('a server that takes pictures shows its settings and the memory of its encoder', async () => {
  const row = (id, place, reserved_bytes, used_bytes) => ({ id, place, reserved_bytes, used_bytes });
  const rows = [
    ...frame.memory.rows, row('image_encoder', 'device', 3 * 2 ** 30, 3 * 2 ** 30), row('picture_rows', 'host', 2 ** 28, 2 ** 26), row('picture_requests', 'host', 600 * 2 ** 20, 2 ** 20),
  ];
  const series = Object.fromEntries(Object.entries({
    picture_max_pixels: 1_073_296, picture_max_new: 100, pictures_encoded_total: 12, picture_cache_hits_total: 0, picture_cache_misses_total: 0,
    picture_cache_bytes: 2 ** 26, picture_cache_budget_bytes: 2 ** 28, picture_request_bytes: 2 ** 20, picture_request_budget_bytes: 2 ** 29,
  }).map(([name, v]) => [`sparkplug_${name}`, v]));
  const sees = more => snapshot({ frame: { ...frame, memory: { ...frame.memory, rows } }, series: { sparkplug_telemetry_enabled: 1, ...series, ...more } });
  const page = await open({ snapshot: sees({}) });
  await page.go('#memory');
  const text = page.text('#m-pictures');
  assert.match(text, /Image encoder3(\.0+)? GiB3(\.0+)? GiB--vision/);
  assert.match(text, /Rows of pictures seen before64(\.0+)? MiB256(\.0+)? MiB--vision-cache-budget/);
  assert.match(text, /Pictures of requests1(\.0+)? MiB512(\.0+)? MiB--vision-request-budget/);
  assert.match(text, /The encoder has read 12 pictures since the start\.One request/, 'and nothing of a share of no pictures');
  assert.match(text, /may have 100 new pictures \(--vision-max-new-pictures\).* more than 1,073,296 pixels is scaled down \(--vision-max-pixels\)/);
  assert.match(page.text('#m-rows'), /Image encoder3(\.0+)? GiB, all used.*Pictures of requests, in host memory1(\.0+)? MiB of 600 MiB.*Kept rows of pictures, in host memory64(\.0+)? MiB of 256 MiB/);

  const seen = await open({ snapshot: sees({ sparkplug_picture_cache_hits_total: 9, sparkplug_picture_cache_misses_total: 3, sparkplug_pictures_encoded_total: 1, sparkplug_picture_max_new: 1 }) });
  await seen.go('#memory');
  assert.match(seen.text('#m-pictures'), /has read 1 picture since the start\. Of 12 pictures that a prompt needed, 75 % had their rows kept\.One request may have 1 new picture \(/);

  const blind = await open({ snapshot: snapshot() });
  await blind.go('#memory');
  assert.ok(blind.find('#m-slots').shown && !blind.find('#m-pictures-card').shown);
});

test('another program has another page', async () => {
  for (const [before, after, reloads] of [
    // It was started again, and is the same.
    ['aaa', 'aaa', 0],
    ['aaa', 'bbb', 1],
    // In its first moments a server does not say which one it is.
    ['aaa', '', 1],
    ['', 'bbb', 1],
    ['', '', 1],
  ]) {
    const page = await open({ snapshot: snapshot({ build: { ...snapshot().build, git_sha: before } }) });
    await page.hide(1_000);
    await page.show();
    assert.equal(page.reloads, 0, 'the same server');
    await page.hide(60_000);
    page.server.snapshot = restarted(START + 61_000, after);
    await page.show();
    assert.equal(page.reloads, reloads, `${before} and then ${after}`);
  }
  // A server that says it a little later is still the same.
  const page = await open({ snapshot: snapshot({ build: { ...snapshot().build, git_sha: '' } }) });
  await page.hide(5_000);
  page.server.snapshot.build = { ...page.server.snapshot.build, git_sha: 'aaa' };
  await page.show();
  assert.equal(page.reloads, 0);
});

test('a past that does not come is asked for again', async () => {
  const page = await open({ past: { '1s': full(600), '1m': full(60) } });
  /** How often the seconds and the minutes were asked for meanwhile. */
  const asked = async work => {
    page.server.asked = [];
    await work();
    return ['1s', '1m'].map(res => page.server.asked.filter(path => path.endsWith(`history?res=${res}`)).length);
  };
  const line = () => lines(page, '#o-decode').map(line => line.length);
  assert.deepEqual(line(), [600]);
  await page.hide(HOUR);
  page.server.past['1s'] = null;
  assert.deepEqual(await asked(() => page.show()), [1, 1], 'what does not come does not hold up the rest');
  await page.live(3);
  assert.equal(line().reduce((a, b) => a + b), 4, 'what has come since the page is back');
  // The page may begin again as often as it likes: it asks once at a time.
  for (let i = 0; i < 3; i++) {
    await page.hide(1_000);
    await page.show();
  }
  assert.deepEqual(await asked(() => page.live(16)), [1, 0]);
  await page.hide();
  assert.deepEqual(await asked(() => page.pass(60_000)), [0, 0], 'nobody looks');
  await page.show();
  page.server.past['1s'] = full(600);
  await page.live(16);
  assert.deepEqual(line(), [600]);
  assert.deepEqual(await asked(() => page.live(30)), [0, 0], 'it has all that there is');
});

test('the past of a server that has gone does not come back', async () => {
  const page = await open({ past: { '1s': full(600), '1m': full(60) } });
  // Its last answer is still on the way when the next server is there.
  const { answer } = page.server;
  let arrive = null;
  page.server.answer = (...asked) => {
    const said = answer.apply(page.server, asked);
    return arrive || !asked[0].endsWith('res=1s') ? said : new Promise(done => (arrive = () => done(said)));
  };
  await page.hide(5_000);
  await page.show();
  await page.hide(60_000);
  page.server.snapshot = restarted(START + 65_000, SHA);
  page.server.past = { '1s': [7, 7, 7], '1m': [] };
  await page.show();
  const now = lines(page, '#o-decode');
  assert.deepEqual(now.map(line => line.length), [3]);
  arrive();
  await page.press('button[data-set="range"][data-value="10"]');
  assert.deepEqual(lines(page, '#o-decode'), now);
});

test('the minute before the page was opened is known, and no hole in the line', async () => {
  // The last minute of the server ended 55 s ago, and that of the clock on the wall 5 s ago.
  const now = Math.floor(START / 60_000) * 60_000 + 5_000;
  const page = await open({ snapshot: snapshot({ frame: { ...frame, unix_ms: now } }), past: { '1s': full(600), '1m': full(60) }, late: { '1m': 55_000 } });
  await page.live(3);
  await page.press('button[data-set="range"][data-value="60"]');
  assert.equal(lines(page, '#o-decode').length, 1);
});

test('what is said of a value goes with it', async () => {
  const page = await open({ past: { '1s': full(600), '1m': [] } });
  const plot = page.find('#o-decode .plot');
  plot.fire('pointermove', { clientX: 400, clientY: 50 });
  assert.match(page.text('#tip'), /100 tok\/s/);
  // The pointer stays where it is. The server is started again and has three seconds behind it.
  page.server.snapshot = restarted(START + 60_000, SHA);
  page.server.past['1s'] = [7, 7, 7];
  await page.hide();
  await page.show();
  await page.live(1);
  assert.doesNotMatch(page.text('#tip'), /100 tok\/s/);
});
