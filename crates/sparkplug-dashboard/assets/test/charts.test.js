// Numbers, scales and shapes of the charts. Run with `node --test crates/sparkplug-dashboard/assets/test/`.
import assert from 'node:assert/strict';
import test from 'node:test';
import * as c from '../charts.js';

test('what is not known is a dash, never zero and never NaN', () => {
  for (const f of [c.fixed, c.short, c.compact, c.rate, c.percent, c.bytes, c.ms, c.us, c.duration, c.clock]) {
    for (const v of [null, undefined, NaN, Infinity, -Infinity]) assert.equal(f(v), '–', `${f.name}(${v})`);
  }
  assert.deepEqual(c.bytesParts(null), ['–', '']);
  assert.deepEqual(c.msParts(null), ['–', '']);
  for (const [v, parts] of [[59_900, ['59.9', 's']], [59_960, ['1.0', 'min']], [175_000, ['2.9', 'min']], [754_000, ['13', 'min']], [3_580_000, ['1.0', 'h']]]) assert.deepEqual(c.msParts(v), parts);
});

test('numbers', () => {
  const rows = [
    [c.fixed, [0, '0'], [999, '999'], [1000, '1,000'], [1234567.8, '1,234,568'], [-1234, '−1,234'], [-0.4, '0']],
    [c.short, [0, '0'], [0.0123, '0.012'], [1.234, '1.23'], [18.24, '18.2'], [247.1, '247'], [3571, '3,571']],
    [c.compact, [0, '0'], [0.25, '0.25'], [2.5, '2.5'], [250, '250'], [1500, '1,500'], [10_000, '10K'], [12_500, '12.5K'], [1.5e6, '1.5M'], [2e9, '2B']],
    [c.rate, [0, '0'], [0.4, '0.4'], [82.71, '82.7'], [115.7, '116'], [3571.2, '3,571']],
    [c.percent, [0, '0 %'], [0.0049, '< 1 %'], [0.005, '1 %'], [0.558, '56 %'], [1, '100 %']],
    [c.bytes, [0, '0 B'], [512, '512 B'], [1536, '1.50 KiB'], [892_207_104, '851 MiB'], [31_754_837_438, '29.6 GiB'], [130_594_021_376, '122 GiB'], [2 ** 40, '1.00 TiB'], [-1_048_576, '−1.00 MiB']],
    [c.ms, [0, '0 ms'], [0.1, '0.100 ms'], [18.2, '18.2 ms'], [999, '999 ms'], [999.6, '1.00 s'], [1412, '1.41 s'], [59_000, '59.0 s'], [59_960, '1 min'], [200_000, '3 min 20 s']],
    [c.duration, [0, '0 s'], [59.9, '59 s'], [60, '1 min'], [200, '3 min 20 s'], [3_600, '1 h'], [7_500, '2 h 5 min'], [273_600, '3 d 4 h'], [-5, '0 s']],
  ];
  for (const [f, ...cases] of rows) for (const [v, text] of cases) assert.equal(f(v), text, `${f.name}(${v})`);
  assert.equal(c.us(25_600), '25.6 ms');
  assert.deepEqual([0, 0.0002, 0.0123].map(v => c.percent(v, 1)), ['0 %', '< 0.1 %', '1.2 %']);
  // One unit for amounts that are compared, and for all numbers of an axis.
  assert.equal(c.bytes(2 ** 29, 2 ** 33), '0.50 GiB');
  assert.deepEqual([0, 2500, 5000, 7500, 10_000].map(v => c.compact(v, 10_000)), ['0', '2.5K', '5K', '7.5K', '10K']);
  assert.deepEqual([0, 2000, 4000].map(v => c.compact(v, 4000)), ['0', '2,000', '4,000']);
});

test('the numbers of an axis are written alike, with their unit', () => {
  const axis = (kind, top, n) => c.ticks(top / kind.size(top), n).map(v => kind.text(v * kind.size(top), top));
  assert.deepEqual(axis(c.TIMES, 43.9, 3), ['0', '20 ms', '40 ms', '60 ms']);
  assert.deepEqual(axis(c.TIMES, 760, 4), ['0', '200 ms', '400 ms', '600 ms', '800 ms']);
  // From a second on in seconds, as `ms` writes the values themselves.
  assert.deepEqual(axis(c.TIMES, 1_900, 4), ['0', '0.5 s', '1 s', '1.5 s', '2 s']);
  assert.deepEqual(axis(c.TIMES, 13_000, 3), ['0', '5 s', '10 s', '15 s']);
  assert.deepEqual(axis(c.TIMES, 2_100, 3), ['0', '1 s', '2 s', '3 s']);
  assert.deepEqual(axis(c.TIMES, 100_000, 3), ['0', '50 s', '100 s']);
  assert.deepEqual(axis(c.TIMES, 178_000, 3), ['0', '1 min', '2 min', '3 min']);
  assert.deepEqual(axis(c.TIMES, 9_000_000, 3), ['0', '1 h', '2 h', '3 h']);
  assert.deepEqual(axis(c.BYTE_AXIS, 130_594_021_376, 3), ['0', '50 GiB', '100 GiB', '150 GiB']);
  assert.deepEqual(axis(c.BYTE_AXIS, 399 * 2 ** 20, 3), ['0', '200 MiB', '400 MiB']);
  // Its last tick is more than one GiB, and still says MiB like all others.
  assert.deepEqual(axis(c.BYTE_AXIS, 1_020 * 2 ** 20, 3), ['0', '500 MiB', '1,000 MiB', '1,500 MiB']);
  assert.deepEqual(axis(c.SHARES, 1, 4), ['0 %', '25 %', '50 %', '75 %', '100 %']);
  assert.deepEqual(axis(c.NUMBERS, 9_500, 4), ['0', '2,500', '5,000', '7,500', '10,000']);
});

test('the cells of a table know their column, and whether anything is known', () => {
  const [tag, , caption, [, , [, , ...head]], [, , [, attrs, ...first], [, , ...second]]] = c.table(
    ['Where', 'Hits', ''], [{ attrs: { key: 1 }, cells: ['In RAM', { n: '4' }, ['b', null, 'x']] }, ['On the SSD', { n: '–' }, '–']], {}, 'Since the start');
  assert.deepEqual([tag, caption, attrs], ['table', ['caption', null, 'Since the start'], { key: 1 }]);
  assert.deepEqual(head.map(([, { class: kind }, text]) => [text, kind]), [['Where', null], ['Hits', 'n'], ['', null]]);
  assert.deepEqual(first, [['td', { class: null, 'data-name': 'Where' }, 'In RAM'], ['td', { class: 'n', 'data-name': 'Hits' }, '4'], ['td', { class: null, 'data-name': null }, ['b', null, 'x']]]);
  // A narrow screen leaves these out.
  assert.deepEqual(second.map(([, { class: kind }]) => kind), [null, 'n none', 'none']);
});

test('a time of another day says which', () => {
  const now = new Date(2026, 11, 22, 10, 38, 47).getTime();
  assert.equal(c.when(now, now), '10:38:47');
  assert.equal(c.when(now - 10 * 3_600_000, now, false), '00:38');
  assert.equal(c.when(now - 11 * 3_600_000, now), '21 Dec 23:38');
  assert.equal(c.when(null, now), '–');
});

test('ticks are round, begin at or below the least value and end at or above the largest', () => {
  assert.deepEqual(c.ticks(347), [0, 100, 200, 300, 400]);
  assert.deepEqual(c.ticks(0.3), [0, 0.1, 0.2, 0.3]);
  assert.deepEqual(c.ticks(0), [0, 0.25, 0.5, 0.75, 1]);
  assert.deepEqual(c.ticks(20, 3, 18), [18, 19, 20]);
  for (let i = 0; i < 2_000; i++) {
    const max = 10 ** (i / 200 - 3);
    for (const n of [2, 3, 4, 6]) {
      const t = c.ticks(max, n);
      assert.ok(t[0] === 0 && t.at(-1) >= max * (1 - 1e-9) && t.length <= n + 1 && t.length >= 2, `${max} in ${n}: ${t}`);
    }
  }
});

test('ticks of time are round in the time zone of the clock', () => {
  const at = (h, m, s = 0) => Date.UTC(2026, 11, 22, h, m, s);
  const read = list => list.map(t => new Date(t).toISOString().slice(11, 19));
  assert.deepEqual(read(c.timeTicks(at(9, 1, 7), at(9, 11, 7), 6, 60)), ['09:02:00', '09:04:00', '09:06:00', '09:08:00', '09:10:00']);
  // Midnight in Berlin, and in a zone that is half an hour off.
  assert.deepEqual(read(c.timeTicks(at(0, 0), at(23, 59), 3, 60)), ['11:00:00', '23:00:00']);
  assert.deepEqual(read(c.timeTicks(at(0, 0), at(12, 0), 4, 330)), ['00:30:00', '03:30:00', '06:30:00', '09:30:00']);
  for (const minutes of [10, 60, 1_440]) for (let n = 2; n < 20; n++) {
    const t = c.timeTicks(at(0, 3, 21), at(0, 3, 21) + minutes * 60_000, n, 60);
    assert.ok(t.length >= 1 && t.length <= n + 1, `${minutes} min in ${n}: ${t.length}`);
  }
  // However wide a chart is, no time of day is there twice.
  const wide = c.timeTicks(at(9, 1, 7), at(9, 11, 7), 40, 60);
  assert.deepEqual([wide.length, wide[1] - wide[0]], [10, 60_000]);
});

test('a table has rows at round times, and does not promise more than there are values', () => {
  const to = Date.UTC(2026, 11, 22, 12, 25, 37, 250);
  const read = (minutes, every, end = to, n = 1_440) => {
    const t = Array.from({ length: n }, (_, i) => end - (n - 1 - i) * every).filter(t => t >= to - minutes * 60_000);
    const [step, rows] = c.roundTimes(t, to - minutes * 60_000, to, every);
    return [step / 1_000, rows.length, ...rows.slice(0, 3).map(i => new Date(t[i]).toISOString().slice(11, 19))];
  };
  assert.deepEqual(read(10, 1_000), [10, 60, '12:25:30', '12:25:20', '12:25:10']);
  assert.deepEqual(read(60, 2_000), [30, 96, '12:25:31', '12:25:01', '12:24:31'], 'the 48 minutes that are known');
  // The minutes of a server end at the second at which it was started, those of the page with the clock.
  assert.deepEqual(read(60, 60_000), [60, 61, '12:25:37', '12:24:37', '12:23:37']);
  assert.deepEqual(read(60, 60_000, to - 37_250), [60, 60, '12:25:00', '12:24:00', '12:23:00']);
  assert.deepEqual(read(1_440, 60_000), [900, 96, '12:15:37', '12:00:37', '11:45:37']);
  assert.deepEqual(read(1_440, 60_000, to - 37_250), [900, 96, '12:15:00', '12:00:00', '11:45:00']);
  assert.deepEqual(c.roundTimes([], 0, 600_000, 1_000), [10_000, []]);
});

test('a scale stays in its range', () => {
  const y = c.scale(0, 100, 176, 10);
  assert.deepEqual([0, 50, 100, 200, -5].map(y), [176, 93, 10, 10, 176]);
  assert.equal(c.scale(5, 5, 0, 10)(5), 0);
});

test('a line has a gap where nothing is known, and a value on its own is a dot', () => {
  const id = v => v;
  assert.equal(c.linePath([0, 1, 2, 3, 4, 5], [1, 2, null, 4, null, 6], id, id), 'M0 1L1 2M3 4h0M5 6h0');
  assert.equal(c.linePath([0, 1], [null, NaN], id, id), '');
  assert.equal(c.linePath([], [], id, id), '');
});

test('the nearest value is found in a list that grows', () => {
  const t = [0, 10, 20, 40];
  assert.deepEqual([-5, 4, 5, 6, 29, 31, 99].map(v => c.nearest(t, v)), [0, 0, 0, 1, 2, 3, 3]);
  assert.equal(c.nearest([7], 100), 0);
});

test('labels move apart and stay inside', () => {
  assert.deepEqual(c.spread([10, 60, 100], 14, 0, 200), [10, 60, 100]);
  assert.deepEqual(c.spread([50, 51, 52], 14, 0, 200), [50, 64, 78]);
  assert.deepEqual(c.spread([198, 199, 200], 14, 0, 200), [172, 186, 200]);
  assert.deepEqual(c.spread([52, 50], 14, 0, 200), [64, 50]);
  assert.deepEqual(c.spread([], 14, 0, 200), []);
});

test('the last value and the largest leave out what is not known', () => {
  assert.equal(c.last([1, 2, null, NaN]), 2);
  assert.equal(c.last([null]), null);
  assert.equal(c.largest([[1, null, 5], [NaN, 3]]), 5);
  assert.equal(c.largest([]), 0);
});

test('bursts become a mean of the last values, and gaps stay gaps', () => {
  assert.deepEqual(c.trailing([0, 9, 0, 0, null, 6], 3), [0, 4.5, 3, 3, null, 3]);
  assert.deepEqual(c.trailing([], 10), []);
  assert.equal(c.mean([null, 2, 4]), 3);
  assert.equal(c.mean([null, NaN]), null);
});

test('a quantile of a histogram lies within its bucket', () => {
  const b = [[0.02, 50], [0.03, 90], [Infinity, 100]];
  assert.ok(Math.abs(c.bucketQuantile(0.5, b) - 0.02) < 1e-12);
  assert.ok(Math.abs(c.bucketQuantile(0.7, b) - 0.025) < 1e-12);
  assert.equal(c.bucketQuantile(0.99, b), 0.03, 'beyond the last bound there is only that bound');
  assert.equal(c.bucketQuantile(0.5, []), null);
  assert.equal(c.bucketQuantile(0.5, [[0.02, 0], [Infinity, 0]]), null);
  assert.equal(c.bucketQuantile(0.5, [[Infinity, 5]]), null);
});

test('the counts of the experts are read as they were written', () => {
  const n = new Uint32Array([0, 1, 255, 256, 0x01020304, 0xffffffff]);
  const b64 = Buffer.from(n.buffer).toString('base64');
  assert.deepEqual(Array.from(c.counts(b64)), Array.from(n));
  assert.equal(c.counts('').length, 0);
});

test('experts that share the work', () => {
  const even = c.expertUse(new Uint32Array(512).fill(7));
  assert.ok(Math.abs(even.effective - 512) < 1e-6 && even.silent === 0 && even.load === 1);
  const some = c.expertUse(new Uint32Array(512).fill(9, 0, 92));
  assert.ok(Math.abs(some.effective - 92) < 1e-6 && some.silent === 420);
  assert.deepEqual(c.expertUse(new Uint32Array(4)), { sum: 0, effective: null, silent: 4, load: null });
});

test('how many experts take half of the routes', () => {
  const row = new Uint32Array([1, 0, 50, 4, 30, 15]);
  assert.deepEqual([0.5, 0.51, 0.9, 1].map(q => c.busiest(row, q)), [1, 2, 3, 5]);
  assert.equal(c.busiest(new Uint32Array(512).fill(4_000_000_000), 0.5), 256, 'the sum may be more than 32 bits hold');
  assert.equal(c.busiest(new Uint32Array(4), 0.5), null);
  assert.deepEqual([...row], [1, 0, 50, 4, 30, 15], 'the counts stay in their order');
});

test('a colour between two others', () => {
  assert.deepEqual(c.ramp(['#000000', '#ffffff'], 0.5), [128, 128, 128]);
  assert.deepEqual(c.ramp(['#000000', '#102030', '#ffffff'], 0.5), [16, 32, 48]);
  assert.deepEqual([-1, 0, 1, 9].map(t => c.ramp(['#010203', '#040506'], t)), [[1, 2, 3], [1, 2, 3], [4, 5, 6], [4, 5, 6]]);
});

test('the parts of the memory add up to all of it', () => {
  const row = (id, place, reserved_bytes) => ({ id, place, reserved_bytes, used_bytes: null });
  const m = {
    total_bytes: 1000, available_bytes: 500, page_cache_bytes: 300, vram: null,
    rows: [row('weights', 'device', 250), row('kv', 'device', 60), row('rings', 'device', 10), row('scratch', 'device', 20), row('staging', 'device', 5), row('prefix_ram', 'device', 10), row('host_anon', 'host', 0), row('artifact_cache', 'page_cache', 250)],
  };
  const [bar, ...more] = c.memoryBars(m);
  assert.equal(more.length, 0);
  assert.deepEqual(bar.parts, [['weights', 250], ['state', 80], ['scratch', 25], ['other', 145], ['page_cache', 300], ['free', 200]]);
  assert.equal(bar.parts.reduce((n, [, b]) => n + b, 0), 1000);
  // Of a discrete GPU the weights are in its own memory.
  const [gpu, host] = c.memoryBars({ ...m, vram: { total_bytes: 400, used_bytes: 360, free_bytes: 40 } });
  assert.deepEqual(gpu.parts, [['weights', 250], ['state', 80], ['scratch', 25], ['other', 5], ['free', 40]]);
  assert.deepEqual(host.parts, [['other', 500], ['page_cache', 300], ['free', 200]]);
});
