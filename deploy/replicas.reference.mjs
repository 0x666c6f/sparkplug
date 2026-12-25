// End-to-end test. Pass the CPU build directory containing sparkplug and examples/loadprobe.
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { createInterface } from 'node:readline';
import { setTimeout as sleep } from 'node:timers/promises';
import { test } from 'node:test';
import { createRouter } from './replicas.mjs';

const bin = process.argv[2];
const key = 'local-test-key';
const headers = { authorization: 'Bearer ' + key, 'content-type': 'application/json' };

async function start(t, model) {
  const child = spawn(bin + '/sparkplug', [
    'serve', model, '--port', '0', '--served-model-name', 'spark', '--backend', 'reference',
    '--max-concurrency', '1', '--slots', '4', '--max-context', '1024', '--checkpoint-budget', '64MiB',
    '--mtp-k', '0', '--cpu-affinity', 'off',
  ], { env: { CUDA_VISIBLE_DEVICES: '', SPARKPLUG_API_KEY: key } });
  t.after(() => child.kill());
  const log = createInterface({ input: child.stderr });
  let messages = '';
  for await (const line of log) {
    messages += line + '\n';
    const match = line.match(/listening on (\S+)/);
    if (match) {
      child.stderr.resume();
      return { child, url: 'http://' + match[1] };
    }
  }
  throw Error(messages);
}

async function completed(node) {
  const page = await (await fetch(node.url + '/metrics')).text();
  return Number(page.match(/^sparkplug_requests_total\{outcome="length"\} (\d+)/m)[1]);
}

function post(url, data, path = '/v1/completions', auth = headers) {
  return fetch(url + path, { method: 'POST', headers: auth, body: JSON.stringify({
    model: 'spark', temperature: 0, [path === '/v1/responses' ? 'max_output_tokens' : 'max_tokens']: 8, ignore_eos: true, ...data,
  }) });
}

test('return to a warm slot, move on saturation and on loss, preserve greedy tokens', { timeout: 120000 }, async t => {
  const dir = mkdtempSync(tmpdir() + '/replicas-');
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = dir + '/tiny.splug';
  execFileSync(bin + '/examples/loadprobe', ['make', file, '--index-mib', '1', '--sections', '0']);
  const a = await start(t, file);
  const b = await start(t, file);
  const direct = await start(t, file);
  const models = await (await fetch(a.url + '/v1/models', { headers })).json();
  const replicas = [a, b].map(({ url }) => ({ url, build: 'test', tokenizer: 'tiny', template: 'tiny', features: 'default', images: false }));
  const router = createRouter({ replicas, models }, key).listen(0, 'localhost');
  await once(router, 'listening');
  t.after(() => { router.close(); router.closeAllConnections(); });
  const url = 'http://localhost:' + router.address().port;
  const prompt = 'Read the Rust function and explain what happens when the input slice is empty. fn first(xs: &[u8]) -> Option<u8> { xs.first().copied() }';
  async function compare(input) {
    const body = { prompt: input, logprobs: 0, prompt_cache_key: 'thread' };
    const routed = await (await post(url, body)).json();
    const reference = await (await post(direct.url, body)).json();
    assert.equal(routed.choices?.[0].logprobs.tokens.length, 8, JSON.stringify(routed));
    assert.deepEqual(routed.choices, reference.choices);
    return routed.usage.prompt_tokens_details.cached_tokens;
  }
  const warm = prompt + '\nNow write a unit test for that case.';
  assert.equal(await compare(prompt), 0);
  const cached = await compare(warm);
  assert.ok(cached > 0);
  assert.deepEqual(await Promise.all([completed(a), completed(b)]), [2, 0]);

  const busy = await post(a.url, { prompt: 'List the powers of two.', max_tokens: 768, stream: true });
  assert.equal((await (await fetch(a.url + '/healthz')).json()).active, 1);
  assert.equal(await compare(warm), 0);
  assert.equal(await completed(b), 1);
  await busy.body.cancel();
  const exited = once(b.child, 'exit');
  b.child.kill('SIGKILL');
  await exited;
  while ((await (await fetch(a.url + '/healthz')).json()).active) await sleep(10);
  assert.ok(await compare(warm) > 0);
  assert.equal(await completed(a), 3);
  assert.equal((await post(url, { prompt }, undefined, {})).status, 401);
  for (const [path, data, auth] of [
    ['/v1/chat/completions', { messages: [{ role: 'user', content: 'Explain a stack.' }] }, headers],
    ['/v1/responses', { input: 'Explain a queue.' }, headers],
    ['/v1/messages?beta=true', { messages: [{ role: 'user', content: 'Explain a heap.' }] },
      { 'x-api-key': key, 'anthropic-version': '2023-06-01', 'content-type': 'application/json' }],
  ]) {
    const reply = await post(url, { ...data, stream: true }, path, auth);
    const text = await reply.text();
    assert.equal(reply.status, 200, text);
    assert.match(text, /\[DONE\]|response\.(completed|incomplete)|message_stop/);
  }
  t.diagnostic('cached tokens on the first return: ' + cached);
});
