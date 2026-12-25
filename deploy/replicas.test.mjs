// Run with node --test deploy/replicas.test.mjs
import assert from 'node:assert/strict';
import { once } from 'node:events';
import http from 'node:http';
import { test } from 'node:test';
import { createRouter } from './replicas.mjs';

const deployment = { build: 'test', tokenizer: 'tiny', template: 'tiny', features: 'default', images: false };
const model = {
  id: 'spark', max_model_len: 4096, created: 0,
  x_sparkplug: {
    arch: 'tiny', recipe: 'tiny', artifact_uuid: 'test', mtp_k: 0, runtime_profile: 'moe',
    runtime_profile_requested: 'auto', residency: 'host', max_concurrency: 2,
  },
};

async function listen(t, server) {
  server.listen(0, 'localhost');
  await once(server, 'listening');
  t.after(() => {
    server.close();
    server.closeAllConnections();
  });
  return 'http://localhost:' + server.address().port;
}

async function setup(t) {
  const replicas = [];
  const nodes = [];
  for (const name of ['left', 'right']) {
    const node = {
      name, calls: [], model: structuredClone(model),
      health: { status: 'ready', state: 'Ready', active: 0, queue_depth: 0, max_concurrency: 2 },
      started: performance.now() - 60000,
      answer: (_, res) => res.end(name),
    };
    node.server = http.createServer(async (req, res) => {
      if (req.url === '/healthz') {
        if (node.dropProbe) return res.destroy();
        return res.end(JSON.stringify({ ...node.health, uptime_s: (performance.now() - node.started) / 1000 }));
      }
      if (req.url === '/v1/models') {
        if (req.headers.authorization !== 'Bearer probe') return res.writeHead(401).end();
        return res.end(JSON.stringify({ data: [{ ...node.model, created: Date.now() }] }));
      }
      let body = '';
      for await (const chunk of req) body += chunk;
      node.calls.push({ path: req.url, body, headers: req.headers });
      node.answer(req, res);
    });
    replicas.push({ url: await listen(t, node.server), ...deployment });
    nodes.push(node);
  }
  const config = { replicas, models: { data: [model] }, maxBodyBytes: 1024 };
  const url = await listen(t, createRouter(config, 'probe'));
  function post(id, headers = {}, path = '/v1/responses', body = JSON.stringify({ model: 'spark', prompt_cache_key: id })) {
    return fetch(url + path, { method: 'POST', headers, body });
  }
  const send = async (...args) => (await post(...args)).text();
  return { left: nodes[0], right: nodes[1], post, send, config, url };
}

test('thread, tenant, model, missing keys and child agents have separate owners', async t => {
  const { send, left } = await setup(t);
  assert.equal(await send('a'), 'left');
  assert.equal(await send('a'), 'left');
  assert.equal(await send('a', { authorization: 'Bearer another' }), 'right');
  assert.equal(await send('a', {}, undefined, '{"model":"other","prompt_cache_key":"a"}'), 'left');
  const path = '/v1/messages?beta=true';
  const main = { 'x-claude-code-session-id': 'p', 'x-api-key': 'key' };
  const child = { ...main, 'x-claude-code-agent-id': 'child' };
  assert.equal(await send(null, main, path), 'right');
  assert.equal(await send(null, child, path), 'left');
  assert.equal(await send(null, main, path), 'right');
  const body = ' { "model": "spark", "metadata": {"user_id": "{\\"session_id\\":\\"p\\"}"} }\n';
  assert.equal(await send(null, { 'x-api-key': 'key', 'x-claude-code-agent-id': 'child' }, path, body), 'left');
  assert.equal(left.calls.at(-1).body, body);
  assert.equal(left.calls.at(-1).path, path);
  assert.equal(left.calls.at(-1).headers['x-api-key'], 'key');
  assert.equal(left.calls.at(-1).headers.authorization, undefined);
  assert.notEqual(await send(), await send());
});

test('one application request when an owner fills, drains or dies, no work when all are full', async t => {
  const { send, left, right, post } = await setup(t);
  assert.equal(await send('a'), 'left');
  Object.assign(left.health, { active: 2, state: 'Busy' });
  assert.equal(await send('a'), 'right');
  right.health.queue_depth = 1;
  const refused = await post('a');
  assert.equal(refused.status, 503);
  assert.equal(refused.headers.get('retry-after'), '1');
  assert.equal(left.calls.length + right.calls.length, 2);
  left.health.active = 1;
  right.health.status = 'draining';
  assert.equal(await send('a'), 'left');
  left.server.close();
  Object.assign(right.health, { status: 'ready', queue_depth: 0 });
  assert.equal(await send('a'), 'right');
  assert.equal(right.calls.length, 2);
});

test('restarts invalidate owners, incompatible or unverified replicas never get prompts', async t => {
  const { send, left, right, post, config } = await setup(t);
  assert.equal(await send('a'), 'left');
  left.started = performance.now();
  assert.equal(await send('a'), 'right');
  right.model.x_sparkplug.artifact_uuid = 'different';
  assert.equal(await send('a'), 'left');
  left.model.max_model_len--;
  assert.equal((await post('a')).status, 503);
  assert.equal(right.calls.length, 1);
  const incomplete = structuredClone(config);
  delete incomplete.models.data[0].x_sparkplug.recipe;
  assert.throws(() => createRouter(incomplete, 'probe'));
  config.replicas[0].images = true;
  assert.throws(() => createRouter(config, 'probe'));
});

test('reservations cover concurrent first calls before health catches up, cancellation releases them', async t => {
  const { left, send, post } = await setup(t);
  const closed = Promise.withResolvers();
  let stopped = 0;
  left.answer = (_, res) => {
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    res.write('data: first\n\n');
    res.on('close', () => { if (++stopped === 2) closed.resolve(); });
  };
  const replies = await Promise.all([post('a'), post('a')]);
  assert.equal(left.calls.length, 2);
  assert.equal(await send('a'), 'right');
  for (const res of replies) {
    const reader = res.body.getReader();
    assert.equal(new TextDecoder().decode((await reader.read()).value), 'data: first\n\n');
    await reader.cancel();
  }
  await closed.promise;
  left.answer = (_, res) => res.end('released');
  assert.equal(await send('new'), 'released');
});

test('preserves refusals and never retries after dispatch, even on a broken stream', async t => {
  const { post, left, right } = await setup(t);
  right.health.active = 2;
  for (const status of [429, 503, 529]) {
    left.answer = (_, res) => res.writeHead(status, { 'Retry-After': '4' }).end('busy');
    const reply = await post('a');
    assert.equal(reply.status, status);
    assert.equal(reply.headers.get('retry-after'), '4');
    assert.equal(await reply.text(), 'busy');
  }
  right.health.active = 1;
  left.answer = (_, res) => res.destroy();
  assert.equal((await post('a')).status, 502);
  left.answer = (_, res) => {
    res.write('data: tool\n\n');
    setTimeout(() => res.destroy(), 30);
  };
  await assert.rejects(async () => (await post('a')).text());
  assert.equal(right.calls.length, 0);
  assert.equal(left.calls.length, 5);
});

test('only inference routes, bounded request bodies', async t => {
  const { post, url, left, right } = await setup(t);
  for (const path of ['/metrics', '/selfcheck', '/dashboard', '/healthz']) {
    assert.equal((await fetch(url + path)).status, 404);
  }
  assert.equal((await post('a', {}, undefined, 'x'.repeat(1025))).status, 413);
  assert.equal(left.calls.length + right.calls.length, 0);
});

test('explicit session wins over the thread header, which wins over a per-call key', async t => {
  const { send } = await setup(t);
  const thread = { 'thread-id': 'codex' };
  const override = { ...thread, 'x-sparkplug-session': 'custom' };
  assert.equal(await send('one', thread), 'left');
  assert.equal(await send('two', override), 'right');
  assert.equal(await send('three', override), 'right');
  assert.equal(await send('four', thread), 'left');
});

test('a disconnect before the first event closes the one submitted request', async t => {
  const { left, right, url } = await setup(t);
  const started = Promise.withResolvers();
  const closed = Promise.withResolvers();
  left.answer = (_, res) => {
    res.on('close', closed.resolve);
    started.resolve();
  };
  const cancel = new AbortController();
  const call = fetch(url + '/v1/completions', { method: 'POST', body: '{}', signal: cancel.signal });
  await started.promise;
  cancel.abort();
  await assert.rejects(call, { name: 'AbortError' });
  await closed.promise;
  assert.equal(left.calls.length, 1);
  assert.equal(right.calls.length, 0);
});

test('loss during the checks falls through before submitting the body', async t => {
  const { left, right, send } = await setup(t);
  assert.equal(await send('a'), 'left');
  left.dropProbe = true;
  assert.equal(await send('a'), 'right');
  left.dropProbe = false;
  assert.equal(await send('a'), 'right');
  assert.equal(left.calls.length, 1);
  assert.equal(right.calls.length, 2);
});

test('a refused move keeps the last successful owner', async t => {
  const { left, right, post, send } = await setup(t);
  assert.equal(await send('a'), 'left');
  left.health.active = 2;
  right.answer = (_, res) => res.writeHead(429, { 'Retry-After': '1' }).end('busy');
  assert.equal((await post('a')).status, 429);
  left.health.active = 1;
  right.answer = (_, res) => res.end('right');
  assert.equal(await send('a'), 'left');
  assert.equal(right.calls.length, 1);
});

test('a broken stream cannot replace a completed turn on the previous owner', async t => {
  const { left, right, post, send } = await setup(t);
  assert.equal(await send('a'), 'left');
  left.health.active = 2;
  right.answer = (_, res) => {
    res.write('data: partial\n\n');
    setTimeout(() => res.destroy(), 30);
  };
  const partial = await post('a');
  assert.equal(partial.status, 200);
  await assert.rejects(partial.text());
  left.health.active = 1;
  right.answer = (_, res) => res.end('right');
  assert.equal(await send('a'), 'left');
  assert.equal(right.calls.length, 1);
});
