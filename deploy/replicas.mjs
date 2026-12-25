// Optional loopback gateway for independent sparkplug serve processes. See docs/OPS_DEPLOY.md.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import http from 'node:http';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';
import { isDeepStrictEqual } from 'node:util';

const positive = n => Number.isSafeInteger(n) && n > 0;
const present = s => typeof s === 'string' && s.trim() !== '';
const lifetime = 60 * 60 * 1000;
const maxSessions = 16384;

// Never retain the prompt, credentials, or the user's account as a session id.
function session(headers, body, path) {
  try {
    const data = JSON.parse(body);
    const messages = path === '/v1/messages';
    let id = headers['x-sparkplug-session'];
    if (!present(id) && path === '/v1/responses') id = headers['thread-id'];
    if (!present(id) && messages) id = headers['x-claude-code-session-id'];
    if (!present(id)) id = data.prompt_cache_key;
    if (!present(id) && messages) id = JSON.parse(data.metadata.user_id).session_id;
    if (!present(id)) return;
    const child = messages ? headers['x-claude-code-agent-id'] : null;
    return createHash('sha256').update(JSON.stringify([
      headers.authorization, headers['x-api-key'], data.model, id, child,
    ])).digest('hex');
  } catch {
    // Let the server report malformed input in the dialect of the request.
  }
}

function endToEnd(headers) {
  const clean = { ...headers };
  for (const field of ['host', 'connection', 'keep-alive', 'proxy-connection', 'proxy-authorization',
    'proxy-authenticate', 'transfer-encoding', 'trailer', 'te', 'upgrade', 'expect',
    ...(headers.connection || '').toLowerCase().split(',')]) {
    delete clean[field.trim()];
  }
  return clean;
}

// Ignore only the clock. In particular, two artifacts with the same model name need not agree.
function identity(models) {
  return models.data.map(({ created, ...entry }) => entry);
}

function complete({ id, max_model_len: context, x_sparkplug: info }) {
  return present(id) && positive(context) && positive(info?.max_concurrency)
    && [info.arch, info.artifact_uuid, info.recipe, info.residency, info.runtime_profile, info.runtime_profile_requested].every(present)
    && (info.mtp_k === 'auto' || (Number.isSafeInteger(info.mtp_k) && info.mtp_k >= 0));
}

async function probe(server, expected, token) {
  const agent = new http.Agent({ keepAlive: true, maxSockets: 1 });
  const signal = AbortSignal.timeout(1000);
  let socket;
  async function get(path, headers = {}) {
    const response = await new Promise((resolve, reject) => {
      http.get(new URL(path, server.url), { agent, signal, headers }, resolve).on('error', reject);
    });
    socket ??= response.socket;
    if (response.statusCode !== 200 || socket !== response.socket) throw Error();
    let data = '';
    response.setEncoding('utf8');
    for await (const chunk of response) {
      data += chunk;
      if (data.length > 1024 * 1024) throw Error();
    }
    return JSON.parse(data);
  }
  try {
    const models = await get('/v1/models', token ? { authorization: 'Bearer ' + token } : {});
    if (!isDeepStrictEqual(identity(models), expected)) throw Error();
    const start = performance.now();
    const pending = server.pending;
    const h = await get('/healthz');
    if (h.status !== 'ready' || !['Ready', 'Busy'].includes(h.state)
        || h.max_concurrency !== expected[0].x_sparkplug.max_concurrency
        || ![h.active, h.queue_depth].every(n => Number.isSafeInteger(n) && n >= 0)
        || !Number.isFinite(h.uptime_s) || h.uptime_s < 0) throw Error();

    // Boot time lies between the send and receive times minus uptime. A non-overlapping
    // interval means a restart even when the new uptime exceeds the last observed one.
    const earliest = start - h.uptime_s * 1000;
    const latest = performance.now() - h.uptime_s * 1000;
    if (earliest > server.latest + 1) server.epoch++;
    server.latest = latest;
    return { server, agent, socket, health: h, pending, epoch: server.epoch };
  } catch {
    agent.destroy();
    server.epoch++;
  }
}

// Reuse the connection on which both probes succeeded. If it has closed, stop before
// writing any part of the call. After end() even a missing response is ambiguous.
async function forward(target, req, res, body, signal, dispatched) {
  const { agent, server, socket } = target;
  let sent = false;
  try {
    const headers = endToEnd(req.headers);
    headers['content-length'] = body.length;
    const upstream = await new Promise((resolve, reject) => {
      const call = http.request(server.url, { agent, signal, headers, method: req.method, path: req.url }, resolve);
      call.on('error', reject);
      call.on('socket', connected => {
        if (connected !== socket || socket.destroyed || signal.aborted) {
          call.destroy(Error());
          return;
        }
        sent = true;
        call.end(body);
        dispatched();
      });
    });
    res.writeHead(upstream.statusCode, endToEnd(upstream.headers));
    res.flushHeaders();
    await pipeline(upstream, res);
    return true;
  } catch (error) {
    if (sent) throw error;
    return false;
  }
}

function fail(res, status, message) {
  if (res.destroyed) return;
  if (res.headersSent) return res.destroy();
  if (status === 503) res.setHeader('retry-after', '1');
  res.writeHead(status, { 'content-type': 'application/json', connection: 'close' });
  res.end(JSON.stringify({ error: { type: 'replica_error', message } }));
}

export function createRouter({ replicas, models, maxBodyBytes = 32 << 20 }, token) {
  const expected = identity(models);
  if (!positive(maxBodyBytes) || !replicas.length || !expected.length || !expected.every(complete)) {
    throw Error('Invalid limits or model manifest');
  }
  const servers = replicas.map(({ url, ...manifest }) => {
    const origin = new URL(url);
    if (origin.protocol !== 'http:' || origin.href !== origin.origin + '/') throw Error('Expected HTTP origin');
    if (!['build', 'template', 'tokenizer', 'features'].every(k => present(manifest[k])) ||
        typeof manifest.images !== 'boolean') throw Error('Incomplete deployment manifest');
    return { url: origin, manifest, epoch: 0, pending: 0, last: 0 };
  });
  if (!servers.every(s => isDeepStrictEqual(s.manifest, servers[0].manifest))
      || new Set(servers.map(s => s.url.origin)).size !== servers.length) throw Error('Mismatched or duplicate replicas');

  const owners = new Map();
  let order = 0;
  let buffered = 0;

  async function route(req, res) {
    const path = req.url.split('?')[0];
    const generation = req.method === 'POST' && ['/v1/completions', '/v1/chat/completions', '/v1/responses', '/v1/messages'].includes(path);
    const metadata = req.method === 'GET' && /^\/v1\/models(?:\/.+)?$/.test(path);
    if (!(generation || metadata || (req.method === 'POST' && path === '/v1/messages/count_tokens'))) {
      return fail(res, 404, 'Unknown endpoint');
    }
    const cancel = new AbortController();
    res.once('close', () => cancel.abort());
    let size = 0;
    let probes = [];
    try {
      const chunks = [];
      for await (const chunk of req.iterator({ destroyOnReturn: false })) {
        if (size + chunk.length > maxBodyBytes) return fail(res, 413, 'Request too large');
        if (buffered + chunk.length > 2 * maxBodyBytes) return fail(res, 503, 'Request buffers full');
        buffered += chunk.length;
        size += chunk.length;
        chunks.push(chunk);
      }
      const body = Buffer.concat(chunks, size);
      chunks.length = 0;
      const key = generation && session(req.headers, body, path);
      probes = (await Promise.all(servers.map(s => probe(s, expected, token)))).filter(Boolean);
      while (probes.length && !cancel.signal.aborted) {
        // Selection and reservation are synchronous. Count each proxied call once even
        // after it shows up in health, and include work already on a server at startup.
        const entry = key && (owners.get(key) || {});
        const owner = entry && (entry.pending || entry.accepted);
        const load = p => generation ? Math.max(p.server.pending, p.health.active + Math.max(0, p.server.pending - p.pending)) : 0;
        const eligible = probes.filter(p => p.epoch === p.server.epoch && !p.socket.destroyed &&
          (!generation || (!p.health.queue_depth && load(p) < p.health.max_concurrency)));
        const pinned = eligible.find(p => owner && owner.server === p.server && owner.epoch === p.epoch && owner.until > performance.now());
        const target = pinned || eligible.sort((a, b) => load(a) - load(b) || a.server.last - b.server.last)[0];
        if (!target) break;
        const { server, epoch } = target;
        const assignment = { server, epoch, until: performance.now() + lifetime };
        if (generation) {
          server.pending++;
          if (!pinned) server.last = ++order;
          if (key) {
            // Simultaneous turns see the reservation, but a refusal cannot move a
            // conversation away from its last successful owner.
            entry.pending = assignment;
            owners.delete(key);
            owners.set(key, entry);
            if (owners.size > maxSessions) owners.delete(owners.keys().next().value);
          }
        }
        try {
          if (await forward(target, req, res, body, cancel.signal, () => {
            for (const p of probes) if (p !== target) p.agent.destroy();
          })) {
            if (entry && res.statusCode >= 200 && res.statusCode < 300) entry.accepted = assignment;
            return;
          }
        } finally {
          if (generation) server.pending--;
          if (entry?.pending === assignment) delete entry.pending;
        }
        probes.splice(probes.indexOf(target), 1);
        target.agent.destroy();
      }
      fail(res, 503, 'No compatible replica available');
    } finally {
      buffered -= size;
      for (const p of probes) p.agent.destroy();
    }
  }

  return http.createServer({ requestTimeout: 30000 }, (req, res) => {
    route(req, res).catch(() => fail(res, 502, 'Upstream failure, request may have been accepted'));
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const config = JSON.parse(readFileSync(process.argv[2], 'utf8'));
  if (!positive(config.port)) throw Error('Expected a listening port');
  createRouter(config, process.env.SPARKPLUG_API_KEY).listen(config.port, 'localhost');
}
