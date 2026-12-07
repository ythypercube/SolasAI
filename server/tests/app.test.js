import assert from 'node:assert/strict';
import http from 'node:http';
import { after, before, test } from 'node:test';

// Stand-in for the Python model API so the Node routes can be tested in isolation.
const received = [];
const modelApi = http.createServer((req, res) => {
  let body = '';
  req.on('data', (chunk) => (body += chunk));
  req.on('end', () => {
    received.push({ url: req.url, body: JSON.parse(body || '{}') });
    if (req.url === '/api/ai/chat-plain') {
      res.setHeader('Content-Type', 'text/plain').end('Model says hello there friend.');
    } else {
      res.setHeader('Content-Type', 'application/json').end('{"ok":true}');
    }
  });
});

let app;
let base;
let appServer;

before(async () => {
  await new Promise((resolve) => modelApi.listen(0, '127.0.0.1', resolve));
  process.env.VERCEL = '1'; // import the app without opening its own listener
  process.env.WEB_SEARCH_ENABLED = 'false';
  process.env.SOLASGPT_URL = `http://127.0.0.1:${modelApi.address().port}/api/ai`;
  ({ default: app } = await import('../src/app.js'));
  appServer = http.createServer(app);
  await new Promise((resolve) => appServer.listen(0, '127.0.0.1', resolve));
  base = `http://127.0.0.1:${appServer.address().port}`;
});

after(() => {
  appServer.close();
  modelApi.close();
});

const post = (path, body) =>
  fetch(base + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  });

test('/chat-plain forwards to the SolasGPT model API', async () => {
  const res = await post('/chat-plain', { sessionId: 't', message: 'tell me about creepers' });
  assert.equal(res.status, 200);
  assert.match(await res.text(), /Model says hello there friend/);
  assert.ok(received.some((r) => r.url === '/api/ai/chat-plain' && r.body.sessionId === 't'));
});

test('/health reports the solasgpt provider only', async () => {
  const data = await (await fetch(`${base}/health`)).json();
  assert.equal(data.provider, 'solasgpt');
  assert.equal(data.model, 'solasgpt');
});

test('/chat rejects an empty message', async () => {
  const res = await post('/chat', { sessionId: 't', message: '' });
  assert.equal(res.status, 400);
});

test('/mc-agent returns an action for a game state', async () => {
  const res = await post('/mc-agent', { sessionId: 'mc', objective: 'collect wood', state: {} });
  assert.equal(res.status, 200);
  assert.equal((await res.json()).ok, true);
});
