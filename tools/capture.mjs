/**
 * Render review shots of the running app in headless Chrome on the real GPU.
 *
 *   npm run shots                                  all shots in src/app/shots.ts into shots/
 *   npm run shots -- --shots eyes-rest,behind-back --size 3840x2160 --out shots/a
 *   npm run shots -- --perf 20 --size 3840x2160    pump for 20 s and report frame times
 *   npm run shots -- --perf 20 --uncapped          no vsync: frameMs is then the real cost of a
 *                                                  frame (GPU pass timings are unreliable on Apple)
 *   npm run shots -- --url-params detail=0.5       extra query parameters
 *   npm run shots -- --close --out shots/a         the standard close-ups (CLOSE_CAMERAS in
 *                                                  src/app/shots.ts) as close-NAME.png
 *   npm run shots -- --close hair,lap              only those close-ups
 *   npm run shots -- --times 21.3,21.5,21.7        each capture at these instants (NAME@T.png):
 *                                                  the same view while the wind moves things
 *
 * Exits non-zero if the page reports an error. Console errors and warnings are printed.
 */
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createServer } from 'vite';

const root = resolve(import.meta.dirname, '..');
const args = process.argv.slice(2);
const option = (name, fallback) => {
  const at = args.indexOf(`--${name}`);
  return at >= 0 ? args[at + 1] : fallback;
};
const [width, height] = option('size', '1920x1080').split('x').map(Number);
const out = resolve(root, option('out', 'shots'));
const perfSeconds = Number(option('perf', 0));
const extra = option('url-params', '');
const uncapped = args.includes('--uncapped');
const chromePath = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const server = await createServer({ root, logLevel: 'error', server: { port: 0, hmr: false } });
await server.listen();
const base = server.resolvedUrls.local[0];
// The shot list and the close-up cameras come from the app itself, so they cannot drift.
const { SHOTS, CLOSE_SHOT, CLOSE_CAMERAS } = await server.ssrLoadModule('/src/app/shots.ts');
const shots = option('shots', Object.keys(SHOTS).join(',')).split(',');
/** What to capture: file name, page query, and whether to report the frame stats. */
const closeNames = option('close', '');
const only = closeNames && !closeNames.startsWith('--') ? closeNames.split(',') : null;
const views = args.includes('--close')
  ? Object.entries(CLOSE_CAMERAS)
      .filter(([name]) => !only || only.includes(name))
      .map(([name, cam]) => ({ name: `close-${name}`, query: `shot=${CLOSE_SHOT}&perf=1&cam=${cam.join(',')}`, stats: false }))
  : shots.map((shot) => ({ name: shot, query: `shot=${shot}&perf=1`, stats: true }));
const times = option('times', '').split(',').filter(Boolean);
// All instants of a series settle from the same start (t0), so together they are one continuous run.
const t0 = Math.min(...times.map(Number)) - 3;
const captures = times.length ? views.flatMap((view) => times.map((t) => ({ ...view, name: `${view.name}@${t}`, query: `${view.query}&t=${t}&t0=${t0}` }))) : views;
const profile = mkdtempSync(join(tmpdir(), 'lingey-chrome-'));
// --mute-audio keeps the machine quiet while the audio graph still runs.
const chrome = spawn(chromePath, [
  '--headless=new',
  '--remote-debugging-port=0',
  `--user-data-dir=${profile}`,
  '--no-first-run',
  '--enable-unsafe-webgpu',
  '--enable-gpu',
  '--use-angle=metal',
  '--hide-scrollbars',
  '--mute-audio',
  ...(uncapped ? ['--disable-frame-rate-limit', '--disable-gpu-vsync'] : []),
  'about:blank',
]);

let failed = false;
try {
  const endpoint = await new Promise((ok, fail) => {
    let text = '';
    const timer = setTimeout(() => fail(new Error(`Chrome did not start\n${text}`)), 20000);
    chrome.stderr.on('data', (data) => {
      text += data;
      const found = text.match(/DevTools listening on (ws:\/\/\S+)/);
      if (found) {
        clearTimeout(timer);
        ok(found[1]);
      }
    });
  });
  const port = new URL(endpoint).port;
  const target = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
  const socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((ok) => (socket.onopen = ok));
  let id = 0;
  const waiting = new Map();
  const seen = new Set();
  socket.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.id) waiting.get(message.id)?.(message);
    let line = null;
    if (message.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(message.params.type)) {
      line = `[${message.params.type}] ${message.params.args.map((a) => a.value ?? a.description ?? '').join(' ')}`;
    }
    if (message.method === 'Runtime.exceptionThrown') {
      line = `[exception] ${message.params.exceptionDetails.exception?.description ?? message.params.exceptionDetails.text}`;
      failed = true;
    }
    if (line && !seen.has(line)) {
      seen.add(line);
      console.log(line.slice(0, 600));
    }
  };
  const send = (method, params = {}) =>
    new Promise((ok, fail) => {
      waiting.set(++id, (m) => (m.error ? fail(new Error(`${method}: ${m.error.message}`)) : ok(m.result)));
      socket.send(JSON.stringify({ id, method, params }));
    });
  const evaluate = async (expression) =>
    (await send('Runtime.evaluate', { expression, returnByValue: true })).result.value;

  await send('Runtime.enable');
  await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });

  async function open(query) {
    await send('Page.navigate', { url: `${base}?${query}&res=${width}x${height}${extra ? `&${extra}` : ''}` });
    await sleep(300);
    for (let i = 0; i < 600; i++) {
      const state = await evaluate('window.__lingey ? [window.__lingey.ready, window.__lingey.error] : null');
      if (state?.[1]) throw new Error(state[1]);
      if (state?.[0]) return;
      await sleep(200);
    }
    throw new Error('page never became ready');
  }

  mkdirSync(out, { recursive: true });
  if (perfSeconds) {
    await open('autopump=1&perf=1');
    // A real key press, so the sound starts and its errors show up here too.
    await send('Input.dispatchKeyEvent', { type: 'keyDown', code: 'Space', key: ' ' });
    for (let t = 5; t <= perfSeconds; t += 5) {
      await sleep(5000);
      console.log(`t=${t}s`, await evaluate('JSON.stringify(window.__lingey.stats())'));
    }
    console.log('buildMs', await evaluate('Math.round(window.__lingey.buildMs)'));
  } else {
    for (const { name, query, stats } of captures) {
      await open(query);
      // Time for temporal effects to settle and GPU timings to come back.
      await sleep(1500);
      const { data } = await send('Page.captureScreenshot', { format: 'png' });
      const file = join(out, `${name}.png`);
      writeFileSync(file, Buffer.from(data, 'base64'));
      if (stats) console.log(file, await evaluate('JSON.stringify(window.__lingey.stats())'), 'buildMs', await evaluate('Math.round(window.__lingey.buildMs)'));
      else console.log(file);
    }
  }
  socket.close();
} catch (error) {
  console.error(String(error.message ?? error).slice(0, 3000));
  failed = true;
} finally {
  const exited = new Promise((ok) => chrome.once('exit', ok));
  chrome.kill();
  await exited;
  await server.close();
  rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
}
process.exit(failed ? 1 : 0);
