// Runs the shipped docs/worker.js + poker.js + poker.wasm in Node, exactly as the site calls
// them, and checks results and error messages. Run with: make test-wasm (needs Node 18+).
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const docs = path.resolve(import.meta.dirname ?? path.dirname(new URL(import.meta.url).pathname), '../docs');
const read = (url) => fs.readFileSync(path.join(docs, path.basename(String(url))));

// A minimal imitation of a browser Web Worker: just the globals the two scripts use.
let onReply;
const self = {
  location: { href: 'http://localhost/worker.js', pathname: '/worker.js' },
  postMessage: (m) => onReply(m),
  fetch: async (u) => new Response(read(u.url ?? u), {
    headers: { 'content-type': String(u.url ?? u).endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream' },
  }),
  WorkerGlobalScope: function () {}, console, performance, URL, Response, WebAssembly,
  TextDecoder, TextEncoder, setTimeout, clearTimeout,
};
self.self = self;
self.importScripts = (f) => vm.runInContext(read(f).toString(), ctx, { filename: f });
const ctx = vm.createContext(self);

const boot = new Promise((res) => { onReply = res; });
vm.runInContext(read('worker.js').toString(), ctx, { filename: 'worker.js' });
const ready = await boot;
if (ready.type !== 'ready') { console.error(ready); process.exit(1); }

let id = 0;
const call = (d) => new Promise((res) => {
  onReply = res;
  self.onmessage({ data: { id: ++id, hero: 'AsKs', board: 'Qs7s2d', opps: ['random'], samples: 200000, seed: 1, maxLeaves: 5e7, weights: W, ...d } });
});
const W = [0, 1, 2, 3].map((i) => `data/approx_weights_s${i}.bin`).join(',');
const EXACT = 0.726829815;   // equity of AsKs on Qs7s2d vs one random hand, by enumeration

let failed = 0;
const check = (name, ok, got) => { failed += !ok; console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${name}  ${got}`); };
const near = async (name, d, tol) => {
  const r = await call(d), eq = r.result?.equity?.value ?? r.result?.equity;
  check(name, r.type === 'result' && Math.abs(eq - EXACT) <= tol, eq ?? r.message);
};
const fails = async (name, d, want) => {
  const r = await call(d);
  check(name, r.type === 'error' && r.message.includes(want), r.message ?? `no error, equity ${r.result.equity.value ?? r.result.equity}`);
};

await near('exact', { method: 'exact' }, 1e-9);
await near('Monte Carlo', { method: 'mc' }, 0.005);
await near('hybrid', { method: 'hybrid' }, 0.005);
await near('network', { method: 'approx' }, 0.03);
for (const method of ['exact', 'mc', 'hybrid', 'approx'])
  await fails(`${method}: duplicate card`, { method, hero: 'AsAs' }, 'duplicate card: As');
await fails('card shared by hero and board', { method: 'mc', board: 'As7s2d' }, 'duplicate card: As');
await fails('bad range', { method: 'exact', opps: ['ZZ'] }, 'bad range token: ZZ');
await fails('bad weight', { method: 'mc', opps: ['QQ:abc'] }, "bad range weight: 'abc'");
await fails('range with nothing in it', { method: 'mc', opps: [','] }, 'empty range');
await fails('impossible range', { method: 'mc', opps: ['AsKs'] }, 'no possible holdings');
await fails('two weight files', { method: 'approx', weights: 'data/approx_weights_s0.bin,data/approx_weights_s1.bin' }, 'one file or four');
await near('still works after errors', { method: 'exact' }, 1e-9);
console.log(failed ? `\n${failed} WASM CHECKS FAILED` : '\nALL WASM CHECKS PASSED');
process.exit(failed ? 1 : 0);
