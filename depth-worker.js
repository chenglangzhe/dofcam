// Depth pipeline for 景深相机, off the main thread so the viewfinder stays smooth:
// model input -> Depth Anything V2 -> robust normalise -> colour guided filter.
import * as ort from './ort/ort.bundle.min.js';

let session = null;
let ema = null; // smoothed depth range for the live viewfinder (stops flicker)
let queue = Promise.resolve();

self.onmessage = e => {
  const m = e.data;
  // One inference at a time: the session cannot run concurrently.
  queue = queue.then(() => handle(m)).catch(err => {
    self.postMessage({ type: 'err', id: m.id, msg: String((err && err.message) || err) });
  });
};

async function handle(m) {
  if (m.type === 'init') {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmBinary = m.wasm;
    ort.env.wasm.wasmPaths = { mjs: new URL('ort/ort-wasm-glue.js', self.location.href).href, wasm: m.wasmUrl };
    session = await ort.InferenceSession.create(m.model, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    self.postMessage({ type: 'ready', id: m.id });
    return;
  }
  if (m.type === 'run') {
    const t0 = performance.now();
    const { mw, mh } = m, N = mw * mh, f = new Float32Array(3 * N), px = m.m;
    const M = [0.485, 0.456, 0.406], SD = [0.229, 0.224, 0.225];
    for (let i = 0; i < N; i++) for (let k = 0; k < 3; k++) f[k * N + i] = (px[i * 4 + k] / 255 - M[k]) / SD[k];
    const res = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', f, [1, 3, mh, mw]) });
    const o = res[session.outputNames[0]], dims = o.dims;
    const t1 = performance.now();
    const u8 = refine({ d: o.data, w: dims[dims.length - 1], h: dims[dims.length - 2] }, m);
    self.postMessage({ type: 'out', id: m.id, u8, w: m.gw, h: m.gh, tInfer: t1 - t0, tRefine: performance.now() - t1 }, [u8.buffer]);
  }
}

function boxMean(src, w, h, r) {
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w; let s = 0; const e0 = Math.min(r, w - 1);
    for (let x = 0; x <= e0; x++) s += src[row + x];
    for (let x = 0; x < w; x++) {
      const a = x - r - 1, b = x + r;
      if (x > 0) { if (b < w) s += src[row + b]; if (a >= 0) s -= src[row + a]; }
      tmp[row + x] = s / (Math.min(w - 1, b) - Math.max(0, x - r) + 1);
    }
  }
  for (let x = 0; x < w; x++) {
    let s = 0; const e0 = Math.min(r, h - 1);
    for (let y = 0; y <= e0; y++) s += tmp[y * w + x];
    for (let y = 0; y < h; y++) {
      const a = y - r - 1, b = y + r;
      if (y > 0) { if (b < h) s += tmp[b * w + x]; if (a >= 0) s -= tmp[a * w + x]; }
      out[y * w + x] = s / (Math.min(h - 1, b) - Math.max(0, y - r) + 1);
    }
  }
  return out;
}
/* Colour guided filter (He et al.): snaps depth edges to colour edges, so hair,
   leaves and outlines separate better than with a grey guide. */
function guidedColor(R, G, Bc, p, w, h, r, eps) {
  const n = w * h, bm = a => boxMean(a, w, h, r);
  const mul = (x, y) => { const o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = x[i] * y[i]; return o; };
  const mR = bm(R), mG = bm(G), mB = bm(Bc), mp = bm(p);
  const mRp = bm(mul(R, p)), mGp = bm(mul(G, p)), mBp = bm(mul(Bc, p));
  const vRR = bm(mul(R, R)), vRG = bm(mul(R, G)), vRB = bm(mul(R, Bc)), vGG = bm(mul(G, G)), vGB = bm(mul(G, Bc)), vBB = bm(mul(Bc, Bc));
  const aR = new Float32Array(n), aG = new Float32Array(n), aB = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r0 = mR[i], g0 = mG[i], b0 = mB[i], p0 = mp[i];
    const cR = mRp[i] - r0 * p0, cG = mGp[i] - g0 * p0, cB = mBp[i] - b0 * p0;
    const rr = vRR[i] - r0 * r0 + eps, rg = vRG[i] - r0 * g0, rb = vRB[i] - r0 * b0;
    const gg = vGG[i] - g0 * g0 + eps, gb = vGB[i] - g0 * b0, bb = vBB[i] - b0 * b0 + eps;
    const i00 = gg * bb - gb * gb, i01 = gb * rb - rg * bb, i02 = rg * gb - gg * rb;
    const i11 = rr * bb - rb * rb, i12 = rb * rg - rr * gb, i22 = rr * gg - rg * rg;
    const det = rr * i00 + rg * i01 + rb * i02 || 1e-12;
    const x = (i00 * cR + i01 * cG + i02 * cB) / det, y = (i01 * cR + i11 * cG + i12 * cB) / det, z = (i02 * cR + i12 * cG + i22 * cB) / det;
    aR[i] = x; aG[i] = y; aB[i] = z; b[i] = p0 - x * r0 - y * g0 - z * b0;
  }
  const qR = bm(aR), qG = bm(aG), qB = bm(aB), qb = bm(b), q = new Float32Array(n);
  for (let i = 0; i < n; i++) q[i] = qR[i] * R[i] + qG[i] * G[i] + qB[i] * Bc[i] + qb[i];
  return q;
}
function refine(raw, m) {
  // robust normalise model output (disparity: bigger = nearer)
  const s = Array.from(raw.d.filter((_, i) => i % 7 === 0)).sort((a, b) => a - b);
  let lo = s[Math.floor(s.length * 0.01)], hi = s[Math.floor(s.length * 0.995)];
  if (m.live) {
    if (!ema || m.reset) ema = { lo, hi };
    else { ema.lo += (lo - ema.lo) * 0.3; ema.hi += (hi - ema.hi) * 0.3; }
    lo = ema.lo; hi = ema.hi;
  }
  const span = Math.max(1e-6, hi - lo);
  const { gw, gh } = m, px = m.g, n = gw * gh;
  const P = new Float32Array(n), R = new Float32Array(n), G = new Float32Array(n), Bc = new Float32Array(n);
  const { d, w, h } = raw;
  for (let yy = 0; yy < gh; yy++) {
    const fy = Math.min(h - 1, Math.max(0, (yy + 0.5) * h / gh - 0.5)), y0 = Math.floor(fy), y1 = Math.min(h - 1, y0 + 1), ty = fy - y0;
    for (let xx = 0; xx < gw; xx++) {
      const fx = Math.min(w - 1, Math.max(0, (xx + 0.5) * w / gw - 0.5)), x0 = Math.floor(fx), x1 = Math.min(w - 1, x0 + 1), tx = fx - x0;
      const v = (d[y0 * w + x0] * (1 - tx) + d[y0 * w + x1] * tx) * (1 - ty) + (d[y1 * w + x0] * (1 - tx) + d[y1 * w + x1] * tx) * ty;
      const i = yy * gw + xx; P[i] = Math.min(1, Math.max(0, (v - lo) / span));
      R[i] = px[i * 4] / 255; G[i] = px[i * 4 + 1] / 255; Bc[i] = px[i * 4 + 2] / 255;
    }
  }
  const big = Math.max(gw, gh);
  let q = P;
  if (m.live) q = guidedColor(R, G, Bc, q, gw, gh, Math.max(2, Math.round(big / 90)), 3e-3);
  else {
    q = guidedColor(R, G, Bc, q, gw, gh, Math.max(2, Math.round(big / 150)), 2e-3);
    q = guidedColor(R, G, Bc, q, gw, gh, Math.max(1, Math.round(big / 400)), 4e-4);
  }
  const u8 = new Uint8Array(n);
  for (let i = 0; i < n; i++) u8[i] = Math.round(Math.min(1, Math.max(0, q[i])) * 255);
  return u8;
}
