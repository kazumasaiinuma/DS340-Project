/* Culler core: the parts of cull.ipynb that are plain arithmetic, rewritten so a browser gives the
   same numbers as Python. Each function names the Python call it reproduces.                     */
(function (root) {
"use strict";

/* ---------- Pillow resampling (Image.resize BICUBIC, Image.reduce, Image.thumbnail) ---------- */
// img = {w, h, d: Uint8Array RGB}
const PREC = 22;
function bicubic(x) { const a = -0.5; x = Math.abs(x);
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0; }

function coeffs(inSize, in0, in1, outSize) {           // Pillow precompute_coeffs + normalize_coeffs_8bpc
  const scale = (in1 - in0) / outSize, fs = Math.max(scale, 1), support = 2 * fs;
  const ksize = Math.ceil(support) * 2 + 1, kk = new Int32Array(outSize * ksize), b = new Int32Array(outSize * 2);
  const pre = new Float64Array(ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = in0 + (xx + 0.5) * scale, ss = 1 / fs;
    let xmin = Math.trunc(center - support + 0.5); if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5); if (xmax > inSize) xmax = inSize; xmax -= xmin;
    let ww = 0;
    for (let x = 0; x < xmax; x++) { const w = bicubic((x + xmin - center + 0.5) * ss); pre[x] = w; ww += w; }
    for (let x = 0; x < xmax; x++) { const v = ww !== 0 ? pre[x] / ww : pre[x];
      kk[xx * ksize + x] = v < 0 ? Math.trunc(-0.5 + v * (1 << PREC)) : Math.trunc(0.5 + v * (1 << PREC)); }
    b[xx * 2] = xmin; b[xx * 2 + 1] = xmax;
  }
  return { ksize, kk, b };
}
const clip8 = v => Math.min(255, Math.max(0, Math.floor(v / 4194304)));     // Pillow clip8: (v >> 22) clamped

function resample(img, ow, oh, box) {                  // ImagingResample, 3 channels
  box = box || [0, 0, img.w, img.h];
  const needH = ow !== img.w || box[0] !== 0 || box[2] !== ow, needV = oh !== img.h || box[1] !== 0 || box[3] !== oh;
  const H = coeffs(img.w, box[0], box[2], ow), V = coeffs(img.h, box[1], box[3], oh);
  const yFirst = V.b[0], yLast = V.b[oh * 2 - 2] + V.b[oh * 2 - 1];
  let cur = img;
  if (needH) {
    for (let i = 0; i < oh; i++) V.b[i * 2] -= yFirst;
    const th = yLast - yFirst, out = new Uint8Array(ow * th * 3), src = img.d, W = img.w;
    for (let yy = 0; yy < th; yy++) { const row = (yy + yFirst) * W * 3;
      for (let xx = 0; xx < ow; xx++) { const xmin = H.b[xx * 2], xmax = H.b[xx * 2 + 1], k = xx * H.ksize;
        let s0 = 1 << (PREC - 1), s1 = s0, s2 = s0;
        for (let x = 0; x < xmax; x++) { const p = row + (x + xmin) * 3, c = H.kk[k + x]; s0 += src[p] * c; s1 += src[p + 1] * c; s2 += src[p + 2] * c; }
        const o = (yy * ow + xx) * 3; out[o] = clip8(s0); out[o + 1] = clip8(s1); out[o + 2] = clip8(s2); } }
    cur = { w: ow, h: th, d: out };
  }
  if (needV) {
    const out = new Uint8Array(ow * oh * 3), src = cur.d, W = cur.w;
    for (let yy = 0; yy < oh; yy++) { const ymin = V.b[yy * 2], ymax = V.b[yy * 2 + 1], k = yy * V.ksize;
      for (let xx = 0; xx < ow; xx++) { let s0 = 1 << (PREC - 1), s1 = s0, s2 = s0;
        for (let y = 0; y < ymax; y++) { const p = ((y + ymin) * W + xx) * 3, c = V.kk[k + y]; s0 += src[p] * c; s1 += src[p + 1] * c; s2 += src[p + 2] * c; }
        const o = (yy * ow + xx) * 3; out[o] = clip8(s0); out[o + 1] = clip8(s1); out[o + 2] = clip8(s2); } }
    cur = { w: ow, h: oh, d: out };
  }
  return cur;
}

function reduce(img, fx, fy) {                          // Image.reduce((fx, fy)) on the whole image
  const ow = Math.ceil(img.w / fx), oh = Math.ceil(img.h / fy), out = new Uint8Array(ow * oh * 3), s = img.d, W = img.w;
  for (let oy = 0; oy < oh; oy++) { const y0 = oy * fy, y1 = Math.min(y0 + fy, img.h);
    for (let ox = 0; ox < ow; ox++) { const x0 = ox * fx, x1 = Math.min(x0 + fx, img.w), n = (y1 - y0) * (x1 - x0);
      const mult = Math.trunc(Math.fround(Math.fround(1073741824 * 4.0) / (256 * n))), amend = Math.floor(n / 2);
      let a = 0, b = 0, c = 0;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { const p = (y * W + x) * 3; a += s[p]; b += s[p + 1]; c += s[p + 2]; }
      const o = (oy * ow + ox) * 3;
      out[o] = Math.floor((a + amend) * mult / 16777216); out[o + 1] = Math.floor((b + amend) * mult / 16777216); out[o + 2] = Math.floor((c + amend) * mult / 16777216); } }
  return { w: ow, h: oh, d: out };
}

function resize(img, ow, oh, gap) {                     // Image.resize(size, BICUBIC, reducing_gap=gap)
  if (ow === img.w && oh === img.h) return img;
  let box = [0, 0, img.w, img.h];
  if (gap) { const fx = Math.trunc(img.w / ow / gap) || 1, fy = Math.trunc(img.h / oh / gap) || 1;
    if (fx > 1 || fy > 1) { img = reduce(img, fx, fy); box = [0, 0, box[2] / fx, box[3] / fy]; } }
  return resample(img, ow, oh, box);
}

function thumbnailSize(w, h, mx) {                      // Image.thumbnail((mx, mx)) target size
  let x = mx, y = mx;
  if (x >= w && y >= h) return null;
  const aspect = w / h;
  const ra = (n, key) => { const f = Math.floor(n), c = Math.ceil(n); return Math.max(key(c) < key(f) ? c : f, 1); };
  if (x / y >= aspect) x = ra(y * aspect, n => Math.abs(aspect - n / y));
  else y = ra(x / aspect, n => n === 0 ? 0 : Math.abs(aspect - x / n));
  return [x, y];
}
function thumbnail(img, mx) { const s = thumbnailSize(img.w, img.h, mx); return s ? resize(img, s[0], s[1], 2.0) : img; }

function crop(img, x0, y0, x1, y1) { const w = x1 - x0, h = y1 - y0, out = new Uint8Array(Math.max(0, w * h * 3));
  for (let y = 0; y < h; y++) out.set(img.d.subarray(((y + y0) * img.w + x0) * 3, ((y + y0) * img.w + x1) * 3), y * w * 3);
  return { w, h, d: out }; }

/* ---------- OpenCV pieces ---------- */
function gray(img) {                                    // cv2.cvtColor(RGB2GRAY): OpenCV 15-bit fixed point
  const n = img.w * img.h, g = new Uint8Array(n), d = img.d;
  for (let i = 0; i < n; i++) g[i] = (d[i * 3] * 9798 + d[i * 3 + 1] * 19235 + d[i * 3 + 2] * 3735 + 16384) >> 15;
  return { w: img.w, h: img.h, d: g }; }

function lapVar(g, x0 = 0, y0 = 0, x1 = g.w, y1 = g.h) { // cv2.Laplacian(g[y0:y1, x0:x1], CV_64F).var()
  const w = x1 - x0, h = y1 - y0, W = g.w, d = g.d;
  const rf = (i, n) => i < 0 ? -i : i >= n ? 2 * n - 2 - i : i;   // BORDER_REFLECT_101
  let s = 0, s2 = 0;
  for (let y = 0; y < h; y++) { const yu = rf(y - 1, h), yd = rf(y + 1, h);
    for (let x = 0; x < w; x++) { const xl = rf(x - 1, w), xr = rf(x + 1, w);
      const v = d[(y0 + yu) * W + x0 + x] + d[(y0 + yd) * W + x0 + x] + d[(y0 + y) * W + x0 + xl] + d[(y0 + y) * W + x0 + xr] - 4 * d[(y0 + y) * W + x0 + x];
      s += v; s2 += v * v; } }
  const n = w * h, m = s / n; return s2 / n - m * m; }

function yunetInput(img) {                              // BGR float, zero-padded to multiples of 32
  const pw = Math.ceil(img.w / 32) * 32, ph = Math.ceil(img.h / 32) * 32, plane = pw * ph, t = new Float32Array(3 * plane);
  for (let y = 0; y < img.h; y++) for (let x = 0; x < img.w; x++) { const p = (y * img.w + x) * 3, q = y * pw + x;
    t[q] = img.d[p + 2]; t[plane + q] = img.d[p + 1]; t[2 * plane + q] = img.d[p]; }
  return { t, pw, ph };
}
function yunetDecode(out, pw, ph, thr = 0.7, nms = 0.3) { // cv2.FaceDetectorYN postprocess + NMSBoxes
  const boxes = [];
  for (const st of [8, 16, 32]) { const cols = pw / st, cls = out[`cls_${st}`], obj = out[`obj_${st}`], bb = out[`bbox_${st}`];
    for (let i = 0; i < cls.length; i++) { const sc = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
      if (sc < thr) continue;
      const r = Math.floor(i / cols), c = i % cols, cx = (c + bb[i * 4]) * st, cy = (r + bb[i * 4 + 1]) * st, w = Math.exp(bb[i * 4 + 2]) * st, h = Math.exp(bb[i * 4 + 3]) * st;
      boxes.push([cx - w / 2, cy - h / 2, w, h, sc]); } }
  boxes.sort((a, b) => b[4] - a[4]);
  const keep = [];
  for (const b of boxes) { let ok = true;
    for (const k of keep) { const iw = Math.max(0, Math.min(b[0] + b[2], k[0] + k[2]) - Math.max(b[0], k[0])), ih = Math.max(0, Math.min(b[1] + b[3], k[1] + k[3]) - Math.max(b[1], k[1]));
      const inter = iw * ih; if (inter / (b[2] * b[3] + k[2] * k[3] - inter) > nms) { ok = false; break; } }
    if (ok) keep.push(b); }
  return keep;
}

/* ---------- CLIP preprocessing (open_clip / torchvision on a PIL image) ---------- */
const MEAN = [0.48145466, 0.4578275, 0.40821073], STD = [0.26862954, 0.26130258, 0.27577711];
const pyRound = v => { const f = Math.floor(v), r = v - f; return r > 0.5 ? f + 1 : r < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };
function clipInput(img, into, off) {
  let w, h; if (img.w <= img.h) { w = 224; h = Math.trunc(224 * img.h / img.w); } else { h = 224; w = Math.trunc(224 * img.w / img.h); }
  const r = resize(img, w, h, null), top = pyRound((h - 224) / 2), left = pyRound((w - 224) / 2), P = 224 * 224;
  for (let y = 0; y < 224; y++) for (let x = 0; x < 224; x++) { const p = ((y + top) * w + x + left) * 3, q = y * 224 + x;
    for (let c = 0; c < 3; c++) into[off + c * P + q] = (r.d[p + c] / 255 - MEAN[c]) / STD[c]; }
}

/* ---------- Python heapq + sklearn linkage_tree(average, connectivity) + _hc_cut ---------- */
function heapPush(h, it, lt) { h.push(it); siftDown(h, 0, h.length - 1, lt); }
function heapPop(h, lt) { const last = h.pop(); if (h.length) { const r = h[0]; h[0] = last; siftUp(h, 0, lt); return r; } return last; }
function siftDown(h, start, pos, lt) { const it = h[pos]; while (pos > start) { const pp = (pos - 1) >> 1; if (lt(it, h[pp])) { h[pos] = h[pp]; pos = pp; continue; } break; } h[pos] = it; }
function siftUp(h, pos, lt) { const end = h.length, start = pos, it = h[pos]; let c = 2 * pos + 1;
  while (c < end) { const r = c + 1; if (r < end && !lt(h[c], h[r])) c = r; h[pos] = h[c]; pos = c; c = 2 * pos + 1; }
  h[pos] = it; siftDown(h, start, pos, lt); }
function heapify(h, lt) { for (let i = (h.length >> 1) - 1; i >= 0; i--) siftUp(h, i, lt); }

function agglomerate(E, k, T) {                         // AgglomerativeClustering(cosine, average, connectivity=band k | null)
  const n = E.length; if (n < 2) return new Array(n).fill(0);
  const nodes = 2 * n - 1, A = new Array(nodes), edgeLt = (a, b) => a[0] < b[0];
  const dist = (a, b) => { let s = 0, na = 0, nb = 0; for (let i = 0; i < a.length; i++) { na += a[i] * a[i]; nb += b[i] * b[i]; }
    na = Math.sqrt(na); nb = Math.sqrt(nb); for (let i = 0; i < a.length; i++) { const d = a[i] / na - b[i] / nb; s += d * d; } return 0.5 * s; };
  const heap = [];
  for (let i = 0; i < n; i++) { A[i] = new Map();
    for (let j = 0; j < n; j++) if (j !== i && (k == null || Math.abs(i - j) <= k)) { const d = dist(E[i], E[j]); A[i].set(j, d); if (j < i) heap.push([d, i, j]); } }
  heapify(heap, edgeLt);
  const used = new Array(nodes).fill(1), children = [], dists = [];
  const sorted = m => [...m.entries()].sort((a, b) => a[0] - b[0]);
  for (let kk = n; kk < nodes; kk++) {
    let e; do { e = heapPop(heap, edgeLt); } while (!(used[e[1]] && used[e[2]]));
    const [d, i, j] = e; dists.push(d); children.push([i, j]);
    const ni = used[i], nj = used[j]; used[kk] = ni + nj; used[i] = used[j] = 0;
    const out = new Map();
    for (const [key, v] of sorted(A[i])) if (used[key]) out.set(key, v);
    for (const [key, v] of sorted(A[j])) if (used[key]) out.set(key, out.has(key) ? (ni * out.get(key) + nj * v) / (ni + nj) : v);
    const merged = new Map(sorted(out));
    for (const [col, dv] of merged) { A[col].set(kk, dv); heapPush(heap, [dv, kk, col], edgeLt); }
    A[kk] = merged; A[i] = A[j] = null;
  }
  const nClusters = dists.filter(x => x >= T).length + 1;          // _hc_cut
  const lt = (a, b) => a < b, hp = [-(Math.max(...children[children.length - 1]) + 1)];
  for (let c = 0; c < nClusters - 1; c++) { const ch = children[-hp[0] - n]; heapPush(hp, -ch[0], lt);
    const it = -ch[1]; if (hp.length && lt(hp[0], it)) { const r = hp[0]; hp[0] = it; siftUp(hp, 0, lt); } }
  const label = new Array(n).fill(0);
  const desc = node => { const st = [node], o = []; while (st.length) { const x = st.pop(); if (x < n) o.push(x); else st.push(...children[x - n]); } return o; };
  hp.forEach((node, idx) => desc(-node).forEach(l => label[l] = idx));
  return label;
}

/* ---------- cull.ipynb sections 7 and 8 ---------- */
const DEFAULTS = { T: 0.20, K: 5, USE_ORDER: true, SHARP_DROP: 1.0, BLINK_ABS: 0.5, BLINK_REL: 0.3, P_WEAK: 0.2 };

function group(photos, s) {
  const runs = []; let cur = [0];
  for (let i = 1; i < photos.length; i++) { const a = photos[i], b = photos[i - 1];
    const sim = Math.max(a.n_faces, b.n_faces) <= 1.5 * Math.max(Math.min(a.n_faces, b.n_faces), 1) + 1;
    if (a.camera === b.camera && a.shape === b.shape && sim) cur.push(i); else { runs.push(cur); cur = [i]; } }
  if (photos.length) runs.push(cur);
  const g = new Array(photos.length).fill(0); let off = 0;
  for (const idx of runs) { const lab = agglomerate(idx.map(i => photos[i].E), s.USE_ORDER ? Math.min(s.K, idx.length - 1) : null, s.T);
    idx.forEach((i, t) => g[i] = lab[t] + off); off += Math.max(...lab) + 1; }
  const first = new Map(); g.forEach(x => { if (!first.has(x)) first.set(x, first.size); });
  return { groups: g.map(x => first.get(x) + 1), runs: runs.length };
}

function cull(photos, ranker, settings) {
  const s = Object.assign({}, DEFAULTS, settings || {}), W = ranker.W;
  if (!photos.length) return [];
  const { groups } = group(photos, s);
  const rows = photos.map((p, i) => { const C = p.C; let app = 0; for (let j = 0; j < 32; j++) app += C[j] * W[4 + j];
    const score = W[0] * p.sharp + W[1] * p.blink + W[2] * p.smile + W[3] * p.has_face + app;
    return { i, file: p.name, group: groups[i], score, appearance: app, sharp: p.sharp, blink: p.blink, smile: p.smile, has_face: p.has_face, n_faces: p.n_faces, faces: p.faces }; });
  const byG = new Map(); rows.forEach(r => { if (!byG.has(r.group)) byG.set(r.group, []); byG.get(r.group).push(r); });
  for (const rs of byG.values()) {
    const srt = rs.slice().sort((a, b) => b.score - a.score || a.i - b.i);
    srt.forEach((r, k) => { r.rank = k + 1; r.group_size = rs.length; });
    const t = srt[0], maxSharp = Math.max(...rs.map(r => r.sharp));
    const fb = rs.filter(r => r.has_face > 0).map(r => r.blink), minBlink = fb.length ? Math.min(...fb) : 0;
    for (const r of rs) {
      if (r.rank === 1) { Object.assign(r, { p_beats_top: null, flag: [], main_reason: "best in group" }); continue; }
      const p = 1 / (1 + Math.exp(-(r.score - t.score))), why = [];
      if (r.sharp < maxSharp - s.SHARP_DROP) why.push("blurry");
      if (r.has_face && r.blink > s.BLINK_ABS && r.blink - minBlink > s.BLINK_REL) why.push("eyes closed");
      if (r.group_size >= 3 && p < s.P_WEAK) why.push("weak vs best");
      const contrib = { "sharpness": W[0] * (r.sharp - t.sharp), "eyes": W[1] * (r.blink - t.blink), "expression": W[2] * (r.smile - t.smile),
        "face presence": W[3] * (r.has_face - t.has_face), "overall look": r.appearance - t.appearance };
      let mr = null; for (const k in contrib) if (mr === null || contrib[k] < contrib[mr]) mr = k;
      Object.assign(r, { p_beats_top: p, flag: why, main_reason: mr });
    }
  }
  return rows;
}

/* ---------- camera RAW: the JPEG previews the camera embeds in the file ---------- */
function findJpegs(b) {                                 // every complete baseline/progressive JPEG inside a byte array
  const out = [];
  for (let i = 0; i + 3 < b.length; i++) {
    if (b[i] !== 0xFF || b[i + 1] !== 0xD8 || b[i + 2] !== 0xFF) continue;
    let j = i + 2, w = 0, h = 0, end = -1;
    while (j + 4 <= b.length && b[j] === 0xFF) {
      const m = b[j + 1];
      if (m === 0xFF) { j++; continue; }
      if (m === 0x01 || (m >= 0xD0 && m <= 0xD8)) { j += 2; continue; }
      const L = (b[j + 2] << 8) | b[j + 3];
      if (m === 0xC0 || m === 0xC1 || m === 0xC2) { h = (b[j + 5] << 8) | b[j + 6]; w = (b[j + 7] << 8) | b[j + 8]; }
      if (m === 0xC3) { w = h = 0; break; }               // lossless JPEG: the raw sensor data, not a preview
      if (m === 0xDA) { let k = j + 2 + L;
        while (k + 1 < b.length && !(b[k] === 0xFF && b[k + 1] !== 0x00 && !(b[k + 1] >= 0xD0 && b[k + 1] <= 0xD7))) k++;
        if (k + 1 < b.length && b[k + 1] === 0xD9) end = k + 2;
        break; }
      j += 2 + L;
    }
    if (end > 0 && w && h && end - i > w * h / 60) { out.push({ start: i, end, w, h }); i = end - 1; }
  }
  return out.sort((x, y) => y.w * y.h - x.w * x.h);
}

function orient(img, o) {                               // apply an EXIF orientation (1-8) to an RGB image
  if (!o || o === 1) return img;
  const W = img.w, H = img.h, swap = o >= 5, ow = swap ? H : W, oh = swap ? W : H, d = new Uint8Array(W * H * 3);
  for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
    let sx, sy;
    switch (o) { case 2: sx = W - 1 - x; sy = y; break; case 3: sx = W - 1 - x; sy = H - 1 - y; break; case 4: sx = x; sy = H - 1 - y; break;
      case 5: sx = y; sy = x; break; case 6: sx = y; sy = H - 1 - x; break; case 7: sx = W - 1 - y; sy = H - 1 - x; break; default: sx = W - 1 - y; sy = x; }
    const p = (sy * W + sx) * 3, q = (y * ow + x) * 3; d[q] = img.d[p]; d[q + 1] = img.d[p + 1]; d[q + 2] = img.d[p + 2];
  }
  return { w: ow, h: oh, d };
}

const api = { findJpegs, orient, resize, reduce, resample, thumbnail, thumbnailSize, crop, gray, lapVar, yunetInput, yunetDecode, clipInput, agglomerate, group, cull, DEFAULTS };
if (typeof module !== "undefined") module.exports = api; else root.CullCore = api;
})(this);
