/* ---------- Dòng chặng: mỗi câu hỏi một chấm, đứng ở chặng nào thì phóng to chặng đó ---------- */
// Cảnh, các đoạn lời thuộc chấm, nhãn, nhánh. Câu nói về nhiều nhánh thì có một chấm trên mỗi nhánh.
const DOTS = [
  ["1.1", [0, 9], "Mục tiêu"], ["1.2", [0, 9], "Hai nguồn dữ liệu"], ["1.3", [0, 9], "Lưới giờ"], ["1.4", [0, 9], "Ghép bảng"], ["1.5", [0, 9], "Chia dữ liệu"],
  ["2.1", [0, 9], "Soi 24 giờ"], ["2.2", [0, 9], "Ô trống"], ["2.3", [0, 9], "Lỗi cảm biến"], ["2.4", [0, 9], "Đỉnh được giữ"], ["2.5", [0, 9], "Không nhìn trước"],
  ["3.1", [0, 9], "Vì sao tóm tắt"], ["3.2", [0, 9], "63 đặc trưng"], ["3.3", [0, 9], "Tính thử"],
  ["4.1", [0, 0], "Tách hai nhánh"], ["4.1", [1, 2], "Cây và Linear", 0], ["4.1", [3, 9], "Ridge, Lasso, SVR", 1], ["4.2", [0, 9], "Đổi về một thang", 1], ["4.3", [0, 9], "Học từ Train", 1],
  ["5.1", [0, 9], "", 0], ["5.2", [0, 0], "", 1], ["5.2", [1, 9], "Từ cây đến rừng", 2], ["5.3", [0, 9], "Học chung hay riêng?", 2],
  ["5.4", [0, 0], "", 3], ["5.4", [1, 1], "", 4], ["5.4", [2, 2], "", 5], ["5.4", [3, 9], "", 6], ["5.5", [0, 9], "So cả chín cách"],
  ["6.1", [0, 9], "Kết hợp"], ["6.2", [0, 9], "Học máy có đáng?"], ["6.3", [0, 9], "Con số cuối"], ["6.4", [0, 9], "Khoảng dự báo"], ["6.5", [0, 9], "Khi đoán sai"], ["6.6", [0, 9], "Thử điều kiện"],
].map(([id, [from, to], label, lane], i) => ({ i, id, from, to, label, lane, stage: +id[0] }));
const LANES = { 4: ["Số gốc", "Đã chuẩn hóa"], 5: ["Không học máy", "Cây quyết định", "Random Forest", "Linear", "Ridge", "Lasso", "SVR"] };
const dotAt = (id, beat) => DOTS.find((d) => d.id === id && beat >= d.from && beat <= d.to), of = (st) => DOTS.filter((d) => d.stage === st);
const lanesOf = (st) => LANES[st].map((_, l) => of(st).filter((d) => d.lane === l)), L4 = lanesOf(4), L5 = lanesOf(5), SPLIT = dotAt("4.1", 0), ALL = dotAt("5.5", 0);
// Nối chấm: thẳng trong một nhánh, tỏa ra ở chỗ tách, chụm lại ở chỗ gặp.
const LINKS = [], link = (a, b) => LINKS.push([a.i, b.i]), chain = (ns) => ns.slice(1).forEach((n, i) => link(ns[i], n));
chain(DOTS.slice(0, SPLIT.i + 1)); L4.forEach((l) => { link(SPLIT, l[0]); chain(l); });
L5.forEach((l, i) => { link(L4[i < 4 ? 0 : 1].at(-1), l[0]); chain(l); link(l.at(-1), ALL); }); chain(DOTS.slice(ALL.i));
const INTO = DOTS.map((n) => LINKS.map((l, e) => l[1] === n.i ? e : -1).filter((e) => e >= 0));
// Đường dẫn tới một chấm, tính ngược từ chấm đó.
const routeTo = (i, out = new Set()) => { for (const e of INTO[i]) if (!out.has(e)) { out.add(e); routeTo(LINKS[e][0], out); } return out; };
const wrap = (t, n) => { const out = [""]; for (const w of t.split(" ")) (out.at(-1) + " " + w).trim().length > n && out.at(-1) ? out.push(w) : out[out.length - 1] = (out.at(-1) + " " + w).trim(); return out; };

// Vị trí của mọi thứ ở một khung nhìn. zoom = 0 là timeline chính, 1..6 là chi tiết của chặng đó.
function layout(zoom, me) {
  const Y = 62, v = { n: DOTS.map(() => ({})), l: { 4: [], 5: [] }, s: {}, band: { x: 0, y: 0, w: 0, h: 0, o: 0 } };
  const put = (d, x, y, more) => v.n[d.i] = { x, y, mx: x, k: x, o: 1, lo: 0, lx: 0, ly: 21, hit: 9, ...more };
  if (!zoom) {
    const row = (st, c) => of(st).forEach((d, k, a) => put(d, c + (k - (a.length - 1) / 2) * 20, Y)); row(1, 84); row(2, 240); row(3, 376); row(6, 1138);
    const box = { 1: [84, 120, 42], 2: [240, 120, 42], 3: [376, 80, 42], 4: [546, 150, 106], 5: [838, 282, 116], 6: [1138, 140, 42] };
    for (const st in box) { const [x, w, h] = box[st]; v.s[st] = { x, y: Y, w, h, o: 1, num: 0, name: 1, ny: Y + h / 2 + 14 }; }
    put(SPLIT, 492, Y); put(L4[0][0], 560, 36); L4[1].forEach((d, k) => put(d, 538 + k * 22, 86)); v.l[4] = [{ x: 540, y: 21, o: 1 }, { x: 522, y: 105, o: 1 }];
    L5.forEach((ds, l) => { const y = 14 + l * 16; ds.forEach((d, k) => put(d, 722 + k * 150, y, { k: 722, mx: 890, hit: 7 })); v.l[5][l] = { x: 734, y, o: 1 }; }); put(ALL, 956, Y);
    return v;
  }
  const l0 = 28, r0 = 1212, LX = l0 + (zoom - 1) * 36 + (zoom > 1 ? 44 : 0), RX = r0 - (6 - zoom) * 36 - (zoom < 6 ? 44 : 0);
  for (let st = 1; st <= 6; st++) { const x = st < zoom ? l0 + (st - 1) * 36 : st > zoom ? r0 - (6 - st) * 36 : (LX + RX) / 2; v.s[st] = st === zoom ? { x, y: Y, w: RX - LX, h: 110, o: 0, num: 0, name: 0, ny: Y } : { x, y: Y, w: 25, h: 25, o: 1, num: 1, name: 0, ny: Y }; if (st !== zoom) { of(st).forEach((d) => put(d, x, Y, { o: 0 })); if (LANES[st]) v.l[st] = LANES[st].map(() => ({ x, y: Y, o: 0 })); } }
  const on = { lo: 1, hit: 17 };
  if (zoom === 4) {
    const a = 340; put(SPLIT, 215, Y, { ...on, ly: -21 });
    L4.forEach((ds, l) => { const y = l ? 90 : 26; ds.forEach((d, k) => put(d, 540 + k * 220, y, { ...on, k: a - 12 })); v.l[4][l] = { x: a, y, o: 1 }; if (me.lane === l) v.band = { x: a - 12, y: y - 17, w: RX - a + 12, h: 52, o: 1 }; });
  } else if (zoom === 5) {
    L5.forEach((ds, l) => { const y = 10 + l * 19; ds.forEach((d, k) => put(d, LX + 140 + k * 270, y, { k: LX, mx: 880, hit: 10, lo: d.label ? 1 : 0, lx: 14, ly: 0 })); v.l[5][l] = { x: LX + 6, y, o: 1 }; if (me.lane === l) v.band = { x: LX - 6, y: y - 10, w: 886 - LX, h: 20, o: 1 }; });
    put(ALL, 1030, 67, on);
  } else of(zoom).forEach((d, k, a) => put(d, LX + (RX - LX) * (k + .5) / a.length, Y, on));
  return v;
}

// view: null là tự động, "main" và "detail" là do người dùng bấm.
let map = null, view = null, cruise = false;
const lerp = (a, b, p) => { const o = {}; for (const k in b) o[k] = (a[k] ?? b[k]) + (b[k] - (a[k] ?? b[k])) * p; return o; };
const qOf = (id) => scenes.findIndex((q) => q.id === id);
function tip(e, top, text) { const t = $("#tip"), r = e.getBoundingClientRect(); t.innerHTML = `<b></b><span></span>`; t.firstChild.textContent = top; t.lastChild.textContent = text; t.classList.add("on"); const w = t.offsetWidth; t.style.left = clamp(r.left + r.width / 2 - w / 2, 8, innerWidth - w - 8) + "px"; t.style.top = r.bottom + 8 + "px"; }
const tipOff = () => $("#tip").classList.remove("on");
function buildWay() {
  const box = $("#map"); box.innerHTML = ""; const s = el(box, "svg", { viewBox: "0 0 1240 140" }), halo = { stroke: "#EEF4F1", "stroke-width": 5, "paint-order": "stroke", "stroke-linejoin": "round" };
  const text = (p, lines, o = {}) => { const t = el(p, "text", { "font-size": o.size ?? 13, "text-anchor": o.a ?? "middle", "dominant-baseline": "central", ...halo }); lines.forEach((z, i) => { const q = document.createElementNS(NS, "tspan"); q.setAttribute("x", 0); q.setAttribute("dy", i ? 14 : 0); q.textContent = z; t.append(q); }); return t; };
  const click = (e, top, say, go, at = e) => { const show = () => tip(at, typeof top === "function" ? top() : top, say); e.setAttribute("role", "button"); e.setAttribute("aria-label", say); e.onclick = () => { tipOff(); go(); }; e.onkeydown = (z) => { if (z.key === "Enter" || z.key === " ") { z.preventDefault(); z.stopPropagation(); tipOff(); go(); } if (z.key === "Escape") tipOff(); }; e.onpointerenter = show; e.onpointerleave = tipOff; e.onfocus = () => e.matches(":focus-visible") && show(); e.onblur = tipOff; };
  const jump = (d) => { const keep = view, i = qOf(d.id); if (i !== si) load(i); view = keep; cruise = false; goto(cur.starts[d.from] + .001); };
  const head = (id) => { const sc = scenes[qOf(id)], mine = scenes.filter((q) => q.stage === sc.stage), t = Math.round(beatsOf(sc).reduce((a, b) => a + b, 0)); return `Chặng ${sc.stage} · Câu ${mine.indexOf(sc) + 1}/${mine.length} · ${t} giây`; };
  map = { s, now: null, on: null };
  const stage = (i) => { view = null; load(scenes.findIndex((q, j) => q.stage === i + 1 && inMode(j))); }, about = (i) => `${scenes.filter((q) => q.stage === i + 1).length} câu hỏi`;
  map.st = STAGES.map((name, i) => { const g = el(s, "g"), r = el(g, "rect", {}), nm = text(g, [`${i + 1}. ${name}`], { size: 13.5 }); click(g, about(i), `Chặng ${i + 1}: ${name}`, () => stage(i)); return { g, r, nm }; });
  map.band = el(s, "rect", { rx: 10, fill: "#DDF0EA" });
  map.base = LINKS.map(() => el(s, "path", { fill: "none", stroke: "#C3D1CA", "stroke-width": 1.6 }));
  map.lit = LINKS.map(() => el(s, "path", { fill: "none", pathLength: 1, class: "lit" }));
  map.ring = el(s, "circle", { r: 7, class: "beacon" });
  map.ln = {}; for (const st in LANES) map.ln[st] = LANES[st].map((name, l) => { const t = text(s, [name], { a: "start", size: 12.5 }), d = lanesOf(+st)[l][0]; click(t, () => head(d.id), scenes[qOf(d.id)].q, () => jump(d)); return t; });
  map.st.forEach((m, i) => { m.top = el(s, "g"); m.pill = el(m.top, "circle", { r: 13 }); m.num = text(m.top, [i + 1]); click(m.top, about(i), `Chặng ${i + 1}: ${STAGES[i]}`, () => stage(i)); });
  map.nd = DOTS.map((d) => { const g = el(s, "g"), hit = el(g, "circle", { fill: "transparent" }), c = el(g, "circle", { class: "dot" }), t = text(g, d.stage === 5 && d.lane != null ? [d.label] : wrap(d.label, 18), { a: d.stage === 5 && d.lane != null ? "start" : "middle" }); click(g, () => head(d.id), scenes[qOf(d.id)].q, () => jump(d), c); return { g, hit, c, t }; });
}
function paintWay(v) {
  const put = (e, a) => { for (const k in a) e.setAttribute(k, a[k]); }, move = (e, x, y, o) => put(e, { transform: `translate(${x.toFixed(1)} ${y.toFixed(1)})`, opacity: o.toFixed(2), "pointer-events": o < .5 ? "none" : "auto", tabindex: o < .5 ? -1 : 0 });
  map.st.forEach((m, i) => { const q = v.s[i + 1]; put(m.r, { x: q.x - q.w / 2, y: q.y - q.h / 2, width: q.w, height: q.h, rx: Math.min(21, q.h / 2), "stroke-opacity": q.o * (1 - q.num), "fill-opacity": q.o * (1 - q.num) }); put(m.pill, { cx: q.x, cy: q.y, opacity: q.num }); put(m.num, { transform: `translate(${q.x} ${q.y})`, opacity: q.num }); put(m.nm, { transform: `translate(${q.x} ${q.ny})`, opacity: q.name }); m.g.style.pointerEvents = q.name < .5 ? "none" : ""; m.g.setAttribute("tabindex", q.name < .5 ? -1 : 0); m.top.style.pointerEvents = q.num < .5 ? "none" : ""; m.top.setAttribute("tabindex", q.num < .5 ? -1 : 0); });
  put(map.band, { x: v.band.x, y: v.band.y, width: Math.max(0, v.band.w), height: Math.max(0, v.band.h), opacity: v.band.o });
  LINKS.forEach(([i, j], e) => { const a = v.n[i], b = v.n[j], m = Math.max(a.x, a.mx), k = Math.max(m, Math.min(b.x, b.k)), c = (m + k) / 2, same = DOTS[i].stage === DOTS[j].stage && DOTS[i].lane != null && DOTS[i].lane === DOTS[j].lane, d = same ? `M${a.x} ${a.y}L${b.x} ${b.y}` : `M${a.x} ${a.y}L${m} ${a.y}C${c} ${a.y} ${c} ${b.y} ${k} ${b.y}L${b.x} ${b.y}`; map.base[e].setAttribute("d", d); map.lit[e].setAttribute("d", d); });
  for (const st in LANES) v.l[st].forEach((g, l) => move(map.ln[st][l], g.x, g.y, g.o));
  v.n.forEach((n, i) => { const m = map.nd[i]; move(m.g, n.x, n.y, n.o); m.hit.setAttribute("r", n.hit); put(m.t, { transform: `translate(${n.lx} ${n.ly})`, opacity: n.lo }); m.t.style.pointerEvents = n.lo < .5 ? "none" : ""; });
  const c = v.n[map.cur]; map.ring.setAttribute("cx", c.x); map.ring.setAttribute("cy", c.y);
}
// Tự nhìn từ xa lúc mở chặng và lúc xong chặng, còn lại thì phóng to.
const zoomed = () => { const st = cur.sc.stage; if (view) return view === "main" ? 0 : st; if (scenes[nextOf(si)]?.stage !== st && now > cur.total - 2.6) return 0; if (cruise && scenes[nextOf(si, -1)]?.stage !== st && now < 1.5) return 0; return st; };
function wayProgress() {
  if (!map) buildWay();
  const k = cur.starts.findLastIndex((s) => now >= s - 1e-6), me = dotAt(cur.sc.id, k), z = zoomed(), tune = cur.sc.id === "5.4" && k === 4, id = `${z}|${me.i}|${tune}|${mode}`;
  if (id === map.on) return; map.on = id; map.cur = me.i;
  // Đoạn chọn cấu hình nói chung cho cả Ridge, Lasso và SVR.
  const hot = tune ? [4, 5, 6].map((l) => L5[l][0]) : [me], route = new Set(hot.flatMap((d) => [...routeTo(d.i)])), sIn = (d) => inMode(qOf(d.id)), cls = (e, c, ok) => e.setAttribute("class", `${c} ${ok ? "" : "off"}`);
  map.nd.forEach((m, i) => { const d = DOTS[i], h = hot.includes(d); cls(m.g, `nd ${h ? "hot" : i < me.i && sIn(d) ? "done" : ""}`, sIn(d) || h); m.c.setAttribute("r", h ? 7 : 4.5); });
  for (const st in LANES) map.ln[st].forEach((e, l) => cls(e, `gn ${hot.some((d) => d.stage === +st && d.lane === l) ? "hot" : ""}`, of(+st).some((d) => d.lane === l && sIn(d))));
  map.lit.forEach((e, i) => e.setAttribute("class", `lit ${route.has(i) ? "run" : LINKS[i][1] < me.i && mode === "full" ? "was" : ""}`));
  map.st.forEach((m, i) => [m.g, m.top].forEach((e) => e.setAttribute("class", `st ${i + 1 === cur.sc.stage ? "hot" : i + 1 < cur.sc.stage ? "done" : ""}`)));
  $("#peek").textContent = z ? "Timeline chính" : "Timeline chi tiết";
  const to = layout(z, me), from = map.now, box = $("#map"); if (box.scrollWidth > box.clientWidth + 2) box.scrollTo({ left: to.n[me.i].x / 1240 * box.scrollWidth - box.clientWidth * .5, behavior: still ? "auto" : "smooth" });
  const list = (a, b, p) => b.map((x, i) => lerp(a[i], x, p)), all = (p) => ({ n: list(from.n, to.n, p), l: { 4: list(from.l[4], to.l[4], p), 5: list(from.l[5], to.l[5], p) }, s: Object.fromEntries(Object.keys(to.s).map((q) => [q, lerp(from.s[q], to.s[q], p)])), band: lerp(from.band, to.band, p) });
  cancelAnimationFrame(map.raf); if (!from || still) return paintWay(map.now = to);
  const t0 = performance.now(), tick = () => { const p = clamp((performance.now() - t0) / 650); paintWay(map.now = all(ease.io(p))); if (p < 1) map.raf = requestAnimationFrame(tick); }; tick();
}

/* ---------- Bản rút gọn ---------- */
const SHORT = ["1.1", "2.3", "2.4", "3.2", "4.3", "5.3", "6.1", "6.5"];
let mode = "full";
const inMode = (i) => mode === "full" || SHORT.includes(scenes[i]?.id);
// Câu kế tiếp trong chế độ đang chọn, -1 nếu hết.
const nextOf = (i, d = 1) => { for (i += d; i >= 0 && i < scenes.length; i += d) if (inMode(i)) return i; return -1; };
const beatsOf = (sc) => sc.beats.map((b) => b.dur ?? Math.max(4.6, speech(b).length / 16 + 1.2));
function modeUI() {
  const t = (ok) => { const s = Math.round(scenes.filter(ok).flatMap(beatsOf).reduce((a, b) => a + b, 0)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
  $("#mode").innerHTML = `<span class="${mode === "short" ? "on" : ""}">Rút gọn <em>${t((s) => SHORT.includes(s.id))}</em></span><span class="${mode === "full" ? "on" : ""}">Đầy đủ <em>${t(() => true)}</em></span>`;
  $("#mode").setAttribute("aria-label", mode === "full" ? "Đang xem bản đầy đủ, bấm để chuyển sang bản rút gọn" : "Đang xem bản rút gọn, bấm để chuyển sang bản đầy đủ");
}
function setMode(m) {
  mode = m; modeUI(); if (inMode(si)) { const t = now; load(si, t); } else { const n = nextOf(si); load(n < 0 ? nextOf(si, -1) : n); }
}
