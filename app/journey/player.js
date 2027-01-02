// Máy chiếu: mỗi câu hỏi là một cảnh vẽ bằng SVG, mọi chuyển động là hàm của thời gian nên tua được.
const $ = (s) => document.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
const INK = "#14201B", MUT = "#5B6A63", LINE = "#D5E0DA", SOFT = "#E9F0EC", GREEN = "#12705F", TINT = "#E6F4F0";
const WARN = "#9A6A00", WARNBG = "#FFF0CC", RED = "#B91C1C", REDBG = "#FBE3E0";
const PC = { pm25: "#B85A1E", no2: "#4F62C8", o3: "#16806D" }, PN = { pm25: "PM2.5", no2: "NO₂", o3: "O₃" };
const POL = ["pm25", "no2", "o3"];
const f = (v, d = 1) => v == null ? "–" : v.toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const ease = { io: (p) => p < .5 ? 4 * p ** 3 : 1 - (-2 * p + 2) ** 3 / 2, out: (p) => 1 - (1 - p) ** 3, in: (p) => p ** 3, lin: (p) => p,
  back: (p) => 1 + 2.2 * (p - 1) ** 3 + 1.2 * (p - 1) ** 2 };
const long = (c) => c.length === 4 ? "#" + [...c.slice(1)].map((z) => z + z).join("") : c;
const rgb = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
const mix = (a, b, p) => { const B = rgb(long(b)), A = a?.[0] === "#" ? rgb(long(a)) : B; return "#" + A.map((v, i) => Math.round(v + (B[i] - v) * p).toString(16).padStart(2, "0")).join(""); };

// Nền tối: các cảnh vẫn khai báo màu cho nền sáng, lúc tô mới đảo độ sáng (OKLab) và giữ nguyên sắc.
let dark = document.body.classList.contains("dark");
const toned = new Map();
function tone(c) {
  if (!dark || c?.[0] !== "#") return c;
  const hit = toned.get(c); if (hit) return hit;
  const [r, g, b] = rgb(long(c)).map((v) => (v /= 255) <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4);
  const l = Math.cbrt(.4122214708 * r + .5363325363 * g + .0514459929 * b), m = Math.cbrt(.2119034982 * r + .6806995451 * g + .1073969566 * b), s = Math.cbrt(.0883024619 * r + .2817188376 * g + .6299787005 * b);
  const L = .218 + (1 - (.2104542553 * l + .793617785 * m - .0040720468 * s)) * .95, A = 1.9779984951 * l - 2.428592205 * m + .4505937099 * s, Z = .0259040371 * l + .7827717662 * m - .808675766 * s;
  const x = (L + .3963377774 * A + .2158037573 * Z) ** 3, y = (L - .1055613458 * A - .0638541728 * Z) ** 3, z = (L - .0894841775 * A - 1.291485548 * Z) ** 3;
  const out = "#" + [4.0767416621 * x - 3.3077115913 * y + .2309699292 * z, -1.2684380046 * x + 2.6097574011 * y - .3413193965 * z, -.0041960863 * x - .7034186147 * y + 1.707614701 * z]
    .map((v) => Math.round(255 * clamp(v <= .0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - .055)).toString(16).padStart(2, "0")).join("");
  if (toned.size > 4000) toned.clear();
  toned.set(c, out); return out;
}

// Nhớ màu gốc của từng hình để tô lại tại chỗ khi app đổi nền, không phải chạy lại cảnh.
function ink(e, k, c) { if (c?.[0] === "#") (e.raw ??= {})[k] = c; else if (e.raw) delete e.raw[k]; e.setAttribute(k, tone(c)); }
function retone() {
  followApp(); const now = document.body.classList.contains("dark"); if (now === dark) return;
  dark = now; document.querySelectorAll("svg *").forEach((e) => { for (const k in e.raw) e.setAttribute(k, tone(e.raw[k])); });
}
if (appRoot) new MutationObserver(retone).observe(appRoot, { attributes: true, attributeFilter: ["class"] });

/* ---------- Khung vẽ ---------- */
let tracks, frames;
const ATTR = { w: "width", h: "height", fill: "fill", stroke: "stroke", sw: "stroke-width", rad: "r", x1: "x1", x2: "x2", y1: "y1", y2: "y2" };
function el(parent, tag, at = {}, v = {}) {
  const e = document.createElementNS(NS, tag);
  for (const k in at) if (at[k] != null) ink(e, k, at[k]);
  e.v = { x: 0, y: 0, s: 1, r: 0, o: 1, ...v };
  e.parentOf = parent; parent.appendChild(e); paintEl(e, e.v); return e;
}
function paintEl(e, v) {
  if (v.x || v.y || v.s !== 1 || v.r) e.setAttribute("transform", `translate(${v.x.toFixed(2)} ${v.y.toFixed(2)})${v.r ? ` rotate(${v.r.toFixed(2)})` : ""}${v.s !== 1 ? ` scale(${Math.max(0, v.s).toFixed(3)})` : ""}`);
  else e.removeAttribute("transform");
  e.setAttribute("opacity", v.o);
  for (const k in ATTR) if (v[k] !== undefined) ink(e, ATTR[k], k === "w" || k === "h" || k === "rad" ? Math.max(0, v[k]) : v[k]);
  if (v.draw !== undefined) { e.setAttribute("stroke-dasharray", "1 1"); e.setAttribute("stroke-dashoffset", 1 - v.draw); e.style.visibility = v.draw <= 0 ? "hidden" : ""; }
  if (v.num !== undefined) e.textContent = e.fmt(v.num);
}
// Đặt trạng thái lúc chưa chạy.
const init = (e, v) => { Object.assign(e.v, v); paintEl(e, e.v); return e; };
// Chuyển động: từ giá trị đang có tới giá trị mới.
function to(e, t, d, v, ez = "io") {
  if (Array.isArray(e)) return e.forEach((x) => to(x, t, d, v, ez));
  let tr = tracks.get(e); if (!tr) tracks.set(e, tr = {});
  for (const k in v) (tr[k] ??= []).push({ a: t, b: t + Math.max(d, .001), v: v[k], ez: ease[ez] });
  return e;
}
const each = (fn) => frames.push(fn);
const run = (t, d, fn, ez = "io") => each((T) => fn(ease[ez](clamp((T - t) / d))));
function seek(T) {
  for (const [e, tr] of tracks) {
    const now = { ...e.v };
    for (const k in tr) {
      let val = e.v[k];
      for (const s of tr[k]) {
        if (T < s.a) break;
        const p = T >= s.b ? 1 : s.ez((T - s.a) / (s.b - s.a));
        val = typeof s.v === "string" ? (p === 1 ? s.v : mix(val, s.v, clamp(p))) : (val ?? s.v) + (s.v - (val ?? s.v)) * p;
      }
      now[k] = val;
    }
    paintEl(e, now);
  }
  for (const fn of frames) fn(T);
}
const show = (e, t, d = .55, dy = 10) => {
  if (Array.isArray(e)) { e.forEach((x, i) => show(x, t + i * .09, d, dy)); return e; }
  const y = e.v.y; init(e, { o: 0, y: y + dy }); to(e, t, d, { o: 1, y }, "out"); return e;
};
const pop = (e, t, d = .5) => { init(e, { o: 0, s: .4 }); to(e, t, d * .5, { o: 1 }, "out"); to(e, t, d, { s: 1 }, "back"); return e; };
const hide = (e, t, d = .4) => to(e, t, d, { o: 0 }, "out");
const dim = (e, t, o = .25) => to(e, t, .5, { o });
const pulse = (e, t, n = 2, s = 1.12) => { for (let i = 0; i < n; i++) { to(e, t + i * .7, .3, { s }); to(e, t + i * .7 + .3, .35, { s: 1 }); } };

/* ---------- Hình cơ bản ---------- */
const G = (p, x = 0, y = 0) => el(p, "g", {}, { x, y });
const T = (p, x, y, s, o = {}) => { const e = el(p, "text", { "font-size": o.size ?? 14, fill: o.fill ?? INK, "text-anchor": o.a ?? "start", "font-weight": o.w ?? 400, "font-family": o.mono ? "var(--mono)" : o.serif ? "var(--serif)" : null, "dominant-baseline": "central", ...(o.halo ? { stroke: "#FFFFFF", "stroke-width": 6, "paint-order": "stroke" } : {}) }, { x, y }); e.textContent = s; return e; };
const Num = (p, x, y, v, fmt, o = {}) => { const e = T(p, x, y, "", o); e.fmt = fmt; return init(e, { num: v }); };
// Khối chữ nhật, gốc ở tâm để phóng to tại chỗ.
const B = (p, x, y, w, h, o = {}) => el(p, "rect", { x: -w / 2, y: -h / 2, width: w, height: h, rx: Math.min(o.r ?? 8, h / 2), "stroke-dasharray": o.dash }, { x, y, fill: o.fill ?? "#FFFFFF", ...(o.stroke ? { stroke: o.stroke, sw: o.sw ?? 1.5 } : {}) });
// Khối chữ nhật, gốc ở góc để kéo dài.
const R = (p, x, y, w, h, o = {}) => el(p, "rect", { rx: o.r ?? 4 }, { x, y, w, h, fill: o.fill ?? GREEN });
const C = (p, x, y, r, o = {}) => el(p, "circle", { stroke: o.stroke, "stroke-width": o.sw ?? 2 }, { x, y, rad: r, fill: o.fill ?? GREEN });
const L = (p, d, o = {}) => el(p, "path", { d, fill: o.fill ?? "none", stroke: o.stroke ?? INK, "stroke-width": o.sw ?? 2.5, "stroke-linecap": "round", "stroke-linejoin": "round", pathLength: o.dash ? null : 1, "stroke-dasharray": o.dash });
const draw = (e, t, d = 1, ez = "io") => { init(e, { draw: 0 }); return to(e, t, d, { draw: 1 }, ez); };
const arrow = (p, x1, y1, x2, y2, o = {}) => { const g = G(p), a = Math.atan2(y2 - y1, x2 - x1), h = 8; g.line = L(g, `M${x1} ${y1}L${x2} ${y2}`, { stroke: o.stroke ?? MUT, sw: o.sw ?? 2, dash: o.dash });
  L(g, `M${x2 - h * Math.cos(a - .5)} ${y2 - h * Math.sin(a - .5)}L${x2} ${y2}L${x2 - h * Math.cos(a + .5)} ${y2 - h * Math.sin(a + .5)}`, { stroke: o.stroke ?? MUT, sw: o.sw ?? 2 }); return g; };
const tag = (p, x, y, s, o = {}) => { const g = G(p, x, y), size = o.size ?? 13, w = o.width ?? s.length * size * .56 + 22; B(g, 0, 0, w, size + 13, { r: 99, fill: o.bg ?? SOFT }); T(g, 0, .5, s, { a: "middle", size, w: 600, fill: o.fill ?? INK }); return g; };
const tick = (p, x, y, r = 11) => { const g = G(p, x, y); C(g, 0, 0, r); L(g, `M${-r * .42} 0L${-r * .08} ${r * .36}L${r * .46} ${-r * .34}`, { stroke: "#fff", sw: r * .2 }); return g; };
const cross = (p, x, y, r = 11) => { const g = G(p, x, y), k = r * .36; C(g, 0, 0, r, { fill: RED }); L(g, `M${-k} ${-k}L${k} ${k}M${k} ${-k}L${-k} ${k}`, { stroke: "#fff", sw: r * .2 }); return g; };
const pathOf = (pts) => { let d = "", up = true; for (const q of pts) { if (!q) { up = true; continue; } d += `${up ? "M" : "L"}${q[0].toFixed(1)} ${q[1].toFixed(1)}`; up = false; } return d; };
// Điểm chạy dọc đường gấp khúc theo tỷ lệ trục ngang.
const along = (pts, p) => { const x = pts[0][0] + (pts.at(-1)[0] - pts[0][0]) * p, i = Math.max(1, pts.findIndex((q) => q[0] >= x - 1e-6)), a = pts[i - 1], b = pts[i], k = clamp((x - a[0]) / (b[0] - a[0] || 1)); return [x, a[1] + (b[1] - a[1]) * k]; };
function axes(p, x, y, w, h, max, o = {}) {
  const g = G(p), min = o.min ?? 0, n = o.n, Y = (v) => y + h - (v - min) / (max - min) * h, X = (i) => x + (n > 1 ? i / (n - 1) * w : w / 2);
  for (const v of o.ticks ?? []) { L(g, `M${x} ${Y(v)}H${x + w}`, { stroke: v === min || v === 0 ? "#AEBFB7" : LINE, sw: 1 }); T(g, x - 8, Y(v), f(v, o.d ?? 0), { a: "end", size: 12, fill: MUT }); }
  for (const [i, s] of o.labels ?? []) T(g, X(i), y + h + 16, s, { a: "middle", size: 12, fill: MUT });
  return { g, X, Y };
}
// Lộ dần một đường từ trái sang phải, đầu bút là một chấm.
function pen(p, pts, t, d, color, o = {}) {
  const line = L(p, pathOf(pts), { stroke: color, sw: o.sw ?? 2.6 }), id = "c" + Math.random().toString(36).slice(2), x0 = pts[0][0], x1 = pts.at(-1)[0];
  const cp = el(p, "clipPath", { id }), r = el(cp, "rect", { x: x0 - 4, y: -50, height: 700, width: 0 }); line.setAttribute("clip-path", `url(#${id})`);
  const dot = C(p, 0, 0, 5, { fill: color, stroke: "#fff" });
  run(t, d, (q) => { r.setAttribute("width", q <= 0 ? 0 : (x1 - x0) * q + 8); const [x, y] = along(pts, q); dot.setAttribute("transform", `translate(${x} ${y})`); dot.style.visibility = q <= 0 || (o.end && q >= 1) ? "hidden" : ""; }, o.ez ?? "lin");
  return { line, dot };
}

/* ---------- Trình chiếu ---------- */
let scenes = [], remarks = {}, STAGES = [], si = 0, now = 0, playing = false, speed = 1, started = false, beat = -1, cur = null, codeList = [], codeAt = 0, lastFrame = 0;
const S = () => DATA.day;
// Nói rõ số liệu đang xem là của ngày mô phỏng, số thật của đồ án hay chỉ là hình minh họa.
const KIND = { mock: "Ngày mô phỏng", real: "Số liệu thật", demo: "Hình minh họa" };
const kindOf = (sc, k) => sc.beats[k].demo ? "demo" : sc.real === true || sc.real?.includes?.(k) ? "real" : "mock";
const icon = { play: '<svg viewBox="0 0 16 16"><path d="M3 1l12 7-12 7z"/></svg>', pause: '<svg viewBox="0 0 16 16"><path d="M3 1h4v14H3zM9 1h4v14H9z"/></svg>' };
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const speech = (b) => typeof b.say === "function" ? b.say(S()) : b.say;

function load(i, at = 0, run = false) {
  cruise = run; if (view === "detail") view = null;
  si = clamp(i, 0, scenes.length - 1);
  const sc = scenes[si];
  $("#stage>svg")?.remove();
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 720 500"); svg.setAttribute("role", "img"); svg.setAttribute("aria-label", sc.q);
  $("#stage").prepend(svg);
  tracks = new Map(); frames = [];
  const durs = beatsOf(sc), starts = [];
  durs.reduce((t, d, k) => (starts[k] = t, t + d), 0);
  cur = { sc, durs, starts, total: durs.reduce((a, b) => a + b, 0) };
  sc.draw(svg, (k) => starts[k], S(), durs);
  const stage = STAGES[sc.stage - 1], mine = scenes.filter((x, n) => x.stage === sc.stage && (inMode(n) || x === sc));
  $("#stagename").textContent = `Chặng ${sc.stage} · ${stage}`; $("#q").textContent = sc.q;
  $("#talk").innerHTML = ""; $("#track").innerHTML = "";
  sc.beats.forEach((b, k) => {
    const e = document.createElement("button"); e.textContent = speech(b); e.onclick = () => goto(starts[k]); $("#talk").append(e);
    const s = document.createElement("span"); s.style.flex = durs[k]; s.innerHTML = "<i></i>"; $("#track").append(s);
  });
  $("#note").innerHTML = `<b>Nhận xét sau chặng ${sc.stage}</b>${remarks[sc.stage]}`;
  $("#pips").innerHTML = `<span>Câu ${mine.indexOf(sc) + 1}/${mine.length}</span>`;
  mine.forEach((x) => { const e = document.createElement("button"), n = scenes.indexOf(x); e.className = n === si ? "on" : n < si ? "done" : ""; e.setAttribute("aria-label", x.q); e.title = x.q; e.onclick = () => load(n); $("#pips").append(e); });
  const keys = [...new Set(sc.beats.flatMap((b) => [].concat(b.code?.[0] ?? [])))];
  codeList = keys; $("#fsel").innerHTML = keys.map((k, n) => `<option value="${n}">${CODE[k].name}${CODE[k].lines[0].includes("def") ? "()" : ""}</option>`).join("");
  $("#sprev").disabled = sc.stage === 1; $("#snext").disabled = sc.stage === STAGES.length;
  $("#back").disabled = false; beat = -1; goto(at); if (location.protocol !== "about:") location.replace((mode === "short" ? "#ngan-" : "#") + sc.id);
}
function goto(t) { now = clamp(t, 0, cur.total); render(); }
function render() {
  const { sc, starts, durs, total } = cur;
  let k = starts.findLastIndex((s) => now >= s - 1e-6);
  seek(still ? starts[k] + durs[k] : now);
  [...$("#track").children].forEach((e, i) => e.firstChild.style.transform = `scaleX(${clamp((now - starts[i]) / durs[i])})`);
  const mm = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  $("#clock").textContent = `${mm(now)}/${mm(total)}`;
  const last = scenes[nextOf(si)]?.stage !== sc.stage;
  $("#note").classList.toggle("on", last && now > starts.at(-1) + durs.at(-1) * .55);
  wayProgress();
  if (k !== beat) {
    beat = k;
    [...$("#talk").children].forEach((e, i) => e.className = i === k ? "on" : i < k ? "past" : "");
    const on = $("#talk").children[k], box = $("#talk"); box.scrollTo({ top: on.offsetTop - box.offsetTop - 60, behavior: still ? "auto" : "smooth" });
    const kind = kindOf(sc, k); $("#kind").className = kind; $("#kind").textContent = KIND[kind];
    if (sc.beats[k].code) openCode(codeList.indexOf(sc.beats[k].code[0]), sc.beats[k].code.slice(1));
    tryPanel(sc.beats[k].try);
  }
}
function setPlay(on) {
  if (on && now >= cur.total - .01) { if (nextOf(si) > 0) load(nextOf(si), 0, true); else goto(0); }
  playing = on; started ||= on; lastFrame = 0;
  $("#play").innerHTML = (on ? icon.pause : icon.play) + (on ? "Tạm dừng" : "Chạy"); $("#mini").innerHTML = on ? icon.pause : icon.play; $("#tap").classList.toggle("off", started);
}
function loop(ts) {
  if (playing) {
    const dt = lastFrame ? Math.min(.1, (ts - lastFrame) / 1000) : 0; lastFrame = ts; now += dt * speed;
    if (now >= cur.total) { if (nextOf(si) > 0) { load(nextOf(si), 0, true); } else { now = cur.total; render(); setPlay(false); } } else render();
  }
  requestAnimationFrame(loop);
}
function step(d) {
  const k = beat + d;
  if (d < 0 && now - cur.starts[beat] > 1.5) return goto(cur.starts[beat]);
  if (k < 0) { if (nextOf(si, -1) >= 0) { load(nextOf(si, -1)); goto(cur.starts.at(-1)); } return; }
  if (k >= cur.starts.length) { if (nextOf(si) > 0) load(nextOf(si)); return; }
  goto(cur.starts[k]);
}

/* ---------- Code ---------- */
let codeKey = null;
function openCode(n, marks = []) {
  codeAt = (n + codeList.length) % codeList.length;
  const key = codeList[codeAt], c = CODE[key], box = $("#src");
  if (key !== codeKey) {
    codeKey = key;
    box.innerHTML = c.lines.map((s, i) => { const n = s.match(/^ */)[0].length; return `<div style="--in0:0ch;--in:${n + 2}ch"><span>${c.from + i}</span><span>${s.trimStart() || " "}</span></div>`; }).join("");
    c.lines.forEach((s, i) => { const n = s.match(/^ */)[0].length, e = box.children[i].lastChild; e.style.paddingLeft = n + 2 + "ch"; e.style.textIndent = "-2ch"; });
    box.scrollTop = 0; box.animate?.([{ opacity: .2 }, { opacity: 1 }], 350);
  }
  $("#path").textContent = c.path; $("#range").textContent = `Dòng ${c.from}–${c.to} · ${DATA.ref}`; $("#git").href = c.url; $("#fsel").value = codeAt;
  const on = marks.map((m) => c.marks[m]); box.classList.toggle("has", on.length > 0);
  [...box.children].forEach((e, i) => e.classList.toggle("on", on.some(([a, b]) => c.from + i >= a && c.from + i <= b)));
  const first = box.querySelector(".on"); if (first) box.scrollTo({ top: first.offsetTop - box.offsetTop - box.clientHeight * .3, behavior: still ? "auto" : "smooth" });
}

/* ---------- Tự thử điều kiện ở câu cuối ---------- */
let tryHook = null;
const TRY = { pm25: ["PM2.5", "µg/m³"], wind_speed: ["Gió", "m/s"], rain: ["Mưa", "mm"], temperature: ["Nhiệt độ", "°C"], humidity: ["Độ ẩm", "%"] };
function tryPanel(on) {
  const box = $("#try"), [sel, range, out] = box.children; box.classList.toggle("on", !!on); if (!on) return;
  sel.innerHTML = Object.entries(TRY).map(([k, v]) => `<option value="${k}">${v[0]}</option>`).join("");
  const set = () => { const rows = S().what_if[sel.value], r = rows[range.value]; out.textContent = `${f(r[0], 1)} ${TRY[sel.value][1]}`; tryHook?.(sel.value, r); };
  const pick = () => { const rows = S().what_if[sel.value], base = S().raw[sel.value].at(-1); range.min = 0; range.max = rows.length - 1; range.value = rows.reduce((b, r, i) => Math.abs(r[0] - base) < Math.abs(rows[b][0] - base) ? i : b, 0); out.textContent = `${f(base, 1)} ${TRY[sel.value][1]}`; };
  const origin = () => [0, ...[1, 6, 24].flatMap((h) => ["pm25", "no2", "o3"].map((p) => S().final[h][p].base))];
  sel.onchange = () => { setPlay(false); pick(); tryHook?.(sel.value, origin()); }; range.oninput = () => { setPlay(false); set(); }; pick();
}

/* ---------- Nút bấm ---------- */
// Thẻ nhận xét hiện ra thì vẫn thấy trọn đoạn đang nói.
new ResizeObserver(() => { const box = $("#talk"), on = box.querySelector(".on"); if (on) box.scrollTop = Math.max(box.scrollTop, on.offsetTop - box.offsetTop + on.offsetHeight + 8 - box.clientHeight); }).observe($("#talk"));
// Ba trường hợp có sẵn trong ngày mô phỏng, bấm để tới câu xử lý trường hợp đó.
function casesUI() {
  const s = S(), gap = gapOf(s), bad = faultOf(s), keep = keepOf(s);
  const cases = [["2.2", "Ô trống", s.hours[gap], "Mất cả ba chất trong một giờ, được điền bằng giờ trước."],
    ["2.3", "Lỗi cảm biến", bad.h1, `PM2.5 vọt từ ${f(bad.a)} lên ${f(bad.v)} rồi về ${f(bad.b)}, bị thay.`],
    ["2.4", "Đỉnh được giữ", keep.hour, `PM2.5 từ ${f(keep.a)} lên ${f(keep.v)}, giờ sau còn ${f(keep.b)}.`]];
  $("#pick").innerHTML = cases.map(([id, name, hour, text]) => `<button data-id="${id}"><b>${name}</b><em>${hour}</em>${text}</button>`).join("");
  document.querySelectorAll("#pick button").forEach((b) => b.onclick = () => { $("#dlg").close(); load(scenes.findIndex((q) => q.id === b.dataset.id)); });
}
function start() {
  casesUI(); setPlay(false); started = false; $("#tap").classList.remove("off");
  const [, ngan, id] = location.hash.match(/^#(ngan-)?(.*)$/) ?? []; if (ngan) mode = "short"; modeUI(); load(Math.max(0, scenes.findIndex((s) => s.id === id)), 0, true);
  $("#mode").onclick = () => setMode(mode === "full" ? "short" : "full"); $("#peek").onclick = () => { view = zoomed() ? "main" : "detail"; map.on = null; wayProgress(); };
  $("#play").onclick = $("#mini").onclick = () => setPlay(!playing); $("#tap").onclick = () => setPlay(true);
  $("#again").onclick = () => { goto(0); setPlay(true); }; $("#back").onclick = () => step(-1); $("#next").onclick = () => step(1);
  const jump = (d) => load(scenes.findIndex((s, n) => s.stage === cur.sc.stage + d && inMode(n))); $("#sprev").onclick = () => jump(-1); $("#snext").onclick = () => jump(1);
  $("#scn").onclick = () => { setPlay(false); $("#dlg").showModal(); }; $("#dlg").onclick = (e) => { if (e.target === $("#dlg")) $("#dlg").close(); };
  $("#full").onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  $("#speed").onclick = () => { speed = { 1: 1.5, 1.5: 2, 2: .75, .75: 1 }[speed]; $("#speed").textContent = f(speed, speed % 1 ? speed === .75 ? 2 : 1 : 0) + "×"; };
  $("#fsel").onchange = (e) => openCode(+e.target.value); $("#fprev").onclick = () => openCode(codeAt - 1); $("#fnext").onclick = () => openCode(codeAt + 1);
  const tr = $("#track"), scrub = (e) => { const r = tr.getBoundingClientRect(); goto((e.clientX - r.left) / r.width * cur.total); };
  tr.onpointerdown = (e) => { tr.setPointerCapture(e.pointerId); scrub(e); tr.onpointermove = scrub; }; tr.onpointerup = () => tr.onpointermove = null;
  addEventListener("keydown", (e) => { if (/SELECT|INPUT|BUTTON/.test(e.target.tagName) || e.target.closest?.("#way,dialog,.grip")) return; if (e.code === "Space") { e.preventDefault(); setPlay(!playing); } if (e.key === "ArrowRight") step(1); if (e.key === "ArrowLeft") step(-1); });
  const size = { a: 27, b: 48, c: 25 }, apply = () => { for (const k in size) $("#cols").style.setProperty("--" + k, size[k] + "fr"); };
  document.querySelectorAll(".grip").forEach((g) => {
    const k = g.dataset.g, move = (d) => { const v = clamp(size[k] + d, 14, 45), b = size.b + size[k] - v; if (b >= 30) { size.b = b; size[k] = v; apply(); } };
    g.onpointerdown = (e) => { g.setPointerCapture(e.pointerId); let x = e.clientX; g.onpointermove = (m) => { const d = (m.clientX - x) / $("#cols").clientWidth * 100; x = m.clientX; move(k === "a" ? d : -d); }; };
    g.onpointerup = () => g.onpointermove = null; g.onkeydown = (e) => { const d = { ArrowLeft: -2, ArrowRight: 2 }[e.key]; if (d) move(k === "a" ? d : -d); };
  });
  requestAnimationFrame(loop);
}
