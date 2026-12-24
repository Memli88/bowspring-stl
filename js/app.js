import { V, Q, clamp } from './math.js';
import { Renderer } from './gl.js';
import { Figure, actColor } from './figure.js';
import { buildAll, MUSCLE_IDS } from './poses.js';
import { solve, blend, boundsOf } from './skeleton.js';
import { SHAPES } from './hand.js';
import { POSES, SEQ, BACK, MUSCLE_FA, BAND_FA, SECTIONS, TERMS, DIGDRAG, SAFETY } from './content.js';
import { closeupHTML, closeupClick } from './closeup.js';
import { closeItems } from './palm3d.js';
import { between, settle, calm } from './transition.js';

const $ = (s) => document.querySelector(s), fa = (n) => String(n).replace(/\d/g, (d) => '۰۱۲۳۴۵۶۷۸۹'[d]);
const ease = (t) => t * t * (3 - 2 * t);
// ---------------- poses ----------------
const ALL = buildAll();
const swapLR = (o) => ({ R: o.L, L: o.R });
function stepData(i) {
  const st = SEQ[i], side = st.side || 'R', key = st.id + '@' + side, c = POSES[st.id], P = ALL[key];
  const mirrored = side === 'L';
  const mus = {}; for (const id of MUSCLE_IDS) { let v = c.mus[id]; if (v == null) v = .1; if (!Array.isArray(v)) v = [v, v]; mus[id] = mirrored ? [v[1], v[0]] : v; }
  const pose = { ...P, mus, band: c.band.slice() };
  const hand = mirrored ? swapLR(c.hand) : c.hand, foot = mirrored ? swapLR(c.foot) : c.foot;
  const props = st.id === 'savasana' ? [{ pos: [0, .075, -.42] }] : [];
  return { st, side, c, pose, hand, foot, props, key };
}
const STEPS = SEQ.map((_, i) => stepData(i));
for (const d of STEPS) d.pose = settle(d.pose);
const TRANS = 4;
const HOLD = STEPS.reduce((a, d) => a + d.c.hold, 0);
let K = (900 - TRANS * STEPS.length) / HOLD; // پیش‌فرض: دقیقاً ۱۵ دقیقه
const stepDur = (i) => TRANS + STEPS[i].c.hold * K;
// ---------------- state ----------------
const S0 = { idx: 0, t: 0, playing: false, layers: { skin: true, muscle: true, bone: false, bandha: true, skinAlpha: 1 }, tab: 'limbs', sound: true, auto: true, sheetOpen: false };
const A = S0;
let renderer, fig;
try { renderer = new Renderer($('#gl')); fig = new Figure(renderer); } catch (e) { $('#noGL').hidden = false; throw e; }
fig.ready.catch(() => { const n = $('#noGL'); n.textContent = 'مدل بدن بارگذاری نشد؛ یک بار با اینترنت دوباره باز کنید.'; n.hidden = false; });
// ---------------- audio ----------------
let ac = null;
function chime(f = 528, len = 3, vol = .08) {
  if (!A.sound) return; try {
    ac = ac || new (window.AudioContext || window.webkitAudioContext)(); if (ac.state === 'suspended') ac.resume();
    const now = ac.currentTime, g = ac.createGain(); g.gain.setValueAtTime(0, now); g.gain.linearRampToValueAtTime(vol, now + .02); g.gain.exponentialRampToValueAtTime(.0001, now + len); g.connect(ac.destination);
    [[1, 1], [2.76, .35], [5.4, .12]].forEach(([m, a]) => { const o = ac.createOscillator(); o.type = 'sine'; o.frequency.value = f * m; const gg = ac.createGain(); gg.gain.value = a; o.connect(gg); gg.connect(g); o.start(now); o.stop(now + len); });
  } catch (e) { }
}
// ---------------- wake lock ----------------
let wl = null;
async function wake(on) { try { if (on && 'wakeLock' in navigator) wl = await navigator.wakeLock.request('screen'); else if (wl) { await wl.release(); wl = null; } } catch (e) { } }
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && A.playing) wake(true); });
// ---------------- camera ----------------
const cam = { yaw: 38, pit: 14, dist: 3, target: [0, .5, 0], fov: .62, zoom: 1, tdist: 3, ttarget: [0, .5, 0] };
{
  const el = $('#gl'), ptr = new Map(); let last = 0;
  el.addEventListener('pointerdown', (e) => { el.setPointerCapture(e.pointerId); ptr.set(e.pointerId, [e.clientX, e.clientY]); });
  el.addEventListener('pointerup', (e) => { ptr.delete(e.pointerId); const n = performance.now(); if (n - last < 300) { cam.yaw = 38; cam.pit = 14; cam.zoom = 1; } last = n; });
  el.addEventListener('pointercancel', (e) => ptr.delete(e.pointerId));
  el.addEventListener('pointermove', (e) => {
    if (!ptr.has(e.pointerId)) return; const p = ptr.get(e.pointerId);
    if (ptr.size === 1) { cam.yaw -= (e.clientX - p[0]) * .45; cam.pit = clamp(cam.pit + (e.clientY - p[1]) * .3, -5, 80); }
    else if (ptr.size === 2) { const o = [...ptr.entries()].find(([id]) => id !== e.pointerId)[1]; const d0 = Math.hypot(p[0] - o[0], p[1] - o[1]), d1 = Math.hypot(e.clientX - o[0], e.clientY - o[1]); cam.zoom = clamp(cam.zoom * d0 / Math.max(d1, 1), .5, 1.8); }
    ptr.set(e.pointerId, [e.clientX, e.clientY]);
  });
}
// ---------------- timeline ----------------
function currentPose(now) {
  const s = STEPS[A.idx], prev = A.idx > 0 ? STEPS[A.idx - 1] : s;
  if (A.t < TRANS && A.idx > 0 || (A.idx === 0 && A.t < 1.5)) { return A.idx === 0 ? s.pose : between(prev.pose, s.pose, clamp(A.t / TRANS, 0, 1), A.idx); }
  return s.pose;
}
function breathAt(s, tt) {
  const [i, h, o] = s.c.breath || [4, 2, 4], cyc = i + h + o, u = tt % cyc;
  let b, ph, left;
  if (u < i) { b = ease(u / i); ph = 'دم'; left = i - u; } else if (u < i + h) { b = 1; ph = h ? 'باندا' : 'دم'; left = i + h - u; } else { b = 1 - ease((u - i - h) / o); ph = 'بازدم'; left = cyc - u; }
  return { b, ph, left, hold: u >= i && u < i + h, cyc, u };
}
let lastPhase = '', clock = 0;
function go(i, keep) { A.idx = clamp(i, 0, STEPS.length - 1); A.t = 0; clock = 0; lastPhase = ''; ui(); if (!keep) chime(528 + (A.idx % 3) * 44, 3.5, .07); }
function setPlay(p) { A.playing = p; $('#icPlay').hidden = p; $('#icPause').hidden = !p; wake(p); if (p) chime(396, 4, .06); $('#isTxt').textContent = p ? 'در حال اجرا' : 'مکث'; }
// ---------------- UI ----------------
const arrow = (v) => (v > 0 ? '+' : '') + fa(Math.round(v));
function ankleTxt(a) { return Math.abs(a) < 7 ? 'خنثی (۹۰°)' : a > 0 ? `پلانتارفلکشن ${fa(Math.round(a))}°` : `دورسی‌فلکشن ${fa(Math.round(-a))}°`; }
function wristTxt(a) { return Math.abs(a) < 7 ? 'خنثی' : a > 0 ? `اکستنشن ${fa(Math.round(a))}°` : `فلکشن ${fa(Math.round(-a))}°`; }
let lastSolve = null;
function ui() {
  const d = STEPS[A.idx], c = d.c; $('#tFa').textContent = c.fa.replace(/\s*\([^)]*\)/g, '') + (d.st.side ? (d.side === 'R' ? ' · سمت راست' : ' · سمت چپ') : ''); $('#tEn').textContent = c.en;
  $('#stepNo').textContent = fa(A.idx + 1) + '/' + fa(STEPS.length); $('#secName').textContent = SECTIONS[c.sec];
  $('#dsum').textContent = '≈ ' + fa(Math.round(STEPS.reduce((a, _, i) => a + stepDur(i), 0) / 60)) + ' دقیقه';
  [...$('#dlist').children].forEach((li) => li.classList.toggle('cur', +li.dataset.i === A.idx));
  panel(true);
}
function panel(force) {
  const d = STEPS[A.idx], c = d.c, S = lastSolve; if (!S) return;
  const el = $('#panel'); let h = '';
  if (A.tab === 'limbs') {
    const L = [['H', 'R', 'دست راست', d.hand.R], ['H', 'L', 'دست چپ', d.hand.L], ['F', 'R', 'پای راست', d.foot.R], ['F', 'L', 'پای چپ', d.foot.L]];
    h = '<div class="grid">' + L.map(([g, k, nm, note]) => {
      const on = S.contact[g + k], ang = S.ang[g + k];
      const joint = g === 'H' ? `مچ دست: <b>${wristTxt(ang.wrist)}</b>` : `مچ پا: <b>${ankleTxt(ang.ankle)}</b>`;
      const bend = g === 'H' ? `آرنج: <b>${fa(Math.round(ang.elbow))}°</b>` : `زانو: <b>${fa(Math.round(ang.knee))}°</b>`;
      return `<div class="card"><h4>${nm}<span class="tag ${on ? '' : 'air'}">${on ? 'روی زمین' : 'در هوا'}</span></h4><div class="kv">${joint}</div><div class="kv">${bend}</div><div>${note}</div></div>`;
    }).join('') + '</div>';
  } else if (A.tab === 'back') {
    const b = BACK[c.back];
    h = `<div class="card"><h4><span><span class="bk">${b.fa}</span><span class="kv">${b.en} Back</span></h4><div>${b.d}</div></div><div class="grid" style="margin-top:8px"><div class="card"><div class="kv">قوس کمر (+ = آنتاک): <b>${arrow(S.ang.lumbarExt)}°</b></div><div class="kv">قوس سینه‌ای: <b>${arrow(S.ang.thoracicExt)}°</b></div></div><div class="card"><div class="kv">خم جانبی: <b>${arrow(S.ang.sideBend)}°</b></div><div class="kv">پیچش ستون: <b>${arrow(S.ang.twist)}°</b></div></div></div>
    <div class="card" style="margin-top:8px"><b>راهنمای انواع کمر</b><br>${Object.values(BACK).map((x) => `<span class="bk">${x.fa}</span>${x.d}`).join('<br>')}</div>`;
  } else if (A.tab === 'mus') {
    const m = d.pose.mus, rows = MUSCLE_IDS.map((id) => [id, Math.max(m[id][0], m[id][1]), m[id]]).sort((a, b) => b[1] - a[1]).slice(0, 9);
    h = '<div class="card">' + rows.map(([id, v, rl]) => `<div class="mrow"><span>${MUSCLE_FA[id]}</span><span class="kv">${rl[0] === rl[1] ? fa(Math.round(v * 100)) + '٪' : 'ر ' + fa(Math.round(rl[0] * 100)) + ' · چ ' + fa(Math.round(rl[1] * 100)) + '٪'}</span></div><div class="bar"><i style="width:${Math.round(v * 100)}%"></i></div>`).join('') + '</div>' +
      `<div class="card" style="margin-top:8px"><b>باندا‌ها</b>` + d.pose.band.map((v, i) => `<div class="mrow"><span>${BAND_FA[i]}</span><span class="kv">${fa(Math.round(v * 100))}٪</span></div><div class="bar"><i style="width:${Math.round(v * 100)}%"></i></div>`).join('') + '</div>';
  } else if (A.tab === 'palm') h = closeupHTML();
  else h = (['R', 'L'].some((k) => S.contact['H' + k]) && !['gluteBridge', 'savasana', 'twistRest'].includes(d.st.id) ? `<div class="card safety">${SAFETY}</div>` : '') + '<div class="card"><ul class="cues">' + (DIGDRAG.includes(d.st.id) ? [...c.cues, 'دیگ–درگ: پنجه را پایین و جلو فشار دهید و هم‌زمان، بدون سُر خوردن، به عقب بکشید.'] : c.cues).map((x) => `<li>${x}</li>`).join('') + `</ul><div class="kv" style="margin-top:6px">ریتم تنفس: <b>${(c.breath || [4, 2, 4]).map(fa).join(' - ')}</b></div></div><div class="card" style="margin-top:8px"><b>اصطلاحات</b>${TERMS.map(([n, t]) => `<p><b>${n}:</b> ${t}</p>`).join('')}</div>`;
  if (force || el.dataset.k !== A.tab + A.idx) { el.innerHTML = h; el.dataset.k = A.tab + A.idx; } else el.innerHTML = h;
}
const hud = document.createElement('div'); hud.id = 'hud'; document.body.appendChild(hud);
$('#layers').insertAdjacentHTML('beforeend', '<button class="chip" id="bFocus">زوم دست</button>');
$('#bFocus').onclick = (e) => { A.focus = ((A.focus || 0) + 1) % 4; e.currentTarget.textContent = ['زوم دست', 'زوم پا', 'زوم باندا', 'کل بدن'][A.focus]; };
const tags = [['مولا', '#59ff8c'], ['اودیانا', '#33f2ff'], ['گلوی باز', '#a894ff']].map(([n, c]) => { const e = document.createElement('div'); e.className = 'btag'; e.textContent = n; e.style.color = c; e.hidden = true; document.body.appendChild(e); return e; });
const lab = document.createElement('div'); lab.id = 'clab'; lab.hidden = true; lab.innerHTML = '<span>تاکو</span><span>هیرو</span>'; document.body.appendChild(lab);
['hand', 'foot'].forEach((part) => {
  const b = document.createElement('button'); b.className = 'chip'; b.dataset.c = part; b.textContent = part === 'hand' ? 'کف دست ۳D' : 'کف پا ۳D'; $('#layers').appendChild(b);
  b.onclick = () => {
    A.close = A.close === part ? null : part; lab.hidden = !A.close; document.body.classList.toggle('close', !!A.close);
    cam.yaw = A.close ? 0 : 38; cam.pit = A.close ? 0 : 14; cam.zoom = 1;
    document.querySelectorAll('[data-c]').forEach((x) => x.classList.toggle('on', x.dataset.c === A.close));
  };
});
// drawer
$('#dset').insertAdjacentHTML('beforeend', `<label>مدت <select id="optLen"><option value="15">۱۵ دقیقه</option><option value="full">کامل (حدود ${fa(Math.round((HOLD + TRANS * STEPS.length) / 60))} دقیقه)</option></select></label>`);
$('#optLen').onchange = (e) => { K = e.target.value === '15' ? (900 - TRANS * STEPS.length) / HOLD : 1; go(0, true); };
{
  const ol = $('#dlist'); let sec = '';
  STEPS.forEach((d, i) => {
    if (d.c.sec !== sec) { sec = d.c.sec; ol.insertAdjacentHTML('beforeend', `<li class="sec">${SECTIONS[sec]}</li>`); }
    ol.insertAdjacentHTML('beforeend', `<li data-i="${i}"><span class="n">${fa(i + 1)}</span><span>${d.c.fa}${d.st.side ? (d.side === 'R' ? ' (راست)' : ' (چپ)') : ''}</span><span class="s">${fa(Math.round(stepDur(i)))}ث</span></li>`);
  });
  ol.addEventListener('click', (e) => { const li = e.target.closest('li[data-i]'); if (li) { $('#drawer').hidden = true; go(+li.dataset.i); } });
  $('#btnMenu').onclick = () => { $('#drawer').hidden = false; ol.querySelector('.cur')?.scrollIntoView({ block: 'center' }); };
  $('#dClose').onclick = () => $('#drawer').hidden = true;
  $('#optSound').onchange = (e) => A.sound = e.target.checked; $('#optAuto').onchange = (e) => A.auto = e.target.checked;
}
let warned = false;
function wristNote() {
  if (warned) return; warned = true;
  try { if (localStorage.getItem('wristNote')) return; localStorage.setItem('wristNote', '1'); } catch (e) { }
  const t = document.createElement('div'); t.id = 'toast';
  t.textContent = 'پیش از تکیه روی دست‌ها مچ‌ها را گرم کنید. درد یا بی‌حسی یعنی توقف.';
  document.body.appendChild(t); t.onclick = () => t.remove(); setTimeout(() => t.remove(), 9000);
}
$('#bPlay').onclick = () => { if (!A.playing) wristNote(); setPlay(!A.playing); }; $('#bNext').onclick = () => go(A.idx + 1); $('#bPrev').onclick = () => go(A.idx - 1);
$('#grab').onclick = () => { A.sheetOpen = !A.sheetOpen; $('#sheet').classList.toggle('collapsed', !A.sheetOpen); };
$('#panel').onclick = (e) => { if (A.tab === 'palm' && closeupClick(e)) { const y = $('#panel').scrollTop; panel(true); $('#panel').scrollTop = y; } };
$('#tabs').onclick = (e) => { const b = e.target.closest('button'); if (!b) return; A.tab = b.dataset.t; [...$('#tabs').children].forEach((x) => x.classList.toggle('on', x === b)); panel(true); };
$('#layers').onclick = (e) => {
  const b = e.target.closest('.chip'); if (!b || !b.dataset.l) return; const l = b.dataset.l; A.layers[l] = !A.layers[l]; b.classList.toggle('on', A.layers[l]);
  if (l === 'bone') {          // see-through skin while the skeleton is shown, previous opacity afterwards
    const sl = $('#skinA');
    if (A.layers.bone && A.layers.skinAlpha > .5) { A.prevAlpha = A.layers.skinAlpha; A.layers.skinAlpha = .38; sl.value = 38; }
    else if (!A.layers.bone && A.prevAlpha) { A.layers.skinAlpha = A.prevAlpha; sl.value = Math.round(A.prevAlpha * 100); A.prevAlpha = 0; }
  }
};
$('#skinA').oninput = (e) => A.layers.skinAlpha = e.target.value / 100;
// dynamic icon
function makeIcon() {
  const c = document.createElement('canvas'); c.width = c.height = 180; const x = c.getContext('2d');
  const g = x.createLinearGradient(0, 0, 180, 180); g.addColorStop(0, '#12202a'); g.addColorStop(1, '#0a0d14'); x.fillStyle = g; x.fillRect(0, 0, 180, 180);
  const h = new Date().getHours(), hue = 160 + (h / 24) * 60; x.strokeStyle = `hsl(${hue},80%,62%)`; x.lineWidth = 9; x.lineCap = 'round'; x.shadowColor = x.strokeStyle; x.shadowBlur = 14;
  x.beginPath(); x.moveTo(36, 138); x.bezierCurveTo(60, 40, 120, 40, 144, 138); x.stroke();
  x.lineWidth = 5; x.beginPath(); x.moveTo(36, 138); x.lineTo(144, 138); x.stroke(); x.beginPath(); x.arc(90, 70, 9, 0, 7); x.fillStyle = x.strokeStyle; x.fill();
  $('#touchIcon').href = c.toDataURL('image/png');
}
try { makeIcon(); } catch (e) { }
// ---------------- loop ----------------
let prevT = performance.now(), fpsAcc = 0;
function frame(now) {
  const dt = Math.min(.05, (now - prevT) / 1000); prevT = now; fpsAcc += dt;
  if (A.playing) {
    A.t += dt; clock += dt;
    if (A.t >= stepDur(A.idx)) { if (A.idx < STEPS.length - 1 && A.auto) go(A.idx + 1); else if (A.idx >= STEPS.length - 1) { setPlay(false); $('#isTxt').textContent = 'پایان'; } else A.t = stepDur(A.idx) - .01; }
  }
  const d = STEPS[A.idx], P = { ...currentPose(now) }; let S = calm(solve(P), A.idx, A.t / TRANS); lastSolve = S;
  if (d.st.id === 'wristPrep') {   // slow wrist circles with a soft curl and release of the fingers
    const tt = now / 1000, amp = clamp(A.t - TRANS + 1, 0, 1), dirn = Math.floor(tt / 9) % 2 ? -1 : 1, k = .5 - .5 * Math.cos(tt * 1.3);
    const move = (h, sg) => ({ ...h, wr: h.wr + 38 * amp * Math.sin(tt * 1.7), dev: 18 * amp * sg * dirn * Math.cos(tt * 1.7), sh: h.sh.map((v, i) => v + (SHAPES.seed[i] - v) * k * amp) });
    P.H = { R: move(P.H.R, 1), L: move(P.H.L, -1) }; S = solve(P); lastSolve = S;
  }
  const br = breathAt(d, A.playing ? Math.max(0, A.t - TRANS) : now / 1000);
  // mus/band interpolate through P already (blend handles mus + band); during hold use step data
  const mus = P.mus, band = P.band.slice();
  const cyc = (now / 1000) % 4, env = (x) => x > 0 && x < 1.7 ? Math.sin(Math.PI * x / 1.7) : 0;
  const CH = { foot: 0, calf: 1, tib: 1, ham: 2, gmax: 3, gmed: 3, erector: 4, es: 4 };
  fig.dd = DIGDRAG.includes(d.st.id) ? { dig: env(cyc), drag: env(cyc - 2), w(id) { const i = CH[id]; return i === undefined ? 0 : i < 2 ? env(cyc - (1 - i) * .15) : env(cyc - 2 - (i - 2) * .16); } } : null;
  fig.focus = A.focus;
  if (fig.dd) { const f = Q.rot(P.pq, [0, 0, 1]), z = fig.dd.dig - fig.dd.drag; P.pel = [P.pel[0] + f[0] * z * .022, P.pel[1] - z * .016, P.pel[2] + f[2] * z * .022, ...P.pel.slice(3)]; S = solve(P); lastSolve = S; }
  const ex = br.ph === 'بازدم', str = (i) => .55 + .45 * Math.min(1, band[i]);
  fig.bandNow = [(ex || br.hold ? 1 : .4) * str(0), (ex ? 1 : .12) * str(1), (br.hold && !ex ? 1 : .12) * str(2)];
  if (Math.floor(now / 200) !== frame.h) { frame.h = Math.floor(now / 200);
    const top = MUSCLE_IDS.map((id) => { let v = Math.max(...mus[id]); if (fig.dd) v = Math.min(1, v * .7 + .55 * fig.dd.w(id)); return [id, v]; }).sort((a, b) => b[1] - a[1]).slice(0, 4);
    hud.innerHTML = (fig.dd ? `<b>${cyc < 2 ? 'دیگ: پنجه پایین و جلو' : 'درگ: کشش به عقب و بالا'}</b>` : '') + top.map(([id, v]) => `<div>${MUSCLE_FA[id]} ${fa(Math.round(v * 100))}٪<i style="width:${v * 90}px;background:rgb(${actColor(v).map((x) => Math.round(x * 255))})"></i></div>`).join('') + ['گلوی باز', 'اودیانا (دنده‌ها بالا)', 'مولا (کف لگن)'].map((n, i) => `<div style="opacity:${fig.bandNow[2 - i] > .5 ? 1 : .35}">${fig.bandNow[2 - i] > .5 ? '●' : '○'} ${n}</div>`).join(''); }
  const o = fig.update(S, { layers: A.layers, breath: br.b, t: now / 1000, mus, band, P, props: d.props, hold: br.hold });
  // camera framing
  const b = boundsOf(S), ctr = V.scale(V.add(b.lo, b.hi), .5), ext = V.sub(b.hi, b.lo);
  const asp = renderer.canvas.clientWidth / Math.max(1, renderer.canvas.clientHeight);
  const need = Math.max(ext[1] + .5, (Math.max(ext[0], ext[2]) + .5) / asp) * .5 / Math.tan(cam.fov / 2) * 1.12 + .15;
  cam.tdist = need * cam.zoom; cam.dist += (cam.tdist - cam.dist) * (cam.snap ? 1 : Math.min(1, dt * 3));
  const tg = [ctr[0], Math.max(.1, ctr[1]) - cam.dist * (A.sheetOpen ? .17 : .01), ctr[2]]; cam.target = V.lerp(cam.target, tg, cam.snap ? 1 : Math.min(1, dt * 4));
  if (A.focus === 3) { cam.target = S.sj[2]; cam.dist = 1.35 * cam.zoom; } else if (A.focus) { const q = A.focus === 1 ? S.H.R : S.F.R; cam.target = V.add(A.focus === 1 ? q.wrist : q.ankle, Q.rot(A.focus === 1 ? q.qHand : q.qFoot, [0, 0, .06])); cam.dist = .62 * cam.zoom; }
  const ya = cam.yaw * Math.PI / 180, pa = cam.pit * Math.PI / 180;
  const eye = [cam.target[0] + cam.dist * Math.sin(ya) * Math.cos(pa), cam.target[1] + cam.dist * Math.sin(pa), cam.target[2] + cam.dist * Math.cos(ya) * Math.cos(pa)];
  { const nm = V.norm, fw = nm(V.sub(cam.target, eye)), rt = nm(V.cross(fw, [0, 1, 0])), up = V.cross(rt, fw), dt3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], th = Math.tan(cam.fov / 2), cv = renderer.canvas;
    tags.forEach((el, i) => { const p = fig.bandPos && fig.bandNow[i] > .5 ? V.sub(fig.bandPos[i], eye) : null, z = p ? dt3(p, fw) : 0; el.hidden = !(z > .1); if (el.hidden) return;
      el.style.left = ((dt3(p, rt) / (z * th * cv.clientWidth / cv.clientHeight) + 1) / 2 * cv.clientWidth + 34) + 'px'; el.style.top = ((1 - dt3(p, up) / (z * th)) / 2 * cv.clientHeight - 8) + 'px'; }); }
  if (A.close) {
    const asp = renderer.canvas.clientWidth / Math.max(1, renderer.canvas.clientHeight), d = (.47 / asp) * .5 / Math.tan(cam.fov / 2) * cam.zoom;
    const tg = [.025, 1 - d * (A.sheetOpen ? .17 : 0), 0];
    tags.forEach((el) => el.hidden = true);
    renderer.render({ eye: [tg[0], tg[1], d], target: tg, fov: cam.fov }, closeItems(fig, A.close, cam.yaw, cam.pit), (o.sprites.clear(), o.sprites), { shadows: false, lightDir: [-.45, -.5, -.75], mus: o.mus });
  } else renderer.render({ eye, target: cam.target, fov: cam.fov }, o.items, o.sprites, { shadows: true, lightDir: [-.45, -.85, -.55], shadowAlpha: .3, mus: o.mus });
  // breath ring
  const rp = $('#rp'); rp.style.strokeDashoffset = 276.46 * (1 - br.b); $('#rPhase').textContent = br.ph; $('#rCount').textContent = fa(Math.ceil(br.left));
  const bc = br.hold ? '#b9a6ff' : br.ph === 'بازدم' ? '#7aa8ff' : '#4fe3c1'; rp.style.stroke = bc; $('#isDot').style.background = bc;
  if (A.playing && br.ph !== lastPhase) { lastPhase = br.ph; chime(br.ph === 'بازدم' ? 330 : br.hold ? 495 : 440, 1.6, .03); }
  const rem = Math.max(0, stepDur(A.idx) - A.t); $('#timeLeft').textContent = fa(Math.ceil(rem)) + ' ثانیه';
  const total = STEPS.reduce((a, _, i) => a + stepDur(i), 0), done = STEPS.slice(0, A.idx).reduce((a, _, i) => a + stepDur(i), 0) + A.t; $('#barFill').style.width = (100 * done / total) + '%';
  $('#isTime').textContent = Math.floor(done / 60) + ':' + String(Math.floor(done % 60)).padStart(2, '0');
  if (Math.floor(now / 500) !== frame.k) { frame.k = Math.floor(now / 500); if (A.sheetOpen && (A.tab === 'limbs' || A.tab === 'back' || A.tab === 'mus')) panel(false); }
  requestAnimationFrame(frame);
}
// first draw: panel needs a solve
lastSolve = solve(STEPS[0].pose); ui(); A.t = 1.5;
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => { });
requestAnimationFrame(frame);
window.__app = { go, setPlay, A, STEPS, cam };
