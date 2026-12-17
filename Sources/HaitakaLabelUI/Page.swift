/// The single page of the label review UI (HTML, CSS and script inline).
enum LabelUIPage {
    static let html = #"""
<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ラベルの正誤表</title>
<style>
:root { --bg: #f7f7f5; --card: #ffffff; --text: #1d1d1b; --muted: #6b6b66; --line: #e2e2dc; --del: #ffd9d6; --ins: #d6f0dc;
        --keep: #2f7d4f; --fix: #1f5fae; --drop: #b03a2e; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #1b1b1a; --card: #262624; --text: #ecece8; --muted: #a3a39c; --line: #3a3a37; --del: #5a2a27; --ins: #234a2e; }
}
body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.6 -apple-system, "Hiragino Sans", sans-serif; }
header { position: sticky; top: 0; background: var(--bg); border-bottom: 1px solid var(--line); padding: 10px 16px; z-index: 1; }
header h1 { font-size: 17px; margin: 0 0 6px; }
.bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; color: var(--muted); font-size: 13px; }
main { max-width: 980px; margin: 0 auto; padding: 12px 16px 80px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; margin: 10px 0; }
.card.current { outline: 2px solid var(--fix); }
.meta { color: var(--muted); font-size: 12px; display: flex; flex-wrap: wrap; gap: 10px; }
.row { display: grid; grid-template-columns: 92px 1fr; gap: 8px; margin: 4px 0; }
.row b { color: var(--muted); font-weight: 600; font-size: 13px; }
.del { background: var(--del); } .ins { background: var(--ins); }
.actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; align-items: center; }
button { font: inherit; padding: 3px 10px; border-radius: 6px; border: 1px solid var(--line); background: var(--card); color: var(--text); cursor: pointer; }
button.on.keep { background: var(--keep); color: #fff; } button.on.fix { background: var(--fix); color: #fff; } button.on.drop { background: var(--drop); color: #fff; }
textarea, input[type=text] { font: inherit; width: 100%; box-sizing: border-box; background: var(--bg); color: var(--text); border: 1px solid var(--line); border-radius: 6px; padding: 4px 6px; }
.saved { color: var(--muted); font-size: 12px; }
select { font: inherit; }
</style>
</head>
<body>
<header>
  <h1>ラベルの正誤表 <small style="font-weight:normal;font-size:13px"><a href="/phrases" style="color:var(--fix)">語ごと</a>・<a href="/readings" style="color:var(--fix)">読み</a></small></h1>
  <div class="bar">
    <label>表示 <select id="filter">
      <option value="todo">未判定</option><option value="all">すべて</option>
      <option value="keep">ラベルのまま</option><option value="fix">直す</option><option value="drop">落とす</option>
    </select></label>
    <span id="count"></span>
    <span>キー: j / k 移動・p 再生・1 ラベルのまま・2 直す・3 落とす・0 取り消し</span>
    <span id="file"></span>
  </div>
</header>
<main id="list"></main>
<script>
let items = [];
let current = 0;
// Items decided since the filter was chosen stay in the "未判定" view, so a fix can still be edited.
let touched = new Set();
const esc = s => String(s || '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));

// Character diff against the label: characters only in `text` are marked inserted, label characters it lacks deleted.
function diff(label, text) {
  const a = Array.from(label || ''), b = Array.from(text || '');
  const n = a.length, m = b.length;
  const t = Array.from({length: n + 1}, () => new Int32Array(m + 1));
  for (let i = n - 1; 0 <= i; i--) {
    for (let j = m - 1; 0 <= j; j--) {
      if (a[i] === b[j]) { t[i][j] = t[i + 1][j + 1] + 1; continue; }
      t[i][j] = Math.max(t[i + 1][j], t[i][j + 1]);
    }
  }
  let i = 0, j = 0, out = '';
  while (i < n && j < m) {
    if (a[i] === b[j]) { out += esc(a[i]); i++; j++; continue; }
    if (t[i + 1][j] >= t[i][j + 1]) { out += '<span class="del">' + esc(a[i]) + '</span>'; i++; continue; }
    out += '<span class="ins">' + esc(b[j]) + '</span>'; j++;
  }
  while (i < n) { out += '<span class="del">' + esc(a[i]) + '</span>'; i++; }
  while (j < m) { out += '<span class="ins">' + esc(b[j]) + '</span>'; j++; }
  return out;
}

function visible() {
  const f = document.getElementById('filter').value;
  if (f === 'all') { return items; }
  if (f === 'todo') { return items.filter(x => !x.decision || touched.has(x['ファイル'])); }
  return items.filter(x => x.decision === f);
}

function updateCount() {
  const done = items.filter(x => x.decision).length;
  document.getElementById('count').textContent = `判定済み ${done} / ${items.length}・表示 ${visible().length}`;
}

function render() {
  const list = visible();
  updateCount();
  if (list.length <= current) { current = Math.max(0, list.length - 1); }
  document.getElementById('list').innerHTML = list.map((x, k) => card(x, k)).join('');
}

// Redraws one card in place, moving its audio element into the new card so playback is not interrupted.
function redrawCard(k) {
  const old = document.getElementById('card' + k);
  if (!old) { render(); return; }
  const holder = document.createElement('div');
  holder.innerHTML = card(visible()[k], k);
  const fresh = holder.firstElementChild;
  const oldAudio = document.getElementById('audio' + k);
  const newAudio = fresh.querySelector('audio');
  if (oldAudio && newAudio) { newAudio.replaceWith(oldAudio); }
  old.replaceWith(fresh);
}

function setCurrent(k) {
  const prev = document.getElementById('card' + current);
  if (prev) { prev.classList.remove('current'); }
  current = k;
  const now = document.getElementById('card' + current);
  if (now) { now.classList.add('current'); }
}

function card(x, k) {
  const label = x['ラベル'];
  const p = x['ファイル'];
  let fix = x.fixText;
  if (!fix) { fix = x['whisper']; }
  const btn = (d, name) => {
    let cls = d;
    if (x.decision === d) { cls += ' on'; }
    return `<button class="${cls}" onclick="decide(${k}, '${d}')">${name}</button>`;
  };
  let fixBox = '';
  if (x.decision === 'fix') {
    fixBox = `<div class="row"><b>直した文</b><textarea rows="2" id="fix${k}" oninput="typed(${k})">${esc(fix)}</textarea></div>`;
  }
  let cur = '';
  if (k === current) { cur = ' current'; }
  return `<div class="card${cur}" id="card${k}" onclick="setCurrent(${k})">
    <div class="meta"><span>${esc(x['区分'])}</span><span>whisper ${esc(x['whisper CER'])}</span><span>parakeet ${esc(x['parakeet CER'])}</span>
      <span>haitaka ${esc(x['haitaka CER'])}</span><span>w-p ${esc(x['w-p CER'])}</span><span>${esc(x['配信'])}</span><span>${esc(p.split('/').pop())}</span></div>
    <audio id="audio${k}" controls preload="none" src="/audio?path=${encodeURIComponent(p)}" style="width:100%;margin:6px 0"></audio>
    <div class="row"><b>ラベル</b><span>${esc(label)}</span></div>
    <div class="row"><b>whisper</b><span>${diff(label, x['whisper'])}</span></div>
    <div class="row"><b>parakeet</b><span>${diff(label, x['parakeet'])}</span></div>
    <div class="row"><b>haitaka</b><span>${esc(x['haitaka (かな)'])}</span></div>
    ${fixBox}
    <div class="actions">${btn('keep', 'ラベルのまま')}${btn('fix', '直す')}${btn('drop', '落とす')}
      <button onclick="decide(${k}, '')">取り消し</button>
      <input type="text" id="note${k}" placeholder="メモ" value="${esc(x.note)}" oninput="typed(${k})" style="flex:1;min-width:160px">
      <span class="saved" id="saved${k}"></span></div>
  </div>`;
}

// Typing in the fix or note box saves 0.6 s after the last key, without redrawing the page (the cursor stays).
const timers = {};
function typed(k) {
  const s = document.getElementById('saved' + k);
  if (s) { s.textContent = '入力中…'; }
  clearTimeout(timers[k]);
  timers[k] = setTimeout(() => saveText(k), 600);
}
async function saveText(k) {
  const x = visible()[k];
  const box = document.getElementById('fix' + k);
  const noteBox = document.getElementById('note' + k);
  let text = x.fixText || '';
  if (box) { text = box.value; }
  let note = '';
  if (noteBox) { note = noteBox.value; }
  const res = await fetch('/api/errata', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                         body: JSON.stringify({path: x['ファイル'], decision: x.decision || '', text: text, note: note})});
  const s = document.getElementById('saved' + k);
  if (!res.ok) { if (s) { s.textContent = '保存できませんでした'; } return; }
  x.fixText = text;
  x.note = note;
  if (s) { s.textContent = '保存しました'; }
}

async function decide(k, d) {
  const x = visible()[k];
  let text = '';
  if (d === 'fix') {
    const box = document.getElementById('fix' + k);
    if (box) { text = box.value; }
    if (!box) { text = x.fixText || x['whisper']; }
  }
  const noteBox = document.getElementById('note' + k);
  let note = '';
  if (noteBox) { note = noteBox.value; }
  const res = await fetch('/api/errata', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                         body: JSON.stringify({path: x['ファイル'], decision: d, text: text, note: note})});
  if (!res.ok) { alert('保存できませんでした: ' + await res.text()); return; }
  touched.add(x['ファイル']);
  x.decision = d || undefined;
  x.fixText = text;
  x.note = note;
  updateCount();
  redrawCard(k);
  setCurrent(k);
  const s = document.getElementById('saved' + k);
  if (s) { s.textContent = '保存しました'; }
}

function focusCurrent(k) {
  setCurrent(k);
  const el = document.getElementById('card' + current);
  if (el) { el.scrollIntoView({block: 'center'}); }
}

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT') { return; }
  const n = visible().length;
  if (e.key === 'j') { focusCurrent(Math.min(n - 1, current + 1)); }
  if (e.key === 'k') { focusCurrent(Math.max(0, current - 1)); }
  if (e.key === 'p') { const a = document.getElementById('audio' + current); if (a) { a.currentTime = 0; a.play(); } }
  if (e.key === '1') { decide(current, 'keep'); }
  if (e.key === '2') { decide(current, 'fix'); }
  if (e.key === '3') { decide(current, 'drop'); }
  if (e.key === '0') { decide(current, ''); }
});
document.getElementById('filter').addEventListener('change', () => { current = 0; touched = new Set(); render(); });

fetch('/api/items').then(r => r.json()).then(d => {
  items = d.items;
  document.getElementById('file').textContent = '正誤表: ' + d.errataPath;
  render();
  if (items.length === 0) {
    document.getElementById('list').innerHTML = '<div class="card">候補がまだありません (' + esc(d.candidatesPath) + ')。できたらページを読み込み直してください。</div>';
  }
});
</script>
</body>
</html>
"""#
}
