/// The page for reviewing readings: words whose training reading (KanjiConverter) the acoustic model keeps hearing as
/// other kana (reading_check.py), with example segments to play, each decided as the reading to train with.
enum ReadingUIPage {
    static let html = #"""
<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>読みの見直し</title>
<style>
:root { --bg: #f7f7f5; --card: #ffffff; --text: #1d1d1b; --muted: #6b6b66; --line: #e2e2dc; --hit: #fff0b8;
        --keep: #2f7d4f; --fix: #1f5fae; --flag: #c25e00; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #1b1b1a; --card: #262624; --text: #ecece8; --muted: #a3a39c; --line: #3a3a37; --hit: #5a4a14; --flag: #ffa24d; }
}
body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.6 -apple-system, "Hiragino Sans", sans-serif; }
header { position: sticky; top: 0; background: var(--bg); border-bottom: 1px solid var(--line); padding: 10px 16px; z-index: 1; }
header h1 { font-size: 17px; margin: 0 0 6px; }
header a { color: var(--fix); }
.bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; color: var(--muted); font-size: 13px; }
main { max-width: 980px; margin: 0 auto; padding: 12px 16px 80px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; margin: 10px 0; }
.card.current { outline: 2px solid var(--fix); }
.card h3 { font-size: 18px; margin: 0; display: flex; gap: 12px; align-items: baseline; flex-wrap: wrap; }
.card h3 small { color: var(--muted); font-weight: normal; font-size: 13px; }
.meta { color: var(--muted); font-size: 12px; }
.ex { display: grid; grid-template-columns: 220px 1fr; gap: 8px; align-items: center; margin: 6px 0; font-size: 14px; }
.ex audio { width: 220px; height: 30px; }
.ex small { color: var(--muted); }
mark { background: var(--hit); color: inherit; }
.got { color: var(--flag); font-weight: 600; }
.actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; align-items: center; }
button { font: inherit; padding: 3px 10px; border-radius: 6px; border: 1px solid var(--line); background: var(--card); color: var(--text); cursor: pointer; }
button.on.keep { background: var(--keep); color: #fff; } button.on.fix { background: var(--fix); color: #fff; } button.on.ctx { background: var(--muted); color: #fff; }
input[type=text] { font: inherit; box-sizing: border-box; background: var(--bg); color: var(--text); border: 1px solid var(--line); border-radius: 6px; padding: 3px 6px; }
.saved { color: var(--muted); font-size: 12px; }
select { font: inherit; }
</style>
</head>
<body>
<header>
  <h1>読みの見直し <small style="font-weight:normal;font-size:13px"><a href="/">区間ごと</a>・<a href="/phrases">語ごと</a></small></h1>
  <div class="bar">
    <label>表示 <select id="filter">
      <option value="todo">未判定</option><option value="all">すべて</option>
      <option value="heard">聞こえた読みに直す</option><option value="custom">入力した読み</option>
      <option value="keep">今の読みのまま</option><option value="context">文脈で変わる</option>
    </select></label>
    <span id="count"></span>
    <button onclick="goPage(-1)">前の 100 件</button><span id="pageNo"></span><button onclick="goPage(1)">次の 100 件</button>
    <span>学習のかな (教師データ) の読みを直す。キー: j / k 移動・n / b 次 / 前の 100 件・1 聞こえた読みに直す・2 今の読みのまま・3 文脈で変わる・0 取り消し</span>
    <span id="file"></span>
  </div>
</header>
<main id="list"></main>
<script>
let items = [];
let current = 0;
let touched = new Set();
const PAGE = 100;
let page = 0;
const esc = s => String(s || '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const mark = (text, w) => esc(text).split(esc(w)).join('<mark>' + esc(w) + '</mark>');

function visible() {
  const f = document.getElementById('filter').value;
  if (f === 'all') { return items; }
  if (f === 'todo') { return items.filter(x => !x.rule || touched.has(x.id)); }
  return items.filter(x => x.rule && x.rule.decision === f);
}
function pageItems() { return visible().slice(page * PAGE, (page + 1) * PAGE); }
function pages() { return Math.max(1, Math.ceil(visible().length / PAGE)); }
function goPage(d) { page = Math.min(pages() - 1, Math.max(0, page + d)); current = 0; render(); window.scrollTo(0, 0); }

function updateCount() {
  const done = items.filter(x => x.rule).length;
  document.getElementById('count').textContent = `判定済み ${done} / ${items.length}・表示 ${visible().length}`;
  document.getElementById('pageNo').textContent = `${page + 1} / ${pages()} ページ`;
}

function render() {
  if (pages() <= page) { page = pages() - 1; }
  const list = pageItems();
  updateCount();
  if (list.length <= current) { current = Math.max(0, list.length - 1); }
  const nav = `<div class="actions" style="justify-content:center"><button onclick="goPage(-1)">前の 100 件</button>
    <span>${page + 1} / ${pages()} ページ</span><button onclick="goPage(1)">次の 100 件</button></div>`;
  document.getElementById('list').innerHTML = list.map((x, k) => card(x, k)).join('') + nav;
}

function redrawCard(k) {
  const old = document.getElementById('card' + k);
  if (!old) { render(); return; }
  const holder = document.createElement('div');
  holder.innerHTML = card(pageItems()[k], k);
  const fresh = holder.firstElementChild;
  const oldAudios = old.querySelectorAll('audio');
  const newAudios = fresh.querySelectorAll('audio');
  oldAudios.forEach((a, i) => { if (newAudios[i]) { newAudios[i].replaceWith(a); } });
  old.replaceWith(fresh);
  updateCount();
}

function card(x, k) {
  const r = x.rule || {};
  const on = d => { if (r.decision === d) { return ' on'; } return ''; };
  const others = (x.others || []).map(o => `${esc(o[0] || '(なし)')} ${o[1]}`).join('・');
  const ex = x.examples.map(e => `<div class="ex"><audio controls preload="none" src="/audio?path=${encodeURIComponent(e.path)}"></audio>
    <span>${mark(e.text, x.word)}<br><small>聞こえたかな: ${esc(e.heard)}・この語の所: <span class="got">${esc(e.got || '(なし)')}</span></small></span></div>`).join('');
  let cur = '';
  if (k === current) { cur = ' current'; }
  return `<div class="card${cur}" id="card${k}" onclick="setCurrent(${k})">
    <h3>${esc(x.word)} <small>今の読み <b>${esc(x.reading)}</b>・${x.count} 回・読みどおり ${Math.round(x.asRead * 100)}%・
      聞こえたかな <b class="got">${esc(x.heard)}</b> ${Math.round(x.heardShare * 100)}%</small></h3>
    <div class="meta">ほかに聞こえたかな: ${others}</div>
    ${ex}
    <div class="actions"><button class="fix${on('heard')}" onclick="decide(${k}, 'heard')">「${esc(x.heard)}」に直す</button>
      <button class="keep${on('keep')}" onclick="decide(${k}, 'keep')">今の読み (${esc(x.reading)}) のまま</button>
      <button class="ctx${on('context')}" onclick="decide(${k}, 'context')">文脈で変わる (直さない)</button>
      <button onclick="decide(${k}, '')">取り消し</button></div>
    <div class="actions"><input type="text" id="to${k}" placeholder="ほかの読み (ひらがな)" value="${esc(r.decision === 'custom' ? r.to : '')}" style="flex:1;min-width:180px">
      <button class="fix${on('custom')}" onclick="decide(${k}, 'custom')">この読みにする</button></div>
    <div class="actions"><input type="text" id="note${k}" placeholder="メモ" value="${esc(r.note || '')}" onchange="renote(${k})" style="flex:1;min-width:180px">
      <span class="saved" id="saved${k}"></span></div>
  </div>`;
}

function setCurrent(k) {
  const prev = document.getElementById('card' + current);
  if (prev) { prev.classList.remove('current'); }
  current = k;
  const now = document.getElementById('card' + current);
  if (now) { now.classList.add('current'); }
}

async function decide(k, d) {
  const x = pageItems()[k];
  let to = '';
  if (d === 'heard') { to = x.heard; }
  if (d === 'custom') { to = document.getElementById('to' + k).value.trim(); if (!to) { return; } }
  const note = document.getElementById('note' + k).value;
  const res = await fetch('/api/reading-rule', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                               body: JSON.stringify({id: x.id, decision: d, to: to, note: note})});
  if (!res.ok) { alert('保存できませんでした: ' + await res.text()); return; }
  touched.add(x.id);
  x.rule = d ? {decision: d, to: to, note: note} : undefined;
  redrawCard(k);
  setCurrent(k);
  const s = document.getElementById('saved' + k);
  if (s) { s.textContent = '保存しました'; }
}
function renote(k) { const x = pageItems()[k]; if (x.rule) { decide(k, x.rule.decision); } }

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') { return; }
  const n = pageItems().length;
  const go = k => { setCurrent(k); const el = document.getElementById('card' + current); if (el) { el.scrollIntoView({block: 'center'}); } };
  if (e.key === 'j') { go(Math.min(n - 1, current + 1)); }
  if (e.key === 'k') { go(Math.max(0, current - 1)); }
  if (e.key === 'n') { goPage(1); }
  if (e.key === 'b') { goPage(-1); }
  if (e.key === '1') { decide(current, 'heard'); }
  if (e.key === '2') { decide(current, 'keep'); }
  if (e.key === '3') { decide(current, 'context'); }
  if (e.key === '0') { decide(current, ''); }
});
document.getElementById('filter').addEventListener('change', () => { current = 0; page = 0; touched = new Set(); render(); });

fetch('/api/readings').then(r => r.json()).then(d => {
  items = d.items;
  document.getElementById('file').textContent = '規則: ' + d.rulesPath;
  render();
  if (items.length === 0) {
    document.getElementById('list').innerHTML = '<div class="card">候補がまだありません (' + esc(d.readingsPath) + ')。</div>';
  }
});
</script>
</body>
</html>
"""#
}
