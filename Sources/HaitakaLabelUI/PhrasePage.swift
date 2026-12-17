/// The page for reviewing labels by phrase: groups of forms written for one word (phrases.py), each with example
/// segments to play, and a rule to rewrite the rare forms as the chosen one (HTML, CSS and script inline).
enum PhraseUIPage {
    static let html = #"""
<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>語ごとの見直し</title>
<style>
:root { --bg: #f7f7f5; --card: #ffffff; --text: #1d1d1b; --muted: #6b6b66; --line: #e2e2dc; --hit: #fff0b8;
        --keep: #2f7d4f; --fix: #1f5fae; --flag: #c25e00; --flag-bg: #fff1e3; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #1b1b1a; --card: #262624; --text: #ecece8; --muted: #a3a39c; --line: #3a3a37; --hit: #5a4a14;
          --flag: #ffa24d; --flag-bg: #3d2612; }
}
body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.6 -apple-system, "Hiragino Sans", sans-serif; }
header { position: sticky; top: 0; background: var(--bg); border-bottom: 1px solid var(--line); padding: 10px 16px; z-index: 1; }
header h1 { font-size: 17px; margin: 0 0 6px; }
header a { color: var(--fix); }
.bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; color: var(--muted); font-size: 13px; }
main { max-width: 980px; margin: 0 auto; padding: 12px 16px 80px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; margin: 10px 0; }
.card.current { outline: 2px solid var(--fix); }
.meta { color: var(--muted); font-size: 12px; display: flex; flex-wrap: wrap; gap: 10px; }
.variant { border-top: 1px solid var(--line); padding: 8px 0 4px; }
.variant h3 { font-size: 15px; margin: 0; display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; }
.variant h3 small { color: var(--muted); font-weight: normal; font-size: 12px; }
.ex { display: grid; grid-template-columns: 220px 1fr; gap: 8px; align-items: center; margin: 4px 0; font-size: 14px; }
.ex audio { width: 220px; height: 30px; }
mark { background: var(--hit); color: inherit; }
.actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; align-items: center; }
button { font: inherit; padding: 3px 10px; border-radius: 6px; border: 1px solid var(--line); background: var(--card); color: var(--text); cursor: pointer; }
button.on.keep { background: var(--keep); color: #fff; } button.on.fix { background: var(--fix); color: #fff; }
button.flag { border: 1.5px solid var(--flag); color: var(--flag); background: var(--flag-bg); font-weight: 600; font-size: 13px; padding: 2px 10px; margin-left: 6px; }
button.flag.done { background: var(--flag); color: #fff; }
button.keepone { font-size: 12px; padding: 1px 8px; border-color: var(--keep); color: var(--keep); }
button.keepone.on { background: var(--keep); color: #fff; }
input[type=text] { font: inherit; box-sizing: border-box; background: var(--bg); color: var(--text); border: 1px solid var(--line); border-radius: 6px; padding: 3px 6px; }
.saved { color: var(--muted); font-size: 12px; }
select { font: inherit; }
</style>
</head>
<body>
<header>
  <h1>語ごとの見直し <small style="font-weight:normal;font-size:13px"><a href="/">区間ごと</a>・<a href="/phrases">語ごと</a>・<a href="/phrases?src=ateji">当て字</a>・<a href="/readings">読み</a></small></h1>
  <div class="bar">
    <label>表示 <select id="filter">
      <option value="todo">未判定</option><option value="all">すべて</option>
      <option value="fix">置き換える</option><option value="keep">どれも正しい</option>
    </select></label>
    <span id="count"></span>
    <button onclick="goPage(-1)">前の 100 件</button><span id="pageNo"></span><button onclick="goPage(1)">次の 100 件</button>
    <span>似ているだけの別の語 (農園送り の 農園送 など) は「この書き方は置き換えない」を押してから選ぶ。キー: j / k 移動・n / b 次 / 前の 100 件・1 どれも正しい・2 / 3 … 1 つ目 / 2 つ目 … の書き方が正しい・0 取り消し。正しい書き方を選ぶと、ほかの書き方をその書き方に置き換える規則になる。語は正しいが文のほかの所が違う区間は「後で文を直す」で区間ごとの見直しに回す</span>
    <span id="file"></span>
  </div>
</header>
<main id="list"></main>
<script>
let groups = [];
let current = 0;
// Groups are shown 100 at a time: drawing all of them makes every click slow.
const PAGE = 100;
let page = 0;
function pageItems() { return visible().slice(page * PAGE, (page + 1) * PAGE); }
function pages() { return Math.max(1, Math.ceil(visible().length / PAGE)); }
function goPage(d) {
  page = Math.min(pages() - 1, Math.max(0, page + d));
  current = 0;
  render();
  window.scrollTo(0, 0);
}
let touched = new Set();
// Segments whose label is wrong elsewhere than the phrase: recorded for the segment review (flagged.tsv).
let flagged = new Set();
async function flag(ev, encoded, k, i, j) {
  ev.stopPropagation();
  const g = pageItems()[k];
  const e = g.variants[i].examples[j];
  const res = await fetch('/api/flag', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                       body: JSON.stringify({path: e.path, label: e.text, note: g.id})});
  if (!res.ok) { alert('記録できませんでした: ' + await res.text()); return; }
  flagged.add(e.path);
  redrawCard(k);
  setCurrent(k);
}
const esc = s => String(s || '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const mark = (text, w) => esc(text).split(esc(w)).join('<mark>' + esc(w) + '</mark>');

function visible() {
  const f = document.getElementById('filter').value;
  if (f === 'all') { return groups; }
  if (f === 'todo') { return groups.filter(g => !g.rule || touched.has(g.id)); }
  return groups.filter(g => g.rule && g.rule.decision === f);
}

function updateCount() {
  const done = groups.filter(g => g.rule).length;
  document.getElementById('count').textContent = `判定済み ${done} / ${groups.length}・表示 ${visible().length}`;
  document.getElementById('pageNo').textContent = `${page + 1} / ${pages()} ページ`;
}

function render() {
  if (pages() <= page) { page = pages() - 1; }
  const list = pageItems();
  updateCount();
  if (list.length <= current) { current = Math.max(0, list.length - 1); }
  const nav = `<div class="actions" style="justify-content:center"><button onclick="goPage(-1)">前の 100 件</button>
    <span>${page + 1} / ${pages()} ページ</span><button onclick="goPage(1)">次の 100 件</button></div>`;
  document.getElementById('list').innerHTML = list.map((g, k) => card(g, k)).join('') + nav;
}

// Redraws one card in place (keeping its players) instead of the whole page.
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

function card(g, k) {
  const r = g.rule || {};
  let cur = '';
  if (k === current) { cur = ' current'; }
  const variants = g.variants.map((v, i) => {
    const ex = v.examples.map((e, j) => {
      let flag = '後で文を直す';
      let flagCls = 'flag';
      if (flagged.has(e.path)) { flag = '✓ 記録済み'; flagCls += ' done'; }
      return `<div class="ex"><audio controls preload="none" src="/audio?path=${encodeURIComponent(e.path)}"></audio>
      <span>${mark(e.text, v.text)}${e.asr ? `<br><small style="color:var(--muted)">${esc(e.asrLabel || 'parakeet')}: ${esc(e.asr)}</small>` : ''} <button class="${flagCls}" onclick="flag(event, '${encodeURIComponent(e.path)}', ${k}, ${i}, ${j})">${flag}</button></span></div>`;
    }).join('');
    let keepCls = 'keepone';
    let keepName = 'この書き方は置き換えない';
    if (kept(g).has(v.text)) { keepCls += ' on'; keepName = '✓ 置き換えない'; }
    return `<div class="variant"><h3>${esc(v.text)} <small>${v.count} 回・${v.streams} 配信・${v.users} 配信者・読み ${esc(v.reading)}</small>
      <button class="${keepCls}" onclick="toggleKeep(event, ${k}, ${i})">${keepName}</button></h3>${ex}</div>`;
  }).join('');
  let keepCls = 'keep';
  if (r.decision === 'keep') { keepCls += ' on'; }
  let customCls = 'fix';
  if (r.decision === 'fix' && r.custom) { customCls += ' on'; }
  let scope = r.scope || 'streamers';
  const sel = v => { if (scope === v) { return ' selected'; } return ''; };
  return `<div class="card${cur}" id="card${k}" onclick="setCurrent(${k})">
    <div class="meta"><span>${esc(g.kind)}</span><span>読み ${esc(g.reading)}</span><span>${esc(g.id)}</span>${g.evidence ? `<span style="color:var(--flag)">${esc(g.evidence)}</span>` : ''}</div>
    ${variants}
    <div class="actions"><button class="${keepCls}" onclick="decide(${k}, 'keep')">どれも正しい</button>
      ${g.variants.map((v, i) => {
        let cls = 'fix';
        if (r.decision === 'fix' && r.to === v.text && !r.custom) { cls += ' on'; }
        return `<button class="${cls}" onclick="choose(${k}, ${i})">${esc(v.text)}が正しい</button>`;
      }).join('')}
      <button onclick="decide(${k}, '')">取り消し</button>
      <label style="margin-left:auto">範囲 <select id="scope${k}" onchange="rescope(${k})"><option value="streamers"${sel('streamers')}>その書き方が出る配信者だけ</option>
        <option value="all"${sel('all')}>すべての配信</option></select></label></div>
    <div class="actions"><input type="text" id="to${k}" placeholder="ほかの書き方 (どれも違うとき)" value="${esc(r.custom || '')}" style="flex:1;min-width:180px">
      <button class="${customCls}" onclick="chooseText(${k})">この書き方にする</button></div>
    <div class="actions"><input type="text" id="note${k}" placeholder="メモ" value="${esc(r.note || '')}" onchange="rescope(${k})" style="flex:1;min-width:180px">
      <span class="saved" id="saved${k}"></span></div>
  </div>`;
}

// Forms marked to stay as they are (a different word that only looks alike, such as 農園送 in 農園送り): left out of
// the rewrite whichever form is chosen.
const keptByGroup = {};
function kept(g) {
  if (!keptByGroup[g.id]) { keptByGroup[g.id] = new Set((g.rule && g.rule.keep) || []); }
  return keptByGroup[g.id];
}
function toggleKeep(ev, k, i) {
  ev.stopPropagation();
  const g = pageItems()[k];
  const set = kept(g);
  const t = g.variants[i].text;
  if (set.has(t)) { set.delete(t); } else { set.add(t); }
  if (g.rule && g.rule.decision) { rescope(k); return; }
  redrawCard(k);
}

function setCurrent(k) {
  const prev = document.getElementById('card' + current);
  if (prev) { prev.classList.remove('current'); }
  current = k;
  const now = document.getElementById('card' + current);
  if (now) { now.classList.add('current'); }
}

async function save(k, rule) {
  const g = pageItems()[k];
  const res = await fetch('/api/phrase-rule', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                              body: JSON.stringify(Object.assign({id: g.id}, rule))});
  if (!res.ok) { alert('保存できませんでした: ' + await res.text()); return; }
  touched.add(g.id);
  g.rule = rule.decision ? rule : undefined;
  redrawCard(k);
  setCurrent(k);
  const s = document.getElementById('saved' + k);
  if (s) { s.textContent = '保存しました'; }
}

function ruleFor(k, decision, to, custom) {
  const g = pageItems()[k];
  const scope = document.getElementById('scope' + k).value;
  const note = document.getElementById('note' + k).value;
  const keep = Array.from(kept(g));
  const from = g.variants.map(v => v.text).filter(t => t !== to && !keep.includes(t));
  let users = [];
  for (const v of g.variants) { if (from.includes(v.text)) { users = users.concat(v.userIds); } }
  return {decision: decision, to: to, from: from, scope: scope, users: Array.from(new Set(users)), note: note, custom: custom, keep: keep};
}
function choose(k, i) { const g = pageItems()[k]; save(k, ruleFor(k, 'fix', g.variants[i].text, '')); }
function chooseText(k) {
  const t = document.getElementById('to' + k).value.trim();
  if (!t) { return; }
  save(k, ruleFor(k, 'fix', t, t));
}
function decide(k, d) {
  if (d === 'keep') { save(k, ruleFor(k, 'keep', '', '')); return; }
  save(k, {decision: ''});
}
function rescope(k) {
  const g = pageItems()[k];
  if (g.rule && g.rule.decision === 'fix') { save(k, ruleFor(k, 'fix', g.rule.to, g.rule.custom || '')); }
  if (g.rule && g.rule.decision === 'keep') { save(k, ruleFor(k, 'keep', '', '')); }
}

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') { return; }
  const n = pageItems().length;
  const go = k => { setCurrent(k); const el = document.getElementById('card' + current); if (el) { el.scrollIntoView({block: 'center'}); } };
  if (e.key === 'j') { go(Math.min(n - 1, current + 1)); }
  if (e.key === 'k') { go(Math.max(0, current - 1)); }
  if (e.key === '1') { decide(current, 'keep'); }
  const pick = Number(e.key) - 2;
  if (0 <= pick && pick < 8) { const g = pageItems()[current]; if (g && pick < g.variants.length) { choose(current, pick); } }
  if (e.key === '0') { decide(current, ''); }
  if (e.key === 'n') { goPage(1); }
  if (e.key === 'b') { goPage(-1); }
});
document.getElementById('filter').addEventListener('change', () => { current = 0; page = 0; touched = new Set(); render(); });

if (location.search.includes('src=ateji')) { document.querySelector('h1').firstChild.textContent = '当て字の見直し '; document.title = '当て字の見直し'; }
fetch('/api/phrases' + location.search).then(r => r.json()).then(d => {
  groups = d.groups;
  flagged = new Set(d.flagged || []);
  document.getElementById('file').textContent = '規則: ' + d.rulesPath;
  render();
  if (groups.length === 0) {
    document.getElementById('list').innerHTML = '<div class="card">候補がまだありません (' + esc(d.phrasesPath) + ')。</div>';
  }
});
</script>
</body>
</html>
"""#
}
