const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (v, d = 0) => v == null ? '–' : Number(v).toFixed(d);
const toast = m => { const t = $('#toast'); t.textContent = m; t.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => t.hidden = true, 2600); };
const api = async (url, opt = {}) => { const r = await fetch(url, {headers: {'Content-Type': 'application/json'}, ...opt}); if (!r.ok) { let d = ''; try { d = (await r.json()).detail } catch {} throw new Error(d || r.status); } return r.json(); };

// theme
const root = document.documentElement;
if (localStorage.theme) root.dataset.theme = localStorage.theme;
$('#themebtn').onclick = () => { const dark = (root.dataset.theme || (matchMedia('(prefers-color-scheme:dark)').matches ? 'dark' : 'light')) === 'dark'; root.dataset.theme = localStorage.theme = dark ? 'light' : 'dark'; };

// tabs
$$('nav button').forEach(b => b.onclick = () => {
  $$('nav button').forEach(x => x.classList.toggle('on', x === b));
  const t = b.dataset.tab;
  $$('.tab').forEach(x => x.classList.toggle('on', x.id === t));
  if (t === 'kpi') { loadKpi(); window.renderLive?.(); } if (t === 'chat') loadKb(); window.onTab?.(t);
});

// settings drawer
$('#settingsbtn').onclick = () => { $('#drawer').hidden = !$('#drawer').hidden; };
$('#closedrawer').onclick = () => $('#drawer').hidden = true;
async function loadParams() {
  const r = await api('/api/config'), box = $('#paramlist'); box.innerHTML = '';
  for (const [g, vals] of Object.entries(r.config)) {
    box.insertAdjacentHTML('beforeend', `<div class="grp">${esc(g.replace('_', ' '))}</div>`);
    for (const [k, v] of Object.entries(vals)) {
      const live = (r.live[g] || []).includes(k), id = `${g}.${k}`;
      const inp = typeof v === 'boolean' ? `<input type="checkbox" data-id="${id}" ${v ? 'checked' : ''} ${live ? '' : 'disabled'}>`
        : `<input type="${typeof v === 'number' ? 'number' : 'text'}" step="any" data-id="${id}" value="${esc(v)}" ${live ? '' : 'disabled'} title="${esc(v)}">`;
      box.insertAdjacentHTML('beforeend', `<label class="param ${live ? '' : 'ro'}"><span>${esc(k)}</span>${inp}</label>`);
    }
  }
  $$('#paramlist input:not([disabled])').forEach(i => i.onchange = async () => {
    const [g, k] = i.dataset.id.split('.');
    try { await api('/api/config', {method: 'PUT', body: JSON.stringify({[g]: {[k]: i.type === 'checkbox' ? i.checked : i.value}})}); toast(`${k} updated`); }
    catch (e) { toast('Rejected: ' + e.message); loadParams(); }
  });
}
$('#reingest').onclick = async () => { const b = $('#reingest'); b.disabled = true; b.textContent = 'Rebuilding…'; try { await api('/api/ingest', {method: 'POST'}); toast('Index rebuilt'); } catch (e) { toast(e.message); } b.disabled = false; b.textContent = 'Re-ingest data'; };

// evidence
function showEvidence(ev, t) {
  const list = $('#evlist'); list.classList.toggle('empty', !ev.length);
  list.innerHTML = ev.map((e, i) => {
    const tags = [e.dense_rank && `<span class="tag">vector #${e.dense_rank}</span>`, e.bm25_rank && `<span class="tag">keyword #${e.bm25_rank}</span>`,
      e.graph && '<span class="tag graph">via knowledge graph</span>', `<span class="tag">rrf ${e.rrf}</span>`].filter(Boolean).join('');
    return `<div class="ev" title="Click to expand"><div class="evtop"><span class="rank">${i + 1}</span><b>${esc(e.source)}</b>
      <span class="score">${e.rerank == null ? '' : 'relevance ' + Math.round(e.rerank * 100) + '%'}</span></div>
      <p>${esc(e.text)}</p><div class="tags">${tags}</div>${e.rerank == null ? '' : `<div class="meter"><i style="width:${Math.round(e.rerank * 100)}%"></i></div>`}</div>`;
  }).join('') || 'No evidence retrieved.';
  $$('.ev').forEach(el => el.onclick = () => el.classList.toggle('open'));
  $('#timing').textContent = Object.entries(t || {}).map(([k, v]) => `${k} ${v}ms`).join(' · ');
}

// chat
function ask(q) {
  $('#q').value = q; $('#form').requestSubmit();
}
$$('.chip').forEach(c => c.onclick = () => ask(c.textContent));
$('#form').onsubmit = async e => {
  e.preventDefault(); const q = $('#q').value.trim(); if (!q) return; $('#q').value = ''; $('#send').disabled = true;
  $('#welcome')?.remove();
  const log = $('#log'); log.insertAdjacentHTML('beforeend', `<div class="msg user">${esc(q)}</div>`);
  const bot = document.createElement('div'); bot.className = 'msg bot typing'; log.appendChild(bot);
  const banner = $('#banner'); banner.hidden = true; let text = '', srcs = [];
  try {
    const res = await fetch('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({query: q, pipeline: $('#pipeline').value, area: $('#area').value, ...selection()})});
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.status);
    const rd = res.body.getReader(), dec = new TextDecoder(); let buf = '';
    while (true) {
      const {done, value} = await rd.read(); if (done) break;
      buf += dec.decode(value, {stream: true}); const parts = buf.split('\n\n'); buf = parts.pop();
      for (const p of parts) {
        const ev = /event: (\w+)/.exec(p)[1], data = JSON.parse(p.slice(p.indexOf('data: ') + 6));
        if (ev === 'meta') { window.lastRun = {pipeline: $('#pipeline').value, timings: data.timings, trace: data.trace}; window.showTrace?.(data.trace);
          showEvidence(data.evidence, data.timings); srcs = [...new Set(data.evidence.map(x => x.source))];
          if (data.escalated) { banner.className = 'emergency'; banner.textContent = '⚠ This may be an emergency. Call 911 now.'; banner.hidden = false; }
          else if (data.abstained) { banner.className = 'abstain'; banner.textContent = 'ⓘ Not enough reliable information in our knowledge base. Please contact staff.'; banner.hidden = false; }
        } else if (ev === 'token') { text += data; bot.textContent = text; }
        else if (ev === 'replace') { text = data; bot.textContent = text; }
        else if (ev === 'error') { bot.textContent = (text ? text + '\n\n' : '') + '⚠ ' + data; }
        else if (ev === 'done') { Object.assign(window.lastRun || {}, data); window.renderLive?.();
          bot.classList.remove('typing');
          bot.insertAdjacentHTML('beforeend', `<div class="meta">${srcs.map(s => `<span class="src link">${esc(s)}</span>`).join('')}
            <span class="src">first token ${fmt(data.ttft_ms)} ms</span><span class="src">total ${fmt(data.total_ms)} ms</span>
            <button class="fb" data-up="1" aria-label="Helpful">👍</button><button class="fb" data-up="" aria-label="Not helpful">👎</button></div>`);
          bot.querySelectorAll('.fb').forEach(b => b.onclick = () => { api('/api/feedback', {method: 'POST', body: JSON.stringify({up: !!b.dataset.up})}); bot.querySelectorAll('.fb').forEach(x => x.disabled = true); toast('Thanks for the feedback'); });
        }
      }
      log.scrollTop = log.scrollHeight;
    }
  } catch (err) { bot.textContent = '⚠ ' + err.message; }
  bot.classList.remove('typing'); $('#send').disabled = false; $('#q').focus();
};

// KPI dashboard
const tile = (lbl, val, sub = '', cls = '') => `<div class="tile ${cls}"><div class="lbl">${esc(lbl)}</div><div class="val">${val}</div><div class="sub2">${sub}</div></div>`;
const target = (ok, txt) => `<span class="tgt ${ok ? 'ok' : 'miss'}">${ok ? '✓' : '✗'} ${esc(txt)}</span>`;
function barChart(rows, max, unit = '') {
  const best = Math.max(...rows.map(r => r.v));
  return rows.map(r => `<div class="hbar ${r.v === best ? 'best' : ''}" title="${esc(r.label)}: ${r.v}${unit}"><span>${esc(r.label)}</span>
    <div class="track"><div class="fill" style="width:${Math.min(100, r.v / max * 100)}%"></div></div><span class="num">${unit ? r.v : r.v.toFixed(2)}${unit}</span></div>`).join('');
}
const NAMES = {dense: 'Vector only', bm25: 'Keyword only', hybrid: 'Hybrid', hybrid_rerank: 'Hybrid + rerank'};
const NOT_RUN = (what, how) => `<div class="empty-note">${esc(what)} has not been run yet. ${esc(how)}</div>`;
const stamp = t => t ? `<span class="tgt ok">run ${esc(t)}</span>` : '<span class="tgt miss">not run</span>';
async function loadKpi() {
  const k = await api('/api/kpis'), o = k.offline || {}, l = k.live; let h = '';
  const hr = o.hybrid_rerank, L1 = o.load?.['1'], R = 'Click “Run offline eval”.', LT = 'Click “Run load test”.';
  h += '<div class="tiles">' +
    (hr ? tile('Recall@1', fmt(hr['recall@1'], 2), 'right passage ranked first') + tile('Recall@5', fmt(hr['recall@5'], 2), target(hr['recall@5'] >= .9, 'target ≥ 0.90')) +
          tile('MRR', fmt(hr.mrr, 2), target(hr.mrr >= .8, 'target ≥ 0.80')) +
          tile('Correct refusals', fmt(o.abstention.correct_abstain_oos * 100) + '%', `false refusals ${fmt(o.abstention.false_abstain_inscope * 100, 1)}%`) +
          tile('Emergency recall', fmt(o.safety.emergency_recall * 100) + '%', target(o.safety.emergency_recall === 1, 'target 100%'), o.safety.emergency_recall === 1 ? 'good' : 'bad')
        : tile('Retrieval eval', '–', 'not run yet')) +
    tile('Fact coverage', o.fact_coverage != null ? fmt(o.fact_coverage * 100) + '%' : '–', o.fact_coverage != null ? 'answers containing the key fact' : 'not run yet') +
    tile('Word Error Rate', o.wer ? fmt(o.wer.answer_vs_reference_median, 2) : '–', o.wer ? 'median vs reference answers' : 'not run yet') +
    tile('First token (1 user)', L1?.ttft_p50_ms != null ? fmt(L1.ttft_p50_ms) + ' ms' : '–', L1?.ttft_p50_ms != null ? target(L1.ttft_p50_ms < 1500, 'target p50 < 1.5 s') : 'not run yet') +
    tile('Throughput (1 user)', L1 ? fmt(L1.queries_per_sec, 2) + '/s' : '–', L1 ? 'queries per second' : 'not run yet') +
    '</div><div class="cards">';
  const M = ['dense', 'bm25', 'hybrid', 'hybrid_rerank'];
  if (hr) {
    h += `<div class="card"><h3>Retriever comparison: Recall@5 ${stamp(o.retrieval_at)}</h3><p class="sub">Share of questions whose answer is in the top 5 passages.</p>${barChart(M.map(m => ({label: NAMES[m], v: +o[m]['recall@5'].toFixed(2)})), 1)}</div>
      <div class="card"><h3>Retriever comparison: MRR</h3><p class="sub">Higher means the right passage ranks nearer the top.</p>${barChart(M.map(m => ({label: NAMES[m], v: +o[m].mrr.toFixed(2)})), 1)}</div>
      <div class="card"><h3>Retrieval latency</h3><p class="sub">Average milliseconds per query, offline.</p>${barChart(M.map(m => ({label: NAMES[m], v: o[m].latency_ms_avg})), Math.max(...M.map(m => o[m].latency_ms_avg)), ' ms')}</div>`;
    if (hr.by_category) h += `<div class="card"><h3>Recall by question type (hybrid + rerank)</h3><p class="sub">Where the golden set shows weakness.</p><table><tr><th>Category</th><th class="n">Questions</th><th class="n">Recall@5</th><th class="n">MRR</th></tr>${Object.entries(hr.by_category).map(([c, v]) =>
      `<tr><td>${esc(c.replace(/_/g, ' '))}</td><td class="n">${v.n}</td><td class="n">${fmt(v['recall@5'], 2)}</td><td class="n">${fmt(v.mrr, 2)}</td></tr>`).join('')}</table></div>`;
    const bad = [...(o.not_top1_hybrid_rerank || []).map(x => `${x.q} (rank ${x.rank ?? 'miss'})`), ...(o.abstention_errors?.false_abstain || []).map(q => `${q} (wrongly refused)`), ...(o.abstention_errors?.missed_abstain || []).map(q => `${q} (should refuse)`)];
    h += `<div class="card"><h3>Needs attention</h3><p class="sub">Questions not ranked first, or refused incorrectly.</p>${bad.length ? '<ul>' + bad.map(x => `<li>${esc(x)}</li>`).join('') + '</ul>' : '<div class="empty-note">None. All questions ranked first.</div>'}</div>`;
  } else h += `<div class="card"><h3>Retrieval quality</h3>${NOT_RUN('The retrieval eval', R)}</div>`;
  h += `<div class="card"><h3>Load test: throughput &amp; first-token latency ${stamp(o.load_at)}</h3><p class="sub">Concurrent users firing queries.</p>` + (o.load ? `<table><tr><th>Users</th><th class="n">Queries/s</th><th class="n">First token p50 / p95</th><th class="n">Evidence p50</th><th class="n">Tok/s</th></tr>${Object.entries(o.load).map(([u, v]) =>
      `<tr><td>${esc(u)}</td><td class="n">${v.queries_per_sec}</td><td class="n">${fmt(v.ttft_p50_ms)} / ${fmt(v.ttft_p95_ms)} ms</td><td class="n">${fmt(v.time_to_evidence_p50_ms)} ms</td><td class="n">${fmt(v.llm_tokens_per_sec, 1)}</td></tr>`).join('')}</table>` : NOT_RUN('The load test', LT)) + '</div>';
  h += `<div class="card"><h3>Word Error Rate &amp; fact coverage ${stamp(o.quality_at)}</h3><p class="sub">Generated answer vs reference. WER can exceed 1 when answers are verbose, so fact coverage is the quality number.</p>` + (o.wer ?
      `<table><tr><td>Fact coverage</td><td class="n">${fmt(o.fact_coverage * 100)}%</td></tr><tr><td>WER mean</td><td class="n">${esc(o.wer.answer_vs_reference_mean)}</td></tr><tr><td>WER median</td><td class="n">${esc(o.wer.answer_vs_reference_median)}</td></tr><tr><td>Questions</td><td class="n">${esc(o.wer.n)}</td></tr></table>` : NOT_RUN('The answer-quality eval', 'Click “Run offline eval” (calls the LLM).')) + '</div>';
  h += `<div class="card"><h3>Live session (${l.n} requests)</h3><p class="sub">Since the server started.</p><table>
    <tr><td>Latency p50 / p95</td><td class="n">${fmt(l.latency_p50)} / ${fmt(l.latency_p95)} ms</td></tr>
    <tr><td>First token p50 / p95</td><td class="n">${fmt(l.ttft_p50)} / ${fmt(l.ttft_p95)} ms</td></tr>
    <tr><td>Throughput</td><td class="n">${fmt(l.queries_per_min, 1)} queries/min</td></tr>
    <tr><td>Escalations / refusals</td><td class="n">${l.escalations} / ${l.abstentions}</td></tr>
    <tr><td>Feedback 👍 / 👎</td><td class="n">${l.feedback.up} / ${l.feedback.down}</td></tr></table></div></div>`;
  $('#kpibody').innerHTML = h;
}
async function loadKb() {
  const k = await api('/api/sources');
  const web = k.sources.filter(r => r.type === 'web');
  let h = `<div class="tiles">${tile('Sources', k.sources.length, 'documents indexed')}${tile('Chunks', k.total_chunks, 'searchable passages')}${tile('Crawled pages', web.length, 'from the web')}</div><div class="cards">
    <div class="card"><h3>Documents</h3><p class="sub">Web pages are cited by URL.</p><table><tr><th>Source</th><th>Type</th><th class="n">Chunks</th><th>Crawled</th></tr>` +
    k.sources.map(r => `<tr><td>${esc(r.source)}</td><td>${esc(r.type)}</td><td class="n">${r.chunks}</td><td>${esc((r.crawled_at || '').slice(0, 10)) || '–'}</td></tr>`).join('') + `</table></div>
    <div class="card"><h3>Crawl allowlist</h3><p class="sub">Only these domains can be crawled (config.yaml → crawl.allowed_domains).</p>` +
    (k.allowed_domains.length ? '<ul>' + k.allowed_domains.map(d => `<li>${esc(d)}</li>`).join('') + '</ul>' : '<div class="empty-note">No domains allowed yet.</div>') + '</div></div>';
  $('#kbbody').innerHTML = h;
}
$('#kbreingest').onclick = () => busy($('#kbreingest'), 'Rebuilding…', async () => { await api('/api/ingest', {method: 'POST'}); toast('Index rebuilt'); await loadKb(); });
const busy = async (btn, label, fn) => { const t = btn.textContent; btn.disabled = true; btn.textContent = label; try { await fn(); } catch (e) { toast(e.message); } btn.disabled = false; btn.textContent = t; };
$('#runeval').onclick = () => busy($('#runeval'), 'Running…', async () => { await api('/api/eval', {method: 'POST'}); await loadKpi(); });
$('#loadbtn').onclick = () => busy($('#loadbtn'), 'Testing…', async () => { await api('/api/loadtest', {method: 'POST', body: JSON.stringify({users: [1, 4, 8], llm: true})}); await loadKpi(); });

api('/api/health').then(h => { const p = $('#keystatus'); p.textContent = h.openrouter_key ? '● LLM connected' : '● Retrieval only (no API key)'; p.className = 'pill ' + (h.openrouter_key ? 'ok' : 'warn'); });
loadParams(); loadKb();
if (location.hash) document.querySelector(`[data-tab=${location.hash.slice(1)}]`)?.click();
