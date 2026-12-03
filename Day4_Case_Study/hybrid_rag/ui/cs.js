// Case-study tabs: 2 (3D KG), 3 (LangGraph workflow), 4 (hyperparameters + live KPIs), 5 (compare), plus practice-area + upload for tab 1.
const SEL = {disabled: {hybrid: new Set(), graph: new Set()}, offNodes: new Set(), offEdges: new Set()};
window.selection = () => ({disabled: [...SEL.disabled[$('#pipeline').value]], off_nodes: [...SEL.offNodes], off_edges: [...SEL.offEdges]});

// ---- Tab 1: practice area + upload
api('/api/areas').then(a => { $('#area').innerHTML = a.map(x => `<option value="${esc(x.id)}" title="${esc(x.rule)}">${esc(x.name)}</option>`).join(''); });
$('#file').onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  try {
    const r = await fetch('/api/upload?name=' + encodeURIComponent(f.name), {method: 'POST', headers: {'Content-Type': 'application/json'}, body: await f.arrayBuffer()});
    if (!r.ok) throw new Error((await r.json()).detail);
    toast('Uploaded. Rebuilding index and knowledge graph…');
    await api('/api/ingest', {method: 'POST'}); toast('Ingested ' + f.name); loadKb(); KG.loaded = false;
  } catch (err) { toast(err.message); }
  e.target.value = '';
};

// ---- Tab 2: spherical knowledge graph rendered with Canvas 2D (software 3D projection; no WebGL)
const KG = {loaded: false};
const KCOL = {Drug: '#4aa3f0', Condition: '#f0b64e', Procedure: '#5fd68a', Policy: '#c792ea', ICD10: '#ff8a80', CPT: '#ff8a80', Protocol: '#80cbc4', ReasonCode: '#ffd54f', Entity: '#9aa7b4'};
async function initKG() {
  if (KG.loaded) { KG.resize(); return; }
  const d = await api('/api/kg'); KG.loaded = true;
  const box = $('#kgcanvas'); box.innerHTML = '<canvas></canvas>'; const cv = box.firstChild, ctx = cv.getContext('2d');
  const n = d.nodes.length, P = {}; let ry = 0, rx = .3, zoom = 1, drag = null, moved = 0, hover = null, proj = [];
  d.nodes.forEach((nd, i) => {   // Fibonacci sphere, unit radius
    const y = 1 - 2 * (i + .5) / n, r = Math.sqrt(1 - y * y), th = Math.PI * (1 + Math.sqrt(5)) * i;
    P[nd.id] = [Math.cos(th) * r, y, Math.sin(th) * r];
  });
  KG.resize = () => { cv.width = box.clientWidth; cv.height = box.clientHeight; };
  const rot = ([x, y, z]) => { const c = Math.cos(ry), s = Math.sin(ry), x1 = x * c + z * s, z1 = -x * s + z * c, c2 = Math.cos(rx), s2 = Math.sin(rx); return [x1, y * c2 - z1 * s2, y * s2 + z1 * c2]; };
  const draw = () => {
    const W = cv.width, H = cv.height, R = Math.min(W, H) * .38 * zoom; ctx.clearRect(0, 0, W, H);
    const at = {}; proj = [];
    d.nodes.forEach(nd => { const [x, y, z] = rot(P[nd.id]), f = 1 / (1.8 - z * .5); at[nd.id] = {x: W / 2 + x * R * f * 1.6, y: H / 2 + y * R * f * 1.6, z, f, nd}; proj.push(at[nd.id]); });
    d.edges.forEach(e => { const a = at[e.source], b = at[e.target], dead = SEL.offEdges.has(e.id) || SEL.offNodes.has(e.source) || SEL.offNodes.has(e.target);
      ctx.strokeStyle = `rgba(120,140,160,${dead ? .05 : .15 + .25 * ((a.z + b.z) / 2 + 1) / 2})`; ctx.lineWidth = dead ? .5 : 1; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); });
    proj.sort((a, b) => a.z - b.z).forEach(p => { const off = SEL.offNodes.has(p.nd.id), r = (3 + Math.min(5, p.nd.chunks * .5)) * p.f * 1.6;
      ctx.globalAlpha = off ? .2 : .35 + .65 * (p.z + 1) / 2; ctx.fillStyle = KCOL[p.nd.kind] || '#9aa7b4'; ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 7); ctx.fill();
      if (off) { ctx.strokeStyle = '#ff8a80'; ctx.beginPath(); ctx.arc(p.x, p.y, r + 2, 0, 7); ctx.stroke(); }
      if ((p.z > .55 || hover === p.nd.id) && !off) { ctx.globalAlpha = hover === p.nd.id ? 1 : .8; ctx.fillStyle = '#e8edf2'; ctx.font = '11px sans-serif'; ctx.fillText(p.nd.id, p.x + r + 3, p.y + 4); } });
    ctx.globalAlpha = 1;
  };
  const pick = e => { const b = cv.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top; let best = null, bd = 144;
    for (const p of proj) { const dd = (p.x - mx) ** 2 + (p.y - my) ** 2; if (dd < bd && p.z > -.3) { bd = dd; best = p.nd.id; } } return best; };
  KG.update = () => { const on = n - SEL.offNodes.size; $('#kgstat').textContent = `${on}/${n} nodes · ${d.edges.length - SEL.offEdges.size}/${d.edges.length} edges active`; };
  const kinds = [...new Set(d.nodes.map(x => x.kind))];
  $('#kgside').innerHTML = `<b>Nodes</b>` + kinds.map(k => `<div class="grp"><b style="color:${KCOL[k] || '#9aa7b4'}">${esc(k)}</b>` +
    d.nodes.filter(x => x.kind === k).map(x => `<label><input type="checkbox" data-n="${esc(x.id)}" checked> ${esc(x.id)}</label>`).join('') + '</div>').join('') +
    `<div class="grp"><b>Edges (${d.edges.length})</b>` + d.edges.map(e => `<label><input type="checkbox" data-e="${esc(e.id)}" checked> ${esc(e.source)} <i>${esc(e.rel)}</i> ${esc(e.target)}</label>`).join('') + '</div>' +
    `<p class="sub">Extractor: ${esc(d.stats.extractor)} · ${d.stats.entities} entities · ${d.stats.relations} relations · built in ${d.stats.seconds}s</p>`;
  KG.sync = () => { $$('#kgside input[data-n]').forEach(i => i.checked = !SEL.offNodes.has(i.dataset.n)); $$('#kgside input[data-e]').forEach(i => i.checked = !SEL.offEdges.has(i.dataset.e)); KG.update(); };
  $('#kgside').onchange = e => { const i = e.target, [set, key] = i.dataset.n ? [SEL.offNodes, i.dataset.n] : [SEL.offEdges, i.dataset.e]; i.checked ? set.delete(key) : set.add(key); KG.update(); };
  cv.onpointerdown = e => { drag = [e.clientX, e.clientY]; moved = 0; cv.setPointerCapture(e.pointerId); };
  cv.onpointermove = e => { if (drag) { const dx = e.clientX - drag[0], dy = e.clientY - drag[1]; moved += Math.abs(dx) + Math.abs(dy); ry += dx * .006; rx = Math.max(-1.4, Math.min(1.4, rx + dy * .006)); drag = [e.clientX, e.clientY]; } else hover = pick(e); };
  cv.onpointerup = e => { if (drag && moved < 4) { const id = pick(e); if (id) { SEL.offNodes.has(id) ? SEL.offNodes.delete(id) : SEL.offNodes.add(id); KG.sync(); } } drag = null; };
  cv.onwheel = e => { e.preventDefault(); zoom = Math.max(.5, Math.min(2.5, zoom - e.deltaY * .001)); };
  KG.resize(); KG.update();
  (function loop() { requestAnimationFrame(loop); if (!$('#kg').classList.contains('on')) return; if (!drag) ry += .002; draw(); })();
}
$('#kgreset').onclick = () => { SEL.offNodes.clear(); SEL.offEdges.clear(); KG.sync?.(); };

// ---- Tab 3: LangGraph workflow DAG
const FLOW = {};
const STAGE = {   // type -> [icon, colour, description]
  router: ['⎇', '#a78bfa', 'Scrub PII, detect emergencies, apply practice-area rules'],
  dense_search: ['◎', '#4aa3f0', 'Embedding similarity search (Chroma HNSW)'],
  bm25_search: ['Aa', '#38bdf8', 'Keyword search for exact codes and terms (BM25)'],
  rrf_fusion: ['⋈', '#f0b64e', 'Reciprocal-rank fusion of both result lists'],
  reranker: ['⇅', '#2dd4bf', 'Cross-encoder rescoring of the candidate pool'],
  entity_extraction: ['◈', '#f472b6', 'Link query entities to knowledge-graph nodes'],
  graph_traversal: ['⛓', '#fb923c', 'Multi-hop traversal over entity relations'],
  vector_search: ['◎', '#4aa3f0', 'Embedding similarity search (Chroma HNSW)'],
  subgraph_fusion: ['⋈', '#f0b64e', 'Merge graph-linked and vector chunks, rerank'],
  guardrail_check: ['⛨', '#f87171', 'Abstain when evidence is below the relevance threshold'],
  synthesizer: ['✦', '#4ade80', 'Build CO-STAR prompt and generate the cited answer']};
async function drawFlow() {
  const p = $('#flowsel').value, w = FLOW[p] ||= await api('/api/workflow/' + p), off = SEL.disabled[p];
  const NW = 188, NH = 62, GX = 70, GY = 34, PAD = 28;
  const depth = {}; w.nodes.forEach(n => depth[n.id] = 0);
  for (let i = 0; i < 8; i++) w.edges.forEach(e => depth[e.target] = Math.max(depth[e.target], depth[e.source] + 1));
  const cols = {}; w.nodes.forEach(n => (cols[depth[n.id]] ||= []).push(n.id));
  const nc = Object.keys(cols).length, maxRows = Math.max(...Object.values(cols).map(c => c.length));
  const H = PAD * 2 + maxRows * NH + (maxRows - 1) * GY, W = PAD * 2 + nc * NW + (nc - 1) * GX, P = {};
  Object.entries(cols).forEach(([c, ids]) => { const colH = ids.length * NH + (ids.length - 1) * GY;
    ids.forEach((id, i) => P[id] = {x: PAD + c * (NW + GX), y: (H - colH) / 2 + i * (NH + GY)}); });
  const tr = Object.fromEntries((window.lastTrace?.[p] || []).map(t => [t.node, t]));
  const edgeOff = e => off.has(e.id) || off.has(e.source) || off.has(e.target);
  let svg = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><defs>
    <marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 1L10 5L0 9z" fill="context-stroke"/></marker>
    <filter id="sh" x="-10%" y="-10%" width="120%" height="140%"><feDropShadow dx="0" dy="2" stdDeviation="3" flood-opacity=".18"/></filter></defs>`;
  w.edges.forEach(e => { const a = P[e.source], b = P[e.target], x1 = a.x + NW, y1 = a.y + NH / 2, x2 = b.x - 2, y2 = b.y + NH / 2, m = (x1 + x2) / 2, dead = edgeOff(e);
    const live = tr[e.source]?.status === 'ran' && tr[e.target]?.status === 'ran';
    svg += `<g class="edge ${e.conditional ? 'cond' : ''} ${dead ? 'off' : ''} ${live ? 'live' : ''}" data-e="${esc(e.id)}"><path class="hit" d="M${x1} ${y1} C${m} ${y1} ${m} ${y2} ${x2} ${y2}"/>
      <path class="ed" d="M${x1} ${y1} C${m} ${y1} ${m} ${y2} ${x2} ${y2}" marker-end="url(#ar)"/>${e.conditional ? `<circle cx="${m}" cy="${(y1 + y2) / 2}" r="7"/><text x="${m}" y="${(y1 + y2) / 2 + 3.5}" text-anchor="middle" class="cl">?</text>` : ''}
      <title>${esc(e.id)}${e.conditional ? ' (conditional edge). Click to ' + (dead ? 'enable' : 'bypass') : ''}</title></g>`; });
  w.nodes.forEach(n => { const a = P[n.id], [ic, col, desc] = STAGE[n.id] || ['•', '#9aa7b4', ''], t = tr[n.id];
    const st = off.has(n.id) || t?.status === 'bypassed' ? 'off' : t?.status === 'ran' ? 'ran' : '';
    svg += `<g class="nd ${st}" data-n="${esc(n.id)}" data-req="${n.required ? 1 : ''}" style="--c:${col}" transform="translate(${a.x} ${a.y})">
      <rect class="card" width="${NW}" height="${NH}" rx="12" filter="url(#sh)"/><rect class="stripe" width="6" height="${NH}" rx="3"/>
      <circle class="ico" cx="30" cy="${NH / 2}" r="15"/><text class="icot" x="30" y="${NH / 2 + 5}" text-anchor="middle">${esc(ic)}</text>
      <text class="ttl" x="54" y="26">${esc(n.id.replace(/_/g, ' '))}</text>
      <text class="sb" x="54" y="44">${n.required ? 'required stage' : st === 'off' ? 'bypassed' : t ? t.ms + ' ms' : 'click to bypass'}</text>
      ${t && st === 'ran' ? `<circle class="dot" cx="${NW - 14}" cy="14" r="4"/>` : ''}<title>${esc(desc)}</title></g>`; });
  $('#flowsvg').innerHTML = `<div class="legend"><span><i class="lg ran"></i>ran in last query</span><span><i class="lg"></i>enabled</span><span><i class="lg off"></i>bypassed</span><span><i class="lg c">?</i>conditional edge</span></div>` + svg + '</svg>';
  $$('#flowsvg g.nd').forEach(g => g.onclick = () => { if (g.dataset.req) return toast('Required stage cannot be bypassed'); const id = g.dataset.n; off.has(id) ? off.delete(id) : off.add(id); drawFlow(); });
  $$('#flowsvg g.edge').forEach(g => g.onclick = () => { const id = g.dataset.e; off.has(id) ? off.delete(id) : off.add(id); drawFlow(); });
}
$('#flowsel').onchange = drawFlow; $('#flowreset').onclick = () => { SEL.disabled[$('#flowsel').value].clear(); drawFlow(); };
window.showTrace = trace => { (window.lastTrace ||= {})[$('#pipeline').value] = trace; $('#flowtrace').textContent = 'Last run: ' + trace.map(t => `${t.node} ${t.status} ${t.ms}ms`).join(' → '); };

// ---- Tab 4: hyperparameter sliders + live gauges
const HP = [['Retrieval', 'retrieval', [['top_k_dense', 5, 100, 1], ['top_k_bm25', 5, 100, 1], ['rrf_k', 1, 200, 1], ['weight_bm25', 0, 3, .1], ['graph_boost', 0, .1, .005]]],
            ['Rerank', 'rerank', [['rerank_top_n', 1, 10, 1], ['candidate_pool', 5, 50, 1], ['min_rerank_score', .05, 1, .05]]],
            ['Graph traversal', 'graph', [['hops', 1, 3, 1]]],
            ['Generation', 'generation', [['temperature', 0, 1, .1], ['max_tokens', 100, 1500, 50]]]];
async function drawHP() {
  const cfg = (await api('/api/config')).config;
  $('#hp').innerHTML = HP.map(([title, g, ks]) => `<div class="card"><h3>${title}</h3>` + ks.map(([k, lo, hi, st]) =>
    `<div class="sl"><span>${k}</span><input type="range" min="${lo}" max="${hi}" step="${st}" value="${cfg[g][k]}" data-g="${g}" data-k="${k}"><b>${cfg[g][k]}</b></div>`).join('') + '</div>').join('');
  $$('#hp input[type=range]').forEach(i => { i.oninput = () => i.nextElementSibling.textContent = i.value;
    i.onchange = () => api('/api/config', {method: 'PUT', body: JSON.stringify({[i.dataset.g]: {[i.dataset.k]: i.value}})}).then(() => toast(`${i.dataset.k} = ${i.value}`)).catch(e => { toast(e.message); drawHP(); }); });
}
const gauge = (label, val, max, unit, good) => { const f = Math.max(0, Math.min(1, val / max)), a = Math.PI * f, x = 60 - 50 * Math.cos(a), y = 60 - 50 * Math.sin(a);
  return `<div class="gauge"><svg viewBox="0 0 120 70"><path d="M10 60 A50 50 0 0 1 110 60" fill="none" stroke="var(--surface2)" stroke-width="10"/><path d="M10 60 A50 50 0 0 1 ${x} ${y}" fill="none" stroke="${good ? 'var(--ok)' : 'var(--warn)'}" stroke-width="10"/><text x="60" y="58" text-anchor="middle" font-size="14" fill="var(--fg)">${val == null ? '–' : Math.round(val * 10) / 10}${unit}</text></svg>${esc(label)}</div>`; };
window.renderLive = async () => {
  const r = window.lastRun, k = (await api('/api/kpis')).live;
  let h = '<div class="card"><h3>Live KPIs (last query' + (r ? ', ' + esc(r.pipeline) + ' RAG' : '') + ')</h3><div class="gauges">' +
    gauge('Total latency', r?.total_ms, 8000, ' ms', r?.total_ms < 6000) + gauge('First token latency', r?.ttft_ms, 3000, ' ms', r?.ttft_ms < 1500) +
    gauge('Throughput', k.queries_per_min, 30, ' q/min', true) + gauge('Time to evidence', r?.time_to_evidence_ms, 8000, ' ms', r?.time_to_evidence_ms < 4000) + '</div>';
  const t = r?.timings || {}, mx = Math.max(1, ...Object.values(t));
  h += '<h3 style="margin-top:1rem">Stage latency</h3>' + (Object.keys(t).length ? Object.entries(t).map(([s, v]) => `<div class="stage"><span>${esc(s)}</span><div class="track"><div class="fill" style="width:${v / mx * 100}%"></div></div><span>${v} ms</span></div>`).join('') : '<p class="sub">Ask a question in tab 1 or 5 to populate.</p>');
  $('#livekpi').innerHTML = h + '</div>';
};

// ---- Tab 5: compare
const CHIPS = ['What does CPT 70551 require under Plan Gold?', 'Does a contrast CT claim for a member on metformin need extra documentation, and how long is metformin held?',
  'For atrial fibrillation patients on warfarin, which painkiller is contraindicated and which is the preferred alternative?', 'Audit logs are kept how long, and what share of paid claims is audited against them?'];
$('#cmpchips').innerHTML = CHIPS.map(c => `<button class="chip">${esc(c)}</button>`).join('');
$$('#cmpchips .chip').forEach(c => c.onclick = () => { $('#cmpq').value = c.textContent; $('#cmpform').requestSubmit(); });
$('#cmpform').onsubmit = async e => {
  e.preventDefault(); const q = $('#cmpq').value.trim(); if (!q) return; $('#cmpgo').disabled = true; $('#cmpbody').innerHTML = '<div class="empty-note">Running both pipelines…</div>';
  try {
    const r = await api('/api/compare', {method: 'POST', body: JSON.stringify({query: q, area: $('#area').value, generate: $('#cmpgen').checked})});
    const [H, G] = r.results, fast = H.total_ms <= G.total_ms ? 'hybrid' : 'graph';
    window.lastRun = {pipeline: fast, timings: (fast === 'hybrid' ? H : G).timings, total_ms: Math.min(H.total_ms, G.total_ms)};
    const col = (p, name) => `<div class="card ${p.pipeline === fast ? 'win' : ''}"><h3>${name} ${p.pipeline === fast ? '· faster' : ''}</h3>
      ${p.message ? `<p class="sub">${esc(p.message)}</p>` : ''}${p.answer ? `<p>${esc(p.answer)}</p>` : ''}
      <p class="sub">Retrieved ${p.evidence.length} passages · ${p.total_ms} ms${p.ttft_ms ? ' · first token ' + p.ttft_ms + ' ms' : ''}</p>
      ${p.paths?.length ? `<details><summary>Graph paths (${p.paths.length})</summary><small>${p.paths.slice(0, 8).map(x => esc(x.join(' '))).join('<br>')}</small></details>` : ''}
      ${p.evidence.map(ev => `<div class="ev"><div class="evtop"><b>${esc(ev.source)}</b><span class="score">${ev.rerank == null ? '' : 'rel ' + Math.round(ev.rerank * 100) + '%'}${ev.graph ? ' · via graph' : ''}</span></div><p>${esc(ev.text)}</p></div>`).join('')}</div>`;
    const mt = r.metrics, stg = [...new Set([...Object.keys(H.timings), ...Object.keys(G.timings)])];
    let table = `<div class="card"><h3>Side-by-side</h3><table><tr><th>Metric</th><th class="n">Hybrid RAG</th><th class="n">Graph RAG</th></tr>
      <tr><td>Total latency</td><td class="n">${H.total_ms} ms</td><td class="n">${G.total_ms} ms</td></tr>
      <tr><td>Passages retrieved</td><td class="n">${H.evidence.length}</td><td class="n">${G.evidence.length}</td></tr>
      <tr><td>Graph-only passages</td><td class="n">${H.evidence.filter(x => x.graph).length}</td><td class="n">${G.evidence.filter(x => x.graph).length}</td></tr>
      ${r.labelled ? `<tr><td>Answer completeness (key facts in context)</td><td class="n">${fmt(mt.hybrid.completeness * 100)}%</td><td class="n">${fmt(mt.graph.completeness * 100)}%</td></tr>
      <tr><td>Multi-hop accuracy</td><td class="n">${mt.hybrid.hit ? '✓' : '✗'}</td><td class="n">${mt.graph.hit ? '✓' : '✗'}</td></tr>` : '<tr><td colspan="3" class="sub">Answer completeness / multi-hop accuracy need a labelled question (chips above).</td></tr>'}
      <tr><td>Ingestion overhead (graph build)</td><td class="n">index only</td><td class="n">+${r.ingest.graph.seconds}s, ${r.ingest.graph.llm_calls} LLM calls</td></tr></table>
      <h3 style="margin-top:1rem">Stage latency (ms)</h3>${stg.map(s => { const a = H.timings[s], b = G.timings[s], m = Math.max(a || 0, b || 0, 1);
        return `<div class="stage"><span>${esc(s)}</span><div><div class="track"><div class="fill" style="width:${(a || 0) / m * 100}%"></div></div><div class="track"><div class="fill" style="background:var(--warn);width:${(b || 0) / m * 100}%"></div></div></div><span>${a ?? '–'} / ${b ?? '–'}</span></div>`; }).join('')}
      <p class="sub">Blue = Hybrid, amber = Graph.</p></div>`;
    $('#cmpbody').innerHTML = table + `<div class="cmpgrid">${col(H, 'Hybrid RAG')}${col(G, 'Graph RAG')}</div>`;
  } catch (err) { $('#cmpbody').innerHTML = `<div class="empty-note">${esc(err.message)}</div>`; }
  $('#cmpgo').disabled = false;
};

window.onTab = t => { if (t === 'kg') initKG(); if (t === 'flow') drawFlow(); if (t === 'kpi') drawHP(); };

// ---- Tab 1: test questions (grouped chips; guardrail probes also set the practice area)
api('/api/testquestions').then(qs => {
  const groups = [...new Set(qs.map(x => x.group))];
  $('#tq').innerHTML = groups.map(g => `<div class="tqg"><b>${esc(g)}</b><div class="chips">` + qs.filter(x => x.group === g).map(x =>
    `<button class="chip" data-area="${esc(x.area || '')}">${esc(x.q)}</button>`).join('') + '</div></div>').join('');
  $$('#tq .chip').forEach(c => c.onclick = () => { if (c.dataset.area) $('#area').value = c.dataset.area; ask(c.textContent); });
});
