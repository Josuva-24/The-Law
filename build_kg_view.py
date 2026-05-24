#!/usr/bin/env bash
'''exec' "$(dirname "$0")/.venv/bin/python" "$0" "$@"
' '''
"""Build a self-contained graphical HTML view of the Constitution KG."""
import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

COLOR = {
    "concept": "#22d3ee",
    "article": "#34d399",
    "part": "#fbbf24",
    "schedule": "#fb923c",
    "passage": "#94a3b8",
}


def connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    return con


def load_graph(fts: Path, max_related_per_article: int = 3) -> dict:
    con = connect(fts)
    nodes_raw = {r["id"]: dict(r) for r in con.execute("SELECT * FROM kg_nodes")}
    edges = [dict(r) for r in con.execute("SELECT src,dst,type,weight,metadata_json FROM kg_edges")]

    visible_ids: set[str] = set()
    visible_edges: list[dict] = []

    for node_id, n in nodes_raw.items():
        if n["type"] in {"concept", "article", "part", "schedule"}:
            visible_ids.add(node_id)

    # Keep high-signal structure edges; passage nodes are too many for a useful first view.
    article_related: dict[str, list[dict]] = defaultdict(list)
    for e in edges:
        src_t = nodes_raw.get(e["src"], {}).get("type")
        dst_t = nodes_raw.get(e["dst"], {}).get("type")
        if e["src"] not in visible_ids or e["dst"] not in visible_ids:
            continue
        if e["type"] in {"belongs_to", "mentions"}:
            visible_edges.append(e)
        elif e["type"] == "related_to" and src_t == "article" and dst_t == "article":
            article_related[e["src"]].append(e)

    for src, rels in article_related.items():
        for e in sorted(rels, key=lambda x: float(x["weight"]), reverse=True)[:max_related_per_article]:
            visible_edges.append(e)

    # Degree sizing from visible graph.
    degree = defaultdict(int)
    for e in visible_edges:
        degree[e["src"]] += 1
        degree[e["dst"]] += 1

    nodes = []
    for node_id in sorted(visible_ids, key=lambda x: (nodes_raw[x]["type"], x)):
        n = nodes_raw[node_id]
        meta = json.loads(n["metadata_json"] or "{}")
        label = n["label"]
        if n["type"] == "article" and meta.get("title"):
            label = f"{label}: {meta['title']}"
        elif n["type"] == "part" and meta.get("title"):
            label = f"{label}: {meta['title']}"
        nodes.append({
            "id": node_id,
            "type": n["type"],
            "label": label,
            "short": n["label"],
            "color": COLOR.get(n["type"], "#94a3b8"),
            "degree": degree[node_id],
            "meta": meta,
        })

    graph = {
        "nodes": nodes,
        "edges": [{"source": e["src"], "target": e["dst"], "type": e["type"], "weight": round(float(e["weight"]), 3)} for e in visible_edges],
        "stats": {
            "all_nodes": con.execute("SELECT count(*) FROM kg_nodes").fetchone()[0],
            "all_edges": con.execute("SELECT count(*) FROM kg_edges").fetchone()[0],
            "visible_nodes": len(nodes),
            "visible_edges": len(visible_edges),
            "node_types": {r["type"]: r["c"] for r in con.execute("SELECT type,count(*) c FROM kg_nodes GROUP BY type")},
            "edge_types": {r["type"]: r["c"] for r in con.execute("SELECT type,count(*) c FROM kg_edges GROUP BY type")},
        },
    }
    con.close()
    return graph


def render_html(graph: dict, source: Path) -> str:
    data = json.dumps(graph, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Constitution Knowledge Graph</title>
<style>
:root {{ --bg:#020617; --panel:#0f172a; --line:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --cyan:#22d3ee; --green:#34d399; --violet:#a78bfa; --amber:#fbbf24; --orange:#fb923c; --rose:#fb7185; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:radial-gradient(circle at top, #0f172a 0, var(--bg) 55%); color:var(--text); font-family: JetBrains Mono, ui-monospace, SFMono-Regular, Menlo, monospace; }}
body::before {{ content:""; position:fixed; inset:0; pointer-events:none; background-image:linear-gradient(var(--line) 1px,transparent 1px),linear-gradient(90deg,var(--line) 1px,transparent 1px); background-size:40px 40px; opacity:.28; }}
.wrap {{ position:relative; padding:22px; max-width:1500px; margin:auto; }}
.header {{ display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:14px; }}
h1 {{ margin:0; font-size:24px; letter-spacing:.02em; }}
.sub {{ color:var(--muted); font-size:12px; margin-top:6px; }}
.dot {{ width:10px; height:10px; border-radius:999px; background:var(--green); box-shadow:0 0 18px var(--green); display:inline-block; margin-right:8px; }}
.grid {{ display:grid; grid-template-columns: 320px 1fr; gap:14px; }}
.panel {{ background:rgba(15,23,42,.82); border:1px solid #334155; border-radius:14px; box-shadow:0 18px 60px rgba(0,0,0,.35); backdrop-filter:blur(8px); }}
.sidebar {{ padding:14px; min-height:760px; }}
.card {{ padding:10px 12px; margin:10px 0; border-radius:10px; border:1px solid #1e293b; background:rgba(2,6,23,.45); }}
.card h3 {{ margin:0 0 8px; font-size:12px; color:#cbd5e1; }}
.stat {{ display:flex; justify-content:space-between; color:var(--muted); font-size:11px; margin:4px 0; }}
.stat b {{ color:var(--text); }}
.controls label {{ display:block; font-size:11px; color:var(--muted); margin:9px 0 4px; }}
input[type="text"], select {{ width:100%; background:#020617; color:var(--text); border:1px solid #334155; border-radius:8px; padding:8px; font-family:inherit; font-size:12px; }}
button {{ background:#0e7490; color:white; border:1px solid #22d3ee; border-radius:8px; padding:8px 10px; cursor:pointer; font-family:inherit; font-size:11px; margin-top:8px; }}
button:hover {{ filter:brightness(1.12); }}
.legend span {{ display:inline-flex; align-items:center; gap:6px; margin:4px 8px 4px 0; color:var(--muted); font-size:11px; }}
.sw {{ width:10px; height:10px; border-radius:50%; display:inline-block; }}
.graphbox {{ position:relative; height:760px; overflow:hidden; }}
canvas {{ width:100%; height:100%; display:block; }}
#tip {{ position:absolute; pointer-events:none; display:none; max-width:430px; padding:10px; border-radius:10px; border:1px solid #475569; background:rgba(2,6,23,.94); color:#e2e8f0; font-size:11px; line-height:1.45; box-shadow:0 18px 50px rgba(0,0,0,.45); }}
#details {{ max-height:300px; overflow:auto; white-space:pre-wrap; color:#cbd5e1; font-size:11px; line-height:1.45; }}
.footer {{ color:var(--muted); font-size:10px; margin-top:12px; }}
@media (max-width: 900px) {{ .grid {{ grid-template-columns:1fr; }} .sidebar {{ min-height:0; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div><h1><span class="dot"></span>Constitution Knowledge Graph</h1><div class="sub">Concepts ↔ Articles ↔ Parts/Schedules. Passage nodes hidden by default so the view is usable, not graph soup.</div></div>
    <div class="sub">Source: {source}</div>
  </div>
  <div class="grid">
    <aside class="panel sidebar">
      <div class="card"><h3>KG Stats</h3>
        <div class="stat"><span>All nodes</span><b id="allNodes"></b></div>
        <div class="stat"><span>All edges</span><b id="allEdges"></b></div>
        <div class="stat"><span>Visible nodes</span><b id="visibleNodes"></b></div>
        <div class="stat"><span>Visible edges</span><b id="visibleEdges"></b></div>
      </div>
      <div class="card controls"><h3>Controls</h3>
        <label>Search node</label><input id="search" type="text" placeholder="article 21, equality, part iii..." />
        <label>Node type</label><select id="typeFilter"><option value="all">all</option><option value="concept">concept</option><option value="article">article</option><option value="part">part</option><option value="schedule">schedule</option></select>
        <button id="reset">Reset view</button>
      </div>
      <div class="card legend"><h3>Legend</h3>
        <span><i class="sw" style="background:#22d3ee"></i>concept</span>
        <span><i class="sw" style="background:#34d399"></i>article</span>
        <span><i class="sw" style="background:#fbbf24"></i>part</span>
        <span><i class="sw" style="background:#fb923c"></i>schedule</span>
        <div class="sub">Drag nodes. Scroll to zoom. Click for details. Double-click freezes/unfreezes.</div>
      </div>
      <div class="card"><h3>Selected Node</h3><div id="details">Click a node, mate.</div></div>
    </aside>
    <main class="panel graphbox"><canvas id="kg"></canvas><div id="tip"></div></main>
  </div>
  <div class="footer">Generated locally. No CDN, no tracking, no cloud nonsense.</div>
</div>
<script>
const GRAPH = {data};
const canvas = document.getElementById('kg');
const ctx = canvas.getContext('2d');
const tip = document.getElementById('tip');
let W=0,H=0,DPR=1, scale=1, ox=0, oy=0, dragging=null, hovered=null, selected=null;
let mouse={{x:0,y:0}};
const nodes = GRAPH.nodes.map((n,i)=>({{...n, x:(Math.random()-.5)*900, y:(Math.random()-.5)*600, vx:0, vy:0, fixed:false, i}}));
const byId = Object.fromEntries(nodes.map(n=>[n.id,n]));
const edges = GRAPH.edges.map(e=>({{...e, s:byId[e.source], t:byId[e.target]}})).filter(e=>e.s&&e.t);
let visible = new Set(nodes.map(n=>n.id));
function resize() {{ DPR=window.devicePixelRatio||1; const r=canvas.getBoundingClientRect(); W=r.width; H=r.height; canvas.width=W*DPR; canvas.height=H*DPR; ctx.setTransform(DPR,0,0,DPR,0,0); }}
window.addEventListener('resize', resize); resize();
function initLayout() {{
  for (const n of nodes) {{
    const a = n.i / nodes.length * Math.PI*2;
    const radius = n.type==='concept'?130:(n.type==='part'?300:(n.type==='schedule'?370:230+Math.random()*160));
    n.x=Math.cos(a)*radius; n.y=Math.sin(a)*radius; n.vx=n.vy=0;
  }}
  scale=0.85; ox=W/2; oy=H/2;
}}
initLayout();
function screen(n) {{ return {{x:n.x*scale+ox, y:n.y*scale+oy}}; }}
function world(x,y) {{ return {{x:(x-ox)/scale, y:(y-oy)/scale}}; }}
function radius(n) {{ return Math.min(18, 5 + Math.sqrt(Math.max(1,n.degree))*1.2 + (n.type==='concept'?4:0)); }}
function matches(n) {{ const tf=document.getElementById('typeFilter').value; const q=document.getElementById('search').value.toLowerCase().trim(); return (tf==='all'||n.type===tf) && (!q || n.id.toLowerCase().includes(q)||n.label.toLowerCase().includes(q)||n.short.toLowerCase().includes(q)); }}
function updateVisible() {{ visible = new Set(nodes.filter(matches).map(n=>n.id)); }}
document.getElementById('search').addEventListener('input', updateVisible);
document.getElementById('typeFilter').addEventListener('change', updateVisible);
document.getElementById('reset').onclick=()=>{{ document.getElementById('search').value=''; document.getElementById('typeFilter').value='all'; updateVisible(); initLayout(); }};
function physics() {{
  const shown = nodes.filter(n=>visible.has(n.id));
  for (let i=0;i<shown.length;i++) for (let j=i+1;j<shown.length;j++) {{
    const a=shown[i], b=shown[j]; let dx=a.x-b.x, dy=a.y-b.y; let d2=dx*dx+dy*dy+0.01; if(d2>120000) continue;
    const f=900/d2; const d=Math.sqrt(d2); dx/=d; dy/=d; if(!a.fixed){{a.vx+=dx*f; a.vy+=dy*f}} if(!b.fixed){{b.vx-=dx*f; b.vy-=dy*f}}
  }}
  for (const e of edges) if(visible.has(e.source)&&visible.has(e.target)) {{
    const a=e.s,b=e.t; let dx=b.x-a.x, dy=b.y-a.y; let d=Math.sqrt(dx*dx+dy*dy)||1; const target=e.type==='belongs_to'?150:(e.type==='mentions'?190:90); const f=(d-target)*0.004*(e.weight||1); dx/=d; dy/=d; if(!a.fixed){{a.vx+=dx*f; a.vy+=dy*f}} if(!b.fixed){{b.vx-=dx*f; b.vy-=dy*f}}
  }}
  for (const n of shown) if(!n.fixed) {{ n.vx += -n.x*0.0008; n.vy += -n.y*0.0008; n.vx*=0.86; n.vy*=0.86; n.x+=n.vx; n.y+=n.vy; }}
}}
function draw() {{
  physics(); ctx.clearRect(0,0,W,H); ctx.save(); ctx.translate(ox,oy); ctx.scale(scale,scale);
  ctx.lineWidth=1/scale;
  for (const e of edges) if(visible.has(e.source)&&visible.has(e.target)) {{
    ctx.beginPath(); ctx.moveTo(e.s.x,e.s.y); ctx.lineTo(e.t.x,e.t.y);
    ctx.strokeStyle=e.type==='mentions'?'rgba(34,211,238,.28)':(e.type==='belongs_to'?'rgba(251,191,36,.32)':'rgba(148,163,184,.18)');
    ctx.setLineDash(e.type==='related_to'?[4/scale,5/scale]:[]); ctx.stroke(); ctx.setLineDash([]);
  }}
  for (const n of nodes) if(visible.has(n.id)) {{
    const r=radius(n); ctx.beginPath(); ctx.arc(n.x,n.y,r,0,Math.PI*2); ctx.fillStyle=n.color+'cc'; ctx.fill(); ctx.lineWidth=(selected===n?3:1.4)/scale; ctx.strokeStyle=selected===n?'#fff':n.color; ctx.stroke();
    if (scale>0.55 || n.type!=='article') {{ ctx.font=`${{10/scale}}px JetBrains Mono, monospace`; ctx.fillStyle='#e2e8f0'; ctx.fillText(n.short, n.x+r+4/scale, n.y+3/scale); }}
  }}
  ctx.restore(); requestAnimationFrame(draw);
}}
draw();
function nearest(x,y) {{ let best=null, bd=Infinity; for(const n of nodes) if(visible.has(n.id)) {{ const p=screen(n); const d=(p.x-x)**2+(p.y-y)**2; if(d<bd && d < (radius(n)*scale+8)**2) {{best=n; bd=d;}} }} return best; }}
canvas.addEventListener('mousemove', ev=>{{ const r=canvas.getBoundingClientRect(); mouse.x=ev.clientX-r.left; mouse.y=ev.clientY-r.top; hovered=nearest(mouse.x,mouse.y); if(dragging) {{ const w=world(mouse.x,mouse.y); dragging.x=w.x; dragging.y=w.y; dragging.vx=dragging.vy=0; }} if(hovered) {{ tip.style.display='block'; tip.style.left=(mouse.x+18)+'px'; tip.style.top=(mouse.y+18)+'px'; tip.innerHTML=`<b>${{hovered.label}}</b><br>${{hovered.type}} · degree ${{hovered.degree}}`; }} else tip.style.display='none'; }});
canvas.addEventListener('mousedown', ev=>{{ dragging=hovered; if(dragging) dragging.fixed=true; }});
window.addEventListener('mouseup', ()=>dragging=null);
canvas.addEventListener('click', ()=>{{ if(hovered) {{ selected=hovered; const out = [`${{hovered.label}}`, `id: ${{hovered.id}}`, `type: ${{hovered.type}}`, `degree: ${{hovered.degree}}`]; const rel=edges.filter(e=>e.source===hovered.id||e.target===hovered.id).slice(0,35).map(e=>`${{e.source===hovered.id?'→':'←'}} ${{e.type}} ${{e.source===hovered.id?e.target:e.source}} (${{e.weight}})`); document.getElementById('details').textContent = out.join('\n')+'\n\nEdges:\n'+rel.join('\n'); }} }});
canvas.addEventListener('dblclick', ()=>{{ if(hovered) hovered.fixed=!hovered.fixed; }});
canvas.addEventListener('wheel', ev=>{{ ev.preventDefault(); const before=world(mouse.x,mouse.y); scale*=ev.deltaY<0?1.08:0.92; scale=Math.max(.18, Math.min(3,scale)); const after=world(mouse.x,mouse.y); ox += (after.x-before.x)*scale; oy += (after.y-before.y)*scale; }}, {{passive:false}});
document.getElementById('allNodes').textContent=GRAPH.stats.all_nodes;
document.getElementById('allEdges').textContent=GRAPH.stats.all_edges;
document.getElementById('visibleNodes').textContent=GRAPH.stats.visible_nodes;
document.getElementById('visibleEdges').textContent=GRAPH.stats.visible_edges;
</script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build graphical HTML view of Constitution KG")
    parser.add_argument("--fts", type=Path, default=Path("./data/sqlite/constitution_godtier_ollama_fts.sqlite3"))
    parser.add_argument("--out", type=Path, default=Path("./data/exports/constitution_kg_view.html"))
    parser.add_argument("--max-related-per-article", type=int, default=3)
    args = parser.parse_args()
    graph = load_graph(args.fts.resolve(), args.max_related_per_article)
    args.out.write_text(render_html(graph, args.fts.resolve()), encoding="utf-8")
    print(json.dumps({"output": str(args.out.resolve()), **graph["stats"]}, indent=2))


if __name__ == "__main__":
    main()
