"""Build the public GitHub Pages copies of the heat map and the data-inputs list into docs/.

The Claude artifacts ask viewers to sign in, so these are plain static copies of the same pages
(same text, same charts, same numbers) that anyone can open.

Usage:
    python scripts/public_pages/build.py --results <dir with heat-map JSON files> \
        --indicators <indicators_now.json> --inputs <data_inputs.csv> --d3 <d3.min.js>

Heat-map JSON files read from --results: heatmap_matrix.json, quintile_matrix.json, quintile_cutoffs.json,
quintile_episodes.json, current_exposure.json. Only their "rows" are published (no code in "meta").
"""
import argparse, csv, html, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[1] / "docs"

FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif"

BASE_CSS = f"""
:root{{--font-anthropic-sans:{FONT}}}
*{{box-sizing:border-box}}
body{{margin:0;background:#fff;color:#000;font-family:var(--font-anthropic-sans)}}
.wrap{{max-width:1400px;margin:0 auto;padding:0 28px}}
.topnav{{font-size:14px;padding:10px 0;display:flex;gap:18px;flex-wrap:wrap}}
.topnav a{{color:#000;font-weight:700}}
.foot{{font-size:13px;color:#4A4A4A;padding:24px 0 40px;border-top:1px solid #D9D4CC;margin-top:24px;line-height:1.55}}
"""

# Stand-in for the artifact runtime's dash.data / dash.draw, enough for this page.
DASH_SHIM = """
window.dash=(function(){
  const store={}, draws={};
  function data(n){return store[n]||{status:"loading"};}
  function run(n){const d=draws[n]; if(!d)return;
    document.querySelectorAll('[data-draw="'+n+'"]').forEach(el=>{
      if(typeof d.spec==="function"){d.spec(el);return;}
      if(!d.made.has(el))d.made.set(el,d.spec.mount?d.spec.mount(el):{});
      d.spec.update(el,d.made.get(el));});
    fit();}
  // Scale any chart wider than its box down to fit, so nothing runs off the page.
  function fit(){document.querySelectorAll('[data-draw] svg').forEach(s=>{
    if(s.closest('svg')!==s||s.hasAttribute('viewBox'))return;
    const w=+s.getAttribute('width'), h=+s.getAttribute('height'); if(!w||!h)return;
    s.setAttribute('viewBox','0 0 '+w+' '+h); s.style.maxWidth='100%'; s.style.height='auto';});}
  function draw(n,spec){if(spec)draws[n]={spec,made:new Map()}; run(n);}
  async function load(files){
    await Promise.all(Object.entries(files).map(async([n,u])=>{
      try{const r=await fetch(u); if(!r.ok)throw new Error(r.status); const j=await r.json(); store[n]={status:"ok",data:Array.isArray(j)?j:j.rows};}
      catch(e){store[n]={status:"error"};}
    }));
    Object.keys(draws).forEach(run);
  }
  // Redraw when the page width changes, including when a scrollbar appears after the charts draw.
  let t, lastW=document.documentElement.clientWidth; const redraw=()=>{clearTimeout(t);t=setTimeout(()=>{
    const w=document.documentElement.clientWidth; if(w===lastW)return; lastW=w; Object.keys(draws).forEach(run);},150);};
  window.addEventListener("resize",redraw);
  if(window.ResizeObserver)new ResizeObserver(redraw).observe(document.documentElement);
  return {data,draw,load};
})();
"""

DASH_CSS = """
.dash-select{font:inherit;font-size:14px;padding:6px 10px}
[data-draw]{max-width:100%}
.hm-wrap{max-width:100%}
.dl{margin-top:40px}\n.dl ul{padding-left:40px;font-size:15px;line-height:1.7;max-width:1000px}\n.dl a{color:#000;font-weight:700}\n.dash-skeleton{background:repeating-linear-gradient(90deg,#F3F0EB 0 40px,#FBFAF8 40px 80px)}
"""

DATASETS = {  # dash source name -> (file in --results, published name)
    "matrix": "heatmap_matrix.json",
    "quintiles": "quintile_matrix.json",
    "qcuts": "quintile_cutoffs.json",
    "qepisodes": "quintile_episodes.json",
    "exposure": "current_exposure.json",
}


def nav(prefix):
    return (f'<nav class="topnav"><a href="{prefix}">All pages</a>'
            f'<a href="{prefix}heatmap/">Heat map</a><a href="{prefix}data-inputs/">Data inputs</a></nav>')


def build_heatmap(results, indicators, d3):
    out = DOCS / "heatmap"; (out / "json").mkdir(parents=True, exist_ok=True)
    files = {}
    for name, fn in DATASETS.items():
        rows = json.loads((results / fn).read_text())["rows"]
        (out / "json" / f"{name}.json").write_text(json.dumps(rows, separators=(",", ":")))
        files[name] = f"json/{name}.json"
    rows = json.loads(indicators.read_text())["rows"]
    (out / "json" / "indicators.json").write_text(json.dumps(rows, separators=(",", ":")))
    files["indicators"] = "json/indicators.json"
    shutil.copy(d3, out / "d3.min.js")
    body = (HERE / "heatmap_body.html").read_text()
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Macro indicators vs asset crosses: heat map</title>
<style>{BASE_CSS}{DASH_CSS}</style>
<script src="d3.min.js"></script>
<script>{DASH_SHIM}</script>
</head><body><div class="wrap">
{nav("../")}
{body}
<section class="dl" id="download">
<h2 class="hm-h2">Download the data</h2>
<p class="hm-note">The files this page draws from, as JSON (one list of records each). Click a file name to download it.</p>
<ul>
<li><a href="json/matrix.json" download>matrix.json</a>: scoring results for every cross, signal and horizon (betas, t-stats, R², out-of-sample tests, stability). Feeds Map 1 and the two tables under it.</li>
<li><a href="json/quintiles.json" download>quintiles.json</a>: each cross's return by signal quintile, versus its usual return, full sample and real-time. Feeds Map 2.</li>
<li><a href="json/qcuts.json" download>qcuts.json</a>: the range of each signal in each quintile.</li>
<li><a href="json/qepisodes.json" download>qepisodes.json</a>: months, separate episodes and the largest episode in each quintile.</li>
<li><a href="json/indicators.json" download>indicators.json</a>: each signal's latest reading, history, percentile and quintile.</li>
<li><a href="json/exposure.json" download>exposure.json</a>: current target exposure for each traded cross.</li>
</ul>
</section>
<p class="foot">Static public copy of the heat-map dashboard. Study scored once on 8 Dec 2026 (January 1992 to September 2026);
signal readings and target exposures use data through November 2026, with the late cycle or recession probability from the corrected cycle model of 11 Dec 2026.
Research output, not investment advice. Charts drawn with <a href="https://d3js.org">D3</a> (ISC licence).</p>
</div>
<script>dash.load({json.dumps(files)});</script>
</body></html>
"""
    (out / "index.html").write_text(page)


def build_inputs(csv_path):
    out = DOCS / "data-inputs"; out.mkdir(parents=True, exist_ok=True)
    shutil.copy(csv_path, out / "data_inputs.csv")
    rows = list(csv.reader(csv_path.open(encoding="utf-8")))
    head, body = rows[0], rows[1:]
    groups = sorted({r[0] for r in body}, key=[r[0] for r in body].index)
    e = html.escape
    thead = "".join(f"<th>{e(h)}</th>" for h in head)
    trs = "\n".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in body)
    opts = "".join(f'<option value="{e(g)}">{e(g)}</option>' for g in groups)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Self-driving portfolio: data inputs</title>
<style>{BASE_CSS}
h1{{font-size:36px;font-weight:800;margin:18px 0 8px;border-top:10px solid #F7CF46;padding-top:22px}}
.lead{{font-size:16px;line-height:1.55;max-width:900px;color:#1F1F1F;margin:0 0 18px}}
.controls{{display:flex;gap:16px;flex-wrap:wrap;align-items:center;margin:0 0 14px;font-size:14px;font-weight:700}}
.controls input,.controls select{{font:inherit;font-weight:600;border:2px solid #000;padding:6px 10px;background:#fff}}
.controls input{{min-width:260px}}
.count{{font-weight:400;color:#4A4A4A}}
.tw{{overflow:auto;max-height:78vh;border:1px solid #D9D4CC}}
table{{border-collapse:collapse;font-size:13px;min-width:1500px}}
th,td{{padding:8px 10px;border-bottom:1px solid #E6E1D9;text-align:left;vertical-align:top}}
th{{position:sticky;top:0;background:#fff;border-bottom:3px solid #000;font-weight:800;z-index:2;white-space:nowrap}}
td:nth-child(1),th:nth-child(1){{position:sticky;left:0;background:#fff;z-index:1;white-space:nowrap}}
th:nth-child(1){{z-index:3}}
td:nth-child(2){{font-weight:700;min-width:260px}}
td:nth-child(4){{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px}}
tr:hover td{{background:#FBFAF8}}
</style></head><body><div class="wrap">
{nav("../")}
<h1>Self-driving portfolio: data inputs</h1>
<p class="lead">Every input the pipeline and its research models read: where it comes from, how often, the span of data we hold,
from when past versions (as first published) are kept, and which stage and code use it. {len(body)} inputs.
<a href="data_inputs.csv" download>Download as CSV</a>.</p>
<div class="controls">
  <label>Search <input id="q" type="search" placeholder="Name, ID, source, code…"></label>
  <label>Group <select id="g"><option value="">All groups</option>{opts}</select></label>
  <span class="count" id="n"></span>
</div>
<div class="tw"><table><thead><tr>{thead}</tr></thead><tbody id="tb">
{trs}
</tbody></table></div>
<p class="foot">Static public copy of the data-inputs sheet, as of 11 Dec 2026. FRED / ALFRED series are from the Federal Reserve Bank of St. Louis.</p>
</div>
<script>
const q=document.getElementById("q"), g=document.getElementById("g"), n=document.getElementById("n"), rows=[...document.querySelectorAll("#tb tr")];
function f(){{const s=q.value.trim().toLowerCase(), gr=g.value; let k=0;
  rows.forEach(r=>{{const ok=(!gr||r.cells[0].textContent===gr)&&(!s||r.textContent.toLowerCase().includes(s)); r.hidden=!ok; if(ok)k++;}});
  n.textContent=k+" of "+rows.length+" inputs";}}
q.addEventListener("input",f); g.addEventListener("change",f); f();
</script>
</body></html>
"""
    (out / "index.html").write_text(page)


def build_index():
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agentic portfolio management: public pages</title>
<style>{BASE_CSS}
h1{{font-size:36px;font-weight:800;margin:18px 0 18px;border-top:10px solid #F7CF46;padding-top:22px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:24px;max-width:1000px}}
.card{{border-top:6px solid #000;padding-top:12px}}
.card a{{font-size:20px;font-weight:800;color:#000}}
.card p{{font-size:15px;line-height:1.55;color:#1F1F1F}}
</style></head><body><div class="wrap">
<h1>Agentic portfolio management</h1>
<div class="cards">
 <div class="card"><a href="heatmap/">Macro indicators vs asset crosses: heat map</a>
  <p>Which asset pairs move with inflation, the cycle and VIX, at 1 to 12 months, and where each signal stands now.</p></div>
 <div class="card"><a href="data-inputs/">Data inputs</a>
  <p>Every data series the portfolio pipeline and its research models use, with sources and coverage.</p></div>
</div>
</div></body></html>
"""
    (DOCS / "index.html").write_text(page)
    (DOCS / ".nojekyll").write_text("")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--results", type=Path, required=True)
    a.add_argument("--indicators", type=Path, required=True)
    a.add_argument("--inputs", type=Path, required=True)
    a.add_argument("--d3", type=Path, required=True)
    o = a.parse_args()
    build_heatmap(o.results, o.indicators, o.d3)
    build_inputs(o.inputs)
    build_index()
    print("built", DOCS)
