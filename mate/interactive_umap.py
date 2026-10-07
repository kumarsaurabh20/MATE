"""Interactive, lag-aware UMAP of MATE module trajectories (standalone HTML).

The page is built from tables MATE already writes, so nothing is recomputed:

* ``<prefix>_joint_<method>_embedding.csv``      module coordinates
* ``<prefix>_{RNA|MET}_trajectory_descriptors.csv``  observed trajectories
* ``<prefix>_cross_omics_lag_all_pairs.csv``     best lag per RNA/MET module pair

Clicking a module shows its trajectory in a linked panel together with its
best lag partner (original and lag-shifted), and highlights the modules that
are closest to it in the embedding.

Only ``plotly`` is needed, and only to obtain the plotly.js bundle that is
embedded in the HTML (``pip install plotly``).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

_TIME_COLUMN = re.compile(r"^T(\d+)_(.+)$")  # T1_12, T2_24, ... (observed trajectory)
_COORDS = {
    "umap": ("UMAP1", "UMAP2"),
    "tsne": ("tSNE1", "tSNE2"),
    "pca": ("PC1", "PC2"),
}


def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return str(value)


def _first_present(df: pd.DataFrame, *names: str):
    for name in names:
        if name in df.columns:
            return name
    return None


def _read_csv(path: Path, label: str, required: bool = True):
    if not Path(path).exists():
        if required:
            raise FileNotFoundError(f"Missing {label}: {path}")
        return None
    return pd.read_csv(path)


def trajectories_from_descriptors(descriptors: pd.DataFrame) -> dict:
    """Return ``{StateID: {"labels": [...], "values": [...]}}`` from ``T<i>_<time>`` columns."""
    columns = []
    for column in descriptors.columns:
        match = _TIME_COLUMN.match(column)
        if match:
            columns.append((int(match.group(1)), match.group(2), column))
    columns.sort()
    if not columns or "StateID" not in descriptors.columns:
        return {}
    labels = [label for _, label, _ in columns]
    names = [name for _, _, name in columns]
    result = {}
    for state, row in zip(descriptors["StateID"], descriptors[names].itertuples(index=False)):
        result[str(state)] = {"labels": labels, "values": [_num(v) for v in row]}
    return result


def partners_from_lag_pairs(lag_pairs: pd.DataFrame, top_k: int = 5):
    """Return ``({StateID: [partner, ...]}, lag_unit)`` from the discrete or continuous lag table.

    The lag keeps MATE's sign convention: positive means transcriptomics leads.
    """
    rna_col = _first_present(lag_pairs, "TranscriptState", "TranscriptModule")
    met_col = _first_present(lag_pairs, "MetaboliteState", "MetaboliteModule")
    if rna_col is None or met_col is None:
        raise ValueError("Lag table needs TranscriptState and MetaboliteState columns.")

    if "BestLagSteps" in lag_pairs.columns:
        lag_col, sim_col, gain_col, rel_col, unit = (
            "BestLagSteps", "BestLagSimilarity", "SimilarityGain", "RelationshipType", "steps")
    else:
        lag_col, sim_col, gain_col, rel_col, unit = (
            "BestContinuousLagTime", "BestContinuousSimilarity", "ContinuousSimilarityGain",
            "ContinuousRelationshipType", "time units")
    if lag_col not in lag_pairs.columns:
        raise ValueError(f"Lag table has neither BestLagSteps nor BestContinuousLagTime ({lag_col}).")

    partners: dict = {}
    for _, row in lag_pairs.iterrows():
        rna, met = str(row[rna_col]), str(row[met_col])
        record = {
            "lag": _num(row[lag_col]),
            "sim": _num(row.get(sim_col)),
            "gain": _num(row.get(gain_col)),
            "rel": _text(row.get(rel_col)),
        }
        partners.setdefault(rna, []).append({"id": met, **record})
        partners.setdefault(met, []).append({"id": rna, **record})
    for state, items in partners.items():
        items.sort(key=lambda r: (r["sim"] is None, -(r["sim"] or 0.0)))
        partners[state] = items[:top_k]
    return partners, unit


def build_payload(embedding: pd.DataFrame, descriptors: list, lag_pairs=None,
                  method: str = "umap", top_partners: int = 5, title: str | None = None) -> dict:
    """Assemble everything the HTML page needs as plain JSON-serialisable data."""
    method = method.lower()
    if method not in _COORDS:
        raise ValueError(f"method must be one of {sorted(_COORDS)}")
    x_col, y_col = _COORDS[method]
    state_col = _first_present(embedding, "StateID", "ID")
    if state_col is None or "Modality" not in embedding.columns:
        raise ValueError("Embedding table needs StateID (or ID) and Modality columns.")
    for column in (x_col, y_col):
        if column not in embedding.columns:
            raise ValueError(f"Embedding table has no {column} column (method={method}).")

    traj: dict = {}
    meta: dict = {}
    for table in descriptors:
        traj.update(trajectories_from_descriptors(table))
        if "StateID" in table.columns:
            for _, row in table.iterrows():
                meta[str(row["StateID"])] = {
                    "cond": _text(row.get("Condition")),
                    "pattern": _text(row.get("Pattern")),
                    "trend": _text(row.get("OverallTrend")),
                }

    partners, lag_unit = ({}, "steps")
    if lag_pairs is not None:
        partners, lag_unit = partners_from_lag_pairs(lag_pairs, top_k=top_partners)

    points = []
    for _, row in embedding.iterrows():
        x, y = _num(row[x_col]), _num(row[y_col])
        if x is None or y is None:
            continue
        state = str(row[state_col])
        info = meta.get(state, {})
        points.append({
            "id": state, "mod": str(row["Modality"]), "x": x, "y": y,
            "cond": info.get("cond") or "NA", "pattern": info.get("pattern") or "NA",
            "trend": info.get("trend") or "NA",
        })

    ids = {p["id"] for p in points}
    if not points:
        raise ValueError("No finite embedding coordinates found.")
    if not (ids & set(traj)):
        warnings.warn("No embedding StateID matches a trajectory descriptor StateID; "
                      "the trajectory panel will be empty.")
    if lag_pairs is not None and not (ids & set(partners)):
        warnings.warn("No embedding StateID matches a lag-table state; lag partners will be empty.")

    return {
        "title": title or f"MATE interactive {method.upper()}",
        "method": method.upper(),
        "points": points,
        "traj": {k: v for k, v in traj.items() if k in ids},
        "partners": {k: [p for p in v if p["id"] in ids] for k, v in partners.items() if k in ids},
        "lagUnit": lag_unit,
        "neighbors": 5,
    }


def render_html(payload: dict, include_plotlyjs: str = "inline") -> str:
    """Return the standalone HTML page. ``include_plotlyjs``: ``"inline"`` or ``"cdn"``."""
    if include_plotlyjs == "cdn":
        script = '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>'
    elif include_plotlyjs == "inline":
        try:
            from plotly.offline import get_plotlyjs
        except ImportError as exc:  # pragma: no cover - exercised only without plotly
            raise ImportError(
                "The interactive UMAP needs plotly to embed plotly.js. "
                "Install it with: pip install plotly") from exc
        script = "<script>" + get_plotlyjs() + "</script>"
    else:
        raise ValueError("include_plotlyjs must be 'inline' or 'cdn'")
    data = json.dumps(payload, allow_nan=False).replace("</", "<\\/")
    return (_HTML.replace("__PLOTLYJS__", script)
                 .replace("__TITLE__", payload["title"])
                 .replace("__DATA__", data))


def write_interactive_umap(prefix: str = "MATE", output_html: str | None = None,
                           directory: str = ".", method: str = "umap",
                           top_partners: int = 5, include_plotlyjs: str = "inline") -> Path:
    """Read MATE's output tables for ``prefix`` and write the interactive HTML page."""
    folder = Path(directory)
    embedding = _read_csv(folder / f"{prefix}_joint_{method}_embedding.csv", f"{method} embedding table")
    descriptors = [t for t in (
        _read_csv(folder / f"{prefix}_{tag}_trajectory_descriptors.csv", f"{tag} descriptors", required=False)
        for tag in ("RNA", "MET")) if t is not None]
    if not descriptors:
        raise FileNotFoundError(f"No {prefix}_RNA/MET_trajectory_descriptors.csv found in {folder}")
    lag_pairs = _read_csv(folder / f"{prefix}_cross_omics_lag_all_pairs.csv", "lag table", required=False)
    if lag_pairs is None:
        warnings.warn("Lag table not found; the page is written without lag partners.")
    payload = build_payload(embedding, descriptors, lag_pairs, method=method, top_partners=top_partners,
                            title=f"{prefix}: interactive {method.upper()}")
    target = Path(output_html) if output_html else folder / f"{prefix}_interactive_{method}.html"
    target.write_text(render_html(payload, include_plotlyjs), encoding="utf-8")
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the interactive, lag-aware UMAP from existing MATE output files.")
    parser.add_argument("--prefix", default="MATE", help="Output prefix used for the MATE run. Default: MATE.")
    parser.add_argument("--directory", default=".", help="Folder containing the MATE outputs. Default: .")
    parser.add_argument("--method", default="umap", choices=sorted(_COORDS))
    parser.add_argument("--output", default=None, help="HTML path. Default: <prefix>_interactive_<method>.html")
    parser.add_argument("--top_partners", type=int, default=5)
    parser.add_argument("--plotlyjs", default="inline", choices=["inline", "cdn"],
                        help="inline = fully offline file (~4.5 MB); cdn = small file that needs internet.")
    args = parser.parse_args(argv)
    path = write_interactive_umap(args.prefix, args.output, args.directory, args.method,
                                  args.top_partners, args.plotlyjs)
    print(f"Wrote {path}")
    return 0


_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
__PLOTLYJS__
<style>
 body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;color:#1f2933;background:#fff}
 header{padding:10px 18px;border-bottom:1px solid #e3e7eb;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
 h1{font-size:17px;margin:0;font-weight:600}
 label{font-size:13px;color:#52606d} select{font-size:13px;padding:2px 4px}
 main{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:12px;padding:10px 14px}
 @media(max-width:900px){main{grid-template-columns:1fr}}
 #umap{height:600px} #traj{height:330px}
 .panel{font-size:13px;line-height:1.45}
 .hint{color:#7b8794;padding:30px 10px;text-align:center}
 .note{font-size:12px;color:#7b8794;margin:2px 8px}
 table{border-collapse:collapse;width:100%;margin-top:4px} th,td{text-align:left;padding:3px 6px;border-bottom:1px solid #eef0f2}
 tr.nb{cursor:pointer} tr.nb:hover{background:#f3f6f9}
 .pill{display:inline-block;padding:0 6px;border-radius:9px;background:#eef0f2;font-size:12px}
 .lag{background:#f3f8f4;border-left:3px solid #2e8b57;padding:6px 9px;margin:6px 0}
</style></head><body>
<header><h1>__TITLE__</h1>
 <label>Color by <select id="colorBy"><option>Modality</option><option>Condition</option><option>Pattern</option><option>Lag</option></select></label>
 <label><input type="checkbox" id="norm" checked> Center + L2-normalize trajectories (as in the lag search)</label>
</header>
<main>
 <div><div id="umap"></div>
  <div class="note">Circle = transcriptomics module, diamond = metabolomics module. Click a point to select it; orange rings mark its nearest modules in the embedding, the green ring its best lag partner.</div></div>
 <div>
  <div id="hint" class="hint">Click a module in the embedding to see its trajectory, lag partner and closest modules.</div>
  <div id="traj"></div>
  <div id="info" class="panel"></div>
 </div>
</main>
<script>
const D = __DATA__;
const MODCOL = {Transcriptomics:'#1f77b4', Metabolomics:'#d95f02'};
const PAL = ['#1f77b4','#d95f02','#2ca02c','#9467bd','#8c564b','#e377c2','#17becf','#bcbd22','#7f7f7f','#d62728'];
const pts = D.points, byId = {};
pts.forEach(p => { byId[p.id] = p; });
let sel = null, partnerId = null;

const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt = v => (v === null || v === undefined || isNaN(v)) ? 'NA' : (Math.round(v*1000)/1000).toString();
const symbol = p => p.mod === 'Metabolomics' ? 'diamond' : 'circle';
const topPartner = id => (D.partners[id] || [])[0] || null;
const partnerEntry = id => (D.partners[sel] || []).find(q => q.id === id) || null;

function hoverText(p) {
  const q = topPartner(p.id);
  let t = '<b>' + esc(p.id) + '</b><br>' + esc(p.mod) + ' | ' + esc(p.cond) + '<br>pattern: ' + esc(p.pattern);
  if (q) t += '<br>best partner: ' + esc(q.id) + '<br>lag: ' + fmt(q.lag) + ' ' + D.lagUnit + ' (' + esc(q.rel || 'NA') + '), sim ' + fmt(q.sim);
  return t;
}

function neighbors(id) {
  const s = byId[id];
  return pts.filter(p => p.id !== id)
    .map(p => ({p, d: Math.hypot(p.x - s.x, p.y - s.y)}))
    .sort((a, b) => a.d - b.d).slice(0, D.neighbors);
}

function baseTraces() {
  const mode = document.getElementById('colorBy').value, traces = [];
  const mk = (list, name, color, extra) => ({
    type: 'scatter', mode: 'markers', name: name, x: list.map(p => p.x), y: list.map(p => p.y),
    customdata: list.map(p => p.id), text: list.map(hoverText), hovertemplate: '%{text}<extra></extra>',
    marker: Object.assign({size: 9, symbol: list.map(symbol), color: color, line: {width: 0.6, color: '#fff'}}, extra || {})});
  if (mode === 'Lag') {
    const withLag = pts.filter(p => topPartner(p.id) && topPartner(p.id).lag !== null);
    const without = pts.filter(p => !(topPartner(p.id) && topPartner(p.id).lag !== null));
    const lags = withLag.map(p => topPartner(p.id).lag), m = Math.max(1e-9, ...lags.map(Math.abs));
    traces.push(mk(withLag, 'best-partner lag', lags, {colorscale: 'RdBu', cmin: -m, cmax: m, reversescale: true,
      colorbar: {title: 'lag (' + D.lagUnit + ')<br>+ = RNA leads', thickness: 12}}));
    if (without.length) traces.push(mk(without, 'no lag partner', '#c3c9d0'));
  } else {
    const key = {Modality: p => p.mod, Condition: p => p.cond, Pattern: p => p.pattern}[mode];
    const cats = [...new Set(pts.map(key))].sort(), color = {};
    cats.forEach((c, i) => { color[c] = (mode === 'Modality' && MODCOL[c]) || PAL[i % PAL.length]; });
    cats.forEach(c => traces.push(mk(pts.filter(p => key(p) === c), c, color[c])));
  }
  return traces;
}

function overlayTraces() {
  if (!sel) return [];
  const s = byId[sel], out = [], ring = (list, color, size) => ({
    type: 'scatter', mode: 'markers', hoverinfo: 'skip', showlegend: false,
    x: list.map(p => p.x), y: list.map(p => p.y),
    marker: {size: size, color: 'rgba(0,0,0,0)', line: {color: color, width: 2.5}}});
  out.push(ring(neighbors(sel).map(n => n.p), '#e6a100', 19));
  if (partnerId && byId[partnerId]) out.push(ring([byId[partnerId]], '#2e8b57', 24));
  out.push({type: 'scatter', mode: 'markers', hoverinfo: 'skip', showlegend: false, x: [s.x], y: [s.y],
    marker: {size: 16, symbol: 'star', color: '#111', line: {color: '#fff', width: 1}}});
  return out;
}

let first = true;
function drawUmap() {
  const layout = {margin: {l: 50, r: 10, t: 10, b: 45}, hovermode: 'closest',
    xaxis: {title: D.method + '1', zeroline: false}, yaxis: {title: D.method + '2', zeroline: false},
    legend: {orientation: 'h', y: -0.12}};
  const traces = baseTraces().concat(overlayTraces()), div = document.getElementById('umap');
  if (first) {
    first = false;
    Plotly.newPlot(div, traces, layout, {responsive: true, displaylogo: false}).then(() => {
      div.on('plotly_click', ev => { const id = ev.points && ev.points[0] && ev.points[0].customdata; if (id) select(id); });
    });
  } else { Plotly.react(div, traces, layout); }
}

function normalize(values) {
  const fin = values.filter(v => v !== null);
  if (!fin.length) return values;
  const mean = fin.reduce((a, b) => a + b, 0) / fin.length;
  const norm = Math.sqrt(fin.reduce((a, b) => a + (b - mean) * (b - mean), 0));
  return values.map(v => v === null ? null : (norm > 0 ? (v - mean) / norm : 0));
}

function positions(t) {
  if (D.lagUnit === 'steps') return t.labels.map((_, i) => i + 1);
  const num = t.labels.map(Number);
  return num.every(Number.isFinite) ? num : t.labels.map((_, i) => i + 1);
}

function drawTraj() {
  const div = document.getElementById('traj'), hint = document.getElementById('hint');
  if (!sel || !D.traj[sel]) {
    div.style.display = 'none'; hint.style.display = 'block';
    hint.textContent = sel ? 'No trajectory available for this module.' : hint.textContent;
    return;
  }
  hint.style.display = 'none'; div.style.display = 'block';
  const norm = document.getElementById('norm').checked, prep = t => norm ? normalize(t.values) : t.values;
  const s = byId[sel], T = D.traj[sel], traces = [];
  const line = (t, x, name, color, dash, w) => ({type: 'scatter', mode: 'lines+markers', name: name, x: x,
    y: prep(t), line: {color: color, width: w, dash: dash}, marker: {size: 7}, connectgaps: false});
  traces.push(line(T, positions(T), 'selected: ' + sel, MODCOL[s.mod] || '#333', 'solid', 3));
  const q = partnerId ? partnerEntry(partnerId) : null;
  if (q && D.traj[q.id]) {
    const P = D.traj[q.id], pmod = byId[q.id].mod, color = MODCOL[pmod] || '#555';
    traces.push(line(P, positions(P), 'partner: ' + q.id, color, 'solid', 2));
    if (q.lag !== null && q.lag !== 0) {
      // positive lag = transcriptomics leads, so the metabolomics curve is moved earlier (and RNA later) to align
      const shift = (s.mod === 'Transcriptomics' ? -1 : 1) * q.lag;
      traces.push(line(P, positions(P).map(v => v + shift), 'partner shifted by lag', color, 'dash', 2));
    }
  }
  const layout = {margin: {l: 55, r: 10, t: 10, b: 40}, legend: {orientation: 'h', y: -0.3},
    xaxis: {title: D.lagUnit === 'steps' ? 'measured time point' : 'time'},
    yaxis: {title: norm ? 'centered, L2-normalized value' : 'trajectory value', zeroline: true}};
  if (D.lagUnit === 'steps') { layout.xaxis.tickvals = positions(T); layout.xaxis.ticktext = T.labels; }
  Plotly.newPlot(div, traces, layout, {responsive: true, displaylogo: false});
}

function lagSentence(s, q) {
  if (!q || q.lag === null) return '';
  const who = {Transcriptomics: 'transcriptomics', Metabolomics: 'metabolomics'};
  let text;
  if (q.lag === 0) text = 'The two trajectories are best matched <b>without a shift</b> (synchronous).';
  else {
    const leader = q.lag > 0 ? 'Transcriptomics' : 'Metabolomics', follower = q.lag > 0 ? 'metabolomics' : 'transcriptomics';
    text = '<b>' + leader + ' leads</b>: ' + follower + ' follows by ' + Math.abs(q.lag) + ' ' + D.lagUnit + '.';
  }
  return '<div class="lag">' + text + '<br>similarity at best lag ' + fmt(q.sim) + ', gain over lag 0: ' + fmt(q.gain) + '</div>';
}

function drawInfo() {
  const div = document.getElementById('info');
  if (!sel) { div.innerHTML = ''; return; }
  const s = byId[sel], list = D.partners[sel] || [], q = partnerId ? partnerEntry(partnerId) : null;
  let h = '<b>' + esc(s.id) + '</b> <span class="pill">' + esc(s.mod) + '</span> <span class="pill">' + esc(s.cond) +
    '</span> <span class="pill">pattern ' + esc(s.pattern) + '</span>';
  if (list.length) {
    h += '<div style="margin-top:6px">Lag partner: <select id="partnerSel">' +
      list.map(r => '<option value="' + esc(r.id) + '"' + (r.id === partnerId ? ' selected' : '') + '>' + esc(r.id) +
        ' (lag ' + fmt(r.lag) + ', sim ' + fmt(r.sim) + ')</option>').join('') + '</select></div>' + lagSentence(s, q);
  } else { h += '<div class="lag" style="border-color:#c3c9d0;background:#f6f7f8">No lag partner found for this module.</div>'; }
  h += '<div style="margin-top:6px"><b>Closest modules in the embedding</b></div><table><tr><th>Module</th><th>Modality</th><th>Distance</th></tr>' +
    neighbors(sel).map(n => '<tr class="nb" data-id="' + esc(n.p.id) + '"><td>' + esc(n.p.id) + '</td><td>' + esc(n.p.mod) +
      '</td><td>' + fmt(n.d) + '</td></tr>').join('') + '</table>';
  div.innerHTML = h;
  const ps = document.getElementById('partnerSel');
  if (ps) ps.onchange = () => { partnerId = ps.value; refresh(); };
  div.querySelectorAll('tr.nb').forEach(tr => { tr.onclick = () => select(tr.dataset.id); });
}

function refresh() { drawUmap(); drawTraj(); drawInfo(); }
function select(id) {
  sel = id;
  const t = topPartner(id);
  partnerId = t ? t.id : null;
  refresh();
}
document.getElementById('colorBy').onchange = drawUmap;
document.getElementById('norm').onchange = drawTraj;
drawUmap();
</script></body></html>
"""

if __name__ == "__main__":  # python -m mate.interactive_umap --prefix MATE
    raise SystemExit(main())
