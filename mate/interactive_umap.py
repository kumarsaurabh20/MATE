"""Interactive offline synchronous and lag-aware UMAP viewers for MATE."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


INSTALL_HINT = 'pip install -e ".[interactive]"'


def _validate_threshold(name: str, value: float) -> float:
    """Return value as float; raise ValueError unless it is a number in [0, 1]."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number between 0 and 1, got {value!r}")
    if not 0.0 <= number <= 1.0:  # NaN fails this comparison too
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}")
    return number


def _find_first_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _locate_umap_table(output_prefix: str) -> str:
    """Locate the joint UMAP coordinates CSV written by run_joint_embedding."""
    candidates = [
        f"{output_prefix}_joint_umap_coordinates.csv",
        f"{output_prefix}_umap_coordinates.csv",
        f"{output_prefix}_joint_umap.csv",
        f"{output_prefix}_umap.csv",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path

    # Never pick the continuous-grid embedding (<prefix>_continuous_*): its rows
    # are modelled grid curves, not the observed module fingerprints.
    matches = sorted(
        m for m in glob.glob(f"{output_prefix}*umap*.csv") if "_continuous_" not in os.path.basename(m)
    )
    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not find a UMAP coordinates CSV for prefix '{output_prefix}'. "
        "Run MATE with --embedding_method umap (or --interactive_umap), or pass --umap_csv."
    )


def _parse_members(raw: Any) -> List[str]:
    if pd.isna(raw):
        return []
    text = str(raw).strip()
    if not text:
        return []
    return [tok.strip() for tok in re.split(r"[,;\s|]+", text) if tok.strip()]


def _extract_time_columns(df: pd.DataFrame) -> List[Tuple[str, str]]:
    """Return ordered (column_name, label) pairs for trajectory time points."""
    pattern = re.compile(r"^T(\d+)_(.+)$")
    found: List[Tuple[int, str, str]] = []
    for col in df.columns:
        m = pattern.match(str(col))
        if m:
            found.append((int(m.group(1)), col, m.group(2)))
    found.sort(key=lambda item: item[0])
    return [(col, lbl) for _, col, lbl in found]


def _build_member_lookup(
    transcript_clusters: Optional[pd.DataFrame],
    metabolite_clusters: Optional[pd.DataFrame],
) -> Dict[str, List[str]]:
    """Map module ID -> list of gene/metabolite member IDs."""
    lookup: Dict[str, List[str]] = {}
    for df in (transcript_clusters, metabolite_clusters):
        if df is None or df.empty:
            continue
        id_col = _find_first_column(df, ["ID", "Cluster", "Module", "module_id"])
        mem_col = _find_first_column(df, ["Members", "members", "Features", "features"])
        if not id_col or not mem_col:
            continue
        for _, row in df.iterrows():
            mod_id = str(row[id_col]).strip()
            lookup[mod_id] = _parse_members(row[mem_col])
    return lookup


def _prepare_payload(
    umap_df: pd.DataFrame,
    all_pairs: pd.DataFrame,
    transcript_desc: pd.DataFrame,
    metabolite_desc: pd.DataFrame,
    member_lookup: Dict[str, List[str]],
) -> Dict[str, Any]:
    """Assemble JSON-serializable nodes and cross-omics edges."""
    id_col = _find_first_column(umap_df, ["ID", "Module", "Cluster"])
    x_col = _find_first_column(umap_df, ["UMAP1", "UMAP_1", "Dim1", "x"])
    y_col = _find_first_column(umap_df, ["UMAP2", "UMAP_2", "Dim2", "y"])
    if not (id_col and x_col and y_col):
        raise ValueError(
            f"UMAP table is missing required ID/coordinate columns. Found: {list(umap_df.columns)}"
        )

    cond_col = _find_first_column(umap_df, ["condition", "Condition"])
    mod_col = _find_first_column(umap_df, ["modality", "Modality", "Omics"])
    pat_col = _find_first_column(umap_df, ["Pattern", "ResponseStatePattern"])
    members_col = _find_first_column(umap_df, ["Members", "members", "Features", "features"])

    # Index descriptors by (ID, condition) and fallback by ID
    desc_frames = [d for d in (transcript_desc, metabolite_desc) if d is not None and not d.empty]
    desc_all = pd.concat(desc_frames, ignore_index=True) if desc_frames else pd.DataFrame()
    time_cols = _extract_time_columns(desc_all) if not desc_all.empty else []
    time_labels = [lbl for _, lbl in time_cols]

    desc_by_key: Dict[Tuple[str, str], pd.Series] = {}
    desc_by_id: Dict[str, pd.Series] = {}
    if not desc_all.empty:
        d_id_col = _find_first_column(desc_all, ["ID", "Module", "Cluster"])
        d_cond_col = _find_first_column(desc_all, ["condition", "Condition"])
        if d_id_col:
            for _, row in desc_all.iterrows():
                mid = str(row[d_id_col]).strip()
                cond = str(row[d_cond_col]).strip() if d_cond_col and pd.notna(row[d_cond_col]) else "All"
                desc_by_key[(mid, cond)] = row
                desc_by_id.setdefault(mid, row)

    nodes: List[Dict[str, Any]] = []
    for idx, row in umap_df.iterrows():
        mid = str(row[id_col]).strip()
        cond = str(row[cond_col]).strip() if cond_col and pd.notna(row[cond_col]) else "All"
        modality = (
            str(row[mod_col]).strip()
            if mod_col and pd.notna(row[mod_col])
            else ("Transcriptomics" if mid.startswith("RNA") else "Metabolomics")
        )
        # UMAP IDs may append the condition, while cross-omics edge IDs do not.
        module_id = mid
        condition_suffix = f"::{cond}"
        if cond != "All" and mid.endswith(condition_suffix):
            module_id = mid[:-len(condition_suffix)]

        desc = desc_by_key.get((mid, cond), desc_by_id.get(module_id, desc_by_id.get(mid)))

        pattern = (
            str(row[pat_col])
            if pat_col and pd.notna(row[pat_col])
            else (str(desc["Pattern"]) if desc is not None and "Pattern" in desc and pd.notna(desc["Pattern"]) else "Unknown")
        )

        def _num(col_name: str) -> Optional[float]:
            if desc is not None and col_name in desc and pd.notna(desc[col_name]):
                try:
                    return round(float(desc[col_name]), 4)
                except (TypeError, ValueError):
                    return None
            return None

        traj_vals: List[Optional[float]] = []
        if desc is not None and time_cols:
            for tc, _ in time_cols:
                val = desc[tc] if tc in desc else None
                traj_vals.append(round(float(val), 4) if pd.notna(val) else None)

        nodes.append(
            {
                "key": f"{mid}||{cond}",
                "idx": int(idx),
                "id": mid,
                "module_id": module_id,
                "condition": cond,
                "modality": modality,
                "x": round(float(row[x_col]), 5),
                "y": round(float(row[y_col]), 5),
                "pattern": pattern,
                "peak": _num("Peak"),
                "auc": _num("AUC"),
                "dynamic_range": _num("DynamicRange"),
                "response_timing": (
                    str(desc["ResponseTiming"])
                    if desc is not None and "ResponseTiming" in desc and pd.notna(desc["ResponseTiming"])
                    else "N/A"
                ),
                "members": (
                    _parse_members(row[members_col])
                    if members_col and pd.notna(row[members_col]) and _parse_members(row[members_col])
                    else member_lookup.get(module_id, member_lookup.get(mid, []))
                ),
                "trajectory": traj_vals,
            }
        )

    edges: List[Dict[str, Any]] = []
    if all_pairs is not None and not all_pairs.empty:
        c_col = _find_first_column(all_pairs, ["Condition", "condition"])
        r_col = _find_first_column(all_pairs, ["TranscriptModule", "RNA_Module"])
        m_col = _find_first_column(all_pairs, ["MetaboliteModule", "MET_Module"])
        if r_col and m_col:
            for _, row in all_pairs.iterrows():
                def _edge_float(name, default: float = 0.0) -> float:
                    candidates = name if isinstance(name, (list, tuple)) else [name]
                    col = _find_first_column(all_pairs, candidates)
                    if col and pd.notna(row[col]):
                        try:
                            return round(float(row[col]), 4)
                        except (TypeError, ValueError):
                            return default
                    return default

                rel_col = _find_first_column(all_pairs, ["RelationshipType"])
                edges.append(
                    {
                        "condition": str(row[c_col]).strip() if c_col and pd.notna(row[c_col]) else "All",
                        "rna": str(row[r_col]).strip(),
                        "met": str(row[m_col]).strip(),
                        "lag0": _edge_float(["Similarity_Lag0", "Lag0Similarity"]),
                        "best_lag_sim": _edge_float("BestLagSimilarity"),
                        "best_lag_steps": int(round(_edge_float("BestLagSteps", 0.0))),
                        "best_lag_time": _edge_float("BestLagTimeMedian"),
                        "rmse": _edge_float("BestLagRMSE"),
                        "gain": _edge_float("SimilarityGain"),
                        "rel_type": str(row[rel_col]) if rel_col and pd.notna(row[rel_col]) else "Unknown",
                    }
                )

    return {
        "time_labels": time_labels,
        "nodes": nodes,
        "edges": edges,
    }


def _require_plotly() -> None:
    try:
        import plotly  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"plotly is required for --interactive_umap. Install it with: {INSTALL_HINT}"
        ) from exc


def _get_plotly_js() -> str:
    try:
        from plotly.offline import get_plotlyjs

        return get_plotlyjs()
    except ImportError as exc:
        raise ImportError(
            f"plotly is required for --interactive_umap. Install it with: {INSTALL_HINT}"
        ) from exc


def _render_html(payload: Dict[str, Any], mode: str, default_threshold: float, title: str) -> str:
    plotly_js = _get_plotly_js()
    data_json = json.dumps(
        {
            "mode": mode,
            "default_threshold": default_threshold,
            "time_labels": payload["time_labels"],
            "nodes": payload["nodes"],
            "edges": payload["edges"],
        }
    )

    data_json = data_json.replace("</", "<\\/")  # keep IDs from closing the <script> tag
    is_lag = mode == "lag_aware"
    metric_label = "|BestLagSimilarity|" if is_lag else "|Lag0Similarity|"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<script>{plotly_js}</script>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
  header {{ background: #ffffff; border-bottom: 1px solid #e2e8f0; padding: 12px 20px; display: flex; justify-content: space-between; align-items: center; }}
  header h1 {{ margin: 0; font-size: 18px; }}
  .badge {{ background: #e0f2fe; color: #0369a1; padding: 4px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; }}
  .controls {{ background: #ffffff; border-bottom: 1px solid #e2e8f0; padding: 10px 20px; display: flex; flex-wrap: wrap; gap: 16px; align-items: center; font-size: 13px; }}
  .controls label {{ font-weight: 600; margin-right: 6px; }}
  .controls input[type="text"] {{ padding: 5px 8px; border: 1px solid #cbd5e1; border-radius: 6px; width: 230px; }}
  .controls select {{ padding: 5px 8px; border: 1px solid #cbd5e1; border-radius: 6px; }}
  .layout {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 14px; padding: 14px 20px; height: calc(100vh - 120px); box-sizing: border-box; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; display: flex; flex-direction: column; overflow: hidden; }}
  .right-col {{ display: grid; grid-template-rows: 1.15fr 1fr; gap: 14px; overflow: hidden; }}
  #umap-plot {{ flex: 1; min-height: 400px; }}
  #traj-plot {{ flex: 1; min-height: 220px; }}
  .summary-header {{ font-size: 14px; font-weight: 700; margin-bottom: 6px; }}
  .meta-line {{ font-size: 12px; color: #475569; margin-bottom: 8px; }}
  .table-wrap {{ flex: 1; overflow-y: auto; border: 1px solid #e2e8f0; border-radius: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid #f1f5f9; text-align: left; }}
  th {{ background: #f8fafc; position: sticky; top: 0; font-weight: 600; }}
  tr.clickable:hover {{ background: #eff6ff; cursor: pointer; }}
  tr.active-row {{ background: #dbeafe; font-weight: 600; }}
  .hint {{ color: #64748b; font-size: 12px; margin-top: 8px; }}
  @media (max-width: 900px) {{
    .layout {{ grid-template-columns: 1fr; height: auto; }}
    .right-col {{ grid-template-rows: auto; }}
    #umap-plot {{ min-height: 360px; }}
    #traj-plot {{ min-height: 280px; }}
    .table-wrap {{ max-height: 260px; }}
  }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <span class="badge">{"Lag-Aware View" if is_lag else "Synchronous View (Lag 0)"}</span>
</header>

<div class="controls">
  <div>
    <label for="feature-search">Gene / Metabolite / Module:</label>
    <input id="feature-search" type="text" list="feature-list" placeholder="e.g. Solyc12g100270 or RNA_..." />
    <datalist id="feature-list"></datalist>
  </div>
  <div>
    <label for="color-by">Color by:</label>
    <select id="color-by">
      <option value="modality">Modality</option>
      <option value="condition">Condition</option>
      <option value="pattern">Trajectory Pattern</option>
    </select>
  </div>
  <div>
    <label for="threshold-slider">Min {metric_label}: <span id="threshold-val">{default_threshold:.2f}</span></label>
    <input id="threshold-slider" type="range" min="0" max="1" step="0.05" value="{default_threshold:.2f}" />
  </div>
  <span class="hint" id="search-status" role="status" style="margin:0;"></span>
  <button id="reset-btn" style="padding:5px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;cursor:pointer;">Reset</button>
</div>

<div class="layout">
  <div class="card">
    <div id="umap-plot"></div>
  </div>
  <div class="right-col">
    <div class="card">
      <div class="summary-header" id="summary-title">Click a module or search a gene/metabolite</div>
      <div class="meta-line" id="summary-meta">Related modules passing the similarity threshold will highlight automatically on the UMAP.</div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Related Module</th>
              <th>Lag0 Sim</th>
              <th>BestLag Sim</th>
              <th>Gain</th>
              <th>Lag Steps</th>
              <th>RMSE</th>
              <th>Type</th>
            </tr>
          </thead>
          <tbody id="related-tbody"></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <div id="traj-plot"></div>
      <div class="hint" id="traj-note">Sign convention: positive lag = transcriptomics leads metabolomics.</div>
    </div>
  </div>
</div>

<script>
const DATA = {data_json};
const NODES = DATA.nodes;
const EDGES = DATA.edges;
const MODE = DATA.mode;
const TIME_LABELS = DATA.time_labels;

let selectedKey = null;
let selectedPartnerKey = null;
let colorBy = "modality";
let threshold = DATA.default_threshold;

const esc = s => String(s).replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));
const nodeByKey = new Map(NODES.map(n => [n.key, n]));

function getPartnerModuleId(edge, node) {{
  return edge.rna === node.module_id ? edge.met : edge.rna;
}}

function getPartnerNodeKey(edge, node) {{
  const partnerId = getPartnerModuleId(edge, node);
  const partner = NODES.find(
    n => n.module_id === partnerId && n.condition === node.condition
  );
  return partner ? partner.key : null;
}}

// Populate search datalist with module IDs and all unique gene/metabolite members
const datalist = document.getElementById("feature-list");
const seenTerms = new Set();
NODES.forEach(n => {{
  if (!seenTerms.has(n.id)) {{
    seenTerms.add(n.id);
    const opt = document.createElement("option");
    opt.value = n.id;
    datalist.appendChild(opt);
  }}
  (n.members || []).forEach(m => {{
    if (!seenTerms.has(m)) {{
      seenTerms.add(m);
      const opt = document.createElement("option");
      opt.value = m;
      datalist.appendChild(opt);
    }}
  }});
}});

function getRelatedEdges(node) {{
  if (!node) return [];
  return EDGES.filter(e => {{
    if (e.condition !== node.condition && node.condition !== "All" && e.condition !== "All") return false;
    const isMatch = (e.rna === node.module_id || e.met === node.module_id);
    if (!isMatch) return false;
    const score = MODE === "lag_aware" ? Math.abs(e.best_lag_sim) : Math.abs(e.lag0);
    return score >= threshold;
  }}).sort((a, b) => {{
    const sa = MODE === "lag_aware" ? Math.abs(a.best_lag_sim) : Math.abs(a.lag0);
    const sb = MODE === "lag_aware" ? Math.abs(b.best_lag_sim) : Math.abs(b.lag0);
    return sb - sa;
  }});
}}

function renderUMAP() {{
  if (!NODES.length) {{
    document.getElementById("umap-plot").innerHTML = '<p class="hint">No modules found in the UMAP table.</p>';
    return;
  }}
  const selectedNode = selectedKey ? nodeByKey.get(selectedKey) : null;
  const relEdges = getRelatedEdges(selectedNode);
  const relKeys = new Set(
    relEdges.map(e => getPartnerNodeKey(e, selectedNode)).filter(Boolean)
  );

  const groups = new Map();
  NODES.forEach(n => {{
    const g = n[colorBy] || "Unknown";
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(n);
  }});

  const traces = [];
  for (const [gName, gNodes] of groups.entries()) {{
    traces.push({{
      type: "scatter",
      mode: "markers",
      name: gName,
      x: gNodes.map(n => n.x),
      y: gNodes.map(n => n.y),
      customdata: gNodes.map(n => n.key),
      text: gNodes.map(n => `${{n.id}} (${{n.condition}})<br>Modality: ${{n.modality}}<br>Pattern: ${{n.pattern}}<br>Members: ${{n.members.length}}`),
      hoverinfo: "text",
      marker: {{
        size: gNodes.map(n => n.key === selectedKey ? 18 : (relKeys.has(n.key) ? 14 : 9)),
        symbol: gNodes.map(n => n.key === selectedKey ? "star" : (n.modality.toLowerCase().includes("met") ? "diamond" : "circle")),
        opacity: gNodes.map(n => !selectedKey ? 0.88 : (n.key === selectedKey || relKeys.has(n.key) ? 1.0 : 0.16)),
        line: {{
          width: gNodes.map(n => (n.key === selectedKey || relKeys.has(n.key)) ? 2 : 0.5),
          color: gNodes.map(n => n.key === selectedKey ? "#000000" : "#1e293b")
        }}
      }}
    }});
  }}

  const layout = {{
    margin: {{ t: 20, r: 10, b: 40, l: 45 }},
    xaxis: {{ title: "UMAP 1", zeroline: false }},
    yaxis: {{ title: "UMAP 2", zeroline: false }},
    legend: {{ orientation: "h", y: -0.15 }},
    hovermode: "closest"
  }};

  Plotly.react("umap-plot", traces, layout, {{ responsive: true }});
}}

function renderSummaryAndTrajectory() {{
  const titleEl = document.getElementById("summary-title");
  const metaEl = document.getElementById("summary-meta");
  const tbody = document.getElementById("related-tbody");
  tbody.innerHTML = "";

  const node = selectedKey ? nodeByKey.get(selectedKey) : null;
  if (!node) {{
    titleEl.textContent = "Click a module or search a gene/metabolite";
    metaEl.textContent = "Related modules passing the similarity threshold will highlight automatically on the UMAP.";
    Plotly.react("traj-plot", [], {{ title: "Select a module to view trajectory" }});
    return;
  }}

  const relEdges = getRelatedEdges(node);
  titleEl.textContent = `${{node.id}} (${{node.modality}} | ${{node.condition}})`;
  const memPreview = node.members.slice(0, 8).join(", ") + (node.members.length > 8 ? ` ... (+${{node.members.length - 8}})` : "");
  metaEl.innerHTML = `Pattern: <b>${{esc(node.pattern)}}</b> | Peak: <b>${{node.peak ?? "N/A"}}</b> | AUC: <b>${{node.auc ?? "N/A"}}</b> | Related (>= ${{threshold.toFixed(2)}}): <b>${{relEdges.length}}</b><br>Members: ${{esc(memPreview) || "N/A"}}`;

  if (!relEdges.length) {{
    tbody.innerHTML = `<tr><td colspan="7" style="color:#64748b;">No related modules pass threshold >= ${{threshold.toFixed(2)}}.</td></tr>`;
    renderTrajectory(node, null, null);
    return;
  }}

  if (!selectedPartnerKey || !relEdges.some(e => getPartnerNodeKey(e, node) === selectedPartnerKey)) {{
    selectedPartnerKey = getPartnerNodeKey(relEdges[0], node);
  }}

  let activeEdge = relEdges[0];
  relEdges.forEach(e => {{
    const partnerId = getPartnerModuleId(e, node);
    const pKey = getPartnerNodeKey(e, node);
    if (!pKey) return;
    const tr = document.createElement("tr");
    tr.className = "clickable" + (pKey === selectedPartnerKey ? " active-row" : "");
    if (pKey === selectedPartnerKey) activeEdge = e;
    tr.innerHTML = `
      <td>${{esc(partnerId)}}</td>
      <td>${{e.lag0.toFixed(3)}}</td>
      <td>${{e.best_lag_sim.toFixed(3)}}</td>
      <td>${{e.gain.toFixed(3)}}</td>
      <td>${{e.best_lag_steps}}</td>
      <td>${{e.rmse.toFixed(3)}}</td>
      <td>${{esc(e.rel_type)}}</td>
    `;
    tr.addEventListener("click", () => {{
      selectedPartnerKey = pKey;
      renderSummaryAndTrajectory();
    }});
    tbody.appendChild(tr);
  }});

  renderTrajectory(node, nodeByKey.get(selectedPartnerKey) || null, activeEdge);
}}

function renderTrajectory(node, partner, edge) {{
  document.getElementById("traj-note").textContent =
    "Sign convention: positive lag = transcriptomics leads metabolomics." +
    (MODE === "lag_aware" && edge
      ? ` Best lag for this pair: ${{edge.best_lag_steps}} step(s)` + (edge.best_lag_steps === 0 ? " (no shift applied)." : ".")
      : "");
  const traces = [];
  if (node && node.trajectory.length) {{
    traces.push({{
      type: "scatter",
      mode: "lines+markers",
      name: `${{node.id}} (Selected)`,
      x: TIME_LABELS,
      y: node.trajectory,
      line: {{ width: 3, color: "#2563eb" }}
    }});
  }}
  if (partner && partner.trajectory.length) {{
    traces.push({{
      type: "scatter",
      mode: "lines+markers",
      name: `${{partner.id}} (Measured)`,
      x: TIME_LABELS,
      y: partner.trajectory,
      line: {{ width: 2.5, color: "#dc2626" }}
    }});

    if (MODE === "lag_aware" && edge && edge.best_lag_steps !== 0) {{
      // Positive lag = transcriptomics leads metabolomics
      const shift = edge.best_lag_steps;
      const isPartnerMet = partner.id === edge.met;
      const shiftedY = partner.trajectory.map((_, i) => {{
        const srcIdx = isPartnerMet ? i + shift : i - shift;
        return (srcIdx >= 0 && srcIdx < partner.trajectory.length) ? partner.trajectory[srcIdx] : null;
      }});
      traces.push({{
        type: "scatter",
        mode: "lines+markers",
        name: `${{partner.id}} (shifted ${{Math.abs(shift)}} step(s) to align)`,
        x: TIME_LABELS,
        y: shiftedY,
        line: {{ width: 2, dash: "dot", color: "#16a34a" }}
      }});
    }}
  }}

  Plotly.react("traj-plot", traces, {{
    margin: {{ t: 30, r: 15, b: 35, l: 45 }},
    title: {{ text: partner ? `Trajectory: ${{node.id}} vs ${{partner.id}}` : `Trajectory: ${{node.id}}`, font: {{ size: 13 }} }},
    xaxis: {{ title: "Time" }},
    yaxis: {{ title: "Response" }},
    legend: {{ orientation: "h", y: -0.25 }}
  }}, {{ responsive: true }});
}}

function updateAll() {{
  renderUMAP();
  renderSummaryAndTrajectory();
}}

// Events
const umapDiv = document.getElementById("umap-plot");
updateAll();

if (NODES.length) {{
  umapDiv.on("plotly_click", ev => {{
    if (ev.points && ev.points.length) {{
      selectedKey = ev.points[0].customdata;
      selectedPartnerKey = null;
      updateAll();
    }}
  }});
}}

document.getElementById("color-by").addEventListener("change", e => {{
  colorBy = e.target.value;
  renderUMAP();
}});

document.getElementById("threshold-slider").addEventListener("input", e => {{
  threshold = parseFloat(e.target.value);
  document.getElementById("threshold-val").textContent = threshold.toFixed(2);
  updateAll();
}});

const searchEl = document.getElementById("feature-search");
const statusEl = document.getElementById("search-status");
function findNode(q) {{
  const exact = NODES.find(n => n.id.toLowerCase() === q || (n.members || []).some(m => m.toLowerCase() === q));
  if (exact) return exact;
  return NODES.find(n => n.id.toLowerCase().includes(q) || (n.members || []).some(m => m.toLowerCase().includes(q)));
}}
function runSearch() {{
  const raw = searchEl.value.trim();
  statusEl.textContent = "";
  if (!raw) return;
  const hit = findNode(raw.toLowerCase());
  if (!hit) {{
    statusEl.textContent = `No module, gene or metabolite matches "${{raw}}".`;
    return;
  }}
  selectedKey = hit.key;
  selectedPartnerKey = null;
  statusEl.textContent = `Found in module ${{hit.id}} (${{hit.condition}}).`;
  updateAll();
}}
searchEl.addEventListener("change", runSearch);
searchEl.addEventListener("keydown", e => {{ if (e.key === "Enter") runSearch(); }});

document.getElementById("reset-btn").addEventListener("click", () => {{
  selectedKey = null;
  selectedPartnerKey = null;
  colorBy = "modality";
  threshold = DATA.default_threshold;
  document.getElementById("color-by").value = "modality";
  document.getElementById("threshold-slider").value = threshold.toFixed(2);
  document.getElementById("threshold-val").textContent = threshold.toFixed(2);
  searchEl.value = "";
  statusEl.textContent = "";
  updateAll();
}});
</script>
</body>
</html>
"""


def build_interactive_umap_views(
    output_prefix: str,
    all_pairs: Optional[pd.DataFrame] = None,
    transcript_desc: Optional[pd.DataFrame] = None,
    metabolite_desc: Optional[pd.DataFrame] = None,
    transcript_clusters: Optional[pd.DataFrame] = None,
    metabolite_clusters: Optional[pd.DataFrame] = None,
    umap_csv: Optional[str] = None,
    sync_threshold: float = 0.50,
    lag_threshold: float = 0.50,
) -> Dict[str, str]:
    """Generate standalone synchronous and lag-aware interactive UMAP HTML files."""
    _require_plotly()  # fail fast, before any file is read
    sync_threshold = _validate_threshold("sync_threshold", sync_threshold)
    lag_threshold = _validate_threshold("lag_threshold", lag_threshold)

    umap_path = umap_csv or _locate_umap_table(output_prefix)
    if not os.path.isfile(umap_path):
        raise FileNotFoundError(f"UMAP coordinates file not found: {umap_path}")
    print(f"Interactive UMAP: using coordinates from {umap_path}")
    umap_df = pd.read_csv(umap_path)

    if transcript_desc is None and os.path.isfile(f"{output_prefix}_RNA_trajectory_descriptors.csv"):
        transcript_desc = pd.read_csv(f"{output_prefix}_RNA_trajectory_descriptors.csv")
    if metabolite_desc is None and os.path.isfile(f"{output_prefix}_MET_trajectory_descriptors.csv"):
        metabolite_desc = pd.read_csv(f"{output_prefix}_MET_trajectory_descriptors.csv")
    if transcript_clusters is None and os.path.isfile(f"{output_prefix}_RNA_modules.csv"):
        transcript_clusters = pd.read_csv(f"{output_prefix}_RNA_modules.csv")
    if metabolite_clusters is None and os.path.isfile(f"{output_prefix}_MET_modules.csv"):
        metabolite_clusters = pd.read_csv(f"{output_prefix}_MET_modules.csv")

    if all_pairs is None:
        for cand in (
            f"{output_prefix}_cross_omics_lag_all_pairs.csv",
            f"{output_prefix}_cross_omics_lag_top_pairs.csv",
        ):
            if os.path.isfile(cand):
                all_pairs = pd.read_csv(cand)
                break

    member_lookup = _build_member_lookup(transcript_clusters, metabolite_clusters)
    payload = _prepare_payload(
        umap_df=umap_df,
        all_pairs=all_pairs if all_pairs is not None else pd.DataFrame(),
        transcript_desc=transcript_desc if transcript_desc is not None else pd.DataFrame(),
        metabolite_desc=metabolite_desc if metabolite_desc is not None else pd.DataFrame(),
        member_lookup=member_lookup,
    )

    sync_path = f"{output_prefix}_interactive_umap_synchronous.html"
    lag_path = f"{output_prefix}_interactive_umap_lag_aware.html"

    out_dir = os.path.dirname(sync_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(sync_path, "w", encoding="utf-8") as fh:
        fh.write(_render_html(payload, "synchronous", sync_threshold, "MATE — Interactive Synchronous UMAP"))

    with open(lag_path, "w", encoding="utf-8") as fh:
        fh.write(_render_html(payload, "lag_aware", lag_threshold, "MATE — Interactive Lag-Aware UMAP"))

    return {"synchronous": sync_path, "lag_aware": lag_path}


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Build standalone synchronous and lag-aware interactive UMAP HTML files from MATE outputs."
    )
    parser.add_argument("--prefix", default="MATE", help="Output prefix used in the MATE run.")
    parser.add_argument("--umap_csv", default=None, help="Optional explicit path to UMAP coordinates CSV.")
    # Same flag names as the main MATE CLI; the short forms stay as aliases.
    parser.add_argument(
        "--umap_sync_threshold", "--sync_threshold", dest="sync_threshold",
        default=0.50, type=float, help="|Lag0Similarity| threshold (0-1). Default: 0.50.",
    )
    parser.add_argument(
        "--umap_lag_threshold", "--lag_threshold", dest="lag_threshold",
        default=0.50, type=float, help="|BestLagSimilarity| threshold (0-1). Default: 0.50.",
    )
    args = parser.parse_args()

    try:
        outputs = build_interactive_umap_views(
            output_prefix=args.prefix,
            umap_csv=args.umap_csv,
            sync_threshold=args.sync_threshold,
            lag_threshold=args.lag_threshold,
        )
    except (ImportError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}")
    print(f"Wrote synchronous HTML: {outputs['synchronous']}")
    print(f"Wrote lag-aware HTML:   {outputs['lag_aware']}")


if __name__ == "__main__":
    _cli()