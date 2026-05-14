"""Render a DraftingTrace to a self-contained HTML file.

Click a claim to highlight its cited evidence. Useful for human review and
spotting "this claim cites X but actually says Y" failure modes.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from .trace import DraftingTrace


_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Drafting trace {trace_id}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif;
          max-width: 1100px; margin: 2rem auto; padding: 0 1rem; color: #1a1a1a; }}
  h1 {{ font-size: 1.4rem; }}
  h2 {{ font-size: 1.1rem; margin-top: 2rem; border-bottom: 1px solid #ddd;
        padding-bottom: 0.3rem; }}
  .task {{ background: #f5f5f5; padding: 0.8rem 1rem; border-left: 3px solid #444;
           border-radius: 4px; }}
  .summary {{ background: #eef6ff; padding: 0.6rem 1rem; border-radius: 4px;
              font-size: 0.9rem; }}
  .claim {{ padding: 0.6rem 0.8rem; margin: 0.4rem 0; border-radius: 4px;
            cursor: pointer; border: 1px solid #ddd; transition: background 0.1s; }}
  .claim:hover {{ background: #fafafa; }}
  .claim.active {{ background: #fff8dc; border-color: #d4a017; }}
  .claim .meta {{ font-size: 0.78rem; color: #666; margin-top: 0.3rem; }}
  .verdict-supported {{ border-left: 4px solid #2a9d4a; }}
  .verdict-partial    {{ border-left: 4px solid #d4a017; }}
  .verdict-unsupported{{ border-left: 4px solid #c0392b; }}
  .verdict-no_evidence{{ border-left: 4px solid #888; }}
  .evidence {{ padding: 0.6rem 0.8rem; margin: 0.4rem 0; border: 1px solid #ddd;
               border-radius: 4px; font-size: 0.9rem; }}
  .evidence.highlighted {{ background: #fff8dc; border-color: #d4a017; }}
  .evidence .header {{ font-size: 0.78rem; color: #555; margin-bottom: 0.3rem;
                       font-family: ui-monospace, Menlo, monospace; }}
  .evidence pre {{ white-space: pre-wrap; word-break: break-word; margin: 0;
                   font-family: inherit; }}
  .pill {{ display: inline-block; padding: 0.1rem 0.4rem; border-radius: 3px;
           background: #eee; font-size: 0.75rem; margin-right: 0.3rem; }}
  .ungrounded {{ color: #c0392b; font-weight: 600; }}
</style>
</head>
<body>
<h1>Drafting trace <code>{trace_id}</code></h1>
<div class="task"><strong>Task:</strong> {task}</div>

<h2>Queries used</h2>
<ul>{queries_html}</ul>

{summary_html}

<h2>Draft (click a claim to highlight evidence)</h2>
<div id="claims">{claims_html}</div>

<h2>Evidence</h2>
<div id="evidence">{evidence_html}</div>

<script>
const claimEvidence = {claim_evidence_map_json};
document.querySelectorAll('.claim').forEach(el => {{
  el.addEventListener('click', () => {{
    document.querySelectorAll('.claim.active').forEach(e => e.classList.remove('active'));
    document.querySelectorAll('.evidence.highlighted').forEach(e => e.classList.remove('highlighted'));
    el.classList.add('active');
    const ids = claimEvidence[el.dataset.claimIdx] || [];
    ids.forEach(id => {{
      const ev = document.getElementById('ev-' + id);
      if (ev) ev.classList.add('highlighted');
    }});
  }});
}});
</script>
</body>
</html>
"""


def render_trace_to_html(trace: DraftingTrace, output_path: Path) -> Path:
    """Write a self-contained HTML viewer for a trace."""
    # Build evidence HTML
    evidence_blocks = []
    for ev in trace.evidence:
        eid = ev["id"]
        header = (
            f"[{eid}] source={ev.get('source','')} "
            f"page={ev.get('page')} type={ev.get('block_type','')} "
            f"score={ev.get('score',0):.3f}"
        )
        headings = ev.get("headings") or ""
        if headings:
            header += f"<br/>section: {html.escape(headings)}"
        body = html.escape(ev.get("text", ""))
        evidence_blocks.append(
            f'<div class="evidence" id="ev-{html.escape(eid)}">'
            f'<div class="header">{header}</div>'
            f'<pre>{body}</pre></div>'
        )

    # Build claims HTML + the click→evidence map
    audit_by_idx: dict[int, dict] = {}
    if trace.audit and trace.audit.get("audited"):
        for i, a in enumerate(trace.audit["audited"]):
            audit_by_idx[i] = a

    claim_blocks = []
    claim_evidence_map: dict[str, list[str]] = {}
    for i, c in enumerate(trace.draft.get("claims", [])):
        valid = c.get("valid_citations", [])
        invalid = c.get("invalid_citations", [])
        verdict = (audit_by_idx.get(i) or {}).get("verdict") or "no_audit"
        rationale = (audit_by_idx.get(i) or {}).get("rationale", "")

        verdict_cls = f"verdict-{verdict}" if verdict != "no_audit" else ""
        pills = []
        for cid in valid:
            pills.append(f'<span class="pill">{html.escape(cid)}</span>')
        if invalid:
            pills.append(
                f'<span class="pill ungrounded">invalid: '
                f'{html.escape(",".join(invalid))}</span>'
            )
        if not valid:
            pills.append('<span class="pill ungrounded">UNGROUNDED</span>')

        meta_bits = [
            f"confidence: {html.escape(c.get('confidence', ''))}",
        ]
        if verdict != "no_audit":
            meta_bits.append(f"audit: <strong>{verdict}</strong>")
            if rationale:
                meta_bits.append(f"— {html.escape(rationale)}")

        claim_blocks.append(
            f'<div class="claim {verdict_cls}" data-claim-idx="{i}">'
            f'<div>{html.escape(c.get("text", ""))}</div>'
            f'<div class="meta">{" ".join(pills)} · '
            f'{" · ".join(meta_bits)}</div>'
            f"</div>"
        )
        claim_evidence_map[str(i)] = valid

    # Summary
    summary_html = ""
    if trace.audit and trace.audit.get("summary"):
        s = trace.audit["summary"]
        summary_html = (
            '<h2>Audit summary</h2>'
            f'<div class="summary">'
            f"Faithfulness: <strong>{s.get('faithfulness_score', 0):.0%}</strong> "
            f"({s.get('supported', 0)}/{s.get('total', 0)} supported, "
            f"{s.get('partial', 0)} partial, "
            f"{s.get('unsupported', 0)} unsupported, "
            f"{s.get('no_evidence', 0)} no-evidence)"
            f"</div>"
        )

    queries_html = "".join(
        f"<li>{html.escape(q)}</li>" for q in trace.queries_used
    )

    out = _TEMPLATE.format(
        trace_id=html.escape(trace.trace_id),
        task=html.escape(trace.task),
        queries_html=queries_html or "<li><em>(none)</em></li>",
        summary_html=summary_html,
        claims_html="".join(claim_blocks) or "<em>No claims produced.</em>",
        evidence_html="".join(evidence_blocks) or "<em>No evidence.</em>",
        claim_evidence_map_json=json.dumps(claim_evidence_map),
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(out, encoding="utf-8")
    return output_path