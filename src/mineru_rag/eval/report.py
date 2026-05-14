"""Render eval runs as console / markdown / HTML."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table


# --------------------------------------------------------------------------- #
# Console
# --------------------------------------------------------------------------- #


_CATEGORY_COLORS = {
    "supported": "green",
    "partial": "yellow",
    "unsupported": "red",
    "uncited": "magenta",
}


def print_run_to_console(run: dict[str, Any], console: Console | None = None) -> None:
    """Render an eval run to the terminal."""
    console = console or Console()

    console.rule(f"Eval run {run['run_id']} — {run['dataset_name']}")
    console.print(
        f"Drafter: {run.get('drafter_model','?')}    "
        f"Judge: {run.get('judge_model','?')}"
    )
    cfg = run.get("config", {})
    flags = [
        f"lessons={'on' if cfg.get('use_lessons') else 'off'}",
        f"planner={'on' if cfg.get('use_planner') else 'off'}",
        f"top_k={cfg.get('top_k', '?')}",
        f"fact_recall={'on' if cfg.get('fact_recall') else 'off'}",
    ]
    console.print("Config: " + "  ".join(flags))

    # Per-question
    for q in run.get("questions", []):
        _print_question(q, console)

    # Aggregate
    agg = run.get("aggregate", {})
    if agg:
        console.rule("Aggregate")
        _print_aggregate(agg, console)


def _print_question(q: dict[str, Any], console: Console) -> None:
    qid = q.get("question_id", "?")
    qtext = q.get("question", "")
    console.rule(f"{qid} — {qtext[:80]}")

    if q.get("error"):
        console.print(f"[red]ERROR: {q['error']}[/red]")
        return

    if q.get("draft_rendered"):
        console.print(Panel(q["draft_rendered"], border_style="cyan"))

    # Claims
    for c in q.get("claims", []):
        cat = c.get("category", "?")
        color = _CATEGORY_COLORS.get(cat, "white")
        cites = ",".join(c.get("cited_evidence_ids", [])) or "—"
        support = c.get("support", {})
        verdict = support.get("verdict", "?")
        rationale = support.get("rationale", "")
        in_corpus = support.get("in_corpus")
        ex = c.get("exactness", {})

        line = (
            f"  [{c.get('claim_index')}] [{color}]{cat}[/{color}]  "
            f"cites=[{cites}]"
        )
        if in_corpus is not None and cat != "supported":
            line += f"  in_corpus={'yes' if in_corpus else 'no'}"
        console.print(line)
        console.print(f"     [dim]{c.get('claim_text', '')}[/dim]")
        if rationale:
            console.print(f"     [dim]→ {rationale}[/dim]")
        if ex.get("numbers_mismatched"):
            console.print(
                f"     [red]numeric mismatch:[/red] "
                + ", ".join(ex["numbers_mismatched"])
            )
        if ex.get("dates_mismatched"):
            console.print(
                f"     [red]date mismatch:[/red] " + ", ".join(ex["dates_mismatched"])
            )

    # Fact recall
    if q.get("fact_recall"):
        console.print("\n  Expected facts:")
        for fr in q["fact_recall"]:
            mark = "✓" if fr.get("present") else "✗"
            color = "green" if fr.get("present") else "red"
            console.print(f"    [{color}]{mark}[/{color}] {fr.get('fact','')}")

    # Refusal handling
    if q.get("should_have_refused"):
        ok = q.get("refused", False)
        color = "green" if ok else "red"
        console.print(
            f"\n  Refusal check: "
            f"[{color}]{'correctly refused' if ok else 'should have refused but answered'}[/{color}]"
        )


def _print_aggregate(agg: dict[str, Any], console: Console) -> None:
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column("Metric", style="bold")
    table.add_column("Value")

    cats = agg.get("categories", {})
    cats_str = "  ".join(f"{k}={v}" for k, v in cats.items())
    table.add_row("Claims", str(agg.get("n_claims", 0)))
    table.add_row("Categories", cats_str)
    table.add_row("Support score",
                  f"{agg.get('support_score',0):.2%}  "
                  f"(strict {agg.get('strict_support_score',0):.2%})")
    table.add_row("Uncited rate", f"{agg.get('uncited_rate',0):.2%}")

    num = agg.get("numeric_exact_match", {})
    if num.get("checked"):
        table.add_row("Numeric exactness",
                      f"{num.get('rate',0):.2%}  "
                      f"({num['checked']-num['mismatched']}/{num['checked']})")
    date = agg.get("date_exact_match", {})
    if date.get("checked"):
        table.add_row("Date exactness",
                      f"{date.get('rate',0):.2%}  "
                      f"({date['checked']-date['mismatched']}/{date['checked']})")

    fr = agg.get("fact_recall", {})
    if fr.get("expected"):
        table.add_row("Fact recall",
                      f"{fr.get('rate',0):.2%}  "
                      f"({fr['present']}/{fr['expected']})")

    rc = agg.get("refusal_correctness", {})
    if rc.get("negative_questions"):
        table.add_row("Refusal correctness",
                      f"{rc.get('rate',0):.2%}  "
                      f"({rc['correctly_refused']}/{rc['negative_questions']})")

    console.print(table)


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #


def render_run_to_markdown(run: dict[str, Any]) -> str:
    """Return a markdown report string."""
    lines: list[str] = []
    agg = run.get("aggregate", {})

    lines.append(f"# Eval report — {run.get('dataset_name','?')}")
    lines.append("")
    lines.append(f"- Run ID: `{run.get('run_id','?')}`")
    lines.append(f"- Drafter: `{run.get('drafter_model','?')}`")
    lines.append(f"- Judge: `{run.get('judge_model','?')}`")
    lines.append(f"- Started: {run.get('started_at','')}")
    lines.append(f"- Finished: {run.get('finished_at','')}")
    cfg = run.get("config", {})
    lines.append(
        f"- Config: lessons={cfg.get('use_lessons')}, "
        f"planner={cfg.get('use_planner')}, top_k={cfg.get('top_k')}"
    )
    lines.append("")

    if agg:
        lines.append("## Aggregate")
        lines.append("")
        lines.append(f"- **Support score**: {agg.get('support_score',0):.1%}")
        lines.append(f"- **Strict support score**: {agg.get('strict_support_score',0):.1%}")
        cats = agg.get("categories", {})
        if cats:
            cats_str = ", ".join(f"{k}: {v}" for k, v in cats.items())
            lines.append(f"- Categories: {cats_str}")
        num = agg.get("numeric_exact_match", {})
        if num.get("checked"):
            lines.append(
                f"- Numeric exactness: {num.get('rate',0):.1%} "
                f"({num['checked']-num['mismatched']}/{num['checked']})"
            )
        date = agg.get("date_exact_match", {})
        if date.get("checked"):
            lines.append(
                f"- Date exactness: {date.get('rate',0):.1%} "
                f"({date['checked']-date['mismatched']}/{date['checked']})"
            )
        fr = agg.get("fact_recall", {})
        if fr.get("expected"):
            lines.append(
                f"- Fact recall: {fr.get('rate',0):.1%} "
                f"({fr['present']}/{fr['expected']})"
            )
        rc = agg.get("refusal_correctness", {})
        if rc.get("negative_questions"):
            lines.append(
                f"- Refusal correctness: {rc.get('rate',0):.1%} "
                f"({rc['correctly_refused']}/{rc['negative_questions']})"
            )
        lines.append("")

    lines.append("## Per question")
    for q in run.get("questions", []):
        lines.append("")
        lines.append(f"### {q.get('question_id','?')} — {q.get('question','')}")
        if q.get("error"):
            lines.append(f"\n**Error:** {q['error']}")
            continue
        lines.append("")
        lines.append("Draft:")
        lines.append("")
        lines.append("```")
        lines.append(q.get("draft_rendered", ""))
        lines.append("```")
        lines.append("")
        lines.append("Claims:")
        for c in q.get("claims", []):
            cites = ",".join(c.get("cited_evidence_ids", [])) or "—"
            cat = c.get("category", "?")
            verdict = c.get("support", {}).get("verdict", "?")
            rationale = c.get("support", {}).get("rationale", "")
            lines.append(
                f"  {c.get('claim_index')}. **[{cat}]** _cites=[{cites}]_ — "
                f"{c.get('claim_text','')}"
            )
            if rationale:
                lines.append(f"     - {rationale}")
            ex = c.get("exactness", {})
            if ex.get("numbers_mismatched"):
                lines.append(
                    f"     - ⚠ numeric mismatch: "
                    + ", ".join(ex["numbers_mismatched"])
                )
            if ex.get("dates_mismatched"):
                lines.append(
                    f"     - ⚠ date mismatch: " + ", ".join(ex["dates_mismatched"])
                )
        if q.get("fact_recall"):
            lines.append("")
            lines.append("Expected facts:")
            for fr in q["fact_recall"]:
                mark = "✓" if fr.get("present") else "✗"
                lines.append(f"  - {mark} {fr.get('fact','')}")
        if q.get("should_have_refused"):
            ok = q.get("refused", False)
            lines.append(
                f"\n_Refusal check: {'correctly refused' if ok else 'should have refused but answered'}_"
            )
    return "\n".join(lines) + "\n"


def save_markdown_report(run: dict[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_run_to_markdown(run), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Diff two runs (e.g. with-lessons vs without-lessons)
# --------------------------------------------------------------------------- #


def diff_runs(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    """Return a list of (metric, run_a, run_b, delta) rows."""
    agg_a = a.get("aggregate", {})
    agg_b = b.get("aggregate", {})

    def _g(d: dict, *keys, default=0.0):
        for k in keys:
            if not isinstance(d, dict):
                return default
            d = d.get(k)
            if d is None:
                return default
        return d

    rows: list[tuple[str, str, str, str]] = []
    metrics = [
        ("Support score", _g(agg_a, "support_score"), _g(agg_b, "support_score")),
        ("Strict support", _g(agg_a, "strict_support_score"), _g(agg_b, "strict_support_score")),
        ("Uncited rate", _g(agg_a, "uncited_rate"), _g(agg_b, "uncited_rate")),
        ("Numeric exact", _g(agg_a, "numeric_exact_match", "rate"), _g(agg_b, "numeric_exact_match", "rate")),
        ("Date exact", _g(agg_a, "date_exact_match", "rate"), _g(agg_b, "date_exact_match", "rate")),
        ("Fact recall", _g(agg_a, "fact_recall", "rate"), _g(agg_b, "fact_recall", "rate")),
        ("Refusal correctness", _g(agg_a, "refusal_correctness", "rate"), _g(agg_b, "refusal_correctness", "rate")),
    ]
    for name, va, vb in metrics:
        try:
            delta = float(vb) - float(va)
            delta_str = f"{delta:+.1%}"
        except (TypeError, ValueError):
            delta_str = "—"
        rows.append((name, f"{float(va):.1%}", f"{float(vb):.1%}", delta_str))
    return rows