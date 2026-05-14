"""Goodman — grounded drafting from your documents.

Single entry point for all CLI commands. Installed as the `goodman`
console script via pyproject.toml.

Examples:
    goodman --help
    goodman ingest path/to/pdfs/
    goodman answer "Compare the Transformer's BLEU on EN-FR vs prior ensembles"
    goodman edit <trace_id>
    goodman lessons list
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table

# ----------------------------------------------------------------------------
# App + subcommand groups
# ----------------------------------------------------------------------------

app = typer.Typer(
    name="goodman",
    help=(
        "Goodman — grounded drafting from your documents.\n\n"
        "Workflow: ingest PDFs once, then ask questions. Drafts are produced "
        "claim-by-claim with evidence citations. Edit them and the system "
        "learns from your edits for next time."
    ),
    no_args_is_help=True,
    add_completion=False,
)

lessons_app = typer.Typer(
    name="lessons",
    help="Inspect and manage learned lessons from operator edits.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(lessons_app, name="lessons")

eval_app = typer.Typer(
    name="eval",
    help="Evaluate whether drafts are well supported by the source material.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(eval_app, name="eval")

console = Console()


# ----------------------------------------------------------------------------
# `goodman ingest` — parse PDFs and load them into the index
# ----------------------------------------------------------------------------


@app.command(help="Ingest one or more PDFs (parse, chunk, embed, store, build BM25).")
def ingest(
    paths: list[Path] = typer.Argument(
        ..., help="PDF file(s) or directory containing PDFs."
    ),
    lang: str = typer.Option("en", "--lang", help="Document language hint."),
    force_reparse: bool = typer.Option(
        False, "--force-reparse", help="Ignore the parsed-output cache."
    ),
    skip_bm25: bool = typer.Option(
        False, "--skip-bm25", help="Don't rebuild the BM25 index after ingest."
    ),
) -> None:
    from mineru_rag.ingest import ingest_pdfs
    from mineru_rag.retrieval.bm25 import BM25Index

    pdf_paths: list[Path] = []
    for p in paths:
        if p.is_dir():
            pdf_paths.extend(sorted(p.glob("*.pdf")))
        elif p.suffix.lower() == ".pdf":
            pdf_paths.append(p)

    if not pdf_paths:
        console.print("[red]No PDFs found.[/red]")
        raise typer.Exit(1)

    console.print(f"[bold]Ingesting {len(pdf_paths)} PDF(s)...[/bold]\n")
    stats = ingest_pdfs(pdf_paths, lang=lang, force_reparse=force_reparse)

    table = Table(title="Ingestion summary")
    table.add_column("Source")
    table.add_column("Blocks", justify="right")
    table.add_column("Chunks", justify="right")
    for s in stats:
        table.add_row(s["source"], str(s["num_blocks"]), str(s["num_chunks"]))
    console.print(table)

    if not skip_bm25:
        console.print("\n[bold]Rebuilding BM25 index...[/bold]")
        n = BM25Index().build_from_chroma()
        console.print(f"[green]BM25 index rebuilt with {n} documents.[/green]")


# ----------------------------------------------------------------------------
# `goodman answer` — grounded drafting (the main command)
# ----------------------------------------------------------------------------


@app.command(help="Ask a question or give a drafting task and get a grounded draft.")
def answer(
    task: str = typer.Argument(..., help="The drafting task or question."),
    top_k: int = typer.Option(
        8, "--top-k", "-k", help="How many evidence items to use."
    ),
    source: str | None = typer.Option(
        None, "--source", help="Restrict evidence to a specific source filename."
    ),
    no_planner: bool = typer.Option(
        False, "--no-planner", help="Skip the query planner."
    ),
    no_audit: bool = typer.Option(
        False, "--no-audit", help="Skip the faithfulness audit."
    ),
    no_lessons: bool = typer.Option(
        False, "--no-lessons", help="Don't apply learned lessons (useful for A/B)."
    ),
    no_prompt_edit: bool = typer.Option(
        False, "--no-prompt-edit", help="Don't ask to edit at the end."
    ),
    html: bool = typer.Option(
        False, "--html", help="Also render a clickable HTML trace viewer."
    ),
) -> None:
    from mineru_rag.feedback.review import review_trace
    from mineru_rag.inspection.render import render_trace_to_html
    from mineru_rag.pipeline import DraftingPipeline

    pipeline = DraftingPipeline(
        use_planner=not no_planner,
        run_audit=not no_audit,
        use_lessons=not no_lessons,
    )
    where = {"source": source} if source else None
    result = pipeline.run(task=task, top_k=top_k, where=where)

    console.rule("Rendered draft")
    console.print(Panel(result.render_prose(), border_style="cyan"))

    console.rule("Per-claim breakdown")
    for i, c in enumerate(result.draft.claims, 1):
        cites = ",".join(c.valid_citations) or "—"
        verdict = ""
        if result.audit:
            verdict = f"  [audit={result.audit.audited[i-1].verdict}]"
        invalid = (
            f" [INVALID: {','.join(c.invalid_citations)}]"
            if c.invalid_citations
            else ""
        )
        console.print(
            f"[bold]{i}.[/bold] {c.text}\n"
            f"   citations=[{cites}]  confidence={c.confidence}{verdict}{invalid}"
        )

    if result.audit:
        console.rule("Audit summary")
        console.print(result.audit.summary())

    if result.lessons_applied:
        la = result.lessons_applied
        console.rule("Lessons applied to this draft")
        console.print(
            f"style={len(la.style)}  domain={len(la.domain)}  "
            f"few_shot={len(la.few_shot)}  trust_deltas={len(la.citation_trust)}"
        )

    console.rule("Trace")
    console.print(f"JSON: {result.trace_path}")

    if html and result.trace_path:
        html_path = Path(result.trace_path).with_suffix(".html")
        render_trace_to_html(result.trace, html_path)
        console.print(f"HTML: {html_path}")

    if no_prompt_edit or not sys.stdin.isatty():
        return

    console.rule()
    if Confirm.ask("\nReview and edit this draft now?", default=False):
        edit_result = review_trace(result.trace, learn_default=True)
        _print_edit_result(edit_result)


# ----------------------------------------------------------------------------
# `goodman edit` — open the editor for a past trace
# ----------------------------------------------------------------------------


@app.command(help="Open the browser editor for an existing draft trace.")
def edit(
    trace: str = typer.Argument(
        ..., help="Trace ID (e.g. 'abc123ef') or path to trace_<id>.json."
    ),
    no_learn: bool = typer.Option(
        False, "--no-learn", help="Capture edits but skip lesson extraction."
    ),
    no_open: bool = typer.Option(
        False, "--no-open", help="Print URL instead of opening the browser."
    ),
) -> None:
    from mineru_rag.config import settings
    from mineru_rag.feedback.review import review_trace
    from mineru_rag.inspection.trace import DraftingTrace

    p = Path(trace)
    if not p.exists():
        candidates = list(Path(settings.traces_dir).glob(f"trace_{trace}*.json"))
        candidates = [c for c in candidates if not c.stem.endswith("_edited")]
        if not candidates:
            console.print(f"[red]No trace found for {trace!r}[/red]")
            raise typer.Exit(1)
        if len(candidates) > 1:
            console.print(
                f"[red]Ambiguous id {trace!r}: matched "
                f"{[c.name for c in candidates]}[/red]"
            )
            raise typer.Exit(1)
        p = candidates[0]

    console.print(f"[bold]Editing trace[/bold] {p.name}")
    loaded = DraftingTrace.load(p)
    result = review_trace(
        trace=loaded, learn_default=not no_learn, open_browser=not no_open
    )

    if not result.saved:
        console.print("[yellow]No save — discarded edits.[/yellow]")
        raise typer.Exit(0)
    _print_edit_result(result)


# ----------------------------------------------------------------------------
# `goodman query` — quick retrieval test (no generation)
# ----------------------------------------------------------------------------


@app.command(help="Quick retrieval-only test (no generation). Useful for tuning.")
def query(
    text: str = typer.Argument(..., help="The query text."),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    source: str | None = typer.Option(None, "--source"),
    block_type: str | None = typer.Option(
        None, "--block-type", help="text | table | image | equation"
    ),
) -> None:
    from mineru_rag.search import Searcher

    searcher = Searcher()
    results = searcher.search(
        query=text, top_k=top_k, source=source, block_type=block_type
    )
    if not results:
        console.print("[yellow]No results.[/yellow]")
        return
    console.print(f"[bold]Query:[/bold] {text}\n")
    for i, r in enumerate(results, 1):
        meta = r["metadata"]
        header = (
            f"[{i}] score={r['score']:.3f}  "
            f"source={meta.get('source')}  page={meta.get('page')}  "
            f"type={meta.get('block_type')}"
        )
        headings = meta.get("headings") or ""
        body = (headings + "\n\n" if headings else "") + r["text"][:600]
        console.print(Panel(body, title=header, border_style="cyan"))


# ----------------------------------------------------------------------------
# `goodman rebuild-bm25` — utility to refresh BM25 index
# ----------------------------------------------------------------------------


@app.command(
    "rebuild-bm25",
    help="Rebuild the BM25 index from the current Chroma contents.",
)
def rebuild_bm25() -> None:
    from mineru_rag.retrieval.bm25 import BM25Index

    n = BM25Index().build_from_chroma()
    console.print(f"[green]BM25 index rebuilt with {n} documents.[/green]")


# ----------------------------------------------------------------------------
# `goodman lessons ...` — manage learned lessons
# ----------------------------------------------------------------------------


@lessons_app.command("list", help="List learned lessons (filter by --type).")
def lessons_list(
    type_: str | None = typer.Option(
        None,
        "--type",
        help="Filter: style | domain | few_shot | citation_trust",
    ),
    all_: bool = typer.Option(
        False, "--all", help="Include deactivated lessons."
    ),
) -> None:
    from mineru_rag.feedback.lessons import LessonStore, LessonType

    store = LessonStore()
    lessons = store.all() if all_ else store.active()
    if type_:
        try:
            t = LessonType(type_)
            lessons = [l for l in lessons if l.type == t]
        except ValueError:
            console.print(f"[red]Unknown type {type_!r}[/red]")
            raise typer.Exit(1)

    if not lessons:
        console.print("[yellow]No lessons.[/yellow]")
        return

    table = Table()
    table.add_column("ID")
    table.add_column("Type")
    table.add_column("Scope")
    table.add_column("Conf", justify="right")
    table.add_column("N", justify="right")
    table.add_column("Active")
    table.add_column("Lesson", overflow="fold")
    for l in lessons:
        scope_str = (
            l.scope.value
            if not l.scope_target
            else f"{l.scope.value}:{l.scope_target[:20]}"
        )
        table.add_row(
            l.id,
            l.type.value,
            scope_str,
            f"{l.confidence:.2f}",
            str(l.sightings),
            "✓" if l.active else "✗",
            l.natural_language[:120],
        )
    console.print(table)
    console.print(f"\n{store.stats()}")


@lessons_app.command("show", help="Show full details of one lesson by ID.")
def lessons_show(lesson_id: str) -> None:
    from mineru_rag.feedback.lessons import LessonStore

    store = LessonStore()
    for l in store.all():
        if l.id == lesson_id:
            console.print_json(data=l.to_dict())
            return
    console.print(f"[red]No lesson {lesson_id}[/red]")
    raise typer.Exit(1)


@lessons_app.command(
    "deactivate", help="Soft-delete a lesson so it stops affecting future drafts."
)
def lessons_deactivate(lesson_id: str) -> None:
    from mineru_rag.feedback.lessons import LessonStore

    store = LessonStore()
    if store.deactivate(lesson_id):
        console.print(f"[green]Deactivated {lesson_id}[/green]")
    else:
        console.print(f"[red]No lesson {lesson_id}[/red]")
        raise typer.Exit(1)


# ----------------------------------------------------------------------------
# `goodman eval ...` — support evaluation
# ----------------------------------------------------------------------------


@eval_app.command(
    "support", help="Run a support evaluation over a YAML dataset."
)
def eval_support(
    dataset_path: Path = typer.Argument(..., help="Path to dataset YAML."),
    no_fact_recall: bool = typer.Option(
        False, "--no-fact-recall", help="Skip per-fact recall."
    ),
    no_lessons: bool = typer.Option(
        False, "--no-lessons", help="Run without injecting learned lessons (A/B baseline)."
    ),
    no_planner: bool = typer.Option(
        False, "--no-planner", help="Skip query planner."
    ),
    top_k: int = typer.Option(8, "--top-k", "-k"),
    judge_model: str | None = typer.Option(
        None, "--judge", help="Override the judge model (Ollama tag)."
    ),
    markdown: bool = typer.Option(
        False, "--markdown", help="Also write a markdown report alongside the JSON run."
    ),
) -> None:
    from mineru_rag.eval import (
        EvalConfig,
        SupportEvaluator,
        load_dataset,
        print_run_to_console,
        save_markdown_report,
        save_run,
    )

    dataset = load_dataset(dataset_path)
    cfg = EvalConfig(
        use_lessons=not no_lessons,
        use_planner=not no_planner,
        run_audit=False,
        top_k=top_k,
        fact_recall=not no_fact_recall,
        judge_model=judge_model,
    )
    console.print(
        f"[bold]Evaluating[/bold] {dataset.name}  "
        f"({len(dataset.questions)} questions)\n"
    )
    evaluator = SupportEvaluator(config=cfg)
    run = evaluator.evaluate(dataset)

    run_path = save_run(run)
    console.print(f"\n[green]Run saved:[/green] {run_path}")

    run_dict = run.to_dict()
    print_run_to_console(run_dict, console=console)

    if markdown:
        md_path = run_path.with_suffix(".md")
        save_markdown_report(run_dict, md_path)
        console.print(f"[green]Markdown report:[/green] {md_path}")


@eval_app.command(
    "report",
    help="Render a past eval run from console (or write markdown with --markdown).",
)
def eval_report(
    run_id: str = typer.Argument(..., help="Eval run ID (or part of filename)."),
    markdown: bool = typer.Option(False, "--markdown", help="Write a markdown report next to the JSON."),
) -> None:
    from mineru_rag.eval import find_run, load_run, print_run_to_console, save_markdown_report

    path = find_run(run_id)
    if not path:
        console.print(f"[red]No eval run found matching {run_id!r}.[/red]")
        raise typer.Exit(1)
    run = load_run(path)
    print_run_to_console(run, console=console)
    if markdown:
        md_path = path.with_suffix(".md")
        save_markdown_report(run, md_path)
        console.print(f"\n[green]Markdown:[/green] {md_path}")


@eval_app.command(
    "diff",
    help="Compare two eval runs side-by-side (e.g. with-lessons vs without).",
)
def eval_diff(
    run_a: str = typer.Argument(..., help="First run ID or path."),
    run_b: str = typer.Argument(..., help="Second run ID or path."),
) -> None:
    from mineru_rag.eval import diff_runs, find_run, load_run

    def _resolve(arg: str) -> Path | None:
        p = Path(arg)
        return p if p.exists() else find_run(arg)

    pa = _resolve(run_a)
    pb = _resolve(run_b)
    if not pa or not pb:
        console.print("[red]One or both runs not found.[/red]")
        raise typer.Exit(1)

    a = load_run(pa)
    b = load_run(pb)
    console.rule(
        f"{a.get('run_id','?')} ({a.get('dataset_name')}) vs "
        f"{b.get('run_id','?')} ({b.get('dataset_name')})"
    )
    rows = diff_runs(a, b)
    table = Table()
    table.add_column("Metric")
    table.add_column(f"A ({a.get('run_id','?')[:8]})", justify="right")
    table.add_column(f"B ({b.get('run_id','?')[:8]})", justify="right")
    table.add_column("Δ", justify="right")
    for name, va, vb, delta in rows:
        color = "green" if delta.startswith("+") and delta != "+0.0%" else (
            "red" if delta.startswith("-") else "white"
        )
        table.add_row(name, va, vb, f"[{color}]{delta}[/{color}]")
    console.print(table)


@eval_app.command(
    "bootstrap",
    help="Generate a candidate dataset by sampling chunks from an ingested document.",
)
def eval_bootstrap(
    source: str = typer.Argument(
        ...,
        help="Source filename as stored in Chroma metadata (e.g. 'contract.pdf').",
    ),
    out: Path | None = typer.Option(
        None, "--out", help="Output YAML path. Defaults to eval/datasets/<stem>.yaml."
    ),
    n_batches: int = typer.Option(3, "--batches", help="LLM proposal batches."),
    n_samples: int = typer.Option(8, "--samples", help="Chunks per batch."),
    seed: int | None = typer.Option(None, "--seed"),
    auto_accept: bool = typer.Option(
        False,
        "--auto-accept",
        help="Skip interactive review and accept all proposals as-is.",
    ),
) -> None:
    from mineru_rag.eval.bootstrap import (
        BootstrapConfig,
        DatasetBootstrapper,
        candidates_to_dataset,
    )
    from mineru_rag.eval.dataset import save_dataset

    bootstrapper = DatasetBootstrapper(
        config=BootstrapConfig(n_batches=n_batches, n_samples=n_samples, seed=seed),
    )
    console.print(f"[bold]Proposing questions for[/bold] {source}...")
    candidates = bootstrapper.propose(source)
    if not candidates:
        console.print("[red]No candidates generated. Is the document ingested?[/red]")
        raise typer.Exit(1)

    console.print(f"Got {len(candidates)} candidate questions.\n")
    accepted = []
    for i, c in enumerate(candidates, start=1):
        if auto_accept:
            accepted.append(c)
            continue
        console.rule(f"Candidate {i}/{len(candidates)}")
        console.print(f"[bold]Q:[/bold] {c.question}")
        console.print(f"[dim]difficulty: {c.difficulty}[/dim]")
        if c.expected_facts:
            console.print("Expected facts:")
            for f in c.expected_facts:
                console.print(f"  - {f}")
        choice = typer.prompt(
            "[a]ccept / [e]dit / [s]kip",
            default="a",
            show_default=True,
        ).strip().lower()
        if choice.startswith("s"):
            continue
        if choice.startswith("e"):
            new_q = typer.prompt("Question", default=c.question)
            facts_str = typer.prompt(
                "Expected facts (semicolon-separated, blank to keep)",
                default="; ".join(c.expected_facts),
                show_default=False,
            )
            facts = [f.strip() for f in facts_str.split(";") if f.strip()]
            difficulty = typer.prompt("Difficulty", default=c.difficulty)
            accepted.append(
                type(c)(
                    question=new_q.strip(),
                    expected_facts=facts,
                    difficulty=difficulty,
                    source_chunks=c.source_chunks,
                )
            )
        else:
            accepted.append(c)

    if not accepted:
        console.print("[yellow]Nothing accepted; not writing a dataset.[/yellow]")
        raise typer.Exit(0)

    dataset = candidates_to_dataset(source, accepted, include_negative=True)
    out_path = (
        Path(out) if out
        else Path("eval/datasets") / f"{dataset.name}.yaml"
    )
    save_dataset(dataset, out_path)
    console.print(
        f"\n[green]Wrote dataset:[/green] {out_path} "
        f"({len(dataset.questions)} questions; last one is a negative example)"
    )


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _print_edit_result(result) -> None:
    console.rule("Edit summary")
    if result.captured:
        console.print(result.captured.summary())
    if result.lessons:
        console.rule(f"Lessons learned ({len(result.lessons)})")
        for l in result.lessons:
            console.print(
                f"  • [{l.type.value:<14}] [{l.scope.value:<6}] "
                f"conf={l.confidence:.2f}  {l.natural_language[:160]}"
            )
    if result.edited_trace_path:
        console.print(
            f"\n[green]Edited trace saved:[/green] {result.edited_trace_path}"
        )


# ----------------------------------------------------------------------------
# Entry point for `python -m mineru_rag.cli`
# ----------------------------------------------------------------------------


def main() -> None:
    app()


if __name__ == "__main__":
    main()