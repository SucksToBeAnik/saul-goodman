"""CLI: inspect and manage learned lessons.

Usage:
    uv run python scripts/lessons.py list
    uv run python scripts/lessons.py list --type style
    uv run python scripts/lessons.py show <lesson_id>
    uv run python scripts/lessons.py deactivate <lesson_id>
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from mineru_rag.feedback.lessons import LessonStore, LessonType

app = typer.Typer(add_completion=False)
console = Console()


@app.command("list")
def list_cmd(
    type_: str | None = typer.Option(None, "--type", help="style|domain|few_shot|citation_trust"),
    all_: bool = typer.Option(False, "--all", help="Include deactivated lessons"),
) -> None:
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
        table.add_row(
            l.id,
            l.type.value,
            l.scope.value if not l.scope_target else f"{l.scope.value}:{l.scope_target[:20]}",
            f"{l.confidence:.2f}",
            str(l.sightings),
            "✓" if l.active else "✗",
            l.natural_language[:1000],
        )
    console.print(table)
    console.print(f"\n{store.stats()}")


@app.command("show")
def show(lesson_id: str) -> None:
    store = LessonStore()
    for l in store.all():
        if l.id == lesson_id:
            console.print_json(data=l.to_dict())
            return
    console.print(f"[red]No lesson {lesson_id}[/red]")
    raise typer.Exit(1)


@app.command("deactivate")
def deactivate(lesson_id: str) -> None:
    store = LessonStore()
    if store.deactivate(lesson_id):
        console.print(f"[green]Deactivated {lesson_id}[/green]")
    else:
        console.print(f"[red]No lesson {lesson_id}[/red]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()