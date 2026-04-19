from pathlib import Path

import click
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich import box

console = Console()


def display_result(result: dict):
    console.print(Panel(
        Markdown(result["answer"]),
        title="[bold blue]Answer[/bold blue]",
        border_style="blue",
        padding=(1, 2),
    ))

    if result["sources"]:
        table = Table(box=box.ROUNDED, border_style="dim", show_lines=True, title="Sources")
        table.add_column("Episode", style="bold", max_width=52)
        table.add_column("Guest", style="cyan", max_width=26)
        table.add_column("Date", style="dim", max_width=12)
        table.add_column("Score", justify="right", max_width=8)

        for s in result["sources"]:
            ep = f"#{s['episode_number']}: {s['title']}" if s.get("episode_number") else s["title"]
            table.add_row(ep, s["guest"], s["date"][:10] if s.get("date") else "", f"{s['relevance']:.0%}")

        console.print(table)

    u = result.get("usage", {})
    if u:
        cache_info = f" | cache hit: {u['cache_read']:,}" if u.get("cache_read") else ""
        console.print(f"[dim]Tokens: {u.get('input_tokens', 0):,} in / {u.get('output_tokens', 0):,} out{cache_info}[/dim]")


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    """LennyRAG Rebuild — Query Lenny's Podcast transcripts with AI."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(interactive)


@cli.command()
@click.option("--dir", "transcripts_dir", default=None, help="Path to transcripts directory")
@click.option("--reset", is_flag=True, help="Clear and re-index all transcripts")
def ingest(transcripts_dir, reset):
    """Index .txt transcripts into the vector database."""
    from ingest import ingest_transcripts
    from config import DATA_DIR

    path = Path(transcripts_dir) if transcripts_dir else DATA_DIR
    console.print(f"[bold]Indexing from:[/bold] {path}")
    ingest_transcripts(path, reset=reset)


@cli.command()
@click.argument("question")
@click.option("--top-k", default=8, show_default=True, help="Chunks to retrieve")
def ask(question, top_k):
    """Ask a single question and get an answer with citations."""
    from query import generate_answer

    with console.status("[bold green]Searching and generating answer...[/bold green]"):
        result = generate_answer(question, n_results=top_k)
    display_result(result)


@cli.command()
def interactive():
    """Start an interactive Q&A session (REPL)."""
    from query import generate_answer

    console.print(Panel(
        "[bold blue]LennyRAG Rebuild[/bold blue]\n"
        "Ask anything about Lenny's Podcast.\n"
        "[dim]Type 'quit' or Ctrl+C to exit.[/dim]",
        border_style="blue",
    ))

    while True:
        try:
            question = console.input("\n[bold green]Question:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        with console.status("[bold green]Searching transcripts...[/bold green]"):
            try:
                result = generate_answer(question)
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                continue

        display_result(result)


@cli.command()
def stats():
    """Show database statistics."""
    from qdrant_client import QdrantClient
    from config import QDRANT_DB_PATH, COLLECTION_NAME

    try:
        client = QdrantClient(path=QDRANT_DB_PATH)
        info = client.get_collection(COLLECTION_NAME)
        console.print(f"[green]Collection:[/green] {COLLECTION_NAME}")
        console.print(f"[green]Total vectors:[/green] {info.points_count:,}")
    except Exception:
        console.print("[red]No database found. Run 'python main.py ingest' first.[/red]")


if __name__ == "__main__":
    cli()
