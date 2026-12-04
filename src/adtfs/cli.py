"""Command-line entry point for AD-TFS."""

from __future__ import annotations

import typer

from adtfs import __version__

app = typer.Typer(name="adtfs", help="AD-TFS PRISM-ROM command-line interface.", no_args_is_help=True)


@app.command()
def version() -> None:
    """Print the installed AD-TFS version."""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
