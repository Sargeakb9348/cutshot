"""Command-line entry point."""

import argparse
from collections.abc import Sequence

from cutshot import __version__


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line. With argv=None, argparse reads the real arguments."""
    parser = argparse.ArgumentParser(
        prog="cutshot",
        description="Remove the dead time from volleyball footage.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.parse_args(argv)
