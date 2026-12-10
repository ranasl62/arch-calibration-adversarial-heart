"""Minimal CLI for smoke checks."""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arch", description="ARCH research CLI")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("smoke", help="Verify package import and config paths")
    args = parser.parse_args(argv)

    if args.command == "smoke":
        from arch import __version__

        print(f"arch {__version__} ok")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
