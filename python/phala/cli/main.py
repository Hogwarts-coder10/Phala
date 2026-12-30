# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""
Top-level argparse entrypoint for the `phala` CLI.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from phala._gpu_discovery import get_phala_version
from phala.cli import gpu


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phala",
        description="Phala RL library CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"phala {get_phala_version()}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    gpu.register_subparser(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    return int(handler(args))

