# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 V SS Karthik

"""Allow running the Phala CLI via `python -m phala.cli`."""

from phala.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())

