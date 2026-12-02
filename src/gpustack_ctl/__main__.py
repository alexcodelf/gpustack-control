"""Module entry point for ``python -m gpustack_ctl``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
