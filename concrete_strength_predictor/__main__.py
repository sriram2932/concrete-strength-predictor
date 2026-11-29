"""Concrete strength predictor: learn compressive strength from mix proportions."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["main"]
