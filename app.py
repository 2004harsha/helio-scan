"""Shortcut: `python app.py` is the same as `python -m helioscan`."""

import runpy

if __name__ == "__main__":
    runpy.run_module("helioscan", run_name="__main__")
