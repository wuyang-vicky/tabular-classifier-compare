"""Reproducible comparison of tabular classifiers on UCI MAGIC."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib-cache"))

__version__ = "0.1.0"
