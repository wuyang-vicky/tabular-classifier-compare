"""Module entry point that fixes thread settings before numerical imports."""

import os


def _set_thread_environment() -> None:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"


_set_thread_environment()

from tabular_compare.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
