"""Training logs: one stdout line per update, ``progress.csv`` and TensorBoard event files.

Everything of a run lives under ``runs/<name>/``::

    config.json      hyper-parameters and environment description
    progress.csv     one row per update (all scalars)
    tb/              TensorBoard event files (``tensorboard --logdir runs``)
    ckpt_*.pt        checkpoints (written by ``PPO.save``)
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path


class RunLogger:
    def __init__(self, run_dir: str | Path | None, *, tensorboard: bool = True, stdout: bool = True):
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.stdout = stdout
        self._csv_file = None
        self._csv_writer: csv.DictWriter | None = None
        self._columns: list[str] | None = None
        self._tb = None
        self._warned: set[str] = set()
        if self.run_dir is not None:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            if tensorboard:
                from torch.utils.tensorboard import SummaryWriter  # imported lazily: it is slow to import

                self._tb = SummaryWriter(str(self.run_dir / "tb"))

    # ------------------------------------------------------------------ files
    def write_json(self, name: str, obj) -> None:
        if self.run_dir is not None:
            (self.run_dir / name).write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))

    def _open_csv(self, columns: list[str]) -> None:
        assert self.run_dir is not None
        path = self.run_dir / "progress.csv"
        append = False
        if path.exists() and path.stat().st_size > 0:
            with open(path, newline="") as f:
                header = next(csv.reader(f), None)
            if header == columns:
                append = True  # a resumed run continues the same table
            else:  # different schema: keep the old table under another name
                n = 1
                while (self.run_dir / f"progress.{n}.csv").exists():
                    n += 1
                path.rename(self.run_dir / f"progress.{n}.csv")
        self._csv_file = open(path, "a" if append else "w", newline="")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=columns, extrasaction="ignore")
        if not append:
            self._csv_writer.writeheader()
        self._columns = columns

    # ------------------------------------------------------------------ logging
    def log(self, step: int, row: dict[str, float]) -> None:
        """Write one row of scalars (CSV columns are fixed by the first row)."""
        if self.run_dir is None:
            return
        if self._csv_writer is None:
            self._open_csv(list(row))
        extra = [k for k in row if k not in self._columns and k not in self._warned]
        if extra:
            self._warned.update(extra)
            print(f"[logger] columns not in progress.csv (TensorBoard only): {extra}", file=sys.stderr)
        self._csv_writer.writerow({k: _fmt(row.get(k)) for k in self._columns})
        self._csv_file.flush()
        self.scalars(step, row)

    def scalars(self, step: int, row: dict[str, float]) -> None:
        """TensorBoard only (for values that are not produced every update, e.g. evaluations)."""
        if self._tb is not None:
            for k, v in row.items():
                if isinstance(v, (int, float)) and math.isfinite(v):
                    self._tb.add_scalar(k, v, step)

    def print(self, line: str) -> None:
        if self.stdout:
            print(line, flush=True)

    def close(self) -> None:
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file, self._csv_writer = None, None
        if self._tb is not None:
            self._tb.close()
            self._tb = None


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.6g}"
    return str(v)


def read_progress(run_dir: str | Path) -> list[dict[str, float]]:
    """Load ``progress.csv`` of a run as a list of ``{column: float}`` rows."""
    out = []
    with open(Path(run_dir) / "progress.csv", newline="") as f:
        for row in csv.DictReader(f):
            out.append({k: (float(v) if v not in ("", None) else float("nan")) for k, v in row.items()})
    return out
