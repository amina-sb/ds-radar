"""What leaving ignored columns unread saves the command-line tool.

Writes a reference and a current event table (those of ``large_tables.py``)
with one extra free-text column, a log message of about 160 characters of
the kind a drift check ignores, as CSV and as Parquet. Each comparison then
runs in a fresh process, once reading every column and ignoring the message
in ``compare`` (what the command-line tool did before 0.9.0) and once
leaving it unread, and the wall time and peak resident memory are reported
(Linux only: the peak comes from ``/proc``).

Usage::

    python benchmarks/ignored_columns.py [N]          # default: 1e6
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from large_tables import table

WORDS = np.array(
    "request served from cache after retry timeout upstream worker queue user "
    "session token refreshed payload accepted rejected partial batch shard".split()
)

CHILD = """
import json, sys, time
from pathlib import Path
from ds_radar import compare
from ds_radar.readers import read_snapshot, snapshot_columns
ref, cur, unread = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
ignore = ["message"]
start = time.perf_counter()
if unread:
    header = list(dict.fromkeys(snapshot_columns(ref) + snapshot_columns(cur)))
    frames = [read_snapshot(p, skip=ignore) for p in (ref, cur)]
    compare(*frames, ignore=ignore, header=header)
else:
    frames = [read_snapshot(p) for p in (ref, cur)]
    compare(*frames, ignore=ignore)
seconds = time.perf_counter() - start
# VmHWM, not ru_maxrss: Linux carries ru_maxrss over from the forking parent
status = Path("/proc/self/status").read_text().splitlines()
peak = int(next(x for x in status if x.startswith("VmHWM")).split()[1]) * 1024
print(json.dumps({"seconds": seconds, "peak": peak}))
"""


def messages(rng: np.random.Generator, n: int) -> pd.Series:
    # 20-25 words per row from a small vocabulary: realistic length, few repeats
    length = rng.integers(20, 26, n)
    words = WORDS[rng.integers(0, len(WORDS), (n, 25))]
    rows = [" ".join(w[:k]) for w, k in zip(words, length, strict=True)]
    return pd.Series(rows, dtype=object)


def measure(reference: Path, current: Path, *, unread: bool) -> dict[str, float]:
    out = subprocess.run(
        [sys.executable, "-c", CHILD, str(reference), str(current), str(int(unread))],
        capture_output=True,
        text=True,
        check=True,
    )
    result: dict[str, float] = json.loads(out.stdout)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("size", nargs="?", type=float, default=1e6)
    args = parser.parse_args()
    n = int(args.size)
    rng = np.random.default_rng(0)
    frames = {
        "reference": table(rng, n, shifted=False).assign(message=messages(rng, n)),
        "current": table(rng, n, shifted=True).assign(message=messages(rng, n)),
    }
    print(f"{n:,} rows per snapshot")
    print(f"{'format':<8} {'MB':>6} {'time':>18} {'peak memory':>22}")
    with tempfile.TemporaryDirectory() as d:
        for suffix in ("csv", "parquet"):
            paths = [Path(d) / f"{name}.{suffix}" for name in frames]
            for path, df in zip(paths, frames.values(), strict=True):
                if suffix == "csv":
                    df.to_csv(path, index=False)
                else:
                    df.to_parquet(path, index=False)
            read = measure(*paths, unread=False)
            unread = measure(*paths, unread=True)
            mb = sum(p.stat().st_size for p in paths) / 1e6
            print(
                f"{suffix:<8} {mb:6.0f} "
                f"{read['seconds']:6.2f} -> {unread['seconds']:5.2f} s  "
                f"{read['peak'] / 1e6:7.0f} -> {unread['peak'] / 1e6:5.0f} MB"
            )


if __name__ == "__main__":
    main()
