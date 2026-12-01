"""Verify the published evidence and saved statistics without running kernels."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sqlite3
import statistics
import tarfile
import tempfile


def verify(bootstrap=False):
    here = Path(__file__).resolve().parent
    for line in (here / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = here / name
        assert path.resolve().is_relative_to(here), name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name

    with tempfile.TemporaryDirectory(prefix="verify-numba-evidence-") as temporary:
        root = Path(temporary)
        with tarfile.open(here / "evidence.tar.gz") as archive:
            members = archive.getmembers()
            manifest = json.load(archive.extractfile("manifest.json"))
            assert {m.name for m in members} == set(manifest["files"]) | {"manifest.json"}
            assert len(members) == len(manifest["files"]) + 1
            for member in members:
                path = root / member.name
                assert member.isfile() and path.resolve().is_relative_to(root), member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, path.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                if member.name != "manifest.json":
                    record = manifest["files"][member.name]
                    assert path.stat().st_size == record["bytes"], member.name
                    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], member.name

        base = json.loads((root / "base-source.json").read_text())
        with tarfile.open(here.parents[3] / base["repository_archive"]) as archive:
            source = archive.extractfile(base["member"]).read()
        assert hashlib.sha256(source).hexdigest() == base["sha256"]
        with tarfile.open(fileobj=io.BytesIO(source)) as archive:
            assert archive.getmembers()

        jobs = json.loads((root / "run-index.json").read_text())
        cases = {(job["job_id"], case["kernel"]): case for job in jobs for case in job["cases"]}
        for job in jobs:
            directory = root / job["directory"]
            env = json.loads((directory / "environment.json").read_text())
            assert env["versions"]["hpcagent-bench"] == "1.0.5"
            assert env["input_seed"] == 0 and env["warmups"] == 1
            assert env["numba_threads"] == 48 and not env["parent_clock"]
            assert len({(v["socket"], v["core"]) for v in env["topology"]}) == 48
            assert len({v["socket"] for v in env["topology"]}) == 1
            for case in job["cases"]:
                directory = root / case["artifact_directory"]
                for label in ("measured-source", "supplied-source"):
                    hashes = directory / f"{label}-sha256.json"
                    if not hashes.exists():
                        continue
                    for name, expected in json.loads(hashes.read_text()).items():
                        assert hashlib.sha256((directory / label / name).read_bytes()).hexdigest() == expected
                if case["status"] == "complete":
                    checks = json.loads((directory / "numpy-validation.json").read_text())["checks"]
                    assert checks and all(check["passed"] for check in checks), case["kernel"]

        for name in manifest["database_snapshots"]:
            with sqlite3.connect(f"file:{root / name}?mode=ro", uri=True) as connection:
                assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok", name

        if bootstrap:
            import numpy as np
            from hpcagent_bench.stats.summary import bootstrap_ci

        with (here / "timings.tsv").open() as source:
            rows = list(csv.DictReader(source, delimiter="\t"))
        unique = set()
        counts = {}
        samples_total = 0
        for row in rows:
            key = row["job_id"], row["kernel"], row["run"]
            assert key not in unique, key
            unique.add(key)
            case = cases[row["job_id"], row["kernel"]]
            assert case["status"] == "complete" and row["artifact_directory"] == case["artifact_directory"]
            directory = root / row["artifact_directory"]
            with sqlite3.connect(f"file:{directory / 'ledger.db'}?mode=ro", uri=True) as ledger:
                result = ledger.execute(
                    'SELECT measurement_id,validated,status,preset,datatype FROM measurements '
                    'WHERE run=? AND kernel=? AND "column"=?', (row["run"], row["kernel"], "numba")
                ).fetchall()
                assert len(result) == 1 and result[0][1:] == (1, "ok", "XL", row["cli_datatype"]), key
                samples = [v[0] for v in ledger.execute(
                    "SELECT host_ms FROM timing_samples WHERE measurement_id=? ORDER BY sample_index", (result[0][0],)
                )]
            assert len(samples) == int(row["retained_calls"]) == 20
            assert all(math.isfinite(v) and v > 0 for v in samples)
            for field, measured in (("median_ms", statistics.median(samples)),
                                    ("variance_ms2", statistics.variance(samples)),
                                    ("stddev_ms", statistics.stdev(samples))):
                assert math.isclose(float(row[field]), measured, rel_tol=1e-10, abs_tol=1e-9), (key, field)
            with sqlite3.connect(f"file:{directory / 'canon.db'}?mode=ro", uri=True) as canon:
                result = canon.execute(
                    'SELECT validated,status,median_ms FROM canon WHERE run=? AND kernel=? AND "column"=?',
                    (row["run"], row["kernel"], "numba")
                ).fetchall()
            assert len(result) == 1 and result[0][:2] == (1, "ok"), key
            assert math.isclose(result[0][2], float(row["median_ms"]), rel_tol=1e-12)
            assert row["bootstrap_method"] == "bootstrap-percentile"
            assert int(row["bootstrap_resamples"]) == 9999 and int(row["bootstrap_seed"]) == 0
            if bootstrap:
                ci = bootstrap_ci(np.asarray(samples), np.median, "median", confidence=.95,
                                  n_resamples=9999, method="percentile", seed=0)
                assert math.isclose(ci.low, float(row["median_ci95_low_ms"]), rel_tol=1e-12)
                assert math.isclose(ci.high, float(row["median_ci95_high_ms"]), rel_tol=1e-12)
            counts.setdefault(row["category"], set()).add(row["kernel"])
            samples_total += len(samples)

        audit = json.loads((here / "audit.json").read_text())
        assert {k: len(v) for k, v in counts.items()} == audit["verified_counts"]
        assert len(rows) == audit["verified_series"] == 80
        assert samples_total == audit["verified_calls"] == 1600
        assert len({row["kernel"] for row in rows}) == audit["verified_kernels"] == 40
        print(f"Verified {len(manifest['files'])} evidence files, 40 kernels, 80 XL series, 1600 retained timings.")
        if bootstrap:
            print("All 80 median bootstrap confidence intervals match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="also recompute intervals using the repository statistics function")
    verify(parser.parse_args().bootstrap)
