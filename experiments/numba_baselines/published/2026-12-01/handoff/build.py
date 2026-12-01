"""Export the verified publication into a canon database with compatible run labels."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tarfile
import tempfile


def build(published, output):
    subprocess.run([sys.executable, str(published / "verify.py")], check=True)
    output.mkdir(parents=True, exist_ok=False)
    database = output / "canon.db"
    with (published / "timings.tsv").open() as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    assert len(rows) == 80
    mapped = []
    with tempfile.TemporaryDirectory(prefix="canon-handoff-") as temporary:
        root = Path(temporary)
        with tarfile.open(published / "evidence.tar.gz") as archive:
            archive.extractall(root, filter="data")
        first = root / rows[0]["artifact_directory"] / "canon.db"
        with sqlite3.connect(f"file:{first}?mode=ro", uri=True) as source, sqlite3.connect(database) as target:
            source.backup(target)
            target.execute("PRAGMA journal_mode=DELETE")
            for name, in target.execute("SELECT name FROM sqlite_master WHERE type='table' AND name!='canon'"):
                assert target.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0] == 0, name
            target.execute("DELETE FROM canon")
            columns = [v[1] for v in target.execute("PRAGMA table_info(canon)")]
            quoted = ",".join(f'"{name}"' for name in columns)
            for row in rows:
                directory = root / row["artifact_directory"]
                with sqlite3.connect(f"file:{directory / 'canon.db'}?mode=ro", uri=True) as source:
                    source.row_factory = sqlite3.Row
                    found = source.execute(
                        'SELECT * FROM canon WHERE run=? AND kernel=? AND "column"=?',
                        (row["run"], row["kernel"], "numba"),
                    ).fetchall()
                    assert len(found) == 1
                    original = dict(found[0])
                with sqlite3.connect(f"file:{directory / 'ledger.db'}?mode=ro", uri=True) as ledger:
                    found = ledger.execute(
                        'SELECT measurement_id,validated,status FROM measurements WHERE run=? AND kernel=? AND "column"=?',
                        (row["run"], row["kernel"], "numba"),
                    ).fetchall()
                    assert len(found) == 1 and found[0][1:] == (1, "ok")
                    samples = [v[0] for v in ledger.execute(
                        "SELECT host_ms FROM timing_samples WHERE measurement_id=? ORDER BY sample_index", (found[0][0],)
                    )]
                assert len(samples) == 20 and all(math.isfinite(v) and v > 0 for v in samples)
                assert original["validated"] == 1 and original["status"] == "ok" and not original["failure"]
                assert original["preset"] == "XL" and original["datatype"] == row["cli_datatype"]
                assert math.isclose(statistics.median(samples), original["median_ms"], rel_tol=1e-12)
                assert json.loads(original["reps_ms"]) == samples
                if row["run"].endswith("repeat1"):
                    label = "cpu-numba"
                else:
                    assert row["run"].endswith("repeat2"), row["run"]
                    label = "cpu-numba-repeat2"
                exported = {**original, "run": label}
                target.execute(
                    f'INSERT INTO canon ({quoted}) VALUES ({",".join("?" for _ in columns)})',
                    [exported[name] for name in columns],
                )
                mapped.append({**row, "source_run": row["run"], "run": label,
                               "source_canon_row": original})
            target.commit()
            assert target.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert target.execute("PRAGMA foreign_key_check").fetchall() == []
            assert target.execute("PRAGMA user_version").fetchone()[0] == 40
            counts = target.execute("SELECT run,COUNT(*) FROM canon GROUP BY run ORDER BY run").fetchall()
            assert counts == [("cpu-numba", 40), ("cpu-numba-repeat2", 40)], counts
            assert target.execute(
                'SELECT COUNT(*) FROM (SELECT run,"column",kernel,COUNT(*) n FROM canon GROUP BY run,"column",kernel HAVING n!=1)'
            ).fetchone()[0] == 0
            target.execute("VACUUM")

    audit = json.loads((published / "audit.json").read_text())
    metadata = {
        "database_sha256": hashlib.sha256(database.read_bytes()).hexdigest(),
        "schema": "hb-results-v1.0", "schema_version": 40,
        "source_evidence_sha256": hashlib.sha256((published / "evidence.tar.gz").read_bytes()).hexdigest(),
        "selection_policy": "cpu-numba uses repeat1 for every kernel; repeat2 is preserved separately. No pooling or selection by runtime.",
        "default_run": "cpu-numba", "second_run": "cpu-numba-repeat2",
        "verified_kernels": 40, "verified_series": 80, "retained_calls": 1600,
        "warmups_per_series": 1, "input_seed": 0, "bootstrap_resamples": 9999, "bootstrap_seed": 0,
        "bootstrap_confidence": .95, "bootstrap_method": "percentile",
        "hpcagent_bench_version": "1.0.5", "clock": "child", "physical_cores": 48,
        "base_source": audit["base_source"], "unavailable": audit["unavailable"],
        "failed_attempts": audit["failed_attempts"], "hardware_exception": audit["hardware_exception"],
        "run_to_run_changes": audit["run_to_run_changes"], "series": mapped,
    }
    (output / "handoff.json").write_text(json.dumps(metadata, indent=2) + "\n")
    shutil.copy2(Path(__file__), output / "build.py")
    (output / "README.md").write_text("""# CPU baseline canon.db handoff

This is a copy/export of validated HPCAgent-Bench 1.0.5 XL measurements, using
the original database schema (user_version 40). No measurements were rerun.

* `cpu-numba`: repeat1 of each of 40 successful kernels, 20 retained calls each.
* `cpu-numba-repeat2`: repeat2 of those same kernels, another 20 calls each.
* Column `numba`, preset `XL`, original precision, timestamps, hardware and
  validation metadata are preserved. `reps_ms` retains all 1600 per-call samples.

The default baseline is the first series for every kernel, selected by run
number rather than runtime. There is no pooled median or interval. Filter to
one run per column when plotting; the sample GPU script already requests
`cpu-numba` and `gpu-triton` explicitly. To examine the second CPU series,
use `--canon-run cpu-numba-repeat2` instead of `--canon-run cpu-numba`.

```bash
hpcagent-bench run-framework --summarize canon.db --canon-run cpu-numba
hpcagent-bench run-framework --summarize canon.db --canon-run cpu-numba-repeat2
```

`handoff.json` maps every exported row to its original job, run, source canon
row, archive location, saved uncertainty and precision notes. The archived
evidence is `experiments/numba_baselines/published/2026-12-01/evidence.tar.gz`.
`build.py` rebuilds this file from that verified publication using standard
Python and SQLite; pass a fresh output directory to avoid replacing artifacts.

Important comparison details:

* All runs used 48 physical cores on one socket and the child clock. Most CPUs
  were EPYC 9654; the SeisSol batched-GEMM pilot used EPYC 7742.
* `ls3df_scf` and `edge_laplacian` succeeded in FP64 after FP32 failures.
  Compare them to FP64 GPU measurements. The unchanged sample GPU script's
  `fp32-if-allowed` selector would choose FP32 for them, so these cases require
  an explicit matching-precision GPU invocation.
* FFT3D uses the documented local Numba/SciPy FFT recovery baseline, rather
  than the original generated direct DFT. The source is in the evidence archive.
* `lu_solver` has no runnable v1.0.5 benchmark definition and no fabricated row.
* Within-series confidence intervals do not describe all variation between
  processes: CFD, GEM and LavaMD had median shifts of about 26–38%.

Use XL on the GPU too, and match the measured source, actual dimensions and
precision. For the sample GPU script, choose a fresh `WORK` directory: it only
copies `BASELINE` if its working canon.db does not already exist. Send the
database together with these notes so the recovery cases remain identifiable.

Rebuild from the repository root:

```bash
python3 experiments/numba_baselines/published/2026-12-01/handoff/build.py --published experiments/numba_baselines/published/2026-12-01 --out /tmp/new-canon-handoff
```
""")
    (output / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in sorted(output.iterdir()) if path.is_file() and path.name != "SHA256SUMS"
    ))
    print(f"Created {database}: 40 validated rows per CPU run, 1600 raw XL samples retained.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.published.resolve(), args.out.resolve())
