"""Build case_study.db (schema.sql) from manifest.toml and the job outputs under raw/, then export every table and
the summary views as CSV under csv/. Rebuilds from scratch each time; nothing in the database is typed in by hand.

    python case_study_data/tools/build_db.py              # on a laptop, after copying raw/ back from the cluster

Inputs (all optional except the manifest): raw/timing/<job>/ (canon.db, versions.tsv, accuracy.jsonl, logs/, job.json),
raw/profile/<job>/ (<kernel>/<label>.csv, versions.tsv, work_counts.json, job.json), raw/profile_range/<job>/
(whole-call memory traffic), raw/baseline/<job>/ (Jan's
cuSPARSE references), raw/baseline/numba/canon.db (Eliisabet's Numba handoff).
"""

import csv
import json
import re
import sqlite3
import sys
from collections import defaultdict

from manifest import ROOT, load

RAW = ROOT / "raw"
DB = ROOT / "case_study.db"
CSV_DIR = ROOT / "csv"

# ncu --page raw prints scaled units; convert to the base unit of tools/metrics.tsv (time in ns).
SCALE = {"": 1, "byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12, "inst": 1, "Kinst": 1e3,
         "Minst": 1e6, "Ginst": 1e9, "nsecond": 1, "usecond": 1e3, "msecond": 1e6, "second": 1e9, "ns": 1, "us": 1e3, "ms": 1e6, "s": 1e9, "%": 1,
         "register/thread": 1, "block": 1, "thread": 1, "warp": 1, "cycle": 1, "Kcycle": 1e3, "Mcycle": 1e6}
WARM = ("for the whole timed call as one range (range replay, caches not flushed, write-backs and copies included): "
        "use this for rooflines and bandwidth (job profile_range)")
CALL_METRICS = (("dram_read_bytes_call", "dram__bytes_op_read.sum", "byte", "bytes read from DRAM " + WARM),
                ("dram_write_bytes_call", "dram__bytes_op_write.sum", "byte", "bytes written to DRAM " + WARM),
                ("l2_bytes_call", "lts__t_bytes.sum", "byte", "bytes through the L2 cache " + WARM))
USED = {line.split("\t")[1] for line in (ROOT / "tools" / "metrics.tsv").read_text().splitlines()[1:] if line.strip()}


def connect() -> sqlite3.Connection:
    DB.unlink(missing_ok=True)
    db = sqlite3.connect(DB)
    db.executescript((ROOT / "schema.sql").read_text())
    return db


def jobs_in(kind: str):
    base = RAW / kind
    if base.is_dir():
        for d in sorted(base.iterdir()):
            if d.is_dir() and (d / "job.json").is_file():
                yield d, json.loads((d / "job.json").read_text())


def add_job(db, facts: dict) -> int:
    keys = ("node", "gpu", "driver", "cuda", "torch", "triton", "cupy", "python", "cpu", "repo_commit")
    vals = tuple(str(facts.get(k, "")) for k in keys)
    db.execute(f"INSERT OR IGNORE INTO environment ({', '.join(keys)}) VALUES ({', '.join('?' * len(keys))})", vals)
    env_id = db.execute(f"SELECT env_id FROM environment WHERE {' AND '.join(k + ' = ?' for k in keys)}", vals).fetchone()[0]
    notes = f"uncommitted: {facts['dirty']}" if facts.get("dirty") else ""
    db.execute("INSERT INTO job VALUES (?, ?, ?, ?, ?, ?)",
               (facts["job_id"], env_id, facts["kind"], facts.get("repeat_idx"), facts["started_at"], notes))
    return facts["job_id"]


def versions_tsv(d) -> dict:
    with open(d / "versions.tsv") as f:
        return {(r["kernel"], r["label"]): r for r in csv.DictReader(f, delimiter="\t")}


def load_manifest(db) -> dict:
    kernels, versions = load()
    for k in kernels.values():
        db.execute("INSERT INTO kernel (kernel, owner, domain, datatype, target, entry) VALUES (?, ?, ?, ?, ?, ?)",
                   (k.name, k.owner, k.domain, k.datatype, k.target, k.entry))
    ids = {}
    for i, v in enumerate(versions):
        cur = db.execute(
            "INSERT INTO version (kernel, label, ord, kind, title, idea, outcome, parent, origin, source, file, "
            "file_sha256, run) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (v.kernel, v.label, i, v.kind, v.title, v.idea, v.outcome, v.parent, v.origin, v.source,
             str(v.path.relative_to(ROOT.parent)), v.sha256(), v.run))
        ids[(v.kernel, v.run)] = (cur.lastrowid, v)
    with open(ROOT / "tools" / "metrics.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            db.execute("INSERT INTO metric_def VALUES (?, ?, ?, ?, ?)",
                       (r["metric"], r["ncu_name"], r["unit"], r["agg"], r["meaning"]))
    return ids


def load_timing(db, ids: dict) -> list[str]:
    warnings = []
    for d, facts in jobs_in("timing"):
        job = add_job(db, facts)
        ran = versions_tsv(d)
        canon = sqlite3.connect(d / "canon.db")
        canon.row_factory = sqlite3.Row
        run_ids = {}
        for row in canon.execute("SELECT * FROM canon"):
            key = (row["kernel"], row["run"])
            if key not in ids:
                warnings.append(f"job {job}: canon row {key} is not in the manifest")
                continue
            vid, v = ids[key]
            sha = ran.get((v.kernel, v.label), {}).get("sha256", "")
            if sha != v.sha256():
                warnings.append(f"job {job}: {v.kernel} {v.label} ran a file with sha {sha[:12]}, manifest has {v.sha256()[:12]}")
            log = d / "logs" / v.kernel / f"{v.label}.log"
            text = log.read_text(errors="replace") if log.is_file() else ""
            later = 1 if "later-call validation: SUCCESS" in text else (0 if "later call did not validate" in text else None)
            reps = json.loads(row["reps_ms"]) if row["reps_ms"] else []
            compile_s = sum(row[c] or 0 for c in ("transform_time", "codegen_time", "compile_time")) or None
            cur = db.execute(
                "INSERT INTO run (version_id, job_id, datatype, status, validated, later_call_validated, n_samples, "
                "compile_s, file_sha256, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (vid, job, row["datatype"], row["status"], row["validated"], later, len(reps), compile_s, sha,
                 (row["failure"] + " " + row["error"]).strip()))
            run_ids[v.run, v.kernel] = cur.lastrowid
            db.executemany("INSERT INTO sample VALUES (?, ?, ?)", [(cur.lastrowid, i, ms) for i, ms in enumerate(reps)])
        for (kernel, label), r in ran.items():
            if not any(k == kernel and ids[(k, run)][1].label == label for run, k in run_ids):
                warnings.append(f"job {job}: {kernel} {label} has no canon row (exit status {r['status']})")
        acc = d / "accuracy.jsonl"
        if acc.is_file():
            latest = {}
            for line in acc.read_text().splitlines():
                rec = json.loads(line)
                if rec["stage"] == "first-call":
                    if (rec["run"], rec["kernel"]) in run_ids:
                        db.execute("UPDATE run SET first_call_s = ? WHERE run_id = ?",
                                   (rec["seconds"], run_ids[rec["run"], rec["kernel"]]))
                    continue
                for o in rec["outputs"]:
                    latest[(rec["run"], rec["kernel"], rec["stage"], o["output"])] = (rec, o)
            for (run, kernel, stage, output), (rec, o) in latest.items():
                if (run, kernel) not in run_ids:
                    continue
                db.execute("INSERT INTO accuracy (run_id, stage, output, n, max_abs_err, max_ref, band_use, "
                           "band_use_base, nan_mismatch, rtol, atol, atol_eff) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (run_ids[run, kernel], stage, output, o.get("n"), o.get("max_abs_err"), o.get("max_ref"),
                            o.get("band_use"), o.get("band_use_base", o.get("band_use")), o.get("nan_mismatch"),
                            rec["rtol"], rec["atol"], o.get("atol_eff")))
    return warnings


def ncu_rows(path) -> list[dict]:
    """The launches of an `ncu --csv --page raw` export, values in base units (metrics.tsv)."""
    lines = [ln for ln in path.read_text(errors="replace").splitlines() if ln.startswith('"')]
    if len(lines) < 2:
        return []
    head, units, *data = csv.reader(lines)
    rows = []
    for values in data:
        row = {"Kernel Name": values[head.index("Kernel Name")]}
        for name, unit, value in zip(head, units, values, strict=False):
            if "__" not in name:
                continue
            if name in USED and unit not in SCALE:  # never import a counter in an unknown unit as if it were base
                raise ValueError(f"{path}: {name} in unknown unit {unit!r}: add it to SCALE")
            try:
                row[name] = float(value.replace(",", "")) * SCALE.get(unit, 1)
            except ValueError:
                pass
        rows.append(row)
    return rows


def short_name(kernel_name: str) -> str:
    """Triton kernels keep their Python names; cut CUDA templates to their base name."""
    return re.split(r"[<(]", kernel_name, maxsplit=1)[0].replace("void ", "").strip() or kernel_name


def load_profiles(db, ids: dict) -> list[str]:
    warnings = []
    mdef = list(db.execute("SELECT metric, ncu_name, agg FROM metric_def"))
    for d, facts in jobs_in("profile"):
        job = add_job(db, facts)
        ran = versions_tsv(d)
        for (kernel, label), r in ran.items():
            vid, v = next(((vid, v) for (k, run), (vid, v) in ids.items() if k == kernel and v.label == label), (None, None))
            path = d / kernel / f"{label}.csv"
            if vid is None or not path.is_file():
                warnings.append(f"profile job {job}: no report for {kernel} {label} (exit status {r['status']})")
                continue
            if r["sha256"] != v.sha256():
                warnings.append(f"profile job {job}: {kernel} {label} profiled a different file")
            launches = ncu_rows(path)
            cur = db.execute("INSERT INTO profile (version_id, job_id, report, launches) VALUES (?, ?, ?, ?)",
                             (vid, job, str((d / kernel / f"{label}.ncu-repz").relative_to(ROOT.parent)), len(launches)))
            groups = defaultdict(list)
            for row in launches:
                groups[short_name(row["Kernel Name"])].append(row)
            groups["*"] = launches
            for gk, rows in groups.items():
                weight = [row.get("gpu__time_duration.sum", 0.0) for row in rows]
                for metric, ncu, agg in mdef:
                    vals = [(row[ncu], w) for row, w in zip(rows, weight, strict=True) if ncu in row]
                    if not vals:
                        continue
                    if agg == "sum":
                        value = sum(x for x, _ in vals)
                    elif agg == "max":
                        value = max(x for x, _ in vals)
                    else:
                        tw = sum(w for _, w in vals)
                        value = sum(x * w for x, w in vals) / tw if tw else None
                    db.execute("INSERT INTO profile_metric VALUES (?, ?, ?, ?)", (cur.lastrowid, gk, metric, value))
        work = d / "work_counts.json"
        if work.is_file():
            for w in json.loads(work.read_text()):
                db.execute("INSERT OR REPLACE INTO work VALUES (?, ?, ?, ?, ?)",
                           (w["kernel"], w["quantity"], w["value"], w["unit"], w["how_counted"]))
    # Whole-call memory traffic with warm caches (jobs/profile_range.sbatch): one range per version, attached to the
    # version's kernel-replay profile as gpu_kernel '*'. The range's duration is not imported (it includes host gaps).
    for metric, ncu, unit, meaning in CALL_METRICS:
        db.execute("INSERT INTO metric_def VALUES (?, ?, ?, 'sum', ?)", (metric, ncu, unit, meaning))
    for d, facts in jobs_in("profile_range"):
        job = add_job(db, {**facts, "kind": "profile"})
        db.execute("UPDATE job SET notes = trim(notes || ' range replay (app-range), caches not flushed: the *_call "
                   "metrics') WHERE job_id = ?", (job,))
        for (kernel, label), r in versions_tsv(d).items():
            vid, v = next(((vid, v) for (k, run), (vid, v) in ids.items() if k == kernel and v.label == label), (None, None))
            path = d / kernel / f"{label}.csv"
            rows = ncu_rows(path) if vid is not None and path.is_file() else []
            if len(rows) != 1:
                warnings.append(f"range profile job {job}: {kernel} {label}: {len(rows)} ranges (exit {r['status']})")
                continue
            if r["sha256"] != v.sha256():
                warnings.append(f"range profile job {job}: {kernel} {label} profiled a different file")
            pid = db.execute("SELECT profile_id FROM profile WHERE version_id = ? ORDER BY job_id LIMIT 1", (vid,)).fetchone()
            if pid is None:
                warnings.append(f"range profile job {job}: {kernel} {label} has no kernel-replay profile to attach to")
                continue
            for metric, ncu, _unit, _meaning in CALL_METRICS:
                if ncu in rows[0]:
                    db.execute("INSERT INTO profile_metric VALUES (?, '*', ?, ?)", (pid[0], metric, rows[0][ncu]))
    # CloudSC has no closed-form flop count: use the executed fp64 flops of the final owner version.
    row = db.execute(
        "SELECT SUM(CASE m.metric WHEN 'fp64_fma' THEN 2 * m.value ELSE m.value END) FROM profile_metric m "
        "JOIN profile p USING (profile_id) JOIN version v USING (version_id) "
        "WHERE v.kernel = 'cloudsc_monolith' AND v.label = 'skip' AND m.gpu_kernel = '*' "
        "AND m.metric IN ('fp64_add', 'fp64_mul', 'fp64_fma')").fetchone()
    if row and row[0]:
        db.execute("INSERT OR REPLACE INTO work VALUES ('cloudsc_monolith', 'useful_flops', ?, 'flop', ?)",
                   (row[0], "no closed form: the EXECUTED fp64 flops (add + mul + 2 fma, Nsight Compute) of Klejdi's "
                            "final version 'skip' in the profile job, so this includes any redundant work it does"))
    return warnings


def add_baseline(db, kernel, name, impl, hardware, datatype, primary, source, notes, repeats) -> None:
    cur = db.execute("INSERT INTO baseline (kernel, name, implementation, hardware, datatype, primary_baseline, "
                     "source, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                     (kernel, name, impl, hardware, datatype, primary, source, notes))
    for rep, samples in enumerate(repeats, start=1):
        db.executemany("INSERT INTO baseline_sample VALUES (?, ?, ?, ?)",
                       [(cur.lastrowid, rep, i, ms) for i, ms in enumerate(samples)])


def load_baselines(db) -> list[str]:
    warnings = []
    kernels = {r[0]: r[1] for r in db.execute("SELECT kernel, datatype FROM kernel")}
    # Eliisabet's handoff canon.db (harness schema): repeat 1 = run 'cpu-numba' (her default baseline), repeat 2 =
    # 'cpu-numba-repeat2'; separate processes, 20 retained calls each.
    numba = RAW / "baseline" / "numba" / "canon.db"
    if numba.is_file():
        src = sqlite3.connect(f"file:{numba}?mode=ro", uri=True)
        for k, dtype in kernels.items():
            rows = {run: (dt, cpu, v, s, json.loads(reps)) for run, dt, cpu, v, s, reps in src.execute(
                "SELECT run, datatype, cpu, validated, status, reps_ms FROM canon WHERE kernel = ? AND preset = 'XL' "
                "AND run IN ('cpu-numba', 'cpu-numba-repeat2')", (k,))}
            if "cpu-numba" not in rows:
                warnings.append(f"numba {k}: not in raw/baseline/numba/canon.db")
                continue
            reps = [rows[r] for r in ("cpu-numba", "cpu-numba-repeat2") if r in rows]
            for dt, _cpu, v, s, _ in reps:
                if dt != dtype or v != 1 or s != "ok":
                    warnings.append(f"numba {k}: {dt}, validated={v}, status={s} (case study: {dtype})")
            add_baseline(db, k, "numba-48c", "Numba (the repo's CPU baseline)", f"{reps[0][1]}, 48 cores",
                         reps[0][0], 1, "raw/baseline/numba/canon.db (Eliisabet's handoff, origin/benchmarking_numbas "
                         "@ bcdc1c34d, harness 1.0.5, Euler)",
                         "repeat 1 = run cpu-numba (her default baseline), repeat 2 = cpu-numba-repeat2; separate "
                         "processes; the two can differ by tens of percent (see raw/baseline/numba/README.md)",
                         [r[4] for r in reps])
    for d, _facts in jobs_in("baseline"):
        mf = sorted((d / "minife").glob("rep*/ref_cusparse_XL.json"))
        if mf:
            add_baseline(db, "minife", "cusparse-cg", "CG with cuSPARSE SpMV + cuBLAS (CuPy), Jan's reference",
                         "NVIDIA GeForce RTX 5060 Ti", "float64", 0, f"raw/baseline/{d.name}/minife",
                         "int32 cast and matrix build inside the timed call", [json.loads(p.read_text())["timed_ms"] for p in mf])
        st = sorted((d / "sptrsv_level").glob("rep*/ref_cusparse_XL.json"))
        for mode, name in (("analysis-once", "cusparse-spsv"), ("full", "cusparse-spsm-full")):
            reps = [json.loads(p.read_text())["modes"][mode]["timed_ms"] for p in st
                    if mode in json.loads(p.read_text())["modes"]]
            if reps:
                add_baseline(db, "sptrsv_level", name, f"cuSPARSE ({mode}), Jan's reference",
                             "NVIDIA GeForce RTX 5060 Ti", "float64", 0, f"raw/baseline/{d.name}/sptrsv_level",
                             "analysis once, untimed" if mode == "analysis-once" else "analysis inside every call", reps)
    return warnings


def export_csv(db) -> None:
    CSV_DIR.mkdir(exist_ok=True)
    names = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name")]
    for name in names:
        cur = db.execute(f"SELECT * FROM {name}")
        with open(CSV_DIR / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([c[0] for c in cur.description])
            w.writerows(cur)


def main() -> int:
    db = connect()
    ids = load_manifest(db)
    warnings = load_timing(db, ids) + load_profiles(db, ids) + load_baselines(db)
    db.commit()
    export_csv(db)
    counts = {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("version", "job", "run", "sample", "accuracy", "profile", "profile_metric", "work", "baseline")}
    print(f"{DB.relative_to(ROOT.parent)}: {counts}")
    for w in warnings:
        print("WARNING", w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
