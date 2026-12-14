-- case_study.db: every measurement of the case-study kernels at XL, raw. Built by tools/build_db.py from
-- manifest.toml and the job outputs under raw/; never edited by hand. No derived numbers are stored (no medians,
-- no speedups): the views at the end compute the usual summaries from the stored samples.
PRAGMA foreign_keys = ON;

-- ------------------------------------------------------------------------------------------------- what was run
CREATE TABLE kernel (
    kernel      TEXT PRIMARY KEY,            -- the benchmark name (run-framework -b)
    owner       TEXT NOT NULL,               -- whose case study it is
    domain      TEXT NOT NULL,
    datatype    TEXT NOT NULL,               -- float32 | float64: the lowest precision that passes the harness
    preset      TEXT NOT NULL DEFAULT 'XL',
    target      TEXT NOT NULL,               -- the benchmark's Triton file a version replaces
    entry       TEXT NOT NULL                -- the entry function the harness calls
) STRICT;

CREATE TABLE version (
    version_id  INTEGER PRIMARY KEY,
    kernel      TEXT NOT NULL REFERENCES kernel (kernel),
    label       TEXT NOT NULL,               -- as in the owner's notes (v0, AIT+B, sparseflux, ...)
    ord         INTEGER NOT NULL,            -- order in manifest.toml (the story order)
    kind        TEXT NOT NULL CHECK (kind IN ('triton', 'external')),
    title       TEXT NOT NULL,
    idea        TEXT NOT NULL,
    outcome     TEXT NOT NULL CHECK (outcome IN ('baseline', 'improved', 'slower')),
    parent      TEXT NOT NULL DEFAULT '',    -- label of the version the idea was added to
    origin      TEXT NOT NULL CHECK (origin IN ('owner', 'ours')),
    source      TEXT NOT NULL,               -- where the file came from (branch @ commit, or the lab)
    file        TEXT NOT NULL,               -- case_study_data/versions/<kernel>/<label>.py
    file_sha256 TEXT NOT NULL,
    run         TEXT NOT NULL,               -- the --canon-run label: triton-<label> | external-<label>
    UNIQUE (kernel, label)
) STRICT;

-- ------------------------------------------------------------------------------------------------- where and how
CREATE TABLE environment (
    env_id      INTEGER PRIMARY KEY,
    node        TEXT NOT NULL,
    gpu         TEXT NOT NULL,
    driver      TEXT NOT NULL,
    cuda        TEXT NOT NULL,               -- torch.version.cuda
    torch       TEXT NOT NULL,
    triton      TEXT NOT NULL,
    cupy        TEXT NOT NULL,
    python      TEXT NOT NULL,
    cpu         TEXT NOT NULL,
    repo_commit TEXT NOT NULL,               -- the case-study-data commit the job ran (harness + versions)
    UNIQUE (node, gpu, driver, cuda, torch, triton, cupy, python, cpu, repo_commit)
) STRICT;

CREATE TABLE job (
    job_id      INTEGER PRIMARY KEY,         -- the Slurm job id
    env_id      INTEGER NOT NULL REFERENCES environment (env_id),
    kind        TEXT NOT NULL CHECK (kind IN ('timing', 'profile', 'baseline')),
    repeat_idx  INTEGER,                     -- timing jobs: 1, 2, 3 (independent repeats); NULL otherwise
    started_at  TEXT NOT NULL,               -- ISO 8601
    notes       TEXT NOT NULL DEFAULT ''
) STRICT;

-- ------------------------------------------------------------------------------------------------- timings
-- One row per (version, timing job): one run-framework invocation, its canon row. The timed calls are in sample.
CREATE TABLE run (
    run_id               INTEGER PRIMARY KEY,
    version_id           INTEGER NOT NULL REFERENCES version (version_id),
    job_id               INTEGER NOT NULL REFERENCES job (job_id),
    datatype             TEXT NOT NULL,      -- as the harness recorded it
    status               TEXT NOT NULL,      -- ok | crash | timeout (canon.status)
    validated            INTEGER,            -- first call matched the reference (canon.validated); NULL = not compared
    later_call_validated INTEGER,            -- the median timed call's output matched too (from the log / hook)
    n_samples            INTEGER NOT NULL,   -- timed calls kept (after the harness's warm-up call)
    compile_s            REAL,               -- canon.compile_time (+ transform/codegen): the harness's own count, which
                                             -- does NOT include Triton's JIT compile (that happens in the first call)
    first_call_s         REAL,               -- wall time of the warm-up/validation call: Triton's compile (cold cache)
                                             -- + one call + copies; the compile cost of a version
    file_sha256          TEXT NOT NULL,      -- sha256 of the file that was in place when it ran (must equal version's)
    error                TEXT NOT NULL DEFAULT '',
    UNIQUE (version_id, job_id)
) STRICT;

CREATE TABLE sample (
    run_id      INTEGER NOT NULL REFERENCES run (run_id),
    idx         INTEGER NOT NULL,            -- 0-based, execution order
    ms          REAL NOT NULL,               -- CUDA-event time of the whole call (the harness's native timing)
    PRIMARY KEY (run_id, idx)
) STRICT;

-- How close each output came to the tolerance band, recorded during the timing jobs' own validations.
CREATE TABLE accuracy (
    run_id      INTEGER NOT NULL REFERENCES run (run_id),
    stage       TEXT NOT NULL,               -- validation | later-call validation
    output      TEXT NOT NULL,               -- output argument name
    n           INTEGER,                     -- elements compared
    max_abs_err REAL,
    max_ref     REAL,                        -- max |reference|
    band_use    REAL,                        -- max |a - r| / (atol_eff + rtol |r|), the harness's band: <= 1 passes
    band_use_base REAL,                      -- the same with the base atol (no allowance for long sums)
    nan_mismatch INTEGER,
    rtol        REAL NOT NULL,
    atol        REAL NOT NULL,
    atol_eff    REAL,                        -- max(atol, eps_acc sqrt(l) max|r|): the harness's floor for sums of length l
    PRIMARY KEY (run_id, stage, output)
) STRICT;

-- ------------------------------------------------------------------------------------------------- profiles
-- One Nsight Compute capture of ONE timed harness call per version (run-framework -r 1, timed call bracketed by
-- cudaProfilerStart/Stop). Counters do not depend on clocks; take times from sample, never from here.
CREATE TABLE profile (
    profile_id  INTEGER PRIMARY KEY,
    version_id  INTEGER NOT NULL REFERENCES version (version_id),
    job_id      INTEGER NOT NULL REFERENCES job (job_id),
    report      TEXT NOT NULL,               -- raw/profile/<job>/<kernel>/<label>.ncu-repz (not in git: cluster scratch)
    launches    INTEGER NOT NULL,            -- GPU kernel launches in the captured call
    UNIQUE (version_id, job_id)
) STRICT;

CREATE TABLE metric_def (
    metric      TEXT PRIMARY KEY,            -- our short name
    ncu_name    TEXT NOT NULL,               -- the Nsight Compute metric
    unit        TEXT NOT NULL,
    agg         TEXT NOT NULL CHECK (agg IN ('sum', 'time_weighted', 'max')),  -- how launches combine
    meaning     TEXT NOT NULL
) STRICT;

-- Per GPU kernel (by name) of the captured call, and the call total under gpu_kernel = '*'.
CREATE TABLE profile_metric (
    profile_id  INTEGER NOT NULL REFERENCES profile (profile_id),
    gpu_kernel  TEXT NOT NULL,               -- kernel name as Nsight reports it, or '*' for the whole call
    metric      TEXT NOT NULL REFERENCES metric_def (metric),
    value       REAL,
    PRIMARY KEY (profile_id, gpu_kernel, metric)
) STRICT;

-- ------------------------------------------------------------------------------------------------- work, baselines
-- What one call needs in principle (same for every version of a kernel): the roofline's useful work.
CREATE TABLE work (
    kernel      TEXT NOT NULL REFERENCES kernel (kernel),
    quantity    TEXT NOT NULL,               -- useful_flops | compulsory_bytes | io_bytes | special_ops | ...
    value       REAL NOT NULL,
    unit        TEXT NOT NULL,
    how_counted TEXT NOT NULL,               -- the formula and its inputs, or where the number comes from
    PRIMARY KEY (kernel, quantity)
) STRICT;

-- Comparison points measured outside this pipeline (Eliisabet's 48-core Numba runs: primary = 1) or with other
-- tools (cuSPARSE references: primary = 0). External GPU codes run through the harness are versions (kind external).
CREATE TABLE baseline (
    baseline_id INTEGER PRIMARY KEY,
    kernel      TEXT NOT NULL REFERENCES kernel (kernel),
    name        TEXT NOT NULL,               -- e.g. numba-48c, cusparse-cg
    implementation TEXT NOT NULL,
    hardware    TEXT NOT NULL,
    datatype    TEXT NOT NULL,
    primary_baseline INTEGER NOT NULL CHECK (primary_baseline IN (0, 1)),
    source      TEXT NOT NULL,               -- file it was imported from, who measured it
    notes       TEXT NOT NULL DEFAULT '',
    UNIQUE (kernel, name)
) STRICT;

CREATE TABLE baseline_sample (
    baseline_id INTEGER NOT NULL REFERENCES baseline (baseline_id),
    repeat_idx  INTEGER NOT NULL,            -- independent repeat (job / process)
    idx         INTEGER NOT NULL,
    ms          REAL NOT NULL,
    PRIMARY KEY (baseline_id, repeat_idx, idx)
) STRICT;

-- ------------------------------------------------------------------------------------------------- views
-- Convenience only (computed on read, nothing stored). Median per run; then per version across timing jobs.
CREATE VIEW run_summary AS
WITH ranked AS (
    SELECT run_id, ms,
           ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY ms) AS r,
           COUNT(*) OVER (PARTITION BY run_id) AS n
    FROM sample
)
SELECT run_id,
       n,
       AVG(ms) FILTER (WHERE r IN ((n + 1) / 2, (n + 2) / 2)) AS median_ms,
       MIN(ms) AS min_ms,
       MAX(ms) AS max_ms
FROM ranked GROUP BY run_id;

CREATE VIEW version_summary AS
SELECT v.kernel, v.label, v.ord, v.kind, v.outcome, k.datatype,
       COUNT(r.run_id) AS jobs,
       SUM(s.n) AS samples,
       MIN(s.median_ms) AS lowest_job_median_ms,
       MAX(s.median_ms) AS highest_job_median_ms,
       (MAX(s.median_ms) - MIN(s.median_ms)) / MIN(s.median_ms) AS between_job_spread,
       MIN(r.validated) AS all_validated
FROM version v
JOIN kernel k USING (kernel)
LEFT JOIN run r ON r.version_id = v.version_id AND r.status = 'ok'
LEFT JOIN run_summary s ON s.run_id = r.run_id
GROUP BY v.version_id
ORDER BY v.kernel, v.ord;
