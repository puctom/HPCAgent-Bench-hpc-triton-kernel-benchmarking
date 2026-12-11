# Reproduce in a fresh results directory

Run from the same cluster checkout with the existing GPU virtual environment. Use the recorded revision for both stage trees. Set `study` to this results directory and `dest` to an unused absolute output path. Each sbatch command requests one RTX 5060 Ti. Wait for that job to finish successfully before running the following command.

```bash
mkdir "$dest"
mkdir -p "$dest"/{chunks/sources,graph/sources,tree,graph/tree}
cp "$study"/{revision.txt,submit.sh} "$dest/"
cp "$study"/chunks/{probe.py,run.sh,summarize.py} "$dest/chunks/"
cp "$study"/chunks/sources/*.py "$dest/chunks/sources/"
cp "$study"/graph/{prepare.py,make_driver.py,probe.py,fixed_plan.py,payback.py} "$dest/graph/"
for tree in "$dest/tree" "$dest/graph/tree"; do
    git archive "$(cat "$dest/revision.txt")" hpcagent_bench helpers pyproject.toml | tar -x -C "$tree"
done
bash "$dest/submit.sh" chunks
# After chunk job completion
PYTHONPATH=. .venv/bin/python "$dest/chunks/summarize.py" "$dest/chunks"
cat "$dest/chunks/winner.txt"
python3 "$dest/graph/prepare.py" "$dest/graph/tree"
python3 "$dest/graph/make_driver.py"
bash "$dest/submit.sh" graph
# After graph job completion
PYTHONPATH=. .venv/bin/python "$dest/graph/summarize.py" "$dest/graph"
python3 "$dest/graph/payback.py"
```

The graph preparation script selects chunks from the new sweep and writes the call-plan binding in the isolated graph tree. The full-mode sources and the binding identify a fixed-buffer implementation together. Both stages write CLI logs, a canon database, a sample ledger and NumPy check JSON. The summary scripts check ledger source hashes, validation flags, variant coverage and per-run sample counts before writing plots and CSVs.
