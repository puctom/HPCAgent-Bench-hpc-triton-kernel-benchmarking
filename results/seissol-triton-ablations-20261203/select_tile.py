"""Choose the lowest median among validated exploratory L tile measurements."""
import sqlite3
import sys
from pathlib import Path
from statistics import median

db = Path(sys.argv[1]).resolve()
with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
    runs = conn.execute("SELECT run, measurement_id FROM measurements "
                        "WHERE run LIKE 'pairs%-L-r1' AND status='ok' AND validated=1")
    medians = {}
    for label, mid in runs:
        samples = conn.execute("SELECT device_ms FROM timing_samples WHERE measurement_id=?", (mid,)).fetchall()
        assert len(samples) == 20
        medians[label.split("-")[0]] = median(value for value, in samples)
assert "pairs128w2" in medians
print(min(medians, key=medians.get))
