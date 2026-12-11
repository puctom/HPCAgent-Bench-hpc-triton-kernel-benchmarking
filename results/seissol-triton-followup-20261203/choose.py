"""Select a validated L tile, or require an XL challenger to win both rounds."""
import sqlite3
import sys
from pathlib import Path
from statistics import median

path, preset, rounds, incumbent, *challengers = sys.argv[1:]
labels = rounds.split(",")
with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
    def measurements(name):
        result = []
        for label in labels:
            rows = db.execute(
                "SELECT t.device_ms FROM timing_samples t JOIN measurements m USING (measurement_id) "
                "WHERE m.run=? AND m.status='ok' AND m.validated=1",
                (f"{name}-{preset}-{label}",),
            ).fetchall()
            if len(rows) != 20:
                return []
            result.append(median(value for value, in rows))
        return result

    control = measurements(incumbent)
    if not control:
        sys.exit(f"No complete validated measurements for {incumbent} at {preset} in {rounds}")
    winner = incumbent
    for challenger in challengers:
        times = measurements(challenger)
        if times and all(candidate < baseline for candidate, baseline in zip(times, control, strict=True)):
            winner, control = challenger, times
    print(winner)
