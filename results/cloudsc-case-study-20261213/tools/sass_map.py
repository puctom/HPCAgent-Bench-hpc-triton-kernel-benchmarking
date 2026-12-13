"""Join the per-instruction profile (SASS csv) with source lines from the cubin's line table."""
import collections
import csv
import re
import sys

SASS_TXT, PROFILE_CSV, SOURCE = sys.argv[1:4]

# offset -> (python line, inlined-at line, opcode text)
amap, cur = {}, (None, None, None)
for l in open(SASS_TXT):
    m = re.match(r'\s*//## File "([^"]+)", line (\d+)(?: inlined at "([^"]+)", line (\d+))?', l)
    if m:
        cur = (m.group(1), int(m.group(2)), int(m.group(4)) if m.group(4) else None)
        continue
    m = re.match(r"\s+/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;", l)
    if m and cur[0] is not None:
        amap[int(m.group(1), 16)] = (cur, m.group(2))

rows = list(csv.reader(open(PROFILE_CSV)))
hdr, data = rows[1], [r for r in rows[2:] if len(r) > 10]
ix = {h: i for i, h in enumerate(hdr)}
base = int(data[0][0], 16)
reasons = [h for h in hdr if h.startswith("stall_") and "Not Issued" not in h]


def opcode(s):
    s = re.sub(r"^@!?U?P[T0-9]+\s+", "", s.strip())
    return s.split()[0] if s else ""


out, mismatch, missing = [], 0, 0
for r in data:
    off = int(r[0], 16) - base
    if off not in amap:
        missing += 1
        continue
    (f, line, at), text = amap[off]
    if opcode(text).split(".")[0] != opcode(r[1]).split(".")[0]:
        mismatch += 1
    out.append({
        "off": off, "file": f, "line": line, "caller": at or line, "op": opcode(r[1]),
        "inst": float(r[ix["Instructions Executed"]] or 0), "samples": float(r[ix["Warp Stall Sampling (All Samples)"]] or 0),
        **{h: float(r[ix[h]] or 0) for h in reasons},
    })
files = collections.Counter(o["file"] for o in out)
print(f"{len(out)} instructions mapped, {missing} without line info, {mismatch} opcode mismatches; files {dict(files)}",
      file=sys.stderr)
with open(SOURCE.replace(".py", "_sass_by_line.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
