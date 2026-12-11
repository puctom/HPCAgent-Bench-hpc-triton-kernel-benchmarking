"""Generate the four-column run ablation from the frozen control."""
import re
from pathlib import Path

sources = Path(__file__).resolve().parent / "runs" / "sources"
source = (sources / "control.py").read_text()
source = source.replace(
    "    tl.store(counts + 7 * group, tl.sum((live[0] & (col < split)).to(tl.int32), 0))\n"
    "    tl.store(counts + 7 * group + 1, _common(live[0], live[1], col, NB))\n"
    "    tl.store(counts + 7 * group + 2, _common(live[2], live[3], col, NB))",
    "    common = tl.sum((live[0] & (col < split)).to(tl.int32), 0)\n"
    "    first_pair = _common(live[0], live[1], col, NB)\n"
    "    second_pair = _common(live[2], live[3], col, NB)\n"
    "    tl.store(counts + 7 * group, common)\n"
    "    tl.store(counts + 7 * group + 1, first_pair)\n"
    "    tl.store(counts + 7 * group + 2, second_pair)",
)
source = source.replace(
    "        tl.store(indices + (4 * group + side) * NB + position, col, mask)\n"
    "        tl.store(counts + 7 * group + 3 + side, tl.sum(mask.to(tl.int32), 0))",
    """        row_count = tl.sum(mask.to(tl.int32), 0)
        pair = first_pair if side < 2 else second_pair
        end = tl.where(position < common, common,
                       tl.where(position < pair, pair, row_count))
        # A run cannot cross a boundary where the participating rows change.
        run = (position + 3 < end) & (col + 3 < NB)
        for step in tl.static_range(1, 4):
            next_live = tl.gather(mask.to(tl.int32), tl.minimum(col + step, BLOCK - 1), 0)
            run = run & (next_live != 0)
        encoded = col + tl.where(run, NB, 0)
        tl.store(indices + (4 * group + side) * NB + position, encoded, mask)
        tl.store(counts + 7 * group + 3 + side, row_count)""",
)


def replace_loop(match):
    start, end, ptr, body = match.groups()
    return (
        f"    entry = {start or '0'}\n"
        f"    while entry < {end}:\n"
        f"        encoded = tl.load({ptr})\n"
        "        if encoded >= NB:\n"
        "            for step in tl.static_range(4):\n"
        "                col = encoded - NB + step\n"
        + "".join("        " + line for line in body.splitlines(keepends=True))
        + "            entry += 4\n"
        "        else:\n"
        "            col = encoded\n"
        + "".join("    " + line for line in body.splitlines(keepends=True))
        + "            entry += 1\n"
    )


source, count = re.subn(
    r"^    for entry in range\((?:(start|common), )?(.+)\):\n"
    r"        col = tl\.load\((.+)\)\n((?:        [^\n]+\n)+)",
    replace_loop, source, flags=re.MULTILINE,
)
assert count == 4 and "encoded = col + tl.where(run, NB, 0)" in source
compile(source, "columnruns.py", "exec")
(sources / "columnruns.py").write_text(source)
