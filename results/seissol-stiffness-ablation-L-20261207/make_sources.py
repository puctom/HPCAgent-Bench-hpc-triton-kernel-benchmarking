"""Build the isolated ablations from the two archived scalar sources."""
import re
from pathlib import Path
from textwrap import indent

root = Path(__file__).resolve().parent
sources = root / "sources"
scalar = (sources / "scalar.py").read_text()
unrolled = (sources / "unrolled.py").read_text()


def write(name, code):
    compile(code, f"{name}.py", "exec")
    (sources / f"{name}.py").write_text(code)


run_loop = "for step in tl.static_range(4):"
assert unrolled.count(run_loop) == 4
write("rolled", unrolled.replace(run_loop, "for step in tl.range(0, 4, loop_unroll_factor=1):"))


def specialize(match):
    start, end, body = match.groups()
    start = start or "0"
    return (
        "    if SHORT:\n"
        "        for entry in tl.static_range(8):\n"
        f"            if entry >= {start} and entry < {end}:\n"
        + indent(body, "        ")
        + f"    else:\n        for entry in range({start}, {end}):\n"
        + indent(body, "    ")
    )


def add_short_path(code):
    start = code.index("    common = tl.load(count)\n", code.index("def _stiffness"))
    end = code.index("    dst = tmp", start)
    accumulation = code[start:end].replace("common, NB, I1, K2)", "common, NB, I1, K2, SHORT)")
    helper = (
        "@triton.jit\n"
        "def _accumulate(field, valid, cols, count, w0, w1, w2, w3,\n"
        "                T: tl.constexpr, NB: tl.constexpr, I1: tl.constexpr, K2: tl.constexpr, SHORT: tl.constexpr):\n"
        + accumulation.replace("tmp.dtype.element_ty", "T")
        + "    return a0, a1, a2, a3\n\n\n"
    )
    inner = """    lengths = tl.load(count + 3 + tl.arange(0, 4))
    if tl.max(lengths, 0) <= 8:
        a0, a1, a2, a3 = _accumulate(field, valid, cols, count, w0, w1, w2, w3,
                                     tmp.dtype.element_ty, NB, I1, K2, True)
    else:
        a0, a1, a2, a3 = _accumulate(field, valid, cols, count, w0, w1, w2, w3,
                                     tmp.dtype.element_ty, NB, I1, K2, False)
"""
    code = code[:start] + inner + code[end:]
    anchor = "@triton.jit\ndef _stiffness("
    code = code.replace(anchor, helper + anchor)
    code = code.replace("K2: tl.constexpr):\n    common = tl.load(count)",
                        "K2: tl.constexpr, SHORT: tl.constexpr):\n    common = tl.load(count)", 1)
    code, count = re.subn(
        r"^    for entry in range\((?:(start|common), )?(.+)\):\n((?:        [^\n]+\n)+)",
        specialize, code, flags=re.MULTILINE,
    )
    assert count == 4
    return code


write("shortrows", add_short_path(scalar))

# Hybrid excludes the tiles that the tensor path will add to the scalar residual.
hybrid_scalar = scalar.replace(
    "S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr):\n    return tl.load",
    "S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, tiles):\n    live = tl.load",
    1,
).replace(
    "other=0) != 0\n\n\n@triton.jit\ndef _common",
    """other=0) != 0
    if tiles is not None:
        index = ((row // NB) * triton.cdiv(NB, 32) + row % NB // 32) * triton.cdiv(NB, 16) + col // 16
        dense = tl.load(tiles + index, (row < 3 * NB) & (col < NB), other=0) >= 256
        live = live & ~dense
    return live


@triton.jit
def _common""",
    1,
).replace(
    "S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, BLOCK: tl.constexpr):\n    group",
    "S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, BLOCK: tl.constexpr, tiles=None):\n    group",
    1,
).replace("col, NB, S0, S1, S2),", "col, NB, S0, S1, S2, tiles),")
assert hybrid_scalar.count("S1, S2, tiles),") == 4

tensor = (root / "tensor.py").read_text()
for name, threshold in (("densegemm", 0), ("blockgemm", 1), ("hybrid", 256)):
    hybrid = name == "hybrid"
    code = hybrid_scalar if hybrid else scalar
    code = code.replace("def kernel(Q, I, kDivM, star):", "def scalar_kernel(Q, I, kDivM, star):")
    write(name, code + f"\n\nMIN_NNZ = {threshold}\n"
          + f"HYBRID = {hybrid}\n\n" + tensor)
