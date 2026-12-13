import torch, triton, triton.language as tl

@triton.jit
def f64(value: tl.constexpr):
    return tl.full([], value, tl.float64)

@triton.jit
def sign(x):
    return tl.where(x > 0.0, f64(1.0), tl.where(x < 0.0, f64(-1.0), f64(0.0)))

@triton.jit
def demo(x_ptr, who_ptr, sign_ptr, bare_ptr, exact_ptr, n, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)   # the columns this program owns
    m = lane < n                                            # ignore columns past the end
    x = tl.load(x_ptr + lane, mask=m, other=0.0)
    tl.store(who_ptr + lane, tl.program_id(0) + tl.zeros([BLOCK], tl.int32), mask=m)
    tl.store(sign_ptr + lane, sign(x), mask=m)
    tl.store(bare_ptr + lane, (x < 0.1).to(tl.int32), mask=m)        # bare literal
    tl.store(exact_ptr + lane, (x < f64(0.1)).to(tl.int32), mask=m)  # explicit fp64

n, BLOCK, WARPS = 70, 64, 2
x = torch.linspace(-1, 1, n, dtype=torch.float64, device="cuda")
x[5] = 0.1               # exactly fp64 0.1
x[6] = 0.10000000005     # just above fp64 0.1, below fp32 0.1
who = torch.empty(n, dtype=torch.int32, device="cuda")
sgn = torch.empty_like(x)
bare = torch.empty(n, dtype=torch.int32, device="cuda")
exact = torch.empty_like(bare)

demo[(triton.cdiv(n, BLOCK),)](x, who, sgn, bare, exact, n, BLOCK=BLOCK, num_warps=WARPS)

print("programs launched:", triton.cdiv(n, BLOCK))
print("program of each column:", who.tolist())
print("sign matches torch:", torch.equal(sgn, torch.sign(x)))
for i in (5, 6):
    print(f"x={x[i].item():.17g}  bare 'x < 0.1': {bool(bare[i])}   f64 'x < 0.1': {bool(exact[i])}")