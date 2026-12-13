# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Level-scheduled SpTRSV in Triton, version v2_syncfree. See README.md for what each version changes.

import numpy as np
import torch
import triton
import triton.language as tl


# One program per row. The row comes from a global ticket, not program_id, so a row only ever waits for rows
# owned by programs that are already running (no deadlock). ready[r] is set once x[r] is written.
@triton.jit
def sptrsv_syncfree_kernel(
    L_indptr_ptr,
    L_indices_ptr,
    L_data_ptr,
    b_ptr,
    perm_ptr,
    x_ptr,
    ready_ptr,
    ticket_ptr,
):
    # Take the next row in schedule (perm) order.
    idx = tl.atomic_add(ticket_ptr, 1)
    row = tl.load(perm_ptr + idx)
    s = tl.load(b_ptr + row)
    diag = tl.zeros((), dtype=L_data_ptr.dtype.element_ty)
    row_start = tl.load(L_indptr_ptr + row)
    row_end = tl.load(L_indptr_ptr + row + 1)
    for k in range(row_start, row_end):
        col = tl.load(L_indices_ptr + k)
        if col < row:
            # Wait until row `col` has published its result. atomic_add(.., 0) is an atomic READ with
            # acquire semantics: it pairs with the writer's release below.
            flag = tl.atomic_add(ready_ptr + col, 0, sem="acquire", scope="gpu")
            while flag == 0:
                flag = tl.atomic_add(ready_ptr + col, 0, sem="acquire", scope="gpu")
            xc = tl.load(x_ptr + col, volatile=True)  # volatile: don't use a stale cached copy
            s = s - tl.load(L_data_ptr + k) * xc
        elif col == row:
            diag = tl.load(L_data_ptr + k)
    tl.store(x_ptr + row, s / diag)
    tl.debug_barrier()  # make sure the store happens before the flag
    tl.atomic_xchg(ready_ptr + row, 1, sem="release", scope="gpu")  # "row is done"


def device_array(a, device: torch.device) -> torch.Tensor:
    if isinstance(a, torch.Tensor):
        return a.to(device).contiguous()
    return torch.from_numpy(np.ascontiguousarray(a)).to(device)


def sptrsv_syncfree(L_indptr_d, L_indices_d, L_data_d, b_d, perm_d, x_d) -> None:
    n_rows = perm_d.numel()
    ready = torch.zeros(n_rows, dtype=torch.int32, device=x_d.device)  # all "not done"
    ticket = torch.zeros(1, dtype=torch.int32, device=x_d.device)
    sptrsv_syncfree_kernel[(n_rows,)](L_indptr_d, L_indices_d, L_data_d, b_d, perm_d, x_d, ready, ticket, num_warps=1)


def sptrsv_level(L_indptr, L_indices, L_data, b, level_ptr, perm, x, N):
    device = x.device if isinstance(x, torch.Tensor) else torch.device("cuda")
    L_indptr_d = device_array(L_indptr, device)
    L_indices_d = device_array(L_indices, device)
    L_data_d = device_array(L_data, device)
    b_d = device_array(b, device)
    perm_d = device_array(perm, device)
    x_d = device_array(x, device)

    sptrsv_syncfree(L_indptr_d, L_indices_d, L_data_d, b_d, perm_d, x_d)

    # x_d is x itself when x was already a contiguous tensor on the device; otherwise copy the result back.
    if x_d is not x:
        if isinstance(x, torch.Tensor):
            x.copy_(x_d)
        else:
            x[:] = x_d.cpu().numpy()
