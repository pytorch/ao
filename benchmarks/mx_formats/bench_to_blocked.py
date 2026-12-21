# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Time `to_blocked` on float8_e8m0fnu scales, eager and torch.compile(fullgraph=True).

Prints one markdown row per shape, in microseconds per call:
    reference   pad with zeros + slice copy, then two byte reshapes
    int32 off   to_blocked, always on its 5D byte permute
    to_blocked  to_blocked as shipped
    triton      to_blocked(use_triton_kernel=True)

Example:
    python benchmarks/mx_formats/bench_to_blocked.py
"""

import statistics
import types

import torch
import triton
from triton.testing import do_bench

import torchao.prototype.mx_formats.utils as mx_utils
from torchao.prototype.mx_formats.utils import ceil_div, to_blocked

ROUNDS = 5

# (rows, cols) of the scales: cols = 128 is a 4096-wide MXFP8 tensor.
CASES = [
    *(("row-major", (rows, 128)) for rows in (1, 16, 64, 128, 256, 512)),
    *(("row-major", (rows, 128)) for rows in (4096, 40960, 81920)),
    *(("row-major", shape) for shape in ((128, 4), (3000, 100))),
    *(("col-major", (rows, 128)) for rows in (128, 4096, 40960, 81920)),
]


def to_blocked_reference(input_matrix: torch.Tensor) -> torch.Tensor:
    rows, cols = input_matrix.shape
    n_row_blocks = ceil_div(rows, 128)
    n_col_blocks = ceil_div(cols, 4)
    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4

    padded = input_matrix
    if torch.compiler.is_compiling() or (rows, cols) != (padded_rows, padded_cols):
        padded = torch.zeros(
            (padded_rows, padded_cols),
            device=input_matrix.device,
            dtype=input_matrix.dtype,
        )
        padded[:rows, :cols] = input_matrix

    blocks = padded.view(n_row_blocks, 128, n_col_blocks, 4).permute(0, 2, 1, 3)
    rearranged = blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16)
    return rearranged.flatten()


# to_blocked skips its int32 path for fake tensors: same code, every input reported as fake.
to_blocked_int32_off = types.FunctionType(
    to_blocked.__code__,
    {**vars(mx_utils), "is_fake": lambda tensor: True},
    argdefs=to_blocked.__defaults__,
)


def to_blocked_triton(input_matrix: torch.Tensor) -> torch.Tensor:
    return to_blocked(input_matrix, use_triton_kernel=True)


def make_scales(layout: str, shape: tuple[int, int]) -> torch.Tensor:
    raw = torch.randint(0, 255, shape, device="cuda", dtype=torch.uint8)
    if layout == "col-major":
        raw = raw.t().contiguous().t()
    return raw.view(torch.float8_e8m0fnu)


def time_us(fns: list, scales: torch.Tensor) -> list[float]:
    """Median over rounds of each function's median time; odd rounds run in reverse order."""
    samples = [[] for _ in fns]
    for round_index in range(ROUNDS):
        order = list(range(len(fns)))
        if round_index % 2 == 1:
            order.reverse()
        for i in order:
            ms = do_bench(
                lambda: fns[i](scales), warmup=25, rep=100, return_mode="median"
            )
            samples[i].append(ms * 1e3)
    return [statistics.median(times) for times in samples]


def main():
    print(
        f"float8_e8m0fnu scales, {torch.cuda.get_device_name(0)}, torch "
        f"{torch.__version__}, triton {triton.__version__}, us per call\n"
    )
    print(
        "| layout | scales | eager reference | eager int32 off | eager to_blocked "
        "| eager triton | compiled reference | compiled to_blocked "
        "| eager vs reference | int32 vs int32 off | eager vs triton "
        "| compiled vs reference |"
    )
    print("|---|---|" + "---:|" * 10)
    for layout, shape in CASES:
        scales = make_scales(layout, shape)

        # Reset so each shape gets its own static graph instead of a shared dynamic one.
        torch._dynamo.reset()
        fns = [
            to_blocked_reference,
            to_blocked_int32_off,
            to_blocked,
            to_blocked_triton,
            torch.compile(to_blocked_reference, fullgraph=True),
            torch.compile(to_blocked, fullgraph=True),
        ]
        expected = to_blocked_reference(scales).view(torch.uint8)
        for fn in fns:
            if not torch.equal(fn(scales).view(torch.uint8), expected):
                raise RuntimeError(f"wrong output for {layout} {shape}")

        times = time_us(fns, scales)
        ref, int32_off, eager, triton_op, compiled_ref, compiled = times
        cells = [f"{us:.1f}" for us in times]
        cells += [
            f"{ratio:.2f}x"
            for ratio in (
                ref / eager,
                int32_off / eager,
                triton_op / eager,
                compiled_ref / compiled,
            )
        ]
        print(f"| {layout} | {shape} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
