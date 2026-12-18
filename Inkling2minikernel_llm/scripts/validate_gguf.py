"""Validate a GGUF checkpoint against the loader (header, dequant, slices).

Usage::

    python scripts/validate_gguf.py <path.gguf>

Checks, without loading the whole checkpoint:

* the header parses and every tensor type present is supported;
* one tensor of each K-quant type dequantizes to finite values;
* for a 3-D tensor, outer slices are bit-exact against overlapping
  slices (validates ``_load_range``'s block-offset math);
* prints a type histogram and the largest tensors.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from reference.checkpoint_inspect import inspect_gguf_header  # noqa: E402
from reference.gguf_loader import GGUFLoader, _K_QUANT_TYPES  # noqa: E402

_SUPPORTED = {"F32", "F16", "BF16", "Q8_0", "Q5_0", "Q4_K", "Q5_K", "Q6_K"}
_K_TYPE_NAMES = {12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/validate_gguf.py <path.gguf>")
    path = sys.argv[1]
    infos = inspect_gguf_header(path)
    print(f"{path}: {len(infos)} tensors")

    histogram = Counter(info.dtype for info in infos)
    for dtype, count in sorted(histogram.items()):
        print(f"  {dtype:>6}: {count}")

    unsupported = {d for d in histogram if d not in _SUPPORTED}
    if unsupported:
        raise SystemExit(f"unsupported tensor types: {sorted(unsupported)}")

    loader = GGUFLoader(path)

    # One tensor per K-quant type: full dequant must be finite.
    for type_id in sorted(_K_QUANT_TYPES):
        dtype = _K_TYPE_NAMES[type_id]
        candidates = [
            info
            for info in infos
            if info.dtype == dtype and len(info.shape) <= 2
        ]
        if not candidates:
            print(f"  {dtype}: no 1-D/2-D tensor to sample")
            continue
        smallest = min(
            candidates,
            key=lambda info: torch.Size(info.shape).numel(),
        )
        tensor = loader.tensor(smallest.name)
        if not torch.isfinite(tensor).all():
            raise SystemExit(f"{smallest.name} ({dtype}) has non-finite values")
        print(
            f"  {dtype} sample {smallest.name} {tuple(tensor.shape)}: "
            f"finite, min {tensor.min().item():.4g}, "
            f"max {tensor.max().item():.4g}"
        )

    # Overlapping outer slices of a 3-D tensor must agree bit-exactly.
    three_d = next((info for info in infos if len(info.shape) == 3), None)
    if three_d is not None:
        one = loader.tensor_outer_slice(three_d.name, 0, 1)
        two = loader.tensor_outer_slice(three_d.name, 0, 2)
        if not torch.equal(one, two[0:1]):
            raise SystemExit(
                f"outer slice mismatch on {three_d.name}: "
                "block-offset math is wrong"
            )
        print(
            f"  outer slice {three_d.name} {tuple(three_d.shape)}: "
            "0:1 == 0:2[0], bit-exact"
        )

    largest = sorted(
        infos, key=lambda info: torch.Size(info.shape).numel(), reverse=True
    )[:5]
    print("  largest tensors:")
    for info in largest:
        print(f"    {torch.Size(info.shape).numel():>12,}  {info.name}")

    print("OK")


if __name__ == "__main__":
    main()
