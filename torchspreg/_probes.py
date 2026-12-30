"""Reproducible probe vectors for stochastic trace estimation."""

from __future__ import annotations

from collections.abc import Iterator

import torch


def probe_batches(
    n: int,
    probes: int | str,
    batch: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Iterator[tuple[torch.Tensor, bool]]:
    """Yield ``(Z, exact)`` blocks of probe vectors of shape ``(n, b)``.

    ``probes="exact"`` yields the columns of the identity, so ``sum(z' A z)``
    over all blocks is exactly ``tr(A)``. Otherwise yields Rademacher vectors
    drawn from a seeded CPU generator, so every device sees the same probes and
    ``mean(z' A z)`` is an unbiased estimate of ``tr(A)``.
    """
    if batch < 1:
        raise ValueError("the probe batch must be at least 1")
    if probes == "exact":
        for start in range(0, n, batch):
            stop = min(start + batch, n)
            Z = torch.zeros(n, stop - start, dtype=dtype)
            Z[torch.arange(start, stop), torch.arange(stop - start)] = 1.0
            yield Z.to(device), True
        return
    if not isinstance(probes, int) or probes < 1:
        raise ValueError("probes must be a positive int or 'exact'")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    done = 0
    while done < probes:
        b = min(batch, probes - done)
        Z = torch.randint(0, 2, (n, b), generator=gen, dtype=torch.int8)
        yield (Z.to(dtype) * 2 - 1).to(device), False
        done += b
