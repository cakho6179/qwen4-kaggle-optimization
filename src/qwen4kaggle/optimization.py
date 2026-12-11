from __future__ import annotations

import bisect
import heapq
import math
import random
import time
from collections import Counter, OrderedDict
from typing import Any


def benchmark_pinned_transfer(*, device_index: int, size_mib: int = 64, repeats: int = 20) -> list[dict[str, Any]]:
    """Measure pageable/pinned H2D and D2H copies; this is a microbenchmark, not model TPS."""
    import torch

    if not torch.cuda.is_available() or device_index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {device_index} is not available")
    device = torch.device(f"cuda:{device_index}")
    n = size_mib * 1024 * 1024
    gpu = torch.empty(n, dtype=torch.uint8, device=device)
    results: list[dict[str, Any]] = []

    for pinned in (False, True):
        host = torch.empty(n, dtype=torch.uint8, pin_memory=pinned)
        host.fill_(7)
        # Warm-up to initialize CUDA context and allocator.
        for _ in range(3):
            gpu.copy_(host, non_blocking=pinned)
        torch.cuda.synchronize(device)

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        stream = torch.cuda.Stream(device=device)
        start.record(stream)
        for _ in range(repeats):
            gpu.copy_(host, non_blocking=pinned)
        end.record(stream)
        end.synchronize()
        h2d_ms = start.elapsed_time(end) / repeats

        # D2H measurement uses a destination buffer with the same pinning state.
        host_out = torch.empty(n, dtype=torch.uint8, pin_memory=pinned)
        start.record(stream)
        for _ in range(repeats):
            host_out.copy_(gpu, non_blocking=pinned)
        end.record(stream)
        end.synchronize()
        d2h_ms = start.elapsed_time(end) / repeats

        results.append({
            "gpu_index": device_index,
            "gpu_name": torch.cuda.get_device_name(device_index),
            "size_mib": size_mib,
            "repeats": repeats,
            "host_pinned": pinned,
            "h2d_ms_per_copy": h2d_ms,
            "h2d_gib_s": (size_mib / 1024) / (h2d_ms / 1000),
            "d2h_ms_per_copy": d2h_ms,
            "d2h_gib_s": (size_mib / 1024) / (d2h_ms / 1000),
        })
        del host, host_out
    del gpu
    torch.cuda.empty_cache()
    return results


def simulate_cache_policies(trace: list[int], capacities: list[int]) -> list[dict[str, Any]]:
    """Trace-driven LRU/LFU cache simulation. Use real PLE row IDs for model claims."""
    rows: list[dict[str, Any]] = []
    for capacity in capacities:
        if capacity <= 0:
            raise ValueError("Cache capacity must be positive")
        # LRU
        lru: OrderedDict[int, None] = OrderedDict()
        lru_hits = 0
        # LFU with deterministic LRU tie-breaking. v1 scanned the whole cache
        # with min() on every miss (O(capacity) per miss); v2 keeps a lazy
        # heap keyed by exactly the same (freq, last_seen) ordering, so victim
        # choice is identical but eviction is O(log n) amortised. Stale heap
        # entries are validated against current freq/last_seen before use.
        freq: Counter[int] = Counter()
        last_seen: dict[int, int] = {}
        lfu_set: set[int] = set()
        lfu_heap: list[tuple[int, int, int]] = []
        lfu_hits = 0
        for step, key in enumerate(trace):
            if key in lru:
                lru_hits += 1
                lru.move_to_end(key)
            else:
                if len(lru) >= capacity:
                    lru.popitem(last=False)
                lru[key] = None

            if key in lfu_set:
                lfu_hits += 1
            else:
                if len(lfu_set) >= capacity:
                    victim = None
                    while lfu_heap:
                        f, seen, candidate = heapq.heappop(lfu_heap)
                        if candidate in lfu_set and freq[candidate] == f and last_seen.get(candidate) == seen:
                            victim = candidate
                            break
                    if victim is None:  # defensive: heap exhausted, fall back to scan
                        victim = min(lfu_set, key=lambda k: (freq[k], last_seen.get(k, -1)))
                    lfu_set.remove(victim)
                lfu_set.add(key)
            freq[key] += 1
            last_seen[key] = step
            if key in lfu_set:
                heapq.heappush(lfu_heap, (freq[key], step, key))

        total = max(1, len(trace))
        rows.extend([
            {"policy": "LRU", "capacity": capacity, "requests": len(trace), "hits": lru_hits, "hit_rate": lru_hits / total},
            {"policy": "LFU", "capacity": capacity, "requests": len(trace), "hits": lfu_hits, "hit_rate": lfu_hits / total},
        ])
    return rows


def synthetic_zipf_trace(*, n_requests: int = 100_000, vocabulary: int = 1_000_000, alpha: float = 1.1, seed: int = 42) -> list[int]:
    """Generate a synthetic Zipf-like lookup trace, clearly not a measured Qwen PLE trace."""
    if n_requests <= 0 or vocabulary <= 0 or alpha <= 0:
        raise ValueError("n_requests, vocabulary and alpha must be positive")
    rng = random.Random(seed)
    # Sampling via a cumulative distribution is simple and deterministic for the small research trace.
    weights = [1.0 / ((rank + 1) ** alpha) for rank in range(vocabulary)]
    total = sum(weights)
    cumulative = []
    acc = 0.0
    for weight in weights:
        acc += weight / total
        cumulative.append(acc)
    trace = []
    for _ in range(n_requests):
        x = rng.random()
        # C-implemented bisect_left == the hand-rolled search it replaces
        # (first index with cumulative[idx] >= x); clamp for float tail.
        trace.append(min(bisect.bisect_left(cumulative, x), vocabulary - 1))
    return trace


def benchmark_async_overlap(*, device_index: int, size_mib: int = 32, iterations: int = 20, matmul_dim: int = 768) -> dict[str, Any]:
    """Compare sequential copy+compute with independent copy/compute streams.

    This is a scheduling microbenchmark, not a model-integrated PLE prefetcher.
    """
    import torch

    if not torch.cuda.is_available() or device_index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {device_index} is not available")
    device = torch.device(f"cuda:{device_index}")
    n = size_mib * 1024 * 1024
    host = [torch.empty(n, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    device_buffers = [torch.empty(n, dtype=torch.uint8, device=device) for _ in range(2)]
    a = torch.randn((matmul_dim, matmul_dim), device=device, dtype=torch.float16)
    b = torch.randn((matmul_dim, matmul_dim), device=device, dtype=torch.float16)
    copy_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.Stream(device=device)

    with torch.cuda.stream(copy_stream):
        device_buffers[0].copy_(host[0], non_blocking=True)
    with torch.cuda.stream(compute_stream):
        _ = a @ b
    torch.cuda.synchronize(device)

    start = time.perf_counter()
    for i in range(iterations):
        slot = i % 2
        device_buffers[slot].copy_(host[slot], non_blocking=True)
        _ = a @ b
    torch.cuda.synchronize(device)
    sequential_s = time.perf_counter() - start

    start = time.perf_counter()
    for i in range(iterations):
        slot = i % 2
        with torch.cuda.stream(copy_stream):
            device_buffers[slot].copy_(host[slot], non_blocking=True)
        with torch.cuda.stream(compute_stream):
            _ = a @ b
    torch.cuda.synchronize(device)
    overlapped_s = time.perf_counter() - start

    return {
        "gpu_index": device_index, "gpu_name": torch.cuda.get_device_name(device_index),
        "size_mib_per_copy": size_mib, "iterations": iterations, "matmul_dim": matmul_dim,
        "sequential_s": sequential_s, "overlapped_s": overlapped_s,
        "overlap_speedup": sequential_s / overlapped_s if overlapped_s > 0 else None,
        "note": "Independent transfer+GEMM microbenchmark; not model-integrated PLE prefetch.",
    }
