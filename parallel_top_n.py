#!/usr/bin/env python3
"""Parallel computation of the top-N largest elements in an array of length M.

The implementation divides the input data into roughly equal chunks, lets each
worker compute its local top-N using an efficient heap, and finally merges the
partial results to obtain the global top-N. A small CLI is provided so the
script can be exercised directly from the command line.
"""

from __future__ import annotations

import argparse
import heapq
import math
import random
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from multiprocessing import cpu_count
from typing import Iterable, List, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")


def _top_n_chunk(args: Tuple[Sequence[T], int]) -> List[T]:
    """Compute the local top-N inside a worker process."""
    chunk, n = args
    if n <= 0 or not chunk:
        return []
    return heapq.nlargest(min(n, len(chunk)), chunk)


def parallel_top_n(
    values: Iterable[T],
    n: int,
    workers: Optional[int] = None,
    chunk_size: Optional[int] = None,
) -> List[T]:
    """Return the N largest elements from ``values`` using parallel workers.

    Args:
        values: Input data (will be materialized as a list internally).
        n: Number of elements to return. When ``n`` >= len(values) the entire
           array sorted in descending order is returned.
        workers: Optional number of worker processes. Defaults to the minimum of
           CPU count, input length, and 32 to avoid oversubscription.
        chunk_size: Optional chunk size per worker. Defaults to splitting the
           input length evenly across workers.
    """

    data = list(values)
    length = len(data)

    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0 or length == 0:
        return []

    n = min(n, length)

    if workers is None:
        workers = min(cpu_count(), length, 32) or 1
    workers = max(1, workers)

    if chunk_size is None:
        chunk_size = max(1, math.ceil(length / workers))
    else:
        chunk_size = max(1, chunk_size)

    if workers == 1 or length <= chunk_size:
        return heapq.nlargest(n, data)

    slices = [data[i : i + chunk_size] for i in range(0, length, chunk_size)]
    worker_count = min(workers, len(slices))

    if worker_count <= 1:
        return heapq.nlargest(n, data)

    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        partials = executor.map(_top_n_chunk, ((chunk, n) for chunk in slices))
        merged: List[T] = list(chain.from_iterable(partials))

    return heapq.nlargest(n, merged)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "使用并行计算在长度为 M 的数组中求出前 N 个最大值。"
            "默认情况下会生成随机数据来演示算法。"
        )
    )
    parser.add_argument(
        "--size",
        type=int,
        default=1_000_000,
        help="（可选）生成随机数组时的长度 M。",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="要返回的前 N 个最大值。",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="并行进程数，默认自动推断。",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="分配给每个进程的块大小，默认按输入自动划分。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="生成随机数据时使用的随机种子。",
    )
    parser.add_argument(
        "--distribution",
        choices=("uniform", "normal"),
        default="uniform",
        help="生成数据所使用的分布（均匀或正态）。",
    )
    parser.add_argument(
        "--values",
        type=float,
        nargs="*",
        help="直接提供原始数组数据，提供后将忽略 --size 参数。",
    )
    return parser.parse_args()


def _build_dataset(args: argparse.Namespace) -> List[float]:
    if args.values:
        return list(args.values)

    size = args.size
    if size <= 0:
        raise ValueError("--size must be positive when --values is not provided")

    if args.seed is not None:
        random.seed(args.seed)

    if args.distribution == "uniform":
        return [random.random() for _ in range(size)]
    return [random.gauss(0.0, 1.0) for _ in range(size)]


def main() -> None:
    args = _parse_args()
    dataset = _build_dataset(args)
    result = parallel_top_n(
        dataset,
        args.top,
        workers=args.workers,
        chunk_size=args.chunk_size,
    )
    print(f"Top {len(result)} values (descending):")
    print(result)


if __name__ == "__main__":
    main()
