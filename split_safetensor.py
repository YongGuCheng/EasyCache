#!/usr/bin/env python3
"""Split a .safetensors model into n byte-equal parts."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List, Tuple

BUFFER_SIZE = 16 * 1024 * 1024  # 16 MiB


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Divide a .safetensors model file into N ordered parts.",
    )
    parser.add_argument(
        "model_path",
        type=Path,
        help="Path to the source .safetensors file.",
    )
    parser.add_argument(
        "parts",
        type=int,
        help="Number of parts to split the file into (>=2).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to store the split parts (defaults to the source directory).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Prefix for output files (defaults to the source filename).",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=BUFFER_SIZE,
        help=f"Chunk size (in bytes) used while copying (default: {BUFFER_SIZE}).",
    )
    return parser.parse_args()


def split_safetensor_file(
    model_path: Path,
    parts: int,
    output_dir: Path | None = None,
    prefix: str | None = None,
    buffer_size: int = BUFFER_SIZE,
) -> List[Tuple[Path, int]]:
    """Split `model_path` into `parts`, returning metadata about each part."""
    if parts < 2:
        raise ValueError("`parts` must be >= 2.")

    model_path = model_path.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    total_size = model_path.stat().st_size
    if total_size == 0:
        raise ValueError("Model file is empty; nothing to split.")
    if total_size < parts:
        raise ValueError("Number of parts exceeds the file size in bytes.")

    output_dir = (output_dir or model_path.parent).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = prefix or model_path.name
    chunk_size = math.ceil(total_size / parts)
    metadata: List[Tuple[Path, int]] = []

    with model_path.open("rb") as src:
        for part_idx in range(parts):
            remaining_bytes = total_size - src.tell()
            if remaining_bytes <= 0:
                break

            current_part_size = min(chunk_size, remaining_bytes)
            part_name = f"{prefix}.part{part_idx + 1:02d}"
            part_path = output_dir / part_name

            with part_path.open("wb") as dst:
                bytes_left = current_part_size
                while bytes_left > 0:
                    read_len = min(buffer_size, bytes_left)
                    chunk = src.read(read_len)
                    if not chunk:
                        raise IOError(
                            "Unexpected end-of-file while splitting. "
                            "Source file may have been modified during the operation."
                        )
                    dst.write(chunk)
                    bytes_left -= len(chunk)

            metadata.append((part_path, current_part_size))

    if len(metadata) != parts:
        raise RuntimeError(
            f"Expected to create {parts} parts but only created {len(metadata)}."
        )

    return metadata


def main() -> None:
    args = parse_args()
    parts_info = split_safetensor_file(
        model_path=args.model_path,
        parts=args.parts,
        output_dir=args.output_dir,
        prefix=args.prefix,
        buffer_size=args.buffer_size,
    )

    total_bytes = sum(size for _, size in parts_info)
    human_size = f"{total_bytes / (1024 ** 2):.2f} MiB"

    print(f"Split successful: {len(parts_info)} parts totaling {human_size}")
    for part_path, size in parts_info:
        print(f"- {part_path.name}: {size} bytes")


if __name__ == "__main__":
    main()
