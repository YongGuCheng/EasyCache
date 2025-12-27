#!/usr/bin/env python3
"""
Load a legacy PyTorch FSDP (aka "FSDP1") checkpoint and use it with composable
FSDP ("FSDP2").

This script is intentionally self-contained: edit `build_model()` to construct
your real model, then run with `torchrun`.

Supports two common checkpoint layouts:
  1) A single file saved via `torch.save(...)` (full/unsharded state_dict).
  2) A directory saved via `torch.distributed.checkpoint` (DCP), typically used
     for sharded FSDP checkpoints.

Example:
  torchrun --nproc_per_node 8 fsdp1_checkpoint_to_fsdp2.py \
    --ckpt /path/to/fsdp1_ckpt_dir_or_file \
    --save_full /tmp/full_state_dict.pt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn


def build_model() -> nn.Module:
    """
    TODO: Replace this with your model definition.

    Important: `build_model()` must create the *same parameter structure* as the
    model that produced the checkpoint (same modules, names, shapes).
    """
    # A tiny example model (works as a template).
    return nn.Sequential(
        nn.Linear(1024, 4096, bias=False),
        nn.GELU(),
        nn.Linear(4096, 1024, bias=False),
    )


def _init_distributed() -> Tuple[int, int, torch.device]:
    if dist.is_available() and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)

    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    return rank, world_size, device


def _load_fsdp1_checkpoint_to_full_state_dict(
    *,
    ckpt_path: Path,
    model: nn.Module,
    device: torch.device,
    use_orig_params: Optional[bool],
    checkpoint_key: Optional[str],
) -> Dict[str, torch.Tensor]:
    """
    Load a legacy FSDP checkpoint into an FSDP1-wrapped model, then return a
    FULL (unsharded) CPU state_dict (rank0_only).
    """
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
        FullStateDictConfig,
        StateDictType,
    )

    # Heuristic: file checkpoints with flat_param keys usually imply use_orig_params=False.
    inferred_use_orig_params: Optional[bool] = None
    file_state_dict: Optional[Dict[str, Any]] = None
    if ckpt_path.is_file():
        # Map to CPU first; we only use this to infer + later to load.
        obj = torch.load(str(ckpt_path), map_location="cpu")
        if isinstance(obj, dict) and checkpoint_key and checkpoint_key in obj:
            file_state_dict = obj[checkpoint_key]
        elif isinstance(obj, dict) and all(isinstance(k, str) for k in obj.keys()):
            # Could be either a raw model state_dict or a bigger checkpoint dict.
            # If it contains typical optimizer keys etc, require --key.
            maybe_sd = obj
            # Heuristic: model state_dict keys tend to look like "layer.weight".
            looks_like_sd = any(isinstance(v, torch.Tensor) for v in maybe_sd.values())
            has_optimizerish = any(k in obj for k in ("optimizer", "optim", "lr_scheduler", "scaler"))
            if looks_like_sd and not has_optimizerish:
                file_state_dict = maybe_sd
        if file_state_dict is not None:
            keys = list(file_state_dict.keys())
            if any("flat_param" in k for k in keys):
                inferred_use_orig_params = False
            else:
                inferred_use_orig_params = True

    if use_orig_params is None:
        use_orig_params_effective = inferred_use_orig_params if inferred_use_orig_params is not None else True
    else:
        use_orig_params_effective = use_orig_params

    # Wrap with legacy FSDP (FSDP1) just to leverage its checkpoint loading + unsharding.
    model = model.to(device)
    fsdp1_model = FSDP(model, device_id=device if device.type == "cuda" else None, use_orig_params=use_orig_params_effective)

    def load_into_fsdp1() -> None:
        nonlocal file_state_dict
        if ckpt_path.is_file():
            if file_state_dict is None:
                raise ValueError(
                    "File checkpoint doesn't look like a raw model state_dict. "
                    "Pass --key to select the model state_dict within the checkpoint dict."
                )
            missing, unexpected = fsdp1_model.load_state_dict(file_state_dict, strict=False)
            if missing or unexpected:
                # Keep going; for real use-cases you likely want strict=True once keys match.
                if dist.get_rank() == 0:
                    print(f"[warn] load_state_dict strict=False; missing={len(missing)} unexpected={len(unexpected)}")
        else:
            # DCP / sharded checkpoint directory.
            import torch.distributed.checkpoint as dcp
            from torch.distributed.checkpoint import FileSystemReader
            from torch.distributed.fsdp import ShardedStateDictConfig

            # Tell FSDP1 to produce/consume sharded state_dicts compatible with DCP.
            FSDP.set_state_dict_type(
                fsdp1_model,
                StateDictType.SHARDED_STATE_DICT,
                ShardedStateDictConfig(offload_to_cpu=True),
            )
            state: Dict[str, Any] = {"model": fsdp1_model.state_dict()}
            dcp.load_state_dict(state, storage_reader=FileSystemReader(str(ckpt_path)))
            fsdp1_model.load_state_dict(state["model"], strict=False)

    try:
        load_into_fsdp1()
    except Exception as e:
        # Common pitfall: use_orig_params mismatch vs checkpoint.
        if use_orig_params is None and inferred_use_orig_params is None:
            # We guessed True; retry False once.
            if dist.get_rank() == 0:
                print(f"[warn] initial FSDP1 load failed ({type(e).__name__}: {e}); retrying with use_orig_params=False")
            fsdp1_model = FSDP(model, device_id=device if device.type == "cuda" else None, use_orig_params=False)
            load_into_fsdp1()
        else:
            raise

    # Now materialize a full, CPU state_dict (only rank0 gets the full dict).
    FSDP.set_state_dict_type(
        fsdp1_model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    )
    full_sd = fsdp1_model.state_dict()
    if dist.get_rank() != 0:
        # rank0_only=True means other ranks get an empty dict.
        full_sd = {}
    return full_sd


def _wrap_fsdp2(model: nn.Module, device: torch.device) -> nn.Module:
    """
    Wrap a model with composable FSDP (FSDP2).

    Note: In real training you typically call `fully_shard(...)` on submodules
    (e.g. transformer blocks) rather than only at the top-level.
    """
    model = model.to(device)
    try:
        # PyTorch: composable FSDP ("FSDP2") lives under _composable.
        from torch.distributed._composable.fsdp import fully_shard
    except Exception as e:
        raise RuntimeError(
            "Composable FSDP (FSDP2) not available in this PyTorch build. "
            "You likely need a newer PyTorch (e.g. 2.4+)."
        ) from e

    fully_shard(model)
    return model


def _barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser(description="Load an FSDP (FSDP1) checkpoint and use it in FSDP2.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to FSDP1 checkpoint (file or DCP directory).")
    parser.add_argument(
        "--key",
        type=str,
        default=None,
        help="If --ckpt is a file containing a checkpoint dict, the key for the model state_dict (e.g. 'model').",
    )
    parser.add_argument(
        "--use_orig_params",
        type=str,
        default=None,
        choices=("true", "false", "auto"),
        help="Whether the FSDP1 checkpoint used use_orig_params. Default: auto/heuristic.",
    )
    parser.add_argument(
        "--save_full",
        type=str,
        default=None,
        help="Optional path to save the intermediate full (unsharded) state_dict (rank0 only).",
    )
    parser.add_argument(
        "--save_fsdp2_full",
        type=str,
        default=None,
        help="Optional path to save a full state_dict after wrapping with FSDP2 (rank0 only).",
    )
    parser.add_argument("--strict", action="store_true", help="Use strict=True when loading into the FSDP2 model.")
    args = parser.parse_args()

    rank, world_size, device = _init_distributed()
    if rank == 0:
        print(f"[info] world_size={world_size} device={device} ckpt={args.ckpt}")

    use_orig_params: Optional[bool]
    if args.use_orig_params is None or args.use_orig_params == "auto":
        use_orig_params = None
    elif args.use_orig_params == "true":
        use_orig_params = True
    elif args.use_orig_params == "false":
        use_orig_params = False
    else:
        use_orig_params = None

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint path not found: {ckpt_path}")

    # 1) Load FSDP1 checkpoint -> full (CPU) state_dict on rank0.
    model_for_fsdp1 = build_model()
    full_sd = _load_fsdp1_checkpoint_to_full_state_dict(
        ckpt_path=ckpt_path,
        model=model_for_fsdp1,
        device=device,
        use_orig_params=use_orig_params,
        checkpoint_key=args.key,
    )

    # Optionally save intermediate full state_dict.
    if args.save_full is not None and rank == 0:
        out_path = Path(args.save_full)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(full_sd, str(out_path))
        print(f"[info] saved intermediate full state_dict to: {out_path}")
    _barrier()

    # 2) Build a fresh model, load the *full* weights (on every rank).
    model = build_model()
    if world_size > 1:
        # Loading from a file avoids broadcasting a huge python object.
        tmp_path = Path(args.save_full) if args.save_full is not None else Path("/tmp/fsdp_full_state_dict.pt")
        if rank == 0 and args.save_full is None:
            tmp_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(full_sd, str(tmp_path))
        _barrier()
        full_sd_local = torch.load(str(tmp_path), map_location="cpu")
    else:
        full_sd_local = full_sd

    missing, unexpected = model.load_state_dict(full_sd_local, strict=False)
    if rank == 0 and (missing or unexpected):
        print(f"[warn] loaded into unwrapped model strict=False; missing={len(missing)} unexpected={len(unexpected)}")

    # 3) Wrap with FSDP2 and (optionally) re-load to enforce strictness on wrapped model.
    fsdp2_model = _wrap_fsdp2(model, device=device)
    # For many models, loading before wrapping is sufficient. We still load again to
    # make sure the wrapped model sees the same weights (and allow --strict behavior).
    fsdp2_missing, fsdp2_unexpected = fsdp2_model.load_state_dict(full_sd_local, strict=args.strict)
    if rank == 0:
        print(
            f"[info] FSDP2 load done (strict={args.strict}); "
            f"missing={len(fsdp2_missing)} unexpected={len(fsdp2_unexpected)}"
        )

    # Optional: save a full state_dict from the FSDP2-wrapped model (rank0 only).
    if args.save_fsdp2_full is not None:
        try:
            from torch.distributed.fsdp import FullStateDictConfig, StateDictType
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

            # Composable FSDP uses a different implementation, but in recent PyTorch
            # the FULL_STATE_DICT config still works for materializing a full dict.
            # If this fails in your version, just save `full_sd_local` instead.
            FSDP.set_state_dict_type(
                fsdp2_model,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
            )
            sd2 = fsdp2_model.state_dict()
        except Exception:
            sd2 = full_sd_local

        if rank == 0:
            out_path = Path(args.save_fsdp2_full)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(sd2, str(out_path))
            print(f"[info] saved FSDP2 full state_dict to: {out_path}")
        _barrier()

    # Quick sanity forward (optional).
    fsdp2_model.eval()
    with torch.no_grad():
        x = torch.randn(2, 1024, device=device)
        y = fsdp2_model(x)
        if rank == 0:
            print(f"[info] sanity forward ok; output.shape={tuple(y.shape)}")

    _barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

