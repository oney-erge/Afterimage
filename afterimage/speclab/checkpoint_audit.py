"""Compare a local W12 store with every BF16 tensor of the cached reference on CPU."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import platform
import time


def check_scan_guard():
    """Do not let a bulk WSL checkpoint read compete with an active training job."""
    guard = os.environ.get("GPU_GUARD_DIR")
    if not guard:
        if "microsoft" in platform.release().lower() or os.environ.get("WSL_DISTRO_NAME"):
            raise RuntimeError("Set GPU_GUARD_DIR to the Windows guard directory before a WSL scan")
        return
    root = Path(guard)
    if any((root / marker).exists() for marker in ("STOP", "PAUSE")):
        raise RuntimeError("Checkpoint scan stopped by guard marker")
    if not (root / "jobs").is_dir() or any((root / "jobs").glob("*.json")):
        raise RuntimeError("Checkpoint scan requires an empty guard jobs directory")
    status = json.loads((root / "heartbeat.json").read_text())
    if abs(time.time() - status["time_unix"]) > 30 or status["state"] != "run":
        raise RuntimeError("Checkpoint scan requires a current running guard")
    if not status["ram_free_gib"] >= 12:
        raise RuntimeError("Checkpoint scan requires at least 12 GiB of free Windows RAM")


def release_cached_file(path):
    """Discard clean scan pages for this file only, keeping the WSL cache bounded."""
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        with path.open("rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def check_store(model, store):
    check_scan_guard()
    import torch
    from huggingface_hub import try_to_load_from_cache
    from safetensors import safe_open

    from afterimage.runtime.binstore import BinaryWeightReader
    from afterimage.runtime.w12 import decode
    from afterimage.runtime.w12_store import W12_BASE_FILE, read_base

    torch.set_num_threads(min(6, os.cpu_count() or 1))
    idx = try_to_load_from_cache(model, "model.safetensors.index.json")
    if not isinstance(idx, str):
        raise FileNotFoundError(f"missing cached tensor index for {model}")
    files = defaultdict(list)
    for name, shard in json.loads(Path(idx).read_text())["weight_map"].items():
        files[shard].append(name)
    snap = Path(idx).parent
    raw = (store / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    entries = manifest["tensors"]
    if set(entries) != {name for names in files.values() for name in names}:
        raise ValueError("checkpoint and W12 tensor keys differ")
    count = total = split = errors = 0
    with BinaryWeightReader(store / W12_BASE_FILE) as base, BinaryWeightReader(store / "weights.bin") as low:
        for shard, names in sorted(files.items()):
            with safe_open(snap / shard, framework="pt", device="cpu") as checkpoint:
                for name in names:
                    check_scan_guard()
                    item = entries[name]
                    ref = checkpoint.get_tensor(name)
                    if ref.dtype != torch.bfloat16 or list(ref.shape) != item["shape"]:
                        raise ValueError(f"{name}: dtype or shape differs")
                    if "w12_base" in item:
                        planes = read_base(base, item, "cpu")
                        planes.b = torch.from_numpy(low.read(item["blobs"]["b"], verify=True))
                        restored = decode(planes).view(torch.int16)
                        split += ref.numel()
                        del planes
                    else:
                        restored = torch.from_numpy(low.read(item["blobs"]["raw"], verify=True))
                        # The small-tensor fallback stores BF16 norms upcast to FP32.
                        if restored.dtype == torch.float32:
                            restored = restored.to(torch.bfloat16)
                        elif restored.dtype != torch.int16:
                            raise ValueError(f"{name}: unsupported raw tensor format")
                        restored = restored.view(torch.int16).reshape(ref.shape)
                    if not torch.equal(restored, ref.view(torch.int16)):
                        errors += int((restored != ref.view(torch.int16)).sum())
                        print("Different bits", name, flush=True)
                    count += 1
                    total += ref.numel()
                    del ref, restored
            for used in (snap / shard, store / W12_BASE_FILE, store / "weights.bin"):
                release_cached_file(used)
            print(model, shard, count, total, errors, flush=True)
    if not split or split != manifest["w12_split_elements"]:
        raise ValueError("wrong split element count")
    return {"model": model, "revision": snap.name, "tensors": count, "bf16_values": total,
            "split_values": split, "mismatches": errors,
            "w12_sha256": hashlib.sha256(raw).hexdigest(), "device": "cpu"}


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", AFTERIMAGE_DIRECT_IO="0", HF_HUB_OFFLINE="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "afterimage_campaign")
    parser.add_argument("--out", type=Path, default=Path("results/speclab/m27-confirmation"))
    parser.add_argument("--model", help="audit this one model (with --store and --name) instead of both Qwen3 targets")
    parser.add_argument("--store", help="its W12 store folder under --root")
    parser.add_argument("--name", default="checkpoint.json", help="output file name for --model")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = ([(args.model, args.store, args.name)] if args.model else
            [(f"Qwen/Qwen3-{size}B", f"qwen-qwen3-{size}b/w12", f"checkpoint-{size}b.json")
             for size in (8, 14)])
    for model, folder, name in jobs:
        result = check_store(model, args.root / folder)
        path = args.out / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(path)
        if result["mismatches"]:
            raise ValueError(f"{model}: stored weights differ from the checkpoint")


if __name__ == "__main__":
    main()
