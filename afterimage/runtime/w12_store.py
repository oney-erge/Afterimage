"""W12 stores for the dense Qwen3 streaming experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .binstore import BinaryWeightReader, BinaryWeightWriter, blobref_to_dict
from .compressed_store import compressed_layer_from_arrays, decompress_layer_gpu
from .w12 import RECONSTRUCTION_BLOCK_ELEMS, W12Planes, decode, encode

W12_SCHEMA_VERSION = 3
W12_BASE_FILE = "w12_base.bin"
BASE_FIELDS = ("ae", "base", "esc_idx", "esc_val")


def convert_store(source, out, log=print) -> dict:
    """Convert one tensor at a time, verifying restored BF16 bits before publishing."""
    from .streaming_engine import CURRENT_SCHEMA_VERSION

    source, out = Path(source), Path(out)
    manifest_path = source / "manifest.json"
    original = manifest_path.read_bytes()
    source_manifest = json.loads(original)
    if (source_manifest.get("schema_version") != CURRENT_SCHEMA_VERSION
            or source_manifest.get("quantize") or source_manifest.get("expert_slices")):
        raise ValueError("W12 conversion requires a dense, exact Afterimage store")

    entries = source_manifest["tensors"]
    split_keys = {
        key for key, meta in entries.items()
        if (key.startswith("model.layers.") or key == "lm_head.weight")
        and key.endswith(".weight") and len(meta["shape"]) == 2
        and (meta["compressed"] or meta.get("dtype") in ("bfloat16", "torch.bfloat16"))
    }
    if not split_keys or "model.embed_tokens.weight" not in entries:
        raise ValueError("W12 conversion requires dense Qwen3-style tensor keys")

    out.mkdir(parents=True, exist_ok=False)
    destination = {**source_manifest, "schema_version": W12_SCHEMA_VERSION, "tensors": {},
                   "w12_source_manifest_sha256": hashlib.sha256(original).hexdigest()}
    split_elements = escapes = 0
    try:
        with (BinaryWeightReader(source / "weights.bin") as reader,
              BinaryWeightWriter(out / "weights.bin") as writer,
              BinaryWeightWriter(out / W12_BASE_FILE) as base_writer):
            for key, meta in entries.items():
                arrays = {name: reader.read(ref, verify="crc32" in ref)
                          for name, ref in meta["blobs"].items()}
                if key not in split_keys:
                    entry = {**meta, "blobs": {name: blobref_to_dict(writer.write(value))
                                              for name, value in arrays.items()}}
                    entry.pop("row_gather", None)
                    entry["comp_bytes"] = sum(x["nbytes"] for x in entry["blobs"].values())
                else:
                    if meta["compressed"]:
                        weight = decompress_layer_gpu(
                            compressed_layer_from_arrays(meta, arrays), device="cpu")
                    else:
                        raw = torch.from_numpy(arrays["raw"])
                        weight = (raw.view(torch.bfloat16) if raw.dtype == torch.int16 else
                                  raw.to(torch.bfloat16))
                    del arrays
                    planes = _encode_blocks(weight)
                    restored = decode(planes)
                    if not torch.equal(weight.view(torch.int16), restored.view(torch.int16)):
                        raise RuntimeError("W12 round trip changed BF16 bits for " + key)
                    refinement = blobref_to_dict(writer.write(planes.b.numpy()))
                    base_refs = {name: blobref_to_dict(base_writer.write(getattr(planes, name).numpy()))
                                 for name in BASE_FIELDS}
                    digest = hashlib.sha256(memoryview(weight.view(torch.int16).numpy()).cast("B"))
                    entry = {"shape": meta["shape"], "orig_bytes": meta["orig_bytes"],
                             "dtype": "bfloat16", "compressed": False,
                             "comp_bytes": refinement["nbytes"], "blobs": {"b": refinement},
                             "w12_base": base_refs, "bf16_sha256": digest.hexdigest()}
                    split_elements += weight.numel()
                    escapes += planes.esc_idx.numel()
                    log("W12 %s: %.3f bits/weight, %.5f%% escapes, BF16 round trip verified"
                        % (key, planes.bits_per_weight(), 100 * planes.escape_rate))
                    del weight, planes, restored
                destination["tensors"][key] = entry
        total = (out / "weights.bin").stat().st_size + (out / W12_BASE_FILE).stat().st_size
        destination.update(total_comp_bytes=total, ratio=destination["total_orig_bytes"] / total,
                           w12_split_elements=split_elements, w12_escapes=escapes)
        temporary_manifest = out / "manifest.json.partial"
        temporary_manifest.write_text(json.dumps(destination, indent=2), encoding="utf-8")
        temporary_manifest.replace(out / "manifest.json")
    except BaseException:
        # Only the files created by this conversion live under the new output directory.
        for name in ("manifest.json.partial", "weights.bin", W12_BASE_FILE):
            (out / name).unlink(missing_ok=True)
        out.rmdir()
        raise
    return destination


def _encode_blocks(weight: torch.Tensor) -> W12Planes:
    block_rows = max(1, RECONSTRUCTION_BLOCK_ELEMS // weight.shape[1])
    blocks = []
    for start in range(0, weight.shape[0], block_rows):
        planes = encode(weight[start:start + block_rows])
        planes.esc_idx += start * weight.shape[1]
        blocks.append(planes)
    combined = {name: torch.cat([getattr(block, name) for block in blocks])
                for name in (*BASE_FIELDS, "b")}
    return W12Planes(**combined, shape=tuple(weight.shape))


def split_placement(manifest: dict, *, cap_bytes: int, host_bytes: int,
                    scratch_bytes: int) -> tuple[dict[str, str], set[str], dict]:
    """Reserve base weights and workspace, then place complete refinement blobs."""
    tensors = manifest["tensors"]
    split_keys = [key for key, meta in tensors.items() if "w12_base" in meta]
    if not split_keys:
        raise ValueError("W12 manifest has no split tensors")
    base_bytes = sum(sum(ref["nbytes"] for ref in meta["w12_base"].values())
                     if "w12_base" in meta else int(meta["orig_bytes"])
                     for meta in tensors.values())
    available = cap_bytes - base_bytes - scratch_bytes
    if available < 0:
        raise ValueError("W12 needs %.3f GB for base weights and workspace, budget %.3f GB"
                         % ((base_bytes + scratch_bytes) / 1e9, cap_bytes / 1e9))
    tiers = dict.fromkeys(tensors, "vram")
    gpu_low = set()
    used_gpu = used_host = streamed = 0
    # Save the serial output-head read first. Prefer smaller blobs next to use the cap.
    for key in sorted(split_keys, key=lambda k: (k != "lm_head.weight", tensors[k]["comp_bytes"])):
        size = int(tensors[key]["comp_bytes"])
        if used_gpu + size <= available:
            gpu_low.add(key)
            used_gpu += size
            tiers[key] = "ram"  # transient BF16 weight backed by a resident B plane
        elif used_host + size <= host_bytes:
            used_host += size
            tiers[key] = "ram"
        else:
            streamed += size
            tiers[key] = "disk"
    return tiers, gpu_low, {"resident_base_bytes": base_bytes, "workspace_bytes": scratch_bytes,
                            "gpu_refinement_bytes": used_gpu, "host_refinement_bytes": used_host,
                            "streamed_refinement_bytes": streamed}


def read_base(reader: BinaryWeightReader, meta: dict, device) -> W12Planes:
    arrays = {name: torch.from_numpy(reader.read(meta["w12_base"][name], verify=True)).to(device)
              for name in BASE_FIELDS}
    return W12Planes(**arrays, b=None, shape=tuple(meta["shape"]))


class W12DraftModel(torch.nn.Module):
    """Hugging Face forward interface over the streaming engine's resident planes."""

    def __init__(self, engine):
        super().__init__()
        self.engine = engine
        self.model = engine.model

    def forward(self, **kwargs):
        return self.engine.forward_w12_draft(**kwargs)
