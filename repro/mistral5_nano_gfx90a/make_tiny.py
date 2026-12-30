"""A truncated Nano checkpoint for bring-up: the first sublayers of the real model (default
"M-M-M*E": 3 GDP mixers, 2 dense FFNs, the first sparse MQA layer with its indexer and the
first MoE), with the real embeddings, readout, norm and head. No MTP, no vision.

    python make_tiny.py <checkpoint> <out dir> [n_sublayers=7]

Its logits mean nothing as language; tools/layer_check.py compares vLLM's run of it with
ref/nano_ref.py, sublayer by sublayer.
"""
import json
import pathlib
import shutil
import sys

from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    p = json.loads((src / "params.json").read_text())
    pattern = p["hybrid_layer_pattern"][:n]
    p["hybrid_layer_pattern"] = pattern
    p["n_layers"] = n
    p["dsa"]["sharing"] = ",".join(p["dsa"]["sharing"].split(",")[:n])
    for k in ("mtp", "vision_encoder"):
        p.pop(k, None)
    index = json.loads((src / "consolidated.safetensors.index.json").read_text())["weight_map"]

    def keep(name: str) -> bool:
        if name.startswith("layers."):
            return int(name.split(".")[1]) < n
        return name.split(".")[0] in ("tok_embeddings", "norm", "output", "wide_residual_readout")

    tensors = {}
    by_file: dict[str, list[str]] = {}
    for name, f in index.items():
        if keep(name):
            by_file.setdefault(f, []).append(name)
    for f, names in by_file.items():
        with safe_open(str(src / f), "pt") as h:
            for name in names:
                tensors[name] = h.get_tensor(name)
    dst.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst / "consolidated-00001-of-00001.safetensors"))
    (dst / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}))
    (dst / "params.json").write_text(json.dumps(p, indent=2))
    shutil.copy(src / "tekken.json", dst / "tekken.json")
    print(f"{dst}: pattern {pattern!r}, {len(tensors)} tensors, "
          f"{sum(t.numel() * t.element_size() for t in tensors.values()) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
