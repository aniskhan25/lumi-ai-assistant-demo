"""Write a tiny Mistral Large 4 directory (Mistral format) for bring-up with
--load-format dummy:

    python make_tiny_config.py <Quark MXFP4 checkpoint dir> <out dir>

Keeps the real geometry: hidden 6144, MLA (64 heads, kv_lora 512, rope 64), the 32-head
top-2048 indexer, SSMax, LeRoPE, the Quark MXFP4 experts and FP8 dense layers, the
tokenizer (tekken.json) and vocabulary. Shrinks to 8 layers and 8 experts (4 active).
The eight layers cover every layer kind:

  layer        0      1     2       3        4     5      6            7
  mlp          dense  MoE   MoE     MoE      MoE   MoE    MoE          MoE
  rope         rope   rope  rope    NoPE     rope  rope   rope         NoPE
  indexer      full   full  shared  full     full  full   shared       full
  KV           own    own   own     own      own   own    layer 4's    own
"""

import json
import pathlib
import re
import shutil
import sys

LAYERS = 8
EXPERTS = 8
KV_SOURCES = [0, 1, 2, 3, 4, 5, 4, 7]
SHARING = ["full", "full", "shared", "full", "full", "full", "shared", "full"]


def main() -> None:
    src, out = map(pathlib.Path, sys.argv[1:3])
    p = json.loads((src / "params.json").read_text())
    p["n_layers"] = LAYERS
    p.pop("vision_encoder", None)
    p.pop("mtp", None)
    p["kv_sharing"] = {"source_layers_str": ",".join(map(str, KV_SOURCES))}
    p["dsa"]["sharing"] = ",".join(SHARING)
    p["moe"]["num_experts"] = EXPERTS
    q = p["quantization_config"]
    keep = re.compile(rf"^layers\.([0-{LAYERS - 1}])\.")
    q["layer_quant_config"] = {k: v for k, v in q["layer_quant_config"].items()
                               if keep.match(k)}
    q["exclude"] = [e for e in q["exclude"]
                    if keep.match(e) or not e.startswith(("layers.", "vision", "mtp",
                                                          "patch", "pre_mm"))]
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps(p, indent=1))
    for name in ("tekken.json",):
        shutil.copyfile(src / name, out / name)
    print(f"wrote {out}: {LAYERS} layers, {EXPERTS} experts, "
          f"{len(q['layer_quant_config'])} layer quant configs, {len(q['exclude'])} excludes")


if __name__ == "__main__":
    main()
