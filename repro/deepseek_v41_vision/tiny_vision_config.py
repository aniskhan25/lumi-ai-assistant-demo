"""The tiny random-weight V4.1 of make_tiny_config.py, plus a 2-layer copy of the real
vision tower config (same width and heads), for bring-up of the vision path.

    python tiny_vision_config.py <V4.1 snapshot dir> <out dir>
"""

import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
src, out = sys.argv[1], pathlib.Path(sys.argv[2])
subprocess.run([sys.executable, str(HERE / "make_tiny_config.py"), src, str(out)], check=True)
full = json.loads((pathlib.Path(src) / "config.json").read_text())
cfg = json.loads((out / "config.json").read_text())
vision = dict(full["vision_config"], num_hidden_layers=2)
cfg["vision_config"] = vision
(out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
print(f"vision_config: {vision}")
