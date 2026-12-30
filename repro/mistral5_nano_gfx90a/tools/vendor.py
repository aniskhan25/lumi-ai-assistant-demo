"""Copy upstream vLLM files into lumi_nano/vendor, byte for byte, from a manifest.

    python tools/vendor.py <upstream vllm checkout> [<manifest>]

The manifest (lumi_nano/vendor/UPSTREAM, default) names the upstream commit on its first
line, then sections of repository paths:
  [MODEL] [NEW] [SHADOW]  -> vendor/<path>        (loaded in place of / next to 0.30's)
  [GRAFT]                 -> vendor/graft/<path>  (definitions run inside 0.30's module)
Files are overwritten; files no longer listed are reported, not deleted.
"""
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent.parent / "lumi_nano" / "vendor"


def main() -> None:
    src = pathlib.Path(sys.argv[1])
    manifest = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "UPSTREAM"
    section, wanted = None, set()
    for line in manifest.read_text().splitlines()[1:]:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            section = line.strip("[]")
            continue
        dst = HERE / ("graft" if section == "GRAFT" else "") / line
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / line, dst)
        wanted.add(dst)
    extra = [p for p in HERE.rglob("*.py") if p not in wanted]
    print(f"vendored {len(wanted)} files from {src}")
    for p in sorted(extra):
        print("not in manifest:", p.relative_to(HERE))


if __name__ == "__main__":
    main()
