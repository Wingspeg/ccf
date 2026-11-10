"""Create self-contained, single-window views of an exported trace."""
import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", default=["00", "03", "07"])
    args = parser.parse_args()
    manifest = json.loads((args.inputs / "manifest.json").read_text())
    windows = {w["name"]: w for w in manifest["windows"]}
    for number in args.windows:
        name = f"window_{number}"
        window = windows[name]
        target = args.output / f"{name}_only"
        target.mkdir(parents=True, exist_ok=False)
        for filename in ("machines.csv", "training.csv", window["file"]):
            shutil.copy2(args.inputs / filename, target / filename)
        selected = dict(manifest, windows=[window])
        (target / "manifest.json").write_text(json.dumps(selected, indent=2) + "\n")


if __name__ == "__main__":
    main()
