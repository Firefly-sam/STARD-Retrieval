"""Reproduce STARD results with a versioned dataset and encoder on Windows."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(destination, url, expected, source=None):
    if destination.is_file():
        if digest(destination) != expected:
            raise ValueError(f"Unexpected existing file: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(destination.suffix + ".tmp")
    print("Preparing", destination.relative_to(ROOT), flush=True)
    with temp.open("wb") as output:
        with (source.open("rb") if source else urlopen(url, timeout=120)) as stream:
            shutil.copyfileobj(stream, output)
    if digest(temp) != expected:
        raise ValueError(f"Hash mismatch: {destination}")
    temp.replace(destination)


def prepare(local):
    pins = json.loads((ROOT / "inputs/sources.json").read_text(encoding="utf-8"))
    for key, path, base in (
        ("raw", Path("raw"), "https://raw.githubusercontent.com/oneal2000/STARD/" + pins["dataset_commit"]),
        ("model", Path("models/bge-small-zh-v1.5"), "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/" + pins["model_revision"]),
    ):
        for name, expected in pins[key].items():
            rel = path / name
            fetch(ROOT / rel, base + "/" + name, expected, local / rel if local else None)
    manifest = ROOT / "inputs/paired_training_manifest_47.json"
    fetch(ROOT / "results/stage4" / manifest.name, None, digest(manifest), manifest)


def run(script, *args):
    print("Running", script, *args, flush=True)
    subprocess.run([sys.executable, "-X", "utf8", "-B", "-u", str(ROOT / script), *args],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="Existing project with raw/ and models/ for offline use")
    parser.add_argument("--check", action="store_true", help="Verify inputs and sampling without training")
    args = parser.parse_args()
    if Path(sys.prefix).name.lower() != "stard":
        raise SystemExit("Use the stard conda environment")
    prepare(args.local.resolve() if args.local else None)
    run("prepare_data.py")
    run("run_stage5.py", "--check")
    if args.check:
        return
    for method in ("bm25", "bge"):
        run("evaluate_baselines.py", "--method", method)
    run("run_stage5.py")
    run("run_final_test.py")
    for split in ("validation", "test"):
        run("experiment_query_memory.py", split)
        run("check_query_memory_controls.py", split)
    for test in ("prior-validation", "prior-test", "stress"):
        run("check_query_memory_controls.py", test)
    # Preserve published aggregate values even if device-dependent rankings differ.
    work = ROOT / "results/recomputed"
    work.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "report/rebuild.py", work / "rebuild.py")
    run("results/recomputed/rebuild.py", str(ROOT))


if __name__ == "__main__":
    main()
