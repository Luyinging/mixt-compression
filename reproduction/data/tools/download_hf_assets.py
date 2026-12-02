"""Download pinned HF model/data on the RECEIVING host; no training or GPU use."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=["model", "datasets"], default=["model", "datasets"])
    parser.add_argument("--plan", action="store_true", help="Print pinned plan without downloading")
    args = parser.parse_args()
    lock_path = ROOT / "configs/hf_sources.lock.json"
    lock = json.loads(lock_path.read_text())
    selected = [s for s in lock["sources"] if ("model" if s["repo_type"] == "model" else "datasets") in args.groups]
    if args.plan:
        print(json.dumps([dict(key=s["key"], repo=s["repo_id"], revision=s["revision"],
                               files=len(s["files"]), gated=s["gated"]) for s in selected], indent=2))
        return
    from huggingface_hub import snapshot_download
    args.asset_root = args.asset_root.expanduser().resolve()
    args.asset_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.asset_root / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "hf_sources_lock_sha256": sha(lock_path), "sources": {}}
    if manifest["hf_sources_lock_sha256"] != sha(lock_path):
        raise RuntimeError("Asset root belongs to a different lock; use a new directory")
    failed = []
    for source in selected:
        destination = args.asset_root / source["key"]
        print(f"Downloading {source['repo_id']} @ {source['revision']}", flush=True)
        try:
            # Login/HF_TOKEN is handled by the Hub client. Never record tokens.
            snapshot_download(repo_id=source["repo_id"], repo_type=source["repo_type"],
                              revision=source["revision"], allow_patterns=source["files"],
                              local_dir=str(destination))
            files = []
            for relative in source["files"]:
                path = destination / relative
                if not path.is_file():
                    raise FileNotFoundError(relative)
                files.append(dict(path=path.relative_to(args.asset_root).as_posix(),
                                  bytes=path.stat().st_size, sha256=sha(path)))
            manifest["sources"][source["key"]] = dict(passed=True, repo_id=source["repo_id"],
                revision=source["revision"], files=files)
        except Exception as exc:
            # Public dataset downloads can proceed if gated model access fails.
            manifest["sources"][source["key"]] = dict(passed=False, repo_id=source["repo_id"],
                revision=source["revision"], error=f"{type(exc).__name__}: {exc}")
            failed.append(source["key"])
            print(f"Failed {source['key']}: {type(exc).__name__}", flush=True)
        write(manifest_path, manifest)
    print(json.dumps(dict(manifest=str(manifest_path), failed=failed,
        note="For gated Llama2, authenticate with an account already granted access; retry --groups model."), indent=2))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
