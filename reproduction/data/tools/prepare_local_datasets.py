"""Normalize pinned downloaded files into local names used by the data builder."""
import argparse
import fnmatch
import json
from pathlib import Path
from download_hf_assets import sha, write, ROOT


def files_manifest(root):
    return [dict(path=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != "_hf_prepared.json"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    from datasets import load_dataset, DatasetDict
    args.asset_root = args.asset_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    lock_path = ROOT / "configs/hf_sources.lock.json"
    lock = json.loads(lock_path.read_text())
    download = json.loads((args.asset_root / "download_manifest.json").read_text())
    assert download["hf_sources_lock_sha256"] == sha(lock_path)
    sources = [s for s in lock["sources"] if s["repo_type"] == "dataset"]
    for source in sources:
        record = download["sources"].get(source["key"], {})
        assert record.get("passed") and record["revision"] == source["revision"], source["key"]
        for file in record["files"]:
            assert sha(args.asset_root / file["path"]) == file["sha256"], file["path"]
    outputs = []
    for source in sources:
        groups = {}
        for spec in source["local_sets"]:
            groups.setdefault(spec["output"], []).append(spec)
        for name, specs in groups.items():
            target = args.output_root / name
            origin = dict(repo_id=source["repo_id"], revision=source["revision"],
                          source_lock_sha256=sha(lock_path), specs=specs)
            if target.exists():
                prior = json.loads((target / "_hf_prepared.json").read_text())
                assert prior["origin"] == origin, name
                for file in prior["files"]:
                    assert sha(target / file["path"]) == file["sha256"], file["path"]
                outputs.append(prior)
                continue
            data = {}
            for spec in specs:
                filenames = [str(args.asset_root / source["key"] / f) for f in source["files"]
                             if fnmatch.fnmatch(f, spec["files_pattern"])]
                assert filenames, (source["key"], spec)
                ds = load_dataset(source["format"], data_files={spec["split"]: filenames}, split=spec["split"])
                for old, new in spec["rename_columns"].items():
                    if old in ds.column_names and new not in ds.column_names:
                        ds = ds.rename_column(old, new)
                assert set(spec["required_columns"]) <= set(ds.column_names), (name, ds.column_names)
                if spec["take_first"] is not None:
                    assert len(ds) >= spec["take_first"]
                    ds = ds.select(range(spec["take_first"]))
                data[spec["split"]] = ds
            obj = DatasetDict(data) if specs[0]["dataset_dict"] else next(iter(data.values()))
            temporary = target.with_name(target.name + ".preparing")
            if temporary.exists():
                raise RuntimeError(f"Incomplete prior preparation: {temporary}; inspect before retrying")
            obj.save_to_disk(str(temporary))
            record = dict(output=name, origin=origin, rows={k: len(v) for k, v in data.items()},
                          files=files_manifest(temporary))
            write(temporary / "_hf_prepared.json", record)
            temporary.rename(target)
            outputs.append(record)
            print(f"Prepared {name}: {record['rows']}", flush=True)
    write(args.output_root / "prepared_manifest.json", dict(passed=True,
          source_lock_sha256=sha(lock_path), outputs=outputs))


if __name__ == "__main__":
    main()
