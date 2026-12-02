"""Verify receiving-host downloads against their pinned lock and recorded hashes."""
import argparse
import json
from pathlib import Path
from download_hf_assets import ROOT, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-root', type=Path, required=True)
    parser.add_argument('--groups', nargs='+', choices=['model', 'datasets'], default=['model', 'datasets'])
    args = parser.parse_args()
    root = args.asset_root.expanduser().resolve()
    lock_path = ROOT / 'configs/hf_sources.lock.json'
    lock = json.loads(lock_path.read_text())
    manifest = json.loads((root / 'download_manifest.json').read_text())
    assert manifest['hf_sources_lock_sha256'] == sha(lock_path)
    checked = 0
    for source in lock['sources']:
        if ('model' if source['repo_type'] == 'model' else 'datasets') not in args.groups:
            continue
        record = manifest['sources'].get(source['key'], {})
        assert record.get('passed') and record['revision'] == source['revision'], source['key']
        expected = {source['key'] + '/' + f for f in source['files']}
        assert {f['path'] for f in record['files']} == expected
        for file in record['files']:
            path = (root / file['path']).resolve()
            assert path.is_relative_to(root) and path.is_file()
            assert path.stat().st_size == file['bytes'] and sha(path) == file['sha256'], path
            checked += 1
    print(json.dumps(dict(passed=True, checked_files=checked, source_lock_sha256=sha(lock_path)), indent=2))


if __name__ == '__main__':
    main()
