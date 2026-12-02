"""CPU-only immutable conversion of all 119 compressed projections."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import sys
import time
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'x5_v2'))
from operators import MPO, BlockMPO, dense_from_mixt, local_mpos, tt_svd, tt_dense
from prepare import atomic_json, sha256

STATE = None


def initialize(checkpoint):
    global STATE
    torch.set_num_threads(2)
    STATE = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True)


def convert(name, output):
    started = time.monotonic()
    out = Path(output)
    stem = name.replace('.', '_')
    metadata = out / (stem + '.json')
    asset_path = out / (stem + '.pt')
    if metadata.exists():
        record = json.loads(metadata.read_text())
        assert sha256(asset_path) == record['sha256']
        return name, record
    bricks = STATE[name + '.bricks'].bfloat16().float().contiguous()
    mats = [m.t().contiguous().double() for m in bricks]
    weight = dense_from_mixt(mats)
    dims = tuple(weight.shape)
    inf = [16, 16, 16] if dims[1] == 4096 else [16, 32, 32]
    outf = [16, 16, 16] if dims[0] == 4096 else [16, 32, 32]
    coarse64, info = tt_svd(weight, inf, outf, tolerance=1e-10)
    coarse = [c.float() for c in coarse64]
    blocks64, block_info = local_mpos(mats, tolerance=1e-10)
    blocks = [[c.float() for c in cs] for cs in blocks64]
    torch.manual_seed(20261112)
    x = torch.randn(2, dims[1]).bfloat16().float()
    expected = x.double() @ weight.t()
    checks = {}
    for label, cls, cs in [('coarse', MPO, coarse), ('block', BlockMPO, blocks)]:
        for reverse in [False, True]:
            actual = cls(cs, reverse)(x).double()
            error = float((actual - expected).norm() / expected.norm())
            assert torch.isfinite(actual).all() and error < 1e-5, (name, label, reverse, error)
            checks[label + ('_rl' if reverse else '_lr')] = error
    error_w = float((tt_dense(coarse).double() - weight).norm() / weight.norm())
    assert error_w < 1e-5
    torch.save(dict(bricks=bricks, coarse=coarse, blocks=blocks), asset_path)
    record = dict(file=asset_path.name, sha256=sha256(asset_path), input_dim=dims[1], output_dim=dims[0],
                  source_bricks_shape=list(bricks.shape), coarse=info, local_blocks=block_info,
                  fp32_action_relative_errors=checks, fp32_coarse_weight_relative_error=error_w,
                  elapsed_seconds=time.monotonic() - started)
    atomic_json(metadata, record)
    assert not torch.cuda.is_initialized()
    return name, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    initialize(args.checkpoint)
    names = sorted(k[:-7] for k in STATE if k.endswith('.bricks'))
    assert len(names) == 119
    digest = sha256(args.checkpoint)
    manifest_path = args.out / 'manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text())['checkpoint_sha256'] == digest
    manifest = dict(status='preparing', checkpoint=args.checkpoint, checkpoint_sha256=digest,
                    conversion='FP64 TT-SVD, relative tail tolerance 1e-10; FP32 stored cores; common BF16-rounded MixT bricks',
                    execution_policy='Native contractions only; reference matrix exists only during CPU numerical verification.',
                    total_projections=len(names), records={})
    atomic_json(manifest_path, manifest)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize, initargs=(args.checkpoint,)) as executor:
        tasks = [executor.submit(convert, name, str(args.out)) for name in names]
        for future in as_completed(tasks):
            name, record = future.result()
            manifest['records'][name] = record
            atomic_json(manifest_path, manifest)
            print(json.dumps(dict(completed=len(manifest['records']), total=len(names), projection=name)), flush=True)
    manifest.update(status='completed', cuda_initialized=torch.cuda.is_initialized())
    assert not manifest['cuda_initialized']
    atomic_json(manifest_path, manifest)


if __name__ == '__main__':
    main()
