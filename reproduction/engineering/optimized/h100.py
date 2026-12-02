"""H100 all-TMA 160-thread backend, inference-only.

Packing and contraction use separate CUDA bindings; the contraction binding
uses 160 threads. Compilation and weight preparation happen before timing,
while activation packing is online.
"""
from __future__ import annotations
import ctypes
import fcntl
import hashlib
import os
import subprocess
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
BASE_SOURCE = HERE / "common_activation_tma_pg8_regacc_bind.cu"
SOURCE = HERE / "common_activation_tma_ab_async_160t_pg8_regacc_bind.cu"
PREFIX = "mixt_common_activation_tma_ab_async_160t_pg8_regacc"
BLOCK_T, BLOCK_U, PLANES, STAGE_K, NATIVE_N = 8, 16, 8, 32, 128
PIPELINE_STAGES = 4



def _cutlass_root() -> Path:
    candidates = (
        Path(os.environ.get("MIXT_CUTLASS_ROOT", "")),
        Path("/opt/pytorch/pytorch/third_party/cutlass"),
    )
    for candidate in candidates:
        if candidate and (candidate / "include" / "cute" / "tensor.hpp").exists():
            return candidate.resolve()
    raise RuntimeError(
        "could not locate CUTLASS/CuTe; set MIXT_CUTLASS_ROOT to a CUTLASS tree"
    )


def _cuda_root() -> Path:
    candidates = (
        Path(os.environ.get("CUDA_HOME", "")),
        Path(os.environ.get("CUDA_PATH", "")),
        Path("/usr/local/cuda"),
    )
    for candidate in candidates:
        if candidate and (candidate / "bin" / "nvcc").exists():
            return candidate.resolve()
    raise RuntimeError("could not locate a CUDA toolkit containing nvcc")


def _valid_k(k_extent: int) -> bool:
    return (
        k_extent >= 256
        and (k_extent & (k_extent - 1)) == 0
        and (k_extent // 8) % STAGE_K == 0
    )


def _validate_cuda_bf16_contiguous(name: str, tensor: torch.Tensor) -> None:
    if tensor.dtype != torch.bfloat16 or not tensor.is_cuda or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous CUDA BF16")


def activation_prelayout_shape(tokens: int, k_extent: int) -> tuple[int, int, int]:
    if tokens <= 0:
        raise ValueError("tokens must be positive")
    if not _valid_k(k_extent):
        raise ValueError("K must be a power of two >=256 with (K/8)%32==0")
    return (tokens, 64, k_extent // 8)


def packed_weight_shape(k_extent: int, n_extent: int) -> tuple[int, int, int, int]:
    if not _valid_k(k_extent):
        raise ValueError("K must be a power of two >=256 with (K/8)%32==0")
    if n_extent <= 0 or n_extent % NATIVE_N:
        raise ValueError("N must be positive and divisible by 128")
    return (4, (n_extent // PLANES) // BLOCK_U, k_extent, NATIVE_N)


def pack_activation(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Permute canonical ``x[T,8K]`` into the common activation layout."""

    _validate_cuda_bf16_contiguous("x", x)
    if x.ndim != 2 or x.shape[1] % PLANES:
        raise ValueError("x must have shape [T,8K]")
    tokens = int(x.shape[0])
    k_extent = int(x.shape[1]) // PLANES
    shape = activation_prelayout_shape(tokens, k_extent)
    if out is None:
        out = torch.empty(shape, device=x.device, dtype=torch.bfloat16)
    _validate_cuda_bf16_contiguous("activation prelayout", out)
    if tuple(out.shape) != shape or out.device != x.device:
        raise ValueError(
            f"activation prelayout must be on {x.device} with shape {shape}"
        )
    if out.numel() != x.numel() or out.nbytes != x.nbytes:
        raise AssertionError("activation prelayout must preserve numel and bytes")

    native = _native("pack")
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device)
        x.record_stream(stream)
        out.record_stream(stream)
        status = native.pack_activation_fn(
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            tokens,
            k_extent,
            ctypes.c_size_t(stream.cuda_stream),
        )
    if status != 0:
        raise RuntimeError(f"activation prelayout failed: {native.error()}")
    return out


def pack_gates(
    gates: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the persistent K/native-N weight permutation."""

    _validate_cuda_bf16_contiguous("gates", gates)
    if gates.ndim != 3 or gates.shape[0] != 4:
        raise ValueError("gates must have shape [4,K,N]")
    k_extent, n_extent = map(int, gates.shape[1:])
    shape = packed_weight_shape(k_extent, n_extent)
    if out is None:
        out = torch.empty(shape, device=gates.device, dtype=torch.bfloat16)
    _validate_cuda_bf16_contiguous("packed gates", out)
    if tuple(out.shape) != shape or out.device != gates.device:
        raise ValueError(f"packed gates must be on {gates.device} with shape {shape}")
    if out.numel() != gates.numel() or out.nbytes != gates.nbytes:
        raise AssertionError("weight pack must preserve numel and bytes")

    native = _native("pack")
    with torch.cuda.device(gates.device):
        stream = torch.cuda.current_stream(gates.device)
        gates.record_stream(stream)
        out.record_stream(stream)
        status = native.pack_b_fn(
            ctypes.c_void_p(gates.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            k_extent,
            n_extent,
            ctypes.c_size_t(stream.cuda_stream),
        )
    if status != 0:
        raise RuntimeError(f"weight pack failed: {native.error()}")
    return out


def _validate_run(
    activation: torch.Tensor,
    packed: torch.Tensor,
    out: torch.Tensor,
) -> tuple[int, int, int]:
    for name, tensor in (
        ("activation", activation),
        ("packed", packed),
        ("out", out),
    ):
        _validate_cuda_bf16_contiguous(name, tensor)
    if len({activation.device, packed.device, out.device}) != 1:
        raise ValueError("activation, packed gates, and out must share a device")
    if activation.ndim != 3 or activation.shape[1] != 64:
        raise ValueError("activation prelayout must have shape [T,64,K/8]")
    if packed.ndim != 4 or packed.shape[0] != 4 or packed.shape[-1] != NATIVE_N:
        raise ValueError("packed gates must have shape [4,U/16,K,128]")
    tokens = int(activation.shape[0])
    k_extent = int(activation.shape[2]) * 8
    n_extent = int(packed.shape[1]) * NATIVE_N
    if tuple(activation.shape) != activation_prelayout_shape(tokens, k_extent):
        raise ValueError("invalid activation prelayout shape")
    if tuple(packed.shape) != packed_weight_shape(k_extent, n_extent):
        raise ValueError("packed gate shape is inconsistent with activation K")
    if tuple(out.shape) != (tokens, PLANES * n_extent):
        raise ValueError("out must have shape [T,8N]")
    return tokens, k_extent, n_extent


def run(
    activation: torch.Tensor,
    packed: torch.Tensor,
    out: torch.Tensor | None = None,
    *, partials_only: bool = False,
) -> torch.Tensor:
    if activation.ndim != 3 or packed.ndim != 4:
        raise ValueError("expected activation[T,64,K/8] and packed[4,U/16,K,128]")
    tokens = int(activation.shape[0])
    n_extent = int(packed.shape[1]) * NATIVE_N
    if out is None:
        out = torch.empty(
            tokens,
            PLANES * n_extent,
            device=activation.device,
            dtype=torch.bfloat16,
        )
    tokens, k_extent, n_extent = _validate_run(activation, packed, out)
    # Use more CTAs for decode; prefill keeps the original all-TMA kernel.
    # Set MIXT_DECODE_SPLIT_K=1 for a reproducible unsplit comparison.
    policy = os.environ.get("MIXT_DECODE_SPLIT_K", "auto")
    if policy == "auto":
        splits = decode_splits(tokens, k_extent, n_extent)
    else:
        splits = int(policy)
    if splits not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError("MIXT_DECODE_SPLIT_K must be auto or a power of two <=64")
    if tokens > 8:
        splits = 1
    splits = min(splits, k_extent // STAGE_K)
    if partials_only and splits == 1:
        raise ValueError('FP32 partial output requires split-K')
    native = _native("core" if splits == 1 else f"split{splits}")
    partials = None
    target = out
    if splits > 1:
        partials = torch.empty((splits, tokens, PLANES * n_extent),
                               device=activation.device, dtype=torch.float32)
        target = partials
    with torch.cuda.device(activation.device):
        stream = torch.cuda.current_stream(activation.device)
        activation.record_stream(stream)
        packed.record_stream(stream)
        out.record_stream(stream)
        status = native.run_fn(
            ctypes.c_void_p(activation.data_ptr()),
            ctypes.c_void_p(packed.data_ptr()),
            ctypes.c_void_p(target.data_ptr()),
            tokens,
            k_extent,
            n_extent,
            ctypes.c_size_t(stream.cuda_stream),
        )
    if status != 0:
        raise RuntimeError(f"all-TMA PG8 160t failed: {native.error()}")
    if partials_only:
        return partials
    if partials is not None:
        from .splitk_reduce import reduce_partials
        reduce_partials(partials, out)
    return out


def decode_splits(tokens: int, k_extent: int, n_extent: int) -> int:
    """Measured H200 policy; unmeasured shapes retain the original kernel.

    More partitions improve concurrency, but larger token/output tiles make
    the FP32 scratch traffic and reduction outweigh the shorter contraction.
    These choices include the reduction in their measured device time.
    """
    if tokens not in (1, 2, 4, 8):
        return 1
    if (k_extent, n_extent) == (512, 512):
        return 16
    if (k_extent, n_extent) == (512, 2048):
        return 16 if tokens == 1 else (8 if tokens == 2 else 4)
    if (k_extent, n_extent) == (2048, 512):
        return 32 if tokens <= 2 else 16
    return 1


def metadata() -> dict[str, int | str | bool]:
    native = _native("core")
    return {
        "decode_split_k_policy": os.environ.get("MIXT_DECODE_SPLIT_K", "auto"),
        "binding": str(native.path),
        "backend": "common_activation_all_tma_pg8_160t",
        "block_t": BLOCK_T,
        "block_u": BLOCK_U,
        "plane_group": PLANES,
        "threads": 160,
        "producer_threads": 32,
        "consumer_threads": 128,
        "producer_warp": 4,
        "pipeline_stages": PIPELINE_STAGES,
        "stage_k": STAGE_K,
        "branch_order": "0123",
        "a_transport": "rank5_tma_common_activation_layout",
        "b_transport": "rank4_folded_tma_existing_packed_layout",
        "tma_transaction_bytes_per_stage": 12288,
        "tma_completion": "shared_A_plus_B_consumer_wait_per_stage_parity",
        "wgmma_wait_depth": 1,
        "pipeline_release_lag_groups": 1,
        "preferred_shared_carveout": "maximum",
        "accumulator": "single_register_fragment_96_cross_branch_shuffles",
        "activation_layout": "[T,64,K/8]",
        "weight_layout": "[4,U/16,K_reordered,128_native_n]",
        "shared_bytes": int(native.shared_fn()),
    }



def _build(kind: str) -> Path:
    cutlass_root, cuda_root = _cutlass_root(), _cuda_root()
    nvcc = Path(os.environ.get("NVCC", str(cuda_root / "bin/nvcc")))
    source = BASE_SOURCE if kind == "pack" else SOURCE
    compiler = subprocess.run([str(nvcc), "--version"], text=True,
                              capture_output=True, check=True).stdout
    signature = hashlib.sha256(b"".join((source.read_bytes(), BASE_SOURCE.read_bytes(),
        (cutlass_root / "include/cutlass/version.h").read_bytes(), compiler.encode(),
        str(cutlass_root).encode(), str(cuda_root).encode()))).hexdigest()[:16]
    # Node-local by default; do not share compiled CUDA caches over NFS.
    cache = Path(os.environ.get("MIXT_BUILD_DIR", f"/tmp/mixt-h100-lite-{os.getuid()}"))
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / f"{kind}-{signature}.so"
    with (cache / "build.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if output.exists():
            return output
        temporary = output.with_suffix(f".so.tmp.{os.getpid()}")
        command = [str(nvcc), "-O3", "-std=c++17", "--expt-relaxed-constexpr",
            "--expt-extended-lambda", "-lineinfo", "-Xcompiler=-fPIC", "-shared",
            "-gencode=arch=compute_90a,code=sm_90a", f"-I{cutlass_root / 'include'}",
            f"-I{cutlass_root / 'tools/util/include'}", str(source), "-lcuda", "-o", str(temporary)]
        if kind.startswith("split"):
            command.insert(1, f"-DMIXT_DECODE_SPLIT_K={int(kind[5:])}")
        result = subprocess.run(command, text=True, capture_output=True)
        if result.returncode:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"H100 binding compilation failed:\n{result.stdout}\n{result.stderr}")
        os.replace(temporary, output)
    return output


class _NativeLibrary:
    def __init__(self, kind: str):
        self.path = _build(kind)
        self.lib = ctypes.CDLL(str(self.path), mode=ctypes.RTLD_LOCAL)
        prefix = "mixt_common_activation_tma_pg8_regacc" if kind == "pack" else PREFIX
        p, i, s = ctypes.c_void_p, ctypes.c_int64, ctypes.c_size_t
        for suffix, attribute, arguments, result in (
            ("last_error", "error_fn", [], ctypes.c_char_p),
            ("shared_bytes", "shared_fn", [], ctypes.c_int),
            ("pack_activation", "pack_activation_fn", [p, p, i, i, s], ctypes.c_int),
            ("pack_b", "pack_b_fn", [p, p, i, i, s], ctypes.c_int),
            ("run", "run_fn", [p, p, p, i, i, i, s], ctypes.c_int),
        ):
            function = getattr(self.lib, f"{prefix}_{suffix}")
            function.argtypes, function.restype = arguments, result
            setattr(self, attribute, function)

    def error(self) -> str:
        raw = self.error_fn()
        return raw.decode("utf-8", errors="replace") if raw else "unknown error"


_NATIVE = {}


def _native(kind: str) -> _NativeLibrary:
    if kind not in _NATIVE:
        _NATIVE[kind] = _NativeLibrary(kind)
    return _NATIVE[kind]
