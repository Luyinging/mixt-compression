"""Portable kernel configuration; CUDA_HOME and MIXT_CUTLASS_ROOT are supplied by the user."""
import os
from pathlib import Path

def configure():
    os.environ.setdefault('MIXT_BUILD_DIR',str(Path.home()/'.cache/mixt-compression/kernels'))
    os.environ.setdefault('MIXT_DECODE_SPLIT_K','auto')
    return {k:os.environ.get(k) for k in ['CUDA_HOME','MIXT_CUTLASS_ROOT','MIXT_BUILD_DIR','MIXT_DECODE_SPLIT_K']}
