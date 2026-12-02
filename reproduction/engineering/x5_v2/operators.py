"""Same-operator CPU conversion and direct MPO application; no CUDA required."""
import math
import torch


def mixt(x, mats):
    count = len(mats)
    di, do = mats[0].shape[1], mats[0].shape[0]
    y = None
    for k, m in enumerate(mats):
        left, right = 2 ** k, 2 ** (count - 1 - k)
        z = x.reshape(-1, left, di, right).transpose(-1, -2)
        z = (z @ m.t()).transpose(-1, -2).reshape(x.shape[0], do * 2 ** (count - 1))
        y = z if y is None else y + z
    return y / count


def dense_from_mixt(mats):
    count = len(mats)
    y = None
    for k, m in enumerate(mats):
        a = torch.eye(2 ** k, dtype=m.dtype, device=m.device)
        b = torch.eye(2 ** (count - 1 - k), dtype=m.dtype, device=m.device)
        z = torch.kron(torch.kron(a, m.contiguous()), b)
        y = z if y is None else y + z
    return y / count


def tt_svd(weight, inf, outf, tolerance=1e-7):
    """Discard only a declared Frobenius tail; no parameter-budget truncation."""
    assert len(inf) == len(outf) and tuple(weight.shape) == (math.prod(outf), math.prod(inf))
    n = len(inf)
    axes = [a for i in range(n) for a in (n + i, i)]
    cur = weight.reshape(*outf, *inf).permute(axes).contiguous()
    budget = float(weight.double().square().sum()) * tolerance ** 2 / max(n - 1, 1)
    previous, cores, discarded = 1, [], []
    for i in range(n - 1):
        matrix = cur.reshape(previous * inf[i] * outf[i], -1)
        # CPU LAPACK handles tall matrices more economically than very wide ones.
        if matrix.shape[0] < matrix.shape[1]:
            v, s, ut = torch.linalg.svd(matrix.t().contiguous(), full_matrices=False)
            u, vh = ut.t().contiguous(), v.t().contiguous()
        else:
            u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        tails = torch.cat([s.double().square().flip(0).cumsum(0).flip(0), s.new_zeros(1).double()])
        ranks = torch.nonzero(tails[1:] <= budget).flatten()
        rank = int(ranks[0]) + 1 if len(ranks) else len(s)
        cores.append(u[:, :rank].reshape(previous, inf[i], outf[i], rank).contiguous())
        discarded.append(float(tails[rank]))
        cur, previous = s[:rank, None] * vh[:rank], rank
    cores.append(cur.reshape(previous, inf[-1], outf[-1], 1).contiguous())
    return cores, dict(tolerance=tolerance, ranks=[c.shape[-1] for c in cores[:-1]],
                       discarded_squared_frobenius=sum(discarded))


def tt_dense(cores):
    result = cores[0].squeeze(0)
    for c in cores[1:]:
        result = torch.tensordot(result, c, dims=([-1], [0]))
    result = result.squeeze(-1)
    n = len(cores)
    return result.permute(list(range(1, 2 * n, 2)) + list(range(0, 2 * n, 2))).reshape(
        math.prod(c.shape[2] for c in cores), math.prod(c.shape[1] for c in cores))


class MPO:
    """GEMM-based contraction with core layout prepared outside the timed path."""
    def __init__(self, cores, reverse=False):
        self.reverse = reverse
        source = [c.permute(3, 1, 2, 0).contiguous() for c in reversed(cores)] if reverse else cores
        self.shapes = [tuple(c.shape) for c in source]
        self.matrices = [c.reshape(c.shape[0] * c.shape[1], c.shape[2] * c.shape[3]).contiguous()
                         for c in source]
        self.inf = [s[1] for s in self.shapes]
        self.outf = [s[2] for s in self.shapes]

    def __call__(self, x):
        batch = x.shape[0]
        n = len(self.inf)
        if self.reverse:
            x = x.reshape(batch, *reversed(self.inf)).permute(0, *range(n, 0, -1)).contiguous()
        t = x.reshape(batch, *self.inf).unsqueeze(1)
        for shape, matrix in zip(self.shapes, self.matrices):
            r, mi, no, s = shape
            # Remaining input sites and already-produced output sites stay in order.
            other = [t.shape[0], *t.shape[3:]]
            t = t.permute(0, *range(3, t.ndim), 1, 2).reshape(-1, r * mi)
            t = (t @ matrix).reshape(*other, no, s).movedim(-1, 1)
        y = t.reshape(batch, *self.outf)
        if self.reverse:
            y = y.permute(0, *range(n, 0, -1)).contiguous()
        return y.reshape(batch, -1)

    def resources(self, tokens):
        remaining = math.prod(self.inf)
        produced, flops, largest = 1, 0, tokens * remaining
        for r, mi, no, s in self.shapes:
            remaining //= mi
            rows = tokens * remaining * produced
            flops += 2 * rows * (r * mi) * (no * s)
            largest = max(largest, rows * r * mi, rows * no * s)
            produced *= no
        return dict(gemm_flops=flops, largest_single_contraction_tensor_elements=largest,
                    stored_parameters=sum(m.numel() for m in self.matrices))


def local_mpos(mats, tolerance=1e-7):
    """Exact direct-sum MPO stored as separate blocks, without dense zero blocks.

    Identity strings are skipped at application. For rectangular maps, singleton
    physical input/output legs are inserted inside the common overlap, preserving
    the original flat feature ordering for every sliding local term.
    """
    count = len(mats)
    ni = int(math.log2(mats[0].shape[1])) + count - 1
    no = int(math.log2(mats[0].shape[0])) + count - 1
    sites = max(ni, no)
    inf, outf = [2] * sites, [2] * sites
    for i in range(sites - ni):
        inf[count - 1 + i] = 1
    for i in range(sites - no):
        outf[count - 1 + i] = 1
    width = sites - count + 1
    blocks, reports = [], []
    for k, m in enumerate(mats):
        ii, oo = inf[k:k + width], outf[k:k + width]
        assert math.prod(ii) == m.shape[1] and math.prod(oo) == m.shape[0]
        cores, report = tt_svd(m, ii, oo, tolerance)
        blocks.append(cores)
        reports.append(dict(**report, input_factors=ii, output_factors=oo,
                            reconstruction_error=float((tt_dense(cores) - m).norm() / m.norm())))
    return blocks, reports


class BlockMPO:
    def __init__(self, blocks, reverse=False):
        self.blocks = [MPO(cs, reverse) for cs in blocks]
        self.di = math.prod(c.shape[1] for c in blocks[0])
        self.do = math.prod(c.shape[2] for c in blocks[0])

    def __call__(self, x):
        total, count = None, len(self.blocks)
        for k, block in enumerate(self.blocks):
            left, right = 2 ** k, 2 ** (count - k - 1)
            z = x.reshape(-1, left, self.di, right).transpose(-1, -2).contiguous()
            z = block(z.reshape(-1, self.di)).reshape(-1, left, right, self.do)
            z = z.transpose(-1, -2).reshape(x.shape[0], -1)
            total = z if total is None else total + z
        return total / count

    def resources(self, tokens):
        rows = [x.resources(tokens * 2 ** (len(self.blocks) - 1)) for x in self.blocks]
        return dict(gemm_flops=sum(x['gemm_flops'] for x in rows),
                    largest_single_contraction_tensor_elements=max(x['largest_single_contraction_tensor_elements'] for x in rows),
                    stored_parameters=sum(x['stored_parameters'] for x in rows),
                    structural_zeros_materialized=False, identity_contractions_skipped=True)
