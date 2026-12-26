"""TwoRoom training-frame SFA, following Ren et al. pfi/sfa.py (3d3dfd66, MIT)."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

import numpy as np

ARCHIVE_SHA256 = '494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca'


def _digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b''):
        h.update(block)
    return h.hexdigest()


def _receipt(path, digest):
    return f'{digest}  {path.name}  {ARCHIVE_SHA256}\n'


def verify(path) -> str:
    """Check an extracted file against its local receipt, not a publisher signature."""
    path = Path(path)
    receipt = Path(f'{path}.sha256').read_text()
    with path.open('rb') as f:
        digest = _digest(f)
    if receipt != _receipt(path, digest):
        raise ValueError('HDF5 SHA-256, name or archive mismatch')
    return digest


def extract(archive, path):
    """Verify the pinned local LeWM tar.zst, then publish one HDF5 without overwriting."""
    path = Path(path)
    receipt = Path(f'{path}.sha256')
    if path.exists() or receipt.exists():
        raise FileExistsError(path)
    with open(archive, 'rb') as src, tempfile.NamedTemporaryFile(dir=path.parent) as dst:
        if _digest(src) != ARCHIVE_SHA256:
            raise ValueError('LeWM archive SHA-256 mismatch')
        src.seek(0)
        with subprocess.Popen(['zstd', '-dc'], stdin=src, stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout, mode='r|') as tar:
                for member in tar:
                    if not member.name.endswith('.h5'):
                        continue
                    name = Path(member.name)
                    if (not member.isfile() or not member.size or dst.tell()
                            or name.is_absolute() or '..' in name.parts):
                        raise ValueError('expected one safe regular .h5')
                    shutil.copyfileobj(tar.extractfile(member), dst, 1 << 20)
            # tar stops at its end markers; drain zstd through the frame checksum.
            while proc.stdout.read(1 << 20):
                pass
            if proc.wait() or not dst.tell():
                raise ValueError('invalid zstd stream or missing .h5')
        dst.seek(0)
        digest = _digest(dst)
        os.link(dst.name, path)
        with receipt.open('x') as f:
            f.write(_receipt(path, digest))


def fit(path, encode):
    """Call encode on RGB uint8 NHWC batches of at most 32; return the CPU fp32 projector."""
    import h5py
    try:
        import hdf5plugin  # noqa: F401 -- register compression filters used in the release
    except ModuleNotFoundError:
        pass  # uncompressed fixtures need only h5py

    with h5py.File(path, 'r') as f:
        px = f.get('pixels')
        if (not isinstance(px, h5py.Dataset) or px.dtype != np.uint8 or px.ndim != 4
                or px.shape[3] != 3 or not all(px.shape)):
            raise ValueError('expected pixels uint8 [N,H,W,3]')
        filters = px.id.get_create_plist()
        for i in range(filters.get_nfilters()):
            code = filters.get_filter(i)[0]
            if not h5py.h5z.filter_avail(code):
                raise ValueError(f'missing HDF5 filter {code}; check hdf5plugin')
        ep_key = 'episode_idx' if 'episode_idx' in f else 'ep_idx'
        for key in (ep_key, 'step_idx'):
            index = f.get(key)
            if (not isinstance(index, h5py.Dataset) or index.shape != (len(px),)
                    or index.dtype.kind not in 'iu'):
                raise ValueError('expected integer episode_idx (or ep_idx) and step_idx [N]')
        ep, step = f[ep_key][:], f['step_idx'][:]
        if ep.min() < 0 or step.min() < 0:
            raise ValueError('negative episode or step')
        candidates = np.flatnonzero(step % 5 == 0)
        if len(candidates) < 1020:
            raise ValueError('need at least 1020 frame candidates')
        # Ren excludes even the last complete run. Runs may cross episode boundaries.
        starts = np.random.default_rng(0).choice(len(candidates) - 20, 1000, replace=False)
        rows = candidates[np.unique(starts[:, None] + np.arange(20))]
        ep, step = ep[rows], step[rows]
        order = np.lexsort((step, ep))
        a, b = order[:-1], order[1:]
        same = ep[a] == ep[b]
        if np.any(same & (step[b] == step[a])):
            raise ValueError('duplicate sampled episode and step')
        keep = same & (step[b] - step[a] == 5)
        a, b = a[keep], b[keep]
        if len(a) < 10:
            raise ValueError(f'only {len(a)} temporal pairs')
        import torch
        batches = []
        for i in range(0, len(rows), 32):
            idx = rows[i:i+32]
            with torch.no_grad():
                emb = encode(px[idx])
            if (not isinstance(emb, torch.Tensor) or emb.device.type != 'cpu'
                    or emb.dtype != torch.float32 or emb.shape != (len(idx), 192)
                    or not torch.isfinite(emb).all()):
                raise ValueError('encode must return finite CPU float32 [batch,192]')
            batches.append(emb)

    z = torch.cat(batches).double()
    centered = z - z.mean(0)
    cov = centered.T @ centered / (len(z) - 1)
    delta = z[b] - z[a]
    moment = delta.T @ delta / len(a)  # not centered
    s, u = torch.linalg.eigh((cov + cov.T) / 2)
    if (s <= 0).any():  # Ren drops these directions, incompatible with a square projector.
        raise ValueError(f'SFA rank {int((s > 0).sum())} instead of 192')
    white = u / (s + 1e-6 * s.max()).sqrt()
    m = white.T @ moment @ white
    lam, q = torch.linalg.eigh((m + m.T) / 2)
    lam = lam.clamp_min(1e-12)
    return ((white @ q) * ((lam / lam[0]) ** -2.0).sqrt()).float()
