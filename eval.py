"""Leave-one-out Recall@K, full-ranking mAP, and fixed validation triplets."""
import argparse
import json

import numpy as np
from retrieval import L2Index


def embed(model, dataset, device, batch_size=256):
    import torch
    from torch.utils.data import DataLoader
    if (isinstance(batch_size, (bool, np.bool_))
            or not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
        raise ValueError('batch_size must be a positive integer')
    batch_size = int(batch_size)
    if len(dataset) == 0:
        raise ValueError('Cannot embed an empty dataset')
    was_training = model.training
    try:
        model.eval()
        zs,ys = [],[]
        with torch.no_grad():
            for x,y in DataLoader(dataset,batch_size=batch_size,shuffle=False):
                zs.append(model(x.to(device)).cpu().numpy())
                ys.append(y.numpy())
        return np.concatenate(zs),np.concatenate(ys)
    finally:
        model.train(was_training)

def _metric_inputs(z, y):
    z, y = np.asarray(z), np.asarray(y)
    if z.ndim != 2 or len(z) < 2 or z.shape[1] == 0:
        raise ValueError('Metrics require at least two embedding samples with nonzero dimension')
    if y.ndim != 1 or len(y) != len(z):
        raise ValueError('Metrics require one-dimensional labels aligned with samples')
    if np.issubdtype(y.dtype, np.inexact) and not np.isfinite(y).all():
        raise ValueError('Numeric labels must be finite')
    if z.dtype.kind not in 'iufc':
        raise ValueError('Embedding samples must be numeric')
    if np.iscomplexobj(z):
        raise ValueError('Embedding samples must be real')
    if not np.isfinite(z).all():
        raise ValueError('Embedding samples must be finite')
    return z, y

def evaluate(z,y,chunk=128):
    """Every test image queries the other N-1 images; self is excluded."""
    if isinstance(chunk, (bool, np.bool_)) or not isinstance(chunk, (int, np.integer)) or chunk < 1:
        raise ValueError('chunk must be a positive integer')
    z, y = _metric_inputs(z, y)
    index = L2Index(z)
    hits = {k:0 for k in (1,5,10)}
    aps = []
    for start in range(0,len(z),chunk):
        stop = min(start+chunk,len(z))
        rank,_ = index.search(z[start:stop],len(z)-1,np.arange(start,stop))
        rel = y[rank] == y[start:stop,None]
        for k in hits:
            hits[k] += int(rel[:,:k].any(1).sum())
        precision = rel.cumsum(1)/np.arange(1,rel.shape[1]+1)
        counts = (y[:,None]==y[start:stop][None,:]).sum(0)-1
        if (counts <= 0).any():
            raise ValueError('Every query needs at least one relevant gallery image')
        aps.extend(((precision*rel).sum(1)/counts).tolist())
    return {**{f'Recall@{k}':v/len(z) for k,v in hits.items()},'mAP':float(np.mean(aps))}

def triplet_accuracy(z,y,seed=42):
    """One fixed random positive and negative per validation anchor."""
    z, y = _metric_inputs(z, y)
    _, counts = np.unique(y, return_counts=True)
    if len(counts) < 2 or (counts < 2).any():
        raise ValueError('Triplets require at least two classes and two samples per class')
    rng = np.random.default_rng(seed)
    p,n = [],[]
    for i,c in enumerate(y):
        p.append(rng.choice(np.flatnonzero((y==c)&(np.arange(len(y))!=i))))
        n.append(rng.choice(np.flatnonzero(y!=c)))
    # Convert before subtracting: unsigned integers wrap and float32 can
    # overflow even when the resulting squared distance fits in float64.
    z = z.astype(np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        dp = ((z-z[p])**2).sum(1)
        dn = ((z-z[n])**2).sum(1)
    if not np.isfinite(dp).all() or not np.isfinite(dn).all():
        raise ValueError('Squared L2 distance exceeds floating-point range')
    return float((dp<dn).mean())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate saved embeddings and labels from a trusted NPZ; no model or PyTorch required")
    parser.add_argument("npz", help="Archive with numeric embeddings and aligned labels arrays")
    parser.add_argument("--chunk", type=int, default=128)
    args = parser.parse_args(argv)
    try:
        archive = np.load(args.npz, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("Expected an NPZ archive")
        with archive:
            if not {"embeddings", "labels"} <= set(archive.files):
                raise ValueError("Archive must include embeddings and labels")
            report = evaluate(archive["embeddings"], archive["labels"], chunk=args.chunk)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

