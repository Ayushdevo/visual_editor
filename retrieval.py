"""Exact NumPy squared-L2 index, with stable tie breaking."""
import numpy as np

class L2Index:
    def __init__(self, embeddings):
        if np.ma.is_masked(embeddings):
            raise ValueError("Gallery embeddings must not contain masked values")
        if isinstance(embeddings, (list, tuple)) and any(
                isinstance(value, (bool, np.bool_))
                for value in np.asarray(embeddings, dtype=object).flat):
            raise ValueError("Gallery embeddings must be numeric, not boolean")
        values = np.asarray(embeddings)
        if np.iscomplexobj(values):
            raise ValueError("Gallery embeddings must be real")
        if values.dtype.kind not in "iuf":
            raise ValueError("Gallery embeddings must be numeric")
        self.gallery = np.array(values,dtype=np.float64,copy=True)
        if self.gallery.ndim != 2 or 0 in self.gallery.shape:
            raise ValueError('Gallery must be a nonempty embedding matrix')
        if not np.isfinite(self.gallery).all():
            raise ValueError('Gallery embeddings must be finite')
        self.gallery.setflags(write=False)
    def _prepare_queries(self, queries):
        if np.ma.is_masked(queries):
            raise ValueError("Query embeddings must not contain masked values")
        if isinstance(queries, (list, tuple)) and any(
                isinstance(value, (bool, np.bool_))
                for value in np.asarray(queries, dtype=object).flat):
            raise ValueError("Query embeddings must be numeric, not boolean")
        q = np.asarray(queries)
        if np.iscomplexobj(q):
            raise ValueError("Query embeddings must be real")
        if q.dtype.kind not in "iuf":
            raise ValueError("Query embeddings must be numeric")
        if q.ndim not in (1, 2):
            raise ValueError("Query matrix dimension must match gallery embeddings")
        q = np.atleast_2d(q).astype(np.float64)
        if q.ndim != 2 or q.shape[1] != self.gallery.shape[1]:
            raise ValueError('Query matrix dimension must match gallery embeddings')
        if not np.isfinite(q).all():
            raise ValueError('Query embeddings must be finite')
        return q

    def _row_distances(self, query):
        # Direct differences avoid cancellation for nearby, large-magnitude vectors.
        with np.errstate(over='ignore', invalid='ignore'):
            difference = self.gallery - query
            result = np.einsum('ij,ij->i', difference, difference)
        if not np.isfinite(result).all():
            raise ValueError('Squared L2 distance exceeds floating-point range')
        return result

    def distances(self, queries):
        q = self._prepare_queries(queries)
        result = np.empty((len(q), len(self.gallery)), dtype=np.float64)
        for row, query in enumerate(q):
            result[row] = self._row_distances(query)
        return result
    def search(self, queries, k=5, exclude=None):
        if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError('k must be a nonnegative integer')
        q = self._prepare_queries(queries)
        if exclude is not None:
            if isinstance(exclude, (tuple, list)) and any(
                    isinstance(index, (bool, np.bool_)) for index in exclude):
                raise ValueError('exclude must contain one valid integer gallery index per query')
            if np.ma.is_masked(exclude):
                raise ValueError("exclude must contain one valid integer gallery index per query")
            excluded = np.asarray(exclude)
            if excluded.shape != (len(q),):
                raise ValueError('exclude must contain one valid integer gallery index per query')
            if excluded.size:
                if (excluded.dtype.kind not in 'iu' or (excluded < 0).any()
                        or (excluded >= len(self.gallery)).any()):
                    raise ValueError('exclude must contain one valid integer gallery index per query')
        available = len(self.gallery) - (exclude is not None)
        width = min(k, available)
        ids = np.empty((len(q), width), dtype=np.intp)
        distances = np.empty((len(q), width), dtype=np.float64)
        for row, query in enumerate(q):
            d = self._row_distances(query)
            if exclude is not None:
                d[excluded[row]] = np.inf
            if width == 0:
                continue
            if width == len(d):
                selected = np.argsort(d, kind='stable')
            else:
                cutoff = np.partition(d, width - 1)[width - 1]
                # Include all strictly closer neighbors and the smallest row
                # indices at the cutoff; partition alone does not preserve ties.
                closer = np.flatnonzero(d < cutoff)
                ties = np.flatnonzero(d == cutoff)[:width - len(closer)]
                selected = np.concatenate((closer, ties))
                selected = selected[np.lexsort((selected, d[selected]))]
            ids[row] = selected
            distances[row] = d[selected]
        return ids, distances

