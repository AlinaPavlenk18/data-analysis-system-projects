"""
Stage 1 of the hybrid recommender: collaborative embeddings + FAISS.

The user-item rating matrix is factorized with TruncatedSVD:
    X ≈ U · Σ · Vᵀ,   user_emb = X·V = U·Σ,   item_emb = V
so `user_emb · item_emb` reconstructs the predicted affinity. Item vectors are
stored in a FAISS inner-product index for fast top-K candidate retrieval, and
a second (L2-normalized) index answers "similar items" via cosine similarity.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

try:
    import faiss
    HAS_FAISS = True
except ImportError:  # pragma: no cover - fallback keeps the POC runnable
    faiss = None
    HAS_FAISS = False


class _NumpyIPIndex:
    """Minimal drop-in for faiss.IndexFlatIP when FAISS is unavailable."""

    def __init__(self, dim: int):
        self.d = dim
        self.xb = np.zeros((0, dim), dtype="float32")

    def add(self, x: np.ndarray) -> None:
        self.xb = np.vstack([self.xb, x])

    def search(self, q: np.ndarray, k: int):
        scores = q @ self.xb.T
        idx = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, idx, axis=1), idx


def _make_index(vectors: np.ndarray):
    vectors = np.ascontiguousarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1]) if HAS_FAISS else _NumpyIPIndex(vectors.shape[1])
    index.add(vectors)
    return index


class EmbeddingModel:
    def __init__(self, n_components: int = 64, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.user_ids: np.ndarray = np.array([])
        self.item_ids: np.ndarray = np.array([])
        self.user_index: Dict[str, int] = {}
        self.item_index: Dict[str, int] = {}
        self.user_emb: Optional[np.ndarray] = None
        self.item_emb: Optional[np.ndarray] = None
        self.explained_variance: float = 0.0
        self.seen: Dict[int, np.ndarray] = {}
        self._ip_index = None
        self._cos_index = None

    # joblib cannot pickle FAISS indexes -> rebuild them on load
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_ip_index"] = None
        state["_cos_index"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._build_indexes()

    def fit(self, inter: pd.DataFrame, all_item_ids: Iterable[str]) -> "EmbeddingModel":
        self.item_ids = np.asarray(list(all_item_ids))
        self.item_index = {it: i for i, it in enumerate(self.item_ids)}
        self.user_ids = np.asarray(inter["user_id"].unique())
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}

        rows = inter["user_id"].map(self.user_index).to_numpy()
        cols = inter["item_id"].map(self.item_index).to_numpy()
        X = csr_matrix((inter["rating"].to_numpy(dtype="float32"), (rows, cols)),
                       shape=(len(self.user_ids), len(self.item_ids)))

        k = int(max(2, min(self.n_components, min(X.shape) - 1)))
        svd = TruncatedSVD(n_components=k, random_state=self.random_state)
        self.user_emb = svd.fit_transform(X).astype("float32")
        self.item_emb = svd.components_.T.astype("float32").copy()
        self.explained_variance = float(svd.explained_variance_ratio_.sum())

        self.seen = {u: X.indices[X.indptr[u]:X.indptr[u + 1]] for u in range(X.shape[0])}
        self._build_indexes()
        return self

    def _build_indexes(self) -> None:
        if self.item_emb is None:
            return
        self._ip_index = _make_index(self.item_emb)
        norms = np.linalg.norm(self.item_emb, axis=1, keepdims=True)
        self._cos_index = _make_index(self.item_emb / np.maximum(norms, 1e-9))

    @property
    def backend(self) -> str:
        return "faiss" if HAS_FAISS else "numpy"

    def fold_in(self, item_ids: List[str], ratings: List[float]) -> np.ndarray:
        """Embed a brand-new user from a few rated items (cold start): u = Σ r_i · v_i."""
        vec = np.zeros(self.item_emb.shape[1], dtype="float32")
        for it, r in zip(item_ids, ratings):
            if it in self.item_index:
                vec += float(r) * self.item_emb[self.item_index[it]]
        return vec

    def search(self, user_vectors: np.ndarray, seen_lists: List[np.ndarray], k: int) -> List[np.ndarray]:
        """Top-k unseen item indices per user via FAISS (batched)."""
        out: List[np.ndarray] = []
        n_items = len(self.item_ids)
        batch = 512
        for start in range(0, len(user_vectors), batch):
            q = np.ascontiguousarray(user_vectors[start:start + batch], dtype="float32")
            seen_batch = seen_lists[start:start + batch]
            max_seen = max((len(s) for s in seen_batch), default=0)
            k_search = int(min(n_items, k + max_seen))
            _, idx = self._ip_index.search(q, k_search)
            for row, seen in zip(idx, seen_batch):
                row = row[row >= 0]
                if len(seen):
                    row = row[~np.isin(row, seen)]
                out.append(row[:k])
        return out

    def similar_items(self, item_id: str, k: int = 10):
        if item_id not in self.item_index:
            return []
        i = self.item_index[item_id]
        v = self.item_emb[i:i + 1]
        v = v / max(float(np.linalg.norm(v)), 1e-9)
        scores, idx = self._cos_index.search(np.ascontiguousarray(v, dtype="float32"), k + 1)
        return [(self.item_ids[j], float(s)) for j, s in zip(idx[0], scores[0]) if j != i and j >= 0][:k]
