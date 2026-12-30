"""Лексический baseline на базе TF-IDF (word + char_wb n-grams)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import numpy.typing as npt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.pipeline import FeatureUnion

FloatArray = npt.NDArray[np.float32]


class TfidfRetriever:
    """Комбинирует словные и символьные n-граммы для устойчивости к опечаткам и шифрам ТУ."""

    def __init__(self) -> None:
        self.vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        min_df=2,
                    ),
                ),
            ]
        )
        self._catalog_matrix: Any = None

    def fit(self, catalog_texts: list[str], extra_train_texts: list[str] | None = None) -> None:
        """Обучает TF-IDF словарь на каталоге и (опционально) train-запросах."""
        corpus = list(catalog_texts)
        if extra_train_texts:
            corpus.extend(extra_train_texts)
        self.vectorizer.fit(corpus)
        self._catalog_matrix = self.vectorizer.transform(catalog_texts)

    def score_queries(self, query_texts: list[str]) -> FloatArray:
        """Возвращает матрицу косинусных сходств формы ``(n_queries, n_catalog)``."""
        if self._catalog_matrix is None:
            raise RuntimeError("TfidfRetriever не обучен — сначала вызовите fit().")
        q_mat = self.vectorizer.transform(query_texts)
        sims: FloatArray = np.asarray(
            linear_kernel(q_mat, self._catalog_matrix),
            dtype=np.float32,
        )
        # Нормализуем к [0, 1] на случай суммы двух FeatureUnion векторов (макс ~2.0).
        sims_out: FloatArray = np.asarray(np.clip(sims / 2.0, 0.0, 1.0), dtype=np.float32)
        return sims_out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "catalog_matrix": self._catalog_matrix}, path)

    @classmethod
    def load(cls, path: Path) -> TfidfRetriever:
        payload = joblib.load(path)
        inst = cls()
        inst.vectorizer = payload["vectorizer"]
        inst._catalog_matrix = payload["catalog_matrix"]
        return inst
