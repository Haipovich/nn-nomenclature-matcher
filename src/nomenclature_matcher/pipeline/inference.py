"""Сервисный слой быстрого поиска и пакетного сопоставления для Streamlit UI."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from nomenclature_matcher.config import ProjectConfig
from nomenclature_matcher.data.attributes import (
    attribute_compatibility_score,
    compare_attributes,
    extract_attributes,
    normalize_text,
)
from nomenclature_matcher.data.loader import CatalogItem
from nomenclature_matcher.models.hybrid_ranker import HybridWeights
from nomenclature_matcher.models.neural_biencoder import (
    BackboneEncoder,
    ContrastiveBiEncoder,
    RuBertBackbone,
)
from nomenclature_matcher.models.tfidf_retriever import TfidfRetriever

FloatArray = npt.NDArray[np.float32]


@dataclass(frozen=True)
class MatchCandidate:
    """Один кандидат из каталога поставщика с разбивкой скоров."""

    rank: int
    catalog_id: int
    category: str
    text: str
    score: float
    neural_sim: float
    tfidf_sim: float
    attr_score: float
    comparison: list[dict[str, str]]


class MatcherService:
    """Выполняет одиночный и пакетный подбор номенклатур поставщика."""

    def __init__(
        self,
        catalog: list[CatalogItem],
        tfidf: TfidfRetriever,
        weights: HybridWeights,
        backbone: BackboneEncoder | None = None,
        biencoder: ContrastiveBiEncoder | None = None,
        catalog_raw_embs: FloatArray | None = None,
        catalog_proj_embs: FloatArray | None = None,
    ) -> None:
        self.catalog = catalog
        self.tfidf = tfidf
        self.weights = weights
        self.backbone = backbone
        self.biencoder = biencoder
        self.catalog_raw_embs = catalog_raw_embs
        self.catalog_proj_embs = catalog_proj_embs

    @classmethod
    def from_artifacts(
        cls,
        config: ProjectConfig | None = None,
        load_backbone: bool = True,
    ) -> tuple[MatcherService, pd.DataFrame, dict[str, Any]]:
        cfg = config or ProjectConfig()
        cat_df = pd.read_parquet(cfg.catalog_path)
        catalog = [
            CatalogItem(
                catalog_id=int(row["catalog_id"]),
                raw_text=str(row["raw_text"]),
                norm_text=str(row["norm_text"]),
                category=str(row["category"]),
                attrs=extract_attributes(str(row["norm_text"])),
            )
            for row in cat_df.to_dict(orient="records")
        ]
        splits_df = pd.read_parquet(cfg.splits_path)
        report: dict[str, Any] = json.loads(cfg.metrics_report_path.read_text(encoding="utf-8"))
        tfidf = TfidfRetriever.load(cfg.tfidf_path)
        weights = HybridWeights(**report["hybrid_weights"])

        backbone: BackboneEncoder | None = None
        biencoder: ContrastiveBiEncoder | None = None
        cat_raw: FloatArray | None = None
        cat_proj: FloatArray | None = None
        if load_backbone and cfg.biencoder_path.exists() and cfg.embeddings_path.exists():
            backbone = RuBertBackbone(
                model_name=str(report["backbone_name"]),
                max_length=cfg.biencoder.max_length,
            )
            biencoder = ContrastiveBiEncoder.load(cfg.biencoder_path, device="cpu")
            npz = np.load(cfg.embeddings_path)
            cat_raw = np.asarray(npz["catalog_raw"], dtype=np.float32)
            cat_proj = np.asarray(npz["catalog_proj"], dtype=np.float32)

        service = cls(
            catalog=catalog,
            tfidf=tfidf,
            weights=weights,
            backbone=backbone,
            biencoder=biencoder,
            catalog_raw_embs=cat_raw,
            catalog_proj_embs=cat_proj,
        )
        return service, splits_df, report

    def match(
        self,
        query_text: str,
        mode: str = "hybrid",
        category_filter: str = "Все",
        top_k: int = 5,
    ) -> list[MatchCandidate]:
        """Ищет top_k подходящих позиций поставщика для одного запроса клиента."""
        norm_q = normalize_text(query_text)
        if not norm_q:
            return []
        q_attrs = extract_attributes(norm_q)

        tfidf_scores = self.tfidf.score_queries([norm_q])[0]
        n = len(self.catalog)
        neural_scores = np.zeros(n, dtype=np.float32)

        if (
            self.backbone is not None
            and self.biencoder is not None
            and self.catalog_proj_embs is not None
        ):
            raw_q = self.backbone.encode([norm_q])
            proj_q = self.biencoder.project(raw_q)
            neural_scores = np.asarray(proj_q @ self.catalog_proj_embs.T, dtype=np.float32)[0]
        elif mode in ("hybrid", "biencoder"):
            neural_scores = tfidf_scores.copy()

        attr_scores = np.asarray(
            [attribute_compatibility_score(q_attrs, item.attrs) for item in self.catalog],
            dtype=np.float32,
        )

        if mode == "tfidf":
            final = tfidf_scores
        elif mode == "biencoder":
            final = neural_scores
        else:
            final = (
                self.weights.w_neural * neural_scores
                + self.weights.w_tfidf * tfidf_scores
                + self.weights.w_attr * attr_scores
            ).astype(np.float32)

        eligible = [
            i
            for i, item in enumerate(self.catalog)
            if category_filter == "Все" or item.category == category_filter
        ]
        if not eligible:
            return []

        eligible.sort(key=lambda i: float(final[i]), reverse=True)
        out: list[MatchCandidate] = []
        for rank, cid in enumerate(eligible[:top_k], start=1):
            item = self.catalog[cid]
            out.append(
                MatchCandidate(
                    rank=rank,
                    catalog_id=item.catalog_id,
                    category=item.category,
                    text=item.norm_text,
                    score=round(float(final[cid]), 4),
                    neural_sim=round(float(neural_scores[cid]), 4),
                    tfidf_sim=round(float(tfidf_scores[cid]), 4),
                    attr_score=round(float(attr_scores[cid]), 4),
                    comparison=compare_attributes(q_attrs, item.attrs),
                )
            )
        return out

    def match_batch(
        self,
        queries: list[str],
        mode: str = "hybrid",
        category_filter: str = "Все",
    ) -> pd.DataFrame:
        """Пакетно сопоставляет список запросов и возвращает плоскую таблицу результатов."""
        rows: list[dict[str, Any]] = []
        for q in queries:
            cands = self.match(q, mode=mode, category_filter=category_filter, top_k=3)
            row: dict[str, Any] = {"Запрос клиента": q}
            for rank in (1, 2, 3):
                if rank <= len(cands):
                    row[f"Top-{rank} Замена"] = cands[rank - 1].text
                    row[f"Top-{rank} Score"] = cands[rank - 1].score
                else:
                    row[f"Top-{rank} Замена"] = ""
                    row[f"Top-{rank} Score"] = 0.0
            rows.append(row)
        out_df: pd.DataFrame = pd.DataFrame(rows)
        return out_df


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Экспортирует DataFrame в UTF-8 BOM CSV для Excel."""
    raw_csv: str = df.to_csv(index=False, sep=";")
    return raw_csv.encode("utf-8-sig")


def df_to_xlsx_bytes(df: pd.DataFrame) -> bytes:
    """Экспортирует DataFrame в байты .xlsx."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Результаты")
    return buf.getvalue()
