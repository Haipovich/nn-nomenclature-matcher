"""Типизированная конфигурация проекта поиска номенклатур."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class RetrievalThresholds(BaseModel):
    """Пороги метрик, зафиксированные в ТЗ до запуска экспериментов."""

    recall_at_5: float = 0.85
    mrr_at_5: float = 0.70
    top1_accuracy: float = 0.60
    top1_size_match: float = 0.90


class BiEncoderConfig(BaseModel):
    """Параметры трансформерного backbone и contrastive-адаптера."""

    backbone_name: str = "cointegrated/rubert-tiny2"
    max_length: int = Field(default=128, ge=16)
    proj_dim: int = Field(default=256, ge=32)
    hidden_dim: int = Field(default=384, ge=64)
    dropout: float = Field(default=0.15, ge=0.0, lt=0.8)
    temperature: float = Field(default=0.07, gt=0.0)
    lr: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    epochs: int = Field(default=45, ge=1)
    patience: int = Field(default=8, ge=1)
    batch_size: int = Field(default=64, ge=8)
    random_seed: int = 42


class ProjectConfig(BaseModel):
    """Корневая конфигурация путей и параметров пайплайна."""

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    thresholds: RetrievalThresholds = Field(default_factory=RetrievalThresholds)
    biencoder: BiEncoderConfig = Field(default_factory=BiEncoderConfig)
    val_ratio: float = Field(default=0.10, gt=0.0, lt=0.5)
    test_ratio: float = Field(default=0.20, gt=0.0, lt=0.5)
    random_seed: int = 42

    @property
    def raw_data_dir(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def catalog_path(self) -> Path:
        return self.artifacts_dir / "catalog.parquet"

    @property
    def splits_path(self) -> Path:
        return self.artifacts_dir / "splits.parquet"

    @property
    def tfidf_path(self) -> Path:
        return self.models_dir / "tfidf.joblib"

    @property
    def biencoder_path(self) -> Path:
        return self.models_dir / "biencoder.pt"

    @property
    def embeddings_path(self) -> Path:
        return self.models_dir / "catalog_embeddings.npz"

    @property
    def metrics_report_path(self) -> Path:
        return self.artifacts_dir / "metrics_report.json"
