"""Нейросетевой Bi-Encoder: предобученный RuBERT-tiny2 + обучаемый contrastive MLP-адаптер."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from nomenclature_matcher.config import BiEncoderConfig
from nomenclature_matcher.data.loader import QueryRecord

FloatArray = npt.NDArray[np.float32]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BackboneEncoder(Protocol):
    """Интерфейс текстового энкодера для RuBERT и офлайн-тестовых стабов."""

    model_name: str
    dim: int

    def encode(self, texts: list[str], batch_size: int = 64) -> FloatArray:
        """Возвращает L2-нормализованные эмбеддинги формы ``(len(texts), dim)``."""
        ...


class RuBertBackbone:
    """Обёртка над предобученным трансформером cointegrated/rubert-tiny2."""

    def __init__(
        self, model_name: str = "cointegrated/rubert-tiny2", max_length: int = 128
    ) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self._tokenizer: Any = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self._model: Any = AutoModel.from_pretrained(model_name, local_files_only=True).to(
                self.device
            )
        except OSError:
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModel.from_pretrained(model_name).to(self.device)
        self._model.eval()
        self.dim = int(self._model.config.hidden_size)

    def encode(self, texts: list[str], batch_size: int = 64) -> FloatArray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        chunks: list[FloatArray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                outputs = self._model(**encoded)
                token_emb: torch.Tensor = outputs.last_hidden_state
                mask: torch.Tensor = encoded["attention_mask"].unsqueeze(-1).float()
                pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                normed = F.normalize(pooled, p=2, dim=1)
                chunks.append(normed.cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)


class ContrastiveAdapter(nn.Module):
    """Residual MLP проекция поверх эмбеддингов трансформера с L2-нормализацией."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 384,
        proj_dim: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.skip = nn.Linear(input_dim, proj_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj: torch.Tensor = self.skip(x) + self.mlp(x)
        return F.normalize(proj, p=2, dim=-1)


@dataclass(frozen=True)
class BiEncoderTrainInfo:
    """Метаданные обучения нейросетевого адаптера для отчёта."""

    params: dict[str, Any]
    device: str
    epochs_ran: int
    best_epoch: int
    best_val_mrr5: float
    train_seconds: float
    loss_fn: str
    optimizer: str


def _mrr_at_5_fast(sims: FloatArray, queries: list[QueryRecord]) -> float:
    if not queries:
        return 0.0
    rr_sum = 0.0
    for i, q in enumerate(queries):
        top5 = np.argsort(-sims[i])[:5]
        for rank, cid in enumerate(top5, start=1):
            if int(cid) in q.gt_catalog_ids:
                rr_sum += 1.0 / rank
                break
    return rr_sum / len(queries)


class ContrastiveBiEncoder:
    """Обучает проекционную голову Bi-Encoder с symmetric InfoNCE и hard negatives."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 384,
        proj_dim: int = 256,
        dropout: float = 0.15,
        temperature: float = 0.07,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 45,
        patience: int = 8,
        batch_size: int = 64,
        random_seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.params: dict[str, Any] = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "proj_dim": proj_dim,
            "dropout": dropout,
            "temperature": temperature,
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "patience": patience,
            "batch_size": batch_size,
            "random_seed": random_seed,
        }
        chosen = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(chosen)
        _set_seed(random_seed)
        self.model = ContrastiveAdapter(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            proj_dim=proj_dim,
            dropout=dropout,
        ).to(self.device)
        self.train_info: BiEncoderTrainInfo | None = None

    @classmethod
    def from_config(cls, input_dim: int, cfg: BiEncoderConfig) -> ContrastiveBiEncoder:
        return cls(
            input_dim=input_dim,
            hidden_dim=cfg.hidden_dim,
            proj_dim=cfg.proj_dim,
            dropout=cfg.dropout,
            temperature=cfg.temperature,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            epochs=cfg.epochs,
            patience=cfg.patience,
            batch_size=cfg.batch_size,
            random_seed=cfg.random_seed,
        )

    def fit(
        self,
        catalog_embs: FloatArray,
        train_embs: FloatArray,
        train_queries: list[QueryRecord],
        val_embs: FloatArray,
        val_queries: list[QueryRecord],
    ) -> BiEncoderTrainInfo:
        """Обучает адаптер на всех парах (query -> gt_catalog_id) против всего каталога."""
        _set_seed(int(self.params["random_seed"]))
        start = time.perf_counter()

        # Разворачиваем множественные допустимые замены в отдельные обучающие пары.
        pair_q_idx: list[int] = []
        pair_c_idx: list[int] = []
        for i, q in enumerate(train_queries):
            for cid in sorted(q.gt_catalog_ids):
                pair_q_idx.append(i)
                pair_c_idx.append(cid)

        q_idx_arr = np.asarray(pair_q_idx, dtype=np.int64)
        c_idx_arr = np.asarray(pair_c_idx, dtype=np.int64)

        cat_t = torch.from_numpy(catalog_embs).to(self.device)
        tr_t = torch.from_numpy(train_embs).to(self.device)
        val_t = torch.from_numpy(val_embs).to(self.device)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.params["lr"]),
            weight_decay=float(self.params["weight_decay"]),
        )
        max_epochs = int(self.params["epochs"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
        temperature = float(self.params["temperature"])
        batch_size = int(self.params["batch_size"])
        patience = int(self.params["patience"])

        rng = np.random.default_rng(int(self.params["random_seed"]))
        best_val_mrr = -1.0
        best_epoch = 1
        best_weights = copy.deepcopy(self.model.state_dict())
        no_improve = 0
        epochs_ran = 0

        for epoch in range(1, max_epochs + 1):
            epochs_ran = epoch
            self.model.train()
            order = rng.permutation(len(q_idx_arr))
            for start_i in range(0, len(order), batch_size):
                b_sel = order[start_i : start_i + batch_size]
                q_ids = torch.from_numpy(q_idx_arr[b_sel]).to(self.device)
                bq = tr_t[q_ids]
                targets = torch.from_numpy(c_idx_arr[b_sel]).to(self.device)

                optimizer.zero_grad(set_to_none=True)
                q_proj = self.model(bq)
                # Полнокаталожный InfoNCE: все позиции каталога выступают кандидатами/негативами.
                c_proj = self.model(cat_t)
                logits = (q_proj @ c_proj.T) / temperature
                loss = F.cross_entropy(logits, targets)
                loss.backward()  # type: ignore[no-untyped-call]
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

            scheduler.step()

            self.model.eval()
            with torch.no_grad():
                vp = self.model(val_t)
                cp = self.model(cat_t)
                val_sims = (vp @ cp.T).cpu().numpy().astype(np.float32)
            val_mrr = _mrr_at_5_fast(val_sims, val_queries)

            if val_mrr > best_val_mrr + 1e-4:
                best_val_mrr = val_mrr
                best_epoch = epoch
                best_weights = copy.deepcopy(self.model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        self.model.load_state_dict(best_weights)
        elapsed = time.perf_counter() - start
        info = BiEncoderTrainInfo(
            params=dict(self.params),
            device=str(self.device),
            epochs_ran=epochs_ran,
            best_epoch=best_epoch,
            best_val_mrr5=round(best_val_mrr, 4),
            train_seconds=round(elapsed, 2),
            loss_fn="Full-Catalog InfoNCE (CrossEntropyLoss)",
            optimizer="AdamW",
        )
        self.train_info = info
        return info

    def project(self, embs: FloatArray) -> FloatArray:
        """Проецирует эмбеддинги в дообученное метрическое пространство."""
        self.model.eval()
        with torch.no_grad():
            t = torch.from_numpy(embs).to(self.device)
            proj_arr: FloatArray = np.asarray(
                self.model(t).cpu().numpy(),
                dtype=np.float32,
            )
        return proj_arr

    def score_queries(self, query_embs: FloatArray, catalog_embs: FloatArray) -> FloatArray:
        """Возвращает косинусное сходство ``(n_queries, n_catalog)`` после проекции."""
        qp = self.project(query_embs)
        cp = self.project(catalog_embs)
        sims: FloatArray = np.asarray(qp @ cp.T, dtype=np.float32)
        return sims

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "params": self.params,
                "state_dict": self.model.state_dict(),
                "train_info": self.train_info,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> ContrastiveBiEncoder:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        inst = cls(**payload["params"], device=device)
        inst.model.load_state_dict(payload["state_dict"])
        inst.train_info = payload["train_info"]
        return inst
