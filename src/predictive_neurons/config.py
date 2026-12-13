"""Typed YAML configuration."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    root: str = ".."
    population: str = "v1_l234"  # "v1_l234" or "all"
    rop_only: bool = False


@dataclass
class CVConfig:
    strategy: str = "contiguous_time"  # "contiguous_time" or "stratified"
    n_splits: int = 5
    seed: int = 42


@dataclass
class SelectionConfig:
    methods: list[str] = field(default_factory=lambda: ["l1", "l2", "anova_f"])
    subset_sizes: list[int] = field(
        default_factory=lambda: [5, 10, 25, 37, 50, 100, 200, 500]
    )
    l1_c: float = 0.05
    l2_c: float = 0.05


@dataclass
class DecoderConfig:
    kind: str = "logreg"  # "logreg" or "rbf_svm"
    c: float = 0.5
    full_c: float = 0.1


@dataclass
class EvalConfig:
    n_random_draws: int = 50
    ablation_sizes: list[int] = field(
        default_factory=lambda: [10, 25, 37, 50, 100, 200, 500, 1000]
    )
    ablation_selector: str = "l2"
    include_jadbio: bool = True


@dataclass
class OutputConfig:
    dir: str = "results/v1_all"


@dataclass
class Config:
    name: str = "v1_all"
    data: DataConfig = field(default_factory=DataConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "Config":
        raw = raw or {}
        return cls(
            name=raw.get("name", "v1_all"),
            data=_build(DataConfig, raw.get("data", {})),
            cv=_build(CVConfig, raw.get("cv", {})),
            selection=_build(SelectionConfig, raw.get("selection", {})),
            decoder=_build(DecoderConfig, raw.get("decoder", {})),
            evaluation=_build(EvalConfig, raw.get("evaluation", {})),
            output=_build(OutputConfig, raw.get("output", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})


def _build(cls: type, data: dict[str, Any]) -> Any:
    fields = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in fields})
