"""Recipe configuration: one schema, strict loading, and one preset per model.

The dataclass defaults are the recipe: the LoRA shape, the objective, the schedule and the sizes of the four
record sets. A preset in ``phishing_detection_recipe/recipes/`` names the model and its tokenizer and repeats the
settings a reader most often changes. ``load`` merges a preset over the defaults and rejects unknown keys and wrongly typed values, so a
misspelled setting fails instead of silently keeping its default.

Key names follow the Hugging Face Trainer where it has one (``learning_rate``, ``warmup_steps``, ``max_grad_norm``,
``adam_beta1``, ``weight_decay``, ``num_train_epochs``, ``max_steps``, ``save_steps``, ``eval_steps``, ``seed``).

Connection settings and paths come from the environment, never from a preset:
  RIVER_API_KEY     required by ``probe``, ``train``, ``evaluate`` and ``decide``
  RIVER_BASE_URL    optional, defaults to the public API
  PHISHING_DETECTION_DATA_DIR      optional, where downloaded files and records live (default ./data)
  PHISHING_DETECTION_OUTPUT_DIR    optional, where runs and evaluations are written (default ./runs)
"""

from __future__ import annotations

import dataclasses
import math
import os
import tomllib
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from phishing_detection_recipe.loss import OBJECTIVES, SCORE_SLOTS
from phishing_detection_recipe.schedule import SCHEDULES

DEFAULT_BASE_URL = "https://api.river.ai"


@dataclass(frozen=True)
class ModelConfig:
    name: str = ""  # base model id served by River
    tokenizer: str | None = None  # Hugging Face tokenizer id; None uses the one River names for the model
    tokenizer_revision: str | None = None  # pinned commit of that tokenizer


@dataclass(frozen=True)
class LoraSettings:
    rank: int = 32
    train_attn: bool = True
    train_mlp: bool = True
    train_unembed: bool = False


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 1e-4  # peak
    lr_scheduler_type: str = "cosine"  # linear warmup, then "cosine" decay or a "constant" rate
    warmup_steps: int = 30
    min_lr_ratio: float = 0.1  # cosine floor, as a fraction of learning_rate
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0  # global L2 clip
    num_train_epochs: int = 1
    batch_size: int = 16  # pages per optimizer step
    rows_per_call: int = 16  # pages in one forward-backward call; a step's calls accumulate into one gradient
    max_steps: int = 0  # stop early after this many steps; 0 trains every epoch
    max_tokens: int = 8192  # a page whose prompt and answer exceed this is left out of the records and counted
    seed: int = 42  # LoRA initialisation
    data_seed: int = 42  # the order of the training pages
    save_steps: int = 100


@dataclass(frozen=True)
class ObjectiveConfig:
    label_smoothing: float = 0.0  # over the two options
    # What the cross-entropy normalises over: "vocabulary" for a model read by generating one token, "options" for
    # one read by comparing the two option codes' logits. See loss.py.
    normalise_over: str = "vocabulary"


@dataclass(frozen=True)
class EvaluationConfig:
    eval_steps: int = 0  # read the dev pages every N steps; 0 reads them only at the start and the end
    dev_limit: int = 10_000  # at most this many dev pages are read each time
    rows_per_call: int = 16  # dev pages in one forward call; each call is one observation of the comparison
    score_rows_per_call: int = 14  # pages in one call of ``evaluate``, which reads a score per page


@dataclass(frozen=True)
class DataConfig:
    records: str = "records"  # built records: a path, or a directory name under PHISHING_DETECTION_DATA_DIR
    # How many pages of each class ``build-records`` selects for each set, before any page is left out.
    train_benign: int = 6400
    train_phish: int = 3200
    dev_benign: int = 600
    dev_phish: int = 300
    threshold_benign: int = 2000
    threshold_phish: int = 1000
    test_benign: int = 6000
    test_phish: int = 3000


@dataclass(frozen=True)
class RecipeConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def validate(self) -> RecipeConfig:
        t, o = self.training, self.objective
        problems = []
        if not self.model.name:
            problems.append("model.name is required")
        if self.model.tokenizer_revision and not self.model.tokenizer:
            problems.append("model.tokenizer_revision needs model.tokenizer")
        if self.lora.rank < 1:
            problems.append("lora.rank must be at least 1")
        if not (self.lora.train_attn or self.lora.train_mlp or self.lora.train_unembed):
            problems.append("lora must train at least one of attn, mlp and unembed")
        if t.learning_rate <= 0:
            problems.append("training.learning_rate must be positive")
        if t.lr_scheduler_type not in SCHEDULES:
            problems.append(f"training.lr_scheduler_type must be one of {SCHEDULES}")
        if not 0 <= t.min_lr_ratio <= 1:
            problems.append("training.min_lr_ratio must be between 0 and 1")
        for name in ("batch_size", "rows_per_call", "num_train_epochs", "max_tokens", "save_steps"):
            if getattr(t, name) < 1:
                problems.append(f"training.{name} must be at least 1")
        for name in ("warmup_steps", "max_steps", "weight_decay", "max_grad_norm"):
            if getattr(t, name) < 0:
                problems.append(f"training.{name} must not be negative")
        if not 0 <= o.label_smoothing < 1:
            problems.append("objective.label_smoothing must be in [0, 1)")
        if o.normalise_over not in OBJECTIVES:
            problems.append(f"objective.normalise_over must be one of {OBJECTIVES}")
        if self.evaluation.eval_steps < 0 or self.evaluation.dev_limit < 0 or self.evaluation.rows_per_call < 1:
            problems.append("evaluation settings must not be negative, and rows_per_call at least 1")
        if not 1 <= self.evaluation.score_rows_per_call <= SCORE_SLOTS:
            problems.append(f"evaluation.score_rows_per_call must be between 1 and {SCORE_SLOTS}")
        for name, value in dataclasses.asdict(self.data).items():
            if name != "records" and value < 0:
                problems.append(f"data.{name} must not be negative")
        if problems:
            raise ValueError("invalid recipe: " + "; ".join(problems))
        return self

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


SECTIONS = tuple(f.name for f in dataclasses.fields(RecipeConfig))


def _accepts(annotation, value) -> bool:
    """Whether a TOML value fits a setting's annotation: booleans are never numbers, numbers are finite, and an
    integer is accepted where a float is expected."""
    if isinstance(annotation, types.UnionType):
        return any(_accepts(member, value) for member in typing.get_args(annotation))
    if annotation is type(None):
        return value is None
    if annotation is bool:
        return isinstance(value, bool)
    if annotation is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if annotation is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if annotation is str:
        return isinstance(value, str)
    raise TypeError(f"unsupported setting type {annotation!r}")


def _section(cls, values: dict[str, Any], where: str):
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - names)
    if unknown:
        raise ValueError(f"unknown key(s) in [{where}]: {', '.join(unknown)}")
    hints = typing.get_type_hints(cls)
    wrong = [f"{where}.{key} = {value!r}" for key, value in values.items() if not _accepts(hints[key], value)]
    if wrong:
        raise ValueError(f"wrong type or non-finite value for {', '.join(wrong)}")
    return cls(**{key: float(value) if hints[key] is float else value for key, value in values.items()})


def from_dict(raw: dict[str, Any]) -> RecipeConfig:
    unknown = sorted(set(raw) - set(SECTIONS))
    if unknown:
        raise ValueError(f"unknown section(s): {', '.join(unknown)}")
    parts = {
        f.name: _section(type(f.default_factory()), raw.get(f.name, {}), f.name)
        for f in dataclasses.fields(RecipeConfig)
    }
    return RecipeConfig(**parts).validate()


def apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``section.key=value`` overrides; values are parsed as TOML scalars."""
    merged = {key: dict(value) for key, value in raw.items()}
    for item in overrides:
        key, separator, text = item.partition("=")
        section, dot, name = key.strip().partition(".")
        if not separator or not dot:
            raise ValueError(f"an override looks like section.key=value, got {item!r}")
        try:
            value = tomllib.loads(f"v = {text.strip()}")["v"]
        except tomllib.TOMLDecodeError:
            raise ValueError(
                f"override {item!r}: the value must be a TOML value; quote a string, as in {key.strip()}='\"{text.strip()}\"'"
            ) from None
        merged.setdefault(section, {})[name] = value
    return merged


PRESET_DIR = Path(__file__).resolve().parent / "recipes"


def presets() -> list[str]:
    return sorted(path.stem for path in PRESET_DIR.glob("*.toml"))


def resolve(recipe: str | Path) -> Path:
    """A recipe TOML: the file itself, or the installed preset of that name."""
    path = Path(recipe)
    if path.is_file():
        return path
    preset = PRESET_DIR / f"{path.name.removesuffix('.toml')}.toml"
    if path.parent == Path(".") and preset.is_file():
        return preset
    raise FileNotFoundError(
        f"no recipe file {str(recipe)!r} and no preset of that name; presets: " + ", ".join(presets())
    )


def load(recipe: str | Path, overrides: list[str] | None = None) -> RecipeConfig:
    return from_dict(apply_overrides(tomllib.loads(resolve(recipe).read_text(encoding="utf-8")), overrides or []))


@dataclass(frozen=True)
class Connection:
    api_key: str
    base_url: str


LOOPBACK = ("localhost", "127.0.0.1", "::1")


def endpoint_arguments(base_url: str) -> dict[str, Any]:
    """The client's host, port and TLS setting for an endpoint URL.

    The API key is sent with every request, so the endpoint must be HTTPS. Plain HTTP is accepted only for a
    loopback address, for development against a server on the same machine.
    """
    endpoint = urlparse(base_url)
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
        raise ValueError("RIVER_BASE_URL must be an https URL")
    secure = endpoint.scheme == "https"
    if not secure and endpoint.hostname not in LOOPBACK:
        raise ValueError("RIVER_BASE_URL must use https: the API key is not sent over plain http, except to localhost")
    return {"endpoint": endpoint.hostname, "port": endpoint.port or (443 if secure else 80), "use_ssl": secure}


def connection() -> Connection:
    """The key and endpoint from the environment, checked before anything is read or sent."""
    key = os.environ.get("RIVER_API_KEY", "")
    if not key:
        raise SystemExit("RIVER_API_KEY is not set")
    base_url = os.environ.get("RIVER_BASE_URL", DEFAULT_BASE_URL)
    endpoint_arguments(base_url)
    return Connection(api_key=key, base_url=base_url)


def data_dir() -> Path:
    return Path(os.environ.get("PHISHING_DETECTION_DATA_DIR", "data"))


def output_dir() -> Path:
    return Path(os.environ.get("PHISHING_DETECTION_OUTPUT_DIR", "runs"))


def records_dir(recipe: RecipeConfig) -> Path:
    """The recipe's records: an existing path as given, otherwise a directory under the data directory."""
    path = Path(recipe.data.records)
    return path if path.is_dir() or path.is_absolute() else data_dir() / path


def quotas(recipe: RecipeConfig) -> dict[str, dict[str, int]]:
    """Pages to select per set and class, as ``{set: {class: count}}``."""
    data = dataclasses.asdict(recipe.data)
    return {
        name: {label: data[f"{name}_{label}"] for label in ("benign", "phish")}
        for name in ("train", "dev", "threshold", "test")
    }
