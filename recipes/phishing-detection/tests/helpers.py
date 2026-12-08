"""Shared test fixtures: a toy-scale recipe and generated records on disk."""

import dataclasses
from pathlib import Path

from phishing_detection_recipe import config
from phishing_detection_recipe.fixtures import build_fixture_records
from phishing_detection_recipe.records import load_set
from phishing_detection_recipe.toy import ToyTokenizer

PRESET = "qwen3.8-27b"


def toy_recipe(*, steps: int = 2, learning_rate: float | None = None, **changes):
    """The preset with its LoRA shape and objective intact, scaled down to a few small steps."""
    recipe = config.load(PRESET)
    training = dataclasses.replace(
        recipe.training,
        batch_size=8,
        max_steps=steps,
        warmup_steps=1,
        save_steps=steps,
        learning_rate=learning_rate or recipe.training.learning_rate,
    )
    recipe = dataclasses.replace(
        recipe, training=training, evaluation=dataclasses.replace(recipe.evaluation, dev_limit=8)
    )
    return dataclasses.replace(recipe, **changes).validate()


def fixture_records(directory: Path):
    """Generated records on disk: the train records, the dev records and the manifest."""
    manifest = build_fixture_records(directory, tokenizer=ToyTokenizer())
    return load_set(directory, "train", manifest), load_set(directory, "dev", manifest), manifest
