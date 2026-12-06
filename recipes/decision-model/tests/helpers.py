"""Shared test fixtures: a toy-scale recipe and a generated mix on disk."""

import dataclasses
from pathlib import Path

from decision_model_recipe import config
from decision_model_recipe.mix import build_fixture_mix, load_mix

PRESET = "qwen3.6-35b-a3b"


def toy_recipe(*, steps: int = 2, learning_rate: float | None = None, **changes):
    """A preset with its LoRA shape and objective intact, scaled down to a few small steps."""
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


def fixture_mix(directory: Path, *, records: int = 48):
    build_fixture_mix(directory, records=records)
    return load_mix(directory)
