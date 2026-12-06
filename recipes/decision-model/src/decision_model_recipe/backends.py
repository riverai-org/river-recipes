"""Where a training step runs: on River, or on the local toy model.

The trainer builds the same rows either way and talks to a backend through five calls:

- ``forward_backward(groups)`` runs the smoothed decision loss over row groups (one group per candidate width),
  accumulates their gradients from zero, and returns the loss and metrics summed over the rows;
- ``optim_step(lr=...)`` applies one AdamW step to the accumulated gradients and returns the gradient norm;
- ``forward(groups)`` runs the unsmoothed loss without gradients and returns the same sums, for evaluation;
- ``save(name)`` saves a checkpoint and returns where it is, if anywhere;
- ``census()`` reports what is training.

The optimizer step is its own call, made only after every forward-backward of the step has returned, so a step
whose forward-backward failed is never applied.

``RiverBackend`` maps these onto the River client: ``create_model`` with a ``LoraConfig``, the decision loss
prepared once per candidate width, ``forward_backward`` and ``forward`` with that prepared loss, ``optim_step`` with
the recipe's AdamW settings. ``LocalToyBackend`` runs the same loss function on ``decision_model_recipe.toy`` with
``torch.optim.AdamW``; it is for smoke tests and never produces a usable model.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Self

from decision_model_recipe.config import RecipeConfig, endpoint_arguments
from decision_model_recipe.loss import METRICS, decision_loss, decision_objective


@dataclass
class Measured:
    """What a pass over some rows returned: the loss and each metric, summed over the rows."""

    loss: float
    metrics: dict[str, float]
    rows: int


Groups = list[tuple[int, list[dict[str, Any]]]]


# --- River ---------------------------------------------------------------------------------------------------------


def _measured(results: list[Any], groups: Groups) -> Measured:
    # River sums a custom loss, and its metrics, over the examples of a call.
    return Measured(
        loss=sum(float(result.metrics["loss"]) for result in results),
        metrics={name: sum(float(result.metrics[f"custom/{name}"]) for result in results) for name in METRICS},
        rows=sum(len(rows) for _, rows in groups),
    )


class RiverBackend:
    """One River session and model for a run. Use as a context manager so the session always closes."""

    def __init__(
        self,
        recipe: RecipeConfig,
        *,
        api_key: str,
        base_url: str,
        run_name: str,
        checkpoint: Any = None,
        create_timeout: float = 3600.0,
        step_timeout: float = 1800.0,
    ) -> None:
        import river_client as river

        self.river, self.recipe, self.step_timeout = river, recipe, step_timeout
        tokenizer = None
        if recipe.model.tokenizer:
            tokenizer = river.load_tokenizer(recipe.model.tokenizer, revision=recipe.model.tokenizer_revision)
        self.client = river.Client(api_key=api_key, **endpoint_arguments(base_url))
        self._session_context = self.client.session(run=run_name)
        self.session = self._session_context.__enter__()
        try:
            self.model = self.session.create_model(
                base_model=recipe.model.name,
                tokenizer=tokenizer,
                checkpoint=checkpoint,
                timeout=create_timeout,
                lora=self.lora_config(),
            )
        except BaseException:
            self.close()
            raise
        self.tokenizer = self.model.tokenizer
        self._losses: dict[tuple[int, float, str], Any] = {}

    def lora_config(self):
        lora = self.recipe.lora
        return self.river.LoraConfig(
            rank=lora.rank,
            train_attn=lora.train_attn,
            train_mlp=lora.train_mlp,
            train_unembed=lora.train_unembed,
            seed=self.recipe.training.seed,
        )

    def _loss(self, width: int, *, training: bool):
        # A prepared loss is bound to the model it was prepared on, and to its constants. The evaluation reads only
        # the metrics, which do not depend on the objective, so it takes the plain unsmoothed loss.
        o = self.recipe.objective
        constants = (o.label_smoothing, o.normalise_over) if training else (0.0, "vocabulary")
        if (width, *constants) not in self._losses:
            objective = decision_objective(width, label_smoothing=constants[0], normalise_over=constants[1])
            self._losses[(width, *constants)] = self.model.prepare_loss(objective)
        return self._losses[(width, *constants)]

    def forward_backward(self, groups: Groups) -> Measured:
        pending = [
            self.model.submit_forward_backward(
                rows, loss_fn=self._loss(width, training=True), zero_out=index == 0, timeout=self.step_timeout
            )
            for index, (width, rows) in enumerate(groups)
        ]
        return _measured([call.result() for call in pending], groups)

    def optim_step(self, *, lr: float) -> float | None:
        t = self.recipe.training
        result = self.model.optim_step(
            lr=lr,
            beta1=t.adam_beta1,
            beta2=t.adam_beta2,
            eps=t.adam_epsilon,
            weight_decay=t.weight_decay,
            grad_clip_norm=t.max_grad_norm or None,
            timeout=self.step_timeout,
        )
        grad_norm = result.metrics.get("grad_norm")
        return None if grad_norm is None else float(grad_norm)

    def forward(self, groups: Groups) -> Measured:
        results = [
            self.model.forward(rows, loss_fn=self._loss(width, training=False), timeout=self.step_timeout)
            for width, rows in groups
        ]
        return _measured(results, groups)

    def save(self, name: str) -> str | None:
        return self.model.save_weights(name, mode="training", timeout=self.step_timeout).path

    def census(self) -> dict[str, Any]:
        """What River was asked to train. ``smoke`` shows parameter counts, on the toy."""
        return {"backend": "river", "base_model": self.model.base_model, "lora": dataclasses.asdict(self.recipe.lora)}

    def close(self) -> None:
        try:
            self._session_context.__exit__(None, None, None)
        finally:
            self.client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


# --- local toy -----------------------------------------------------------------------------------------------------


@dataclass
class LocalToyBackend:
    """The recipe's LoRA shape applied to the toy model, with a real AdamW step on the CPU."""

    recipe: RecipeConfig
    model_seed: int = 0
    tokenizer: Any = field(init=False)

    def __post_init__(self) -> None:
        import torch

        from decision_model_recipe import toy

        self.torch, self.toy = torch, toy
        # A model this small is fastest on one thread. Left alone, PyTorch starts a thread per core of the host, which
        # in a container with a CPU limit is many more than it may use, and the toy slows to a crawl.
        torch.set_num_threads(1)
        self.tokenizer = toy.ToyTokenizer()
        self.model = toy.ToyModel(self.tokenizer.vocab_size, seed=self.model_seed)
        toy.configure_lora(self.model, seed=self.recipe.training.seed, **dataclasses.asdict(self.recipe.lora))
        t = self.recipe.training
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=t.learning_rate,
            betas=(t.adam_beta1, t.adam_beta2),
            eps=t.adam_epsilon,
            weight_decay=t.weight_decay,
        )
        self.initial = {name: parameter.detach().clone() for name, parameter in self.model.named_parameters()}

    def _run(self, groups: Groups, *, training: bool):
        torch = self.torch
        o = self.recipe.objective
        constants = {"label_smoothing": o.label_smoothing, "normalise_over": o.normalise_over} if training else {}
        total = torch.zeros(())
        sums = dict.fromkeys(METRICS, 0.0)
        rows = 0
        for _, group in groups:
            for row in group:
                inputs = {name: torch.as_tensor(column) for name, column in row["loss_data"].items()}
                logits = self.model(torch.as_tensor(row["input_ids"]))
                loss, metrics = decision_loss(logits, inputs, **constants)
                total = total + loss
                for name in METRICS:
                    sums[name] += float(metrics[name].detach())
                rows += 1
        return total, Measured(loss=float(total.detach()), metrics=sums, rows=rows)

    def forward_backward(self, groups: Groups) -> Measured:
        self.optimizer.zero_grad(set_to_none=True)
        total, measured = self._run(groups, training=True)
        total.backward()
        return measured

    def optim_step(self, *, lr: float) -> float | None:
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        max_norm = self.recipe.training.max_grad_norm or float("inf")
        grad_norm = float(self.torch.nn.utils.clip_grad_norm_(trainable, max_norm))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        return grad_norm

    def forward(self, groups: Groups) -> Measured:
        with self.torch.no_grad():
            return self._run(groups, training=False)[1]

    def save(self, name: str) -> str | None:
        return None

    def census(self) -> dict[str, Any]:
        """Parameter counts by kind: trainable, frozen, and ``changed``, the size of the tensors that differ from
        their values at creation. The two lists name any tensor that contradicts the recipe: a frozen one that moved,
        or a trainable one that did not."""
        kinds: dict[str, dict[str, int]] = {}
        changed_frozen, unchanged_trainable = [], []
        for name, parameter in self.model.named_parameters():
            entry = kinds.setdefault(self.toy.parameter_class(name), {"trainable": 0, "frozen": 0, "changed": 0})
            entry["trainable" if parameter.requires_grad else "frozen"] += parameter.numel()
            moved = not self.torch.equal(parameter.detach(), self.initial[name])
            entry["changed"] += parameter.numel() if moved else 0
            if moved and not parameter.requires_grad:
                changed_frozen.append(name)
            if not moved and parameter.requires_grad:
                unchanged_trainable.append(name)
        trainable = sum(entry["trainable"] for entry in kinds.values())
        total = trainable + sum(entry["frozen"] for entry in kinds.values())
        return {
            "backend": "local-toy",
            "parameters": total,
            "trainable_parameters": trainable,
            "trainable_fraction": trainable / total,
            "by_kind": dict(sorted(kinds.items())),
            "frozen_tensors_changed": changed_frozen,
            "trainable_tensors_unchanged": unchanged_trainable,
        }

    def close(self) -> None:
        return None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc) -> None:
        return None
