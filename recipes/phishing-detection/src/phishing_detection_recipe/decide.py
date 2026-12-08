"""``decide``: ask a base model or a trained adapter about one page.

This is how an adapter trained by this recipe answers. The page is reduced and rendered exactly as in training, the
model generates one token with thinking disabled, and that token is the code of its answer. Greedy decoding picks
the more probable of the two answers whenever an option code leads, which is a decision at the model's own
balance point. It is not a decision at a chosen false-alarm rate: that takes the score ``evaluate`` reads, the
difference of the two answers' log-probabilities, and a threshold set on pages of your own.

The HTML is parsed as text and nothing in it is run or fetched; see ``page.py``.
"""

from __future__ import annotations

from typing import Any

from phishing_detection_recipe.config import Connection, RecipeConfig, endpoint_arguments
from phishing_detection_recipe.page import extract
from phishing_detection_recipe.prompt import CODES, code_ids, label_of, prompt_ids
from phishing_detection_recipe.schema import LABELS


def decide(
    recipe: RecipeConfig,
    connection: Connection,
    *,
    url: str,
    html: str,
    checkpoint: str | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """The model's answer for one page; ``checkpoint`` is an adapter this recipe saved."""
    import river_client as river

    tokenizer = river.load_tokenizer(
        recipe.model.tokenizer or recipe.model.name, revision=recipe.model.tokenizer_revision
    )
    ids = prompt_ids(tokenizer, extract(url, html).state())
    if len(ids) + 1 > recipe.training.max_tokens:
        raise SystemExit(
            f"the page is {len(ids) + 1} tokens long, more than training.max_tokens = {recipe.training.max_tokens}; "
            "it is not shortened to fit"
        )
    client = river.Client(api_key=connection.api_key, **endpoint_arguments(connection.base_url))
    try:
        with client.session(run="decide") as session:
            [[sample]] = session.sample(
                prompt_token_ids=ids,
                base_model=recipe.model.name,
                checkpoint=checkpoint,
                max_tokens=1,
                temperature=0.0,
                tokenizer=tokenizer,
                timeout=timeout,
            )
    finally:
        client.close()
    code = dict(zip(code_ids(tokenizer), CODES, strict=True)).get(sample.tokens[0]) if sample.tokens else None
    return {
        "answer": label_of(code),  # None when the token is not one of the two option codes
        "code": code,
        "generated": sample.text,
        "logprob": sample.logprobs[0] if sample.logprobs else None,
        "options": dict(zip(CODES, LABELS, strict=True)),
        "tokens": len(ids),
    }
