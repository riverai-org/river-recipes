"""``decide``: ask a base model or a trained adapter one typed question.

This is how a model trained by this recipe is used. The question is rendered exactly as in training, the model
generates one token with thinking disabled, and that token is the option's code. Greedy decoding picks the most
probable token, which is the option the evaluation counts as the model's answer whenever an option code leads.

An application does the same four things: ``option_codes`` once per tokenizer, ``render_question`` and
``prompt_ids`` per question, then one sampled token from River.
"""

from __future__ import annotations

from typing import Any

from decision_model_recipe.config import Connection, RecipeConfig, endpoint_arguments
from decision_model_recipe.prompt import option_codes, prompt_ids, render_question
from decision_model_recipe.schema import Question, Record


def decide(
    recipe: RecipeConfig,
    connection: Connection,
    *,
    state: str,
    question: Question,
    checkpoint: str | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """The option the model picks for ``question`` about ``state``; ``checkpoint`` is an adapter this recipe saved."""
    import river_client as river

    tokenizer = river.load_tokenizer(
        recipe.model.tokenizer or recipe.model.name, revision=recipe.model.tokenizer_revision
    )
    codes, code_ids = option_codes(tokenizer)
    record = Record(id="decide", source="decide", area="other", state=state, questions={"q": question}, expected={})
    rendered = render_question(record, "q", question, codes, seed=0)
    ids = prompt_ids(tokenizer, rendered.prompt_text)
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
    # What each code stands for: an option's name, "false" or "true", or a score question's level.
    names = question.descriptions() if question.kind == "score" else rendered.keys
    options = dict(zip(codes, names, strict=False))
    code = dict(zip(code_ids, codes, strict=False)).get(sample.tokens[0]) if sample.tokens else None
    code = code if code in options else None
    result = {
        "answer": options.get(code),  # None when the token is not one of the question's option codes
        "code": code,
        "generated": sample.text,
        "logprob": sample.logprobs[0] if sample.logprobs else None,
        "options": options,
    }
    if question.kind == "score":
        result["level"] = None if code is None else codes.index(code)  # the level's position, from 0
    return result
