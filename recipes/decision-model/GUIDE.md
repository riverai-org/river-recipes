# Decision model recipe: guide

The reference for [README.md](README.md): what each stage does, the data, your own records, the two objectives,
configuration, running and resuming, reading a result, the files a run writes, and using an adapter.

## Installing

You need Python 3.12 or newer.

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu .
python -m decision_model_recipe smoke --recipe qwen3.6-35b-a3b   # real optimizer steps on a toy model
```

`smoke` runs the preset's LoRA shape, loss and optimizer settings on a tiny random model and generated records, then
prints which parameters trained. It exits non-zero if a frozen tensor moved or a trainable one did not.

The recipe uses PyTorch on the CPU only: River's client captures the loss function with it, and `smoke` runs a toy
model. The `--extra-index-url` above makes pip pick PyTorch's CPU build. Without it, pip on Linux installs the
default build and about 2.5 GiB of NVIDIA CUDA libraries, which are under NVIDIA's own licence and never used here.
On macOS the option changes nothing. With `uv pip`, add `--index-strategy unsafe-best-match`: without it uv also
takes `requests`, `urllib3` and `certifi` from that index, in versions from 2022.

## How it works

1. **Records.** Each training record is a state (the text to judge) and a typed question about it: `choice` (named
   options), `noul` (yes or no) or `score` (ordered levels). `build-mix` recasts rows of five public datasets into
   this shape. The mix it builds has `choice` and `noul` questions only; `score` is for
   [your own records](#your-own-records).
2. **Prompt.** A question is rendered as `State / Question / Options`, with each option labelled by a single-token
   code (`A`, `B`, ... `Z`, `AA`, ...). The order of `choice` options is permuted per question and per step from a
   seed, so the model cannot learn that a source files its answers under one letter.
3. **Readout.** The answer is the one token after the chat template's generation prompt, with thinking disabled:
   the code of the chosen option.
4. **Loss.** The cross-entropy of that token over the whole vocabulary, against a target that puts 0.9 on the gold
   option's code and spreads 0.1 over the question's options. The loss is a River `CustomLoss`: River captures the
   PyTorch function in `loss.py` and runs it on the training workers. It normalises in float32. With every step it
   reports how the options compare with each other (accuracy, and the gold option's probability among the options)
   and the option mass: how much of the model's probability is on the option codes at all. See
   [Objective](#objective) for the other loss the recipe can train.
5. **Step.** One optimizer step takes 96 records. Rows are grouped by option count, padded to a multiple of eight;
   each group is one `forward_backward` call that accumulates gradients. When all of them have returned a finite
   loss, one AdamW step follows.
6. **Evaluation.** The dev records go through the same loss graph in a forward-only pass, one row per question,
   without label smoothing. It runs before training, at the end, and every `evaluation.eval_steps` steps if you set
   that. A finished run compares the first evaluation with the last: the base model against the trained one, per
   source and overall, with a 95% interval on each change.

The model is created with `create_model(lora=LoraConfig(rank=32, train_attn=True, train_mlp=True,
train_unembed=False))`. The optimizer is AdamW with betas 0.9 and 0.999, epsilon 1e-8 and no weight decay; the
learning rate warms up over 30 steps to 5e-5, then follows a cosine down to a tenth of that; gradients are clipped at
1.0; the run is one epoch, with at most 8,192 tokens per question.

## Presets

| Preset | Base model | Notes |
| --- | --- | --- |
| `qwen3.6-35b-a3b` | `Qwen/Qwen3.6-35B-A3B-FP8` | |
| `qwen3.8-27b` | `Qwen/Qwen3.8-27B-FP8` | The same settings, applied unchanged |

Both presets train under the `vocabulary` [objective](#objective), and each pins its tokenizer to a Hugging Face
commit.
`python -m decision_model_recipe plan --recipe <preset>` prints the resolved settings without contacting River.

## Data

`setup data` downloads five files from their publishers and checks each against the size and SHA-256 pinned in
`src/decision_model_recipe/sources.lock.json`. A file that fails is deleted and named. `--source DIR` copies from a
directory with the same layout instead, for machines without network access.

| Source | Licence | State | Question | Train records |
| --- | --- | --- | --- | --- |
| BANKING77 | CC BY 4.0 | a customer request | which of 77 banking intents | 5,000 |
| CLINC150 | CC BY 3.0 | an utterance | which of 150 intents, or out of scope | 6,000 |
| MASSIVE 1.1 | CC BY 4.0 | a voice-assistant utterance in one of twelve languages | which of 60 intents | 6,000 |
| GSM8K | MIT | an arithmetic word problem | which of five numbers is the answer | 3,000 |
| HANS | MIT | a premise and a hypothesis | does the premise entail the hypothesis, yes or no | 2,000 |

Another 400 records of every source are held out as dev.

GSM8K ships a worked solution, not options. Each problem's four wrong options are the answers of four other
training problems, drawn so that a number is offered as often as it is an answer; picking the smallest option then
scores 20% on the train records and 22% on the dev records, where chance is 20%.

Only training rows are emitted. [DATA_LICENSES.md](DATA_LICENSES.md) gives the licence evidence for every file,
says [what you must do](DATA_LICENSES.md#what-you-must-do) if you share the records, and lists what was left out
and why. `build-mix` writes `NOTICES.md` beside the records; keep it with any copy of them. A model trained on a
mix is your own call.

`build-mix` is deterministic: the same package, seed and scale write the same records in the same order.
`manifest.json` records the SHA-256 of both record files, and `train` refuses a mix that does not match it. At the
default seed and scale the digests are:

```text
train.jsonl.gz  23cbb3fe4ebe3b8f15586be39d94bc05887405daca5e78a04cddc6fcb7e5564b  22000 records
dev.jsonl.gz    20ab153f2f11797387b4fd941ac840d750f9fc187218337d3389cd8d4d652e47   2000 records
```

The digest is of the uncompressed lines, because compressed bytes vary between zlib builds.

The dev records are 400 per source, held out of the same training files. They show whether a run is learning; they
are not a benchmark: the label sets and the kinds of text are the ones the model trains on. No two dev records are
the same item, and no training record is the same item as a dev record. A MASSIVE utterance exists in every
language, so every other form of a dev item is left out of training as well.

`build-mix` also writes `massive-held-out-languages.jsonl` beside the mix: 800 MASSIVE requests in the 40 locales
of the archive that the mix does not train on, none of them an utterance the mix holds in any language. No run
reads it; [`evaluate --records`](#running) does. The intents are the ones the mix trains on, so it is a test of new
languages and new requests, not of a new task. One of the 40 is `zh-TW`, close to the `zh-CN` the mix trains on.

## Your own records

`build-mix --records FILE` adds a file of your own records to the mix as a source of its own; repeat it for more
files. With `--no-public-sources` the mix holds your records alone and needs no download.

```bash
python -m decision_model_recipe build-mix --records tickets.jsonl --no-public-sources
```

A file is JSON Lines, one record per line: the state, one or more typed questions about it, and the gold answer to
each. One record, shown here on several lines:

```json
{
  "state": "Parcel 1 is three days late and the customer wrote twice.",
  "questions": {
    "team": {
      "kind": "choice",
      "instructions": "Which team takes it?",
      "criteria": {"logistics": null, "support": "replies to customers", "billing": null}
    },
    "late": {"kind": "noul", "instructions": "Is the parcel late?"},
    "urgency": {
      "kind": "score",
      "instructions": "How urgent is it?",
      "criteria": ["can wait", "this week", "today"]
    }
  },
  "expected": {"team": "logistics", "late": true, "urgency": 1}
}
```

- `choice`: `criteria` maps each option's name to a description or `null`; the gold answer is an option's name.
- `noul`: yes or no; the gold answer is `true` or `false`.
- `score`: `criteria` lists the levels from lowest to highest; the gold answer is a level's position, from 0.

The source is named after the file, up to its first dot. A tenth of its records, rounded down and at most
`--dev-per-source`, are held out as dev, and the rest train: your records are never capped. A file of fewer than
ten records has no dev records, and a comparison needs at least six evaluation calls of 16 questions to carry an
interval. Records with the same state as a dev record are left out of training. Every line is checked, and a
malformed question, or one whose gold answer is not one of its options, is an error that names the line. The
terms of your records are yours to check; the manifest records the file's SHA-256 and says the recipe has not
reviewed them.

A step takes `training.batch_size` records (96 by default), so a small file needs a smaller batch:
`--set training.batch_size=16`. `build-mix --out DIR` writes the mix somewhere else than `data/mix`; train on it
with `--set 'data.mix="DIR"'`.

## Objective

There are two ways to read a decision from the model, and `objective.normalise_over` chooses the loss that fits the
one you use.

| `normalise_over` | The loss | Fits a model you read by |
| --- | --- | --- |
| `vocabulary` (default) | Cross-entropy of the answer code over the whole vocabulary | Generating one token, as `decide` does |
| `options` | Cross-entropy over the question's option codes only | Comparing the logits of the option codes and ignoring every other token |

The two losses differ by exactly `-log(option mass)`. The `options` loss trains the choice among the options and
puts no pressure on anything else, so the probability the model gives to tokens that are not options is free to
drift. The `vocabulary` loss also trains the model to answer with an option code at all.

The presets ship `vocabulary`. What is known about the difference is one full run of `qwen3.8-27b` under each,
and no more than that.

<!-- The lines below are written by:
     python -m decision_model_recipe report --results results/qwen3.8-27b-seed42-objectives.json --objectives -->
Measured once: one full run of `qwen3.8-27b` under each objective, read on the same records. In brackets, the 95%
interval on the difference.
- Accuracy over the option codes: 0.916 under `vocabulary` and 0.918 under `options` (-0.006 to +0.010) on the dev
  records; 0.811 under `vocabulary` and 0.805 under `options` (-0.022 to +0.010) on the held-out languages.
- Top-token floor: 0.916 under `vocabulary` and 0.918 under `options` (-0.006 to +0.010) on the dev records; 0.811
  under `vocabulary` and 0.805 under `options` (-0.022 to +0.010) on the held-out languages.
- Loss over the option codes: 0.360 under `vocabulary` and 0.358 under `options` (-0.015 to +0.011) on the dev
  records; 0.824 under `vocabulary` and 0.801 under `options` (-0.043 to -0.003) on the held-out languages.
- Option mass on the dev records: 0.997 under `vocabulary` and 0.869 under `options`, which leaves about 13% of
  the probability off the option codes.

Accuracy and the top-token floor did not differ beyond their intervals on either file. The loss over the option
codes was lower under `options` on the held-out languages and no different on the dev records. The floor is a
conservative lower bound on the one-token read, and it is looser the more probability lies off the option codes.
These runs did not read a generated token. A sampled read under `options` would sometimes emit a token that is no
answer, and the probability reported for the answer is lower.

Every run is evaluated the same way whichever loss trained it, and the evaluation reports both reads: `accuracy`
is the read over the option codes, and `top_token_floor` is a lower bound on the one-token read.

```bash
python -m decision_model_recipe train --recipe qwen3.6-35b-a3b --set 'objective.normalise_over="options"'
```

## Configuration

Settings come from the preset; `--set SECTION.KEY=VALUE` overrides one, and `--recipe` also takes the path of your
own TOML file. Unknown keys and wrongly typed values are errors. A value is written as in TOML, so a string keeps
its quotes: `--set training.batch_size=16`, `--set 'data.mix="my-mix"'`. The defaults are in
`src/decision_model_recipe/config.py`.

| Variable | Use |
| --- | --- |
| `RIVER_API_KEY` | Required by `train`, `evaluate` and `decide` |
| `RIVER_BASE_URL` | Optional. Must be `https`, except for `localhost` |
| `DECISION_MODEL_DATA_DIR` | Where source files and mixes live. Default `./data` |
| `DECISION_MODEL_OUTPUT_DIR` | Where runs are written. Default `./runs` |

## Running

```bash
python -m decision_model_recipe train --recipe qwen3.6-35b-a3b --run-name my-run
```

Running the same command with the same `--run-name` resumes from the last checkpoint, which is saved every
`training.save_steps` steps (50 by default) and at the end. Steps after that checkpoint run again from the same
seeds. A resumed run must train the same thing: the recipe, the mix, the number of steps and the tokenizer. A change
to any of them is an error that names what changed. When it saves and when it evaluates (`training.save_steps` and
`evaluation.eval_steps`) may change. A dropped connection is retried from the last checkpoint, up to six times in
a row.

A full run is 230 optimizer steps over about 11.8 million tokens, and each evaluation reads about 890,000 more. The
last step fills its 96 records by wrapping round to the start of the order, so 80 of the 22,000 records are trained
twice. The longest question is 908 tokens with the pinned tokenizers, so nothing is skipped at the default
`max_tokens`. A step uploads about 65 MB: every row carries its option columns at every token, and the three intent
sources have 60 to 151 options.

One run of each preset took about 3.9 hours on `qwen3.6-35b-a3b` (a median step of 50 seconds) and about 1.6 hours
on `qwen3.8-27b` (a median step of 21 seconds). Each included three evaluations of about 3.6 minutes, one more
than the default: they were run with `evaluation.eval_steps=125`, which does not change training. Times depend on
how busy the service is.

Run one job on a model at a time. Start an evaluation after a training run on the same model has finished, not
beside it, and run evaluations one after the other.

`evaluate` reads the base model, or the last checkpoint of a run, on the mix's held-out records without training
anything, and compares the result with an earlier evaluation of the same questions. `--against` also takes an
evaluation a run wrote, such as `runs/my-run/eval/step-000000/summary.json`. Two evaluations compare only if they
read the same records with the same settings; a mismatch is an error before anything is sent to River.

```bash
python -m decision_model_recipe evaluate --recipe qwen3.6-35b-a3b --out base.json
python -m decision_model_recipe evaluate --recipe qwen3.6-35b-a3b --run-name my-run --out trained.json --against base.json
```

`evaluate --records FILE` reads a file of [your own records](#your-own-records) instead of the mix's dev records
and needs no mix; `evaluation.dev_limit` does not apply to it. Records that no run trained on are how you find out
whether a model you trained carries over to your task: the dev records of a mix share its label sets and cannot
show that. The file `build-mix` writes for the purpose asks the mix's MASSIVE intents in other languages:

```bash
python -m decision_model_recipe evaluate --recipe qwen3.6-35b-a3b \
  --records data/mix/massive-held-out-languages.jsonl --out held-out-base.json
python -m decision_model_recipe evaluate --recipe qwen3.6-35b-a3b --run-name my-run \
  --records data/mix/massive-held-out-languages.jsonl --out held-out.json --against held-out-base.json
```

The container image holds the code and its dependencies. Mount a volume at `/workspace` for data and runs, and pass
the key at run time:

```bash
docker build -t decision-model-recipe .
docker run --rm -e RIVER_API_KEY -v "$PWD/work:/workspace" decision-model-recipe \
  python -m decision_model_recipe setup data
```

## Reading a result

The figures in [README.md](README.md#result) are one run of each preset, read before and after training on records
no step trained on, with the presets' own settings. Accuracy is over the option codes.

- The dev records come from the training files and share their label sets, so the dev figure is fit to the mix. The
  held-out-languages figure is the mix's MASSIVE intents asked in 40 other locales, on requests the mix never holds:
  new languages, not a new task. Nothing here measures a label set the model was not trained on;
  [`evaluate --records`](#running) on your own records does that for your task.
- HANS is generated from templates: the pinned training file has 60 of them, in 30 subcases of three heuristics,
  and its dev records come from the same file. That is why it comes close to 1.0 after training. GSM8K's wrong
  options are
  the answers of other problems, so picking the right one in a single token is estimation and elimination, not
  worked arithmetic.
- Each number is one run. No run was repeated, so the spread between runs is not known.
- After training, the top-token floor equals the accuracy on every source and on both files, for both presets, so
  reading one generated token gets at least that share of the questions right. `report --results` prints the
  floor, the option mass and the loss beside the accuracy.
- **Evaluation.** The dev records come from the same training files and share their label sets: a sign that a run
  is learning, not a benchmark and not a test of new tasks. The held-out-languages file tests new languages on the
  same intents. Neither tests a label set the model was not trained on.

## Outputs

A run directory under `DECISION_MODEL_OUTPUT_DIR` holds:

- `plan.json`: what the run trains, which a resumed run must match, and the package and client versions it ran on.
- `steps.jsonl`: one line per optimizer step, with the loss, accuracy, learning rate, gradient norm and option mass.
- `eval/step-000000/summary.json`, and one per later evaluation: accuracy, the top-token floor, skill (accuracy
  rescaled so that chance is 0), negative log-likelihood, the gold option's mean probability and the option mass on
  the dev records, overall and per source, with the sums of every call.
- `state.json`: the next step and the last checkpoint.
- `census.json`: the adapter River was asked to train.
- `training-complete.json`: written when the run finishes: the steps taken, the questions trained on and skipped,
  every evaluation, and `comparison`, the base model against the trained one.

`comparison` gives each metric before and after, per source and overall, with a 95% interval on the change. Both
evaluations make the same calls of 16 questions, so the interval comes from how much the change varies from call
to call within a source. An interval that contains zero means the run did not show a change in that metric. On 400
questions an accuracy change smaller than about five points will not show; the negative log-likelihood is the more
sensitive measure.

A step in which no question can be trained stops the run with an error. A loss that is not finite stops the run
before the optimizer step, and the last checkpoint stands.

River returns a custom loss's metrics summed over a call, so the evaluation has no per-question predictions and no
calibration curve. Accuracy counts a question as correct when the gold option leads every other option by more than
0.0001 nats; a tie counts as wrong.

`top_token_floor` counts a question when the gold code is certain to be the most likely token of the whole
vocabulary: it leads the options, and its probability is larger than all the probability that lies off the options.
A River loss graph cannot take a maximum over the vocabulary, so this is a conservative lower bound on the share
of questions a greedy one-token read gets right. It comes close to `accuracy` as the option mass approaches one.
`accuracy` is not an upper bound on that read: a gold option that leads by less than 0.0001 nats counts as wrong
and can still be the most likely token. The gold code has to exceed the leftover probability by 0.0001, so a tie
does not count.

## Using the adapter

`decide` asks a model one question the way training does and reads one token back:

```bash
python -m decision_model_recipe decide --recipe qwen3.6-35b-a3b --run-name my-run \
  --state "My card still has not arrived after two weeks." \
  --question "What does the customer need?" \
  --option card_arrival --option lost_or_stolen_card --option card_not_working
```

```json
{
  "answer": "card_arrival",
  "code": "B",
  "generated": "B",
  "logprob": -0.0003,
  "options": {"A": "card_not_working", "B": "card_arrival", "C": "lost_or_stolen_card"}
}
```

With three options given in this order the codes always fall as shown. The `logprob` is an illustration; yours
depends on the adapter.

`--run-name` uses the run's last checkpoint, the path in its `state.json`; `--checkpoint` takes any River checkpoint
path. With neither, the base model answers, which shows what a run changed. Leave out `--option` for a yes/no
question, or give `--level` values, lowest first, for a score question. `answer` is what the generated code stands
for in `options`: an option's name, `"false"` or `"true"`, or a level's text, with the level's position from 0 in
`level`. It is `null` when the token the model generated is not one of the question's codes.

Your own code does what `decide.py` does: `option_codes` once per tokenizer, `render_question` and `prompt_ids` per
question, then one greedy token from River's `sample` with the checkpoint. The prompt must be rendered the same
way as in training, with thinking disabled.
