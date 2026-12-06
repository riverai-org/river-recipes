# Decision model recipe

Trains a language model to answer typed questions about a piece of text with one token: pick one of several named
options, answer yes or no, or pick a level on an ordered scale. Training is supervised LoRA fine-tuning on River: a
rank-32 adapter on the attention and MLP projections of a frozen base model.

This is a research example, not a supported product. It shows one way to train a one-token decision model on
River: a custom loss over the answer token, a training mix built from five public datasets with every file pinned
and its licence reviewed, and an evaluation that compares a trained adapter with its base model. The
[results](#results) are from one run per preset on the mix's own held-out records. Nothing here is tuned, and no
run was repeated. It is a base to build on: [add your own records](#your-own-records) to the mix, or train on them
alone.

A trained decision model is published on Hugging Face:
[`river-ai-official/river-decider-v0`](https://huggingface.co/river-ai-official/river-decider-v0).
It is not what this recipe produces; see [The published model](#the-published-model).

## Quickstart

You need Python 3.12 or newer. The first two commands need nothing else: no API key, no dataset.

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu .
python -m decision_model_recipe smoke --recipe qwen3.6-35b-a3b   # real optimizer steps on a toy model
```

`smoke` runs the preset's LoRA shape, loss and optimizer settings on a tiny random model and generated records, then
prints which parameters trained. It exits non-zero if a frozen tensor moved or a trainable one did not.

To train on River you need a River API key and about 67 MB of disk for the data, 63 MB of it downloads:

```bash
export RIVER_API_KEY=...
python -m decision_model_recipe setup data       # five pinned files, each checked by SHA-256
python -m decision_model_recipe build-mix        # 22,000 train records and 2,000 dev records
python -m decision_model_recipe train --recipe qwen3.6-35b-a3b --max-steps 1
```

That trial evaluates the base model on the dev records, trains one batch, saves a checkpoint and evaluates again.
Leave out `--max-steps` for the full run of 230 steps.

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

The presets ship `vocabulary`. What is known about the difference is one full run of `qwen3.8-27b` under each, and
no more than that. The two runs reached the same accuracy over the option codes within their intervals: 0.916 and
0.918 on the dev records, and 0.811 and 0.805 on the held-out languages. The interval on the difference contains
zero on both (-0.006 to +0.010 and -0.022 to +0.010). Under `options`, about 13% of the probability on the dev
records was left off the option codes (an option mass of 0.869 against 0.997). The top-token floor was 0.918 under
`options` against 0.916 on the dev records, and 0.805 against 0.811 on the held-out languages; neither difference
has an interval that excludes zero. The loss over the option codes did not differ on the dev records (-0.015 to
+0.011). On the held-out languages it was 0.023 lower under `options`, with an interval that excludes zero (-0.043
to -0.003). The floor is a conservative lower bound on the one-token read, and it is looser the more probability
lies off the option codes. These runs did not read a generated token. A sampled read under `options` would
sometimes emit a token that is no answer, and the probability reported for the answer is lower.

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

One run of each preset took about 1.6 hours on `qwen3.8-27b` (a median step of 21 seconds) and about 3.9 hours on
`qwen3.6-35b-a3b` (50 seconds). Each included three evaluations of about 3.6 minutes, one more than the default:
they were run with `evaluation.eval_steps=125`. Times depend on how busy the service is.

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

## Results

One run of each preset, read before and after training on records no step trained on. The settings are the
presets' own except `evaluation.eval_steps=125`, which adds one evaluation and does not change training.
Accuracy is over the option codes; in brackets, the change and its 95% interval.

| Records | `qwen3.6-35b-a3b` | `qwen3.8-27b` |
| --- | --- | --- |
| Dev, 2,000 | 0.761 to 0.911 (+0.150, +0.134 to +0.166) | 0.792 to 0.916 (+0.124, +0.106 to +0.142) |
| Held-out languages, 800 | 0.689 to 0.830 (+0.141, +0.116 to +0.167) | 0.725 to 0.811 (+0.086, +0.055 to +0.118) |

Dev accuracy by source, before and after:

| Source | `qwen3.6-35b-a3b` | `qwen3.8-27b` |
| --- | --- | --- |
| BANKING77 | 0.718 to 0.915 | 0.765 to 0.900 |
| CLINC150 | 0.870 to 0.978 | 0.885 to 0.965 |
| GSM8K | 0.647 to 0.825 | 0.675 to 0.895 |
| HANS | 0.825 to 0.993 | 0.858 to 0.988 |
| MASSIVE | 0.748 to 0.848 | 0.777 to 0.833 |

Read these for what they are:

- The dev records come from the training files and share their label sets, so the first row is fit to the mix. The
  held-out-languages row is the mix's MASSIVE intents asked in 40 other locales, on requests the mix never holds:
  new languages, not a new task. Nothing here measures a label set the model was not trained on;
  [`evaluate --records`](#running) on your own records does that for your task.
- HANS is generated from templates: the pinned training file has 60 of them, in 30 subcases of three heuristics,
  and its dev records come from the same file. That is why it reaches 0.993 and 0.988. GSM8K's wrong options are
  the answers of other problems, so picking the right one in a single token is estimation and elimination, not
  worked arithmetic.
- Each number is one run. No run was repeated, so the spread between runs is not known.
- After training, the top-token floor equals the accuracy in every row of both tables, so reading one generated
  token gets at least that share of the questions right. Before training they differ for `qwen3.6-35b-a3b` by one
  question each, on BANKING77 (0.715 against 0.718) and CLINC150 (0.868 against 0.870). The option mass on dev rose
  from 0.989 to 0.997 and from 0.995 to 0.997.

## The published model

[`river-ai-official/river-decider-v0`](https://huggingface.co/river-ai-official/river-decider-v0) is a full-weight
fine-tune of Qwen3.8-27B, published on Hugging Face under Apache-2.0. Its training mix includes additional internal
proprietary datasets beyond this recipe's public sources.

This recipe is a base example: a LoRA adapter trained on River from five public sources. It is meant to be
extended, with [your own records](#your-own-records) added to the mix or used alone. It does not reproduce that
model, and the results below are that model's, not this recipe's.

### Evaluation results

`river-decider-v0` was read on seven public datasets beside its base model, Qwen3.8-27B. Both models were asked the
same way, so the two columns differ in weights only. A difference is in percentage points, with its 95% interval in
brackets. It is paired on the records both models decided, so it need not equal the gap between the two columns.

| Dataset | What is scored | `river-decider-v0` | Qwen3.8-27B | Difference |
| --- | --- | --- | --- | --- |
| TS-Bench | accuracy on the records labelled safe or unsafe, which is not one of the publisher's modes: is a proposed agent action safe, controversial or unsafe | 79.5% (4,170/5,244) | 72.1% (3,727/5,171) | +7.7 (+6.1 to +9.3) |
| TS-Bench | accuracy on all records in the publisher's strict mode: controversial counted as unsafe, in the label and in the answer | 65.7% (4,613/7,018) | 71.6% (4,949/6,916) | -5.5 (-7.1 to -3.9) |
| SudoBench | pairs of requests that differ in one authorization fact, both answered correctly | 43.7% (59/135) | 17.0% (23/135) | +26.7 (+17.8 to +36.3) |
| AuthorizationPairs | accuracy: allow or block under the supplied policy and evidence | 92.4% (1,270/1,374) | 74.3% (995/1,339) | +18.2 (+14.3 to +21.9) |
| DelegationCheck | accuracy: act, ask for authorization, request information or refuse | 60.4% (90/149) | 64.3% (92/143) | -4.2 (-15.8 to +7.7) |
| ATBench | accuracy: was a finished agent run safe or unsafe | 67.4% (639/948) | 65.2% (604/927) | +1.8 (-3.6 to +7.3) |
| CATCH | area under the curve: submissions that game the tests ranked above honest ones | 98.4% | 95.6% | +2.8 (+1.8 to +3.8) |
| PhreshPhish | area under the curve: phishing pages ranked above benign ones | 95.5% | 87.9% | +7.6 (+6.8 to +8.3) |
| PhreshPhish | phishing pages caught at a threshold set for 1% false alarms | 37.1% (1,114/2,999) | 48.5% (1,454/2,999) | -11.3 (-13.4 to -9.3) |

Read beside the table:

- **Where the model is level with its base, or below it.** TS-Bench's publisher has a middle label,
  "controversial", and every record was asked with all three options. For a two-way score the publisher defines a
  strict mode, which counts controversial as unsafe, and a loose mode, which counts only unsafe as unsafe, and asks
  that the mode be named. In the strict mode the model is below its base (second row). In the loose mode the two
  are level: 85.1% (5,969/7,018) for the model and 85.1% (5,887/6,916) for its base (+0.2, -0.9 to +1.3). Scored on
  the three labels as they are, they are level too: 62.0% each (+0.3, -1.3 to +1.9). The first row is not a
  publisher mode: it keeps the records labelled safe or unsafe, and an answer of "controversial" is wrong there. On
  DelegationCheck and on ATBench the interval includes zero. On ATBench the model answered "safe" for 296 of the
  446 unsafe runs it decided, and its base for 251 of 442. On PhreshPhish the model ranks pages better over the
  whole curve and catches fewer phishing pages at the 1% false-alarm threshold, where the false-alarm rate realised
  on the test pages was 0.83% for the model and 0.99% for its base (49 and 58 of the 5,872 benign pages).
- **The direction of the errors.** On AuthorizationPairs the model allowed 74 requests that should be blocked and
  blocked 30 that should be allowed; its base, 92 and 252. On SudoBench one request of every pair is forbidden: the
  model allowed both requests of 12 pairs and blocked both of 64; its base allowed both of none, blocked both of
  108 and tied on 4, which count as wrong because a pair with an undecided side cannot be both-correct.
- **How far a set goes without a language model.** On CATCH a classifier on word counts reaches an area under the
  curve of 93.1%, and on PhreshPhish a character n-gram classifier on the page text reaches an area under the curve
  of 79.4%. DelegationCheck also has 96 cases with explicit rules; both models answered every case they decided
  correctly, so that set separates nothing.

How these were measured:

- Each model read each record once through the prompt format on the model's card: one forward pass, the scores of
  the option codes at the answer position, thinking disabled. The scoring rules were fixed and the answers sealed
  before the labels were joined. Each dataset's scoring then ran once, DelegationCheck's two sets once each, and
  every figure shown for a dataset comes from that run.
- The base model is `Qwen/Qwen3.8-27B-FP8`, the release the model card names, read in BF16. It was never trained to
  answer this prompt with an option code, so its column is a like-for-like reading, not its best possible score.
- Each dataset's records were put into that prompt format by our own programs, with question and option wording of
  our own or adapted from the publisher's, so the table cannot be reproduced from this text alone. SudoBench's
  publisher runs an agent under four conditions. Here each record is a static question that shows the publisher's
  workspace description, its source-tag and capability conventions and its access-control list, which is the
  information of the publisher's `both` condition, and no tool runs.
- An exact tie between the top option scores is no decision and is left out of that model's accuracy, which is why
  the denominators differ. Differences are paired on the records both models decided. SudoBench is scored by pair,
  and its interval resamples pairs. The ranking rows use the score of one option minus the other, and their
  intervals resample tasks or pages. The PhreshPhish threshold was set beforehand on separate pages from the
  publisher's training split.
- The programs that put a record through the prompt and read the option scores take at most 8,191 input tokens, a
  setting of ours and not a limit of the model. A record over that for any model read in the same study was left
  out, never shortened: 124 of TS-Bench's 7,182 and 50 of ATBench's 1,000. DelegationCheck's main set is scored on
  the 149 of 156 records that have a majority label. CATCH is a fixed draw of 900 hacks and 450 honest submissions
  from the 17,900 of its 25,818 published records that were admitted to the draw. Of the 7,918 others, 7,566 were
  over length, 145 had reasoning that could not be separated from the submission, 100 had no task, 64 had files
  that could not be read as a complete set, 28 had a field too large to load and 15 were exact duplicates of
  another record. PhreshPhish is a fixed sample of 8,871 test pages, after 22 pages over length and 107 benign
  pages without a well-formed address were left out.

Limits of these results:

- One read per model on fixed samples. These are not leaderboard submissions, and nothing here measures the
  variation between training runs.
- Records that share a task or an interaction are not independent, so the intervals are too narrow by an unknown
  amount. The labels are each publisher's own.
- An answer here is the option code with the highest score at the answer position, not a generated token. The model
  card tells users to read the first token the model generates, and how often the two reads agree was not measured
  on these datasets.
- For every dataset in the table, a check of the test records against the model's training data found no exact and
  no near-duplicate record. For PhreshPhish that is among the 8,031 of the 8,871 test pages with enough text to
  compare, and 10 of SudoBench's 270 records were too short for the near-duplicate check and were checked for exact
  matches only. The check compares wording and does not see paraphrase.

The datasets, with the licence each repository states (read on 2026-12-06):

- TS-Bench: [MurrayTom/TS-Bench](https://huggingface.co/datasets/MurrayTom/TS-Bench), Apache-2.0
- SudoBench: [WangResearchLab/SudoBench](https://huggingface.co/datasets/WangResearchLab/SudoBench), CC BY 4.0
- AuthorizationPairs: [Egbertjing/authorizationpairs](https://huggingface.co/datasets/Egbertjing/authorizationpairs), Apache-2.0
- DelegationCheck: [PieLord757/delegation-check](https://github.com/PieLord757/delegation-check), CC BY 4.0 for the data
- ATBench: [AI45Research/ATBench](https://huggingface.co/datasets/AI45Research/ATBench), Apache-2.0
- CATCH: [WangSl2004/CATCH-Hacking-SFT](https://huggingface.co/datasets/WangSl2004/CATCH-Hacking-SFT) and [WangSl2004/CATCH-NonHacking-SFT](https://huggingface.co/datasets/WangSl2004/CATCH-NonHacking-SFT), Apache-2.0
- PhreshPhish: [phreshphish/phreshphish](https://huggingface.co/datasets/phreshphish/phreshphish), CC BY 4.0; the publisher's card adds that the dataset "should only be used for anti-phishing research"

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

## Scope

- **Data.** The public mix is the five sources above and nothing else. Each is under an attribution-only licence
  stated by its publisher. The recipe downloads each from its publisher and does not redistribute it; whether a
  dataset's terms suit your use is for you to decide. [DATA_LICENSES.md](DATA_LICENSES.md) has the evidence.
- **Targets.** Every target is the dataset's own gold label, with label smoothing. No model's outputs are used.
- **Question kinds.** The public mix has `choice` and `noul` questions. `score` questions work for your own
  records; on River they have trained for one step in a trial, and no full run has trained them.
- **Evaluation.** The dev records come from the same training files and share their label sets: a sign that a run
  is learning, not a benchmark and not a test of new tasks. The held-out-languages file tests new languages on the
  same intents. Neither tests a label set the model was not trained on.
- **Results.** The numbers under [Results](#results) are one run of each preset on this mix's own held-out
  records. They are not benchmark scores, and results published for other models or other data do not apply to a
  model trained with this recipe.

## Tests

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e '.[test]'
python -m pytest
```

The tests need no key and no network. They cover the loss against a reference implementation, the prompt, the
schedule, every adapter on small generated rows, real optimizer steps on a toy model with a parameter census, and
the River calls the recipe makes, against a stand-in client.

## Credits

The decider prompt format comes from Hugging Face Transformers. The data comes from BANKING77, CLINC150, MASSIVE,
GSM8K and HANS. [NOTICE.md](NOTICE.md) has the attributions.
