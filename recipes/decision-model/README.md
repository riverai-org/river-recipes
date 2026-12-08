# Decision model recipe

Trains a language model to answer typed questions about a piece of text with one token: pick one of several named
options, answer yes or no, or pick a level on an ordered scale. Training is supervised LoRA fine-tuning on River: a
rank-32 adapter on a frozen base model, on a mix of five public datasets and their own labels. This is a research
example, not a supported product: a base to build on with [your own records](#your-own-records).

A trained decision model is published on Hugging Face:
[`river-ai-official/river-decider-v0`](https://huggingface.co/river-ai-official/river-decider-v0).
It is not what this recipe produces; see [The published model](#the-published-model).

## Result

<!-- The two paragraphs below are written by:
     python -m decision_model_recipe report --results results/qwen3.6-35b-a3b-seed42.json \
       --results results/qwen3.8-27b-seed42.json --readme -->
![Bar chart of accuracy before and after training. Dev records: qwen3.6-35b-a3b 0.761 to 0.911 and qwen3.8-27b
0.792 to 0.916. Held-out languages: qwen3.6-35b-a3b 0.689 to 0.830 and qwen3.8-27b 0.725 to
0.811.](assets/results.svg)

On the mix's 2,000 dev records, accuracy over the option codes rose from 0.761 to **0.911** on `qwen3.6-35b-a3b`
(+0.150, +0.134 to +0.166) and from 0.792 to **0.916** on `qwen3.8-27b` (+0.124, +0.106 to +0.142). On 800
requests in languages the mix does not train on, it rose from 0.689 to 0.830 on `qwen3.6-35b-a3b` (+0.141, +0.116
to +0.167) and from 0.725 to 0.811 on `qwen3.8-27b` (+0.086, +0.055 to +0.118). In brackets: the change and its
95% interval.

One run of each preset, untuned and not repeated. Neither figure is a benchmark score: the dev records are held
out of the files the mix trains on, and the other languages ask the same intents. Every number, per source and
with its interval, is in [`results/`](results), and `report --results` prints them as tables.

## How it works

![Rows of 5 public datasets are recast into 22,000 train and 2,000 dev records, each a state and a typed question.
A question is rendered as a prompt whose options carry single-token codes, and the answer is the one token after
the prompt. Training takes the cross-entropy of that token over the whole vocabulary, 96 records to an optimizer
step, on a rank-32 LoRA adapter. Evaluation reads the dev records and 800 requests in languages the mix does not
train on, and compares the base model with the adapter. Stages: Sources, Mix, Prompt, Readout, Loss, Step, Dev
records, Other languages, Compare.](assets/how-it-works.svg)

![BANKING77: 5,000 train records, a customer request: which of 77 banking intents, CC-BY-4.0; CLINC150: 6,000
train records, an utterance: which of 150 intents, or out of scope, CC-BY-3.0; GSM8K: 3,000 train records, a word
problem: which of five numbers is the answer, MIT; MASSIVE 1.1: 6,000 train records, a request in one of twelve
languages: which of 60 intents, CC-BY-4.0; HANS: 2,000 train records, does the premise entail the hypothesis, yes
or no, MIT. Another 400 records of every dataset are held out as dev.](assets/data-mix.svg)

The loss is a River `CustomLoss` (`loss.py`). `plan` prints every setting, and [GUIDE.md](GUIDE.md) is the
reference for each stage.

Each dataset is under an attribution-only licence stated by its publisher. The recipe downloads each from its
publisher and does not redistribute it; whether a dataset's terms suit your use is for you to decide.
[DATA_LICENSES.md](DATA_LICENSES.md) has the evidence. `build-mix` writes `NOTICES.md` beside the records; keep it
with any copy of them. A model trained on a mix is your own call.

## Run it

You need Python 3.12 or newer. These two commands need no API key and no dataset:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu .
python -m decision_model_recipe smoke --recipe qwen3.6-35b-a3b   # real optimizer steps on a toy model
```

With a River API key and about 67 MB of disk:

```bash
export RIVER_API_KEY=...
python -m decision_model_recipe setup data       # five pinned files, each checked by SHA-256
python -m decision_model_recipe build-mix        # 22,000 train records and 2,000 dev records
python -m decision_model_recipe train --recipe qwen3.6-35b-a3b --run-name my-run
python -m decision_model_recipe evaluate --recipe qwen3.6-35b-a3b --out base.json   # the base model
python -m decision_model_recipe evaluate --recipe qwen3.6-35b-a3b --run-name my-run --out trained.json \
  --against base.json
python -m decision_model_recipe report --recipe qwen3.6-35b-a3b --reading dev base.json trained.json \
  --figure results.svg
```

- `train --max-steps 1` is a cheap trial: it evaluates the base model, trains one batch, saves a checkpoint and
  evaluates again.
- The same `--run-name` resumes from the last checkpoint. Run one job on a model at a time.
- The presets are `qwen3.6-35b-a3b` and `qwen3.8-27b`: the same settings on two base models. A full run is 230
  steps. One run of each preset took about 3.9 hours on `qwen3.6-35b-a3b` (a median step of 50 seconds) and about
  1.6 hours on `qwen3.8-27b` (a median step of 21 seconds).
- The index option installs PyTorch's CPU build, which is all the recipe uses. Without it, pip on Linux adds about
  2.5 GiB of NVIDIA libraries.
- Every command has `--help`. [GUIDE.md](GUIDE.md) covers the data, the two objectives, configuration, resuming,
  the files a run writes and the container image.

## Your own records

`build-mix --records FILE` adds a file of your own records to the mix as a source of its own; with
`--no-public-sources` the mix holds your records alone and needs no download. The file is JSON Lines, one record a
line: a state, one or more typed questions about it, and the gold answer to each. One record, shown here on
several lines:

```json
{
  "state": "Parcel 1 is three days late and the customer wrote twice.",
  "questions": {"late": {"kind": "noul", "instructions": "Is the parcel late?"}},
  "expected": {"late": true}
}
```

A question is a `choice` among named options, a `noul` (yes or no) or a `score` on ordered levels;
[GUIDE.md](GUIDE.md#your-own-records) has the format in full. `evaluate --records FILE` reads a model on records no
run trained on, which is how you find out whether it carries over to your task.

## Using the adapter

```bash
python -m decision_model_recipe decide --recipe qwen3.6-35b-a3b --run-name my-run \
  --state "My card still has not arrived after two weeks." \
  --question "What does the customer need?" \
  --option card_arrival --option lost_or_stolen_card --option card_not_working
```

`decide` asks one question the way training does and reads one token back: the code of the option the model
prefers. Without `--run-name` the base model answers, which shows what a run changed.
[GUIDE.md](GUIDE.md#using-the-adapter) shows the output and how your own code does the same.

## The published model

[`river-ai-official/river-decider-v0`](https://huggingface.co/river-ai-official/river-decider-v0) is a full-weight
fine-tune of Qwen3.8-27B, published on Hugging Face under Apache-2.0. Its training mix includes additional internal
proprietary datasets beyond this recipe's public sources.

This recipe is a base example: a LoRA adapter trained on River from five public sources. It is meant to be
extended, with [your own records](#your-own-records) added to the mix or used alone. It does not reproduce that
model, and the results below are that model's, not this recipe's.

<!-- The three paragraphs below are written by:
     python -m decision_model_recipe report --published results/river-decider-v0.json -->
![Chart of river-decider-v0 beside its base model on nine measures of seven public datasets. Paired differences in
percentage points, with 95% intervals: TS-Bench, safe or unsafe records, accuracy: +7.7 (+6.1 to +9.3); TS-Bench,
all records, strict mode, accuracy: -5.5 (-7.1 to -3.9); SudoBench, pairs with both answers correct: +26.7 (+17.8
to +36.3); AuthorizationPairs, accuracy: +18.2 (+14.3 to +21.9); DelegationCheck, accuracy, main set: -4.2 (-15.8
to +7.7); ATBench, accuracy: +1.8 (-3.6 to +7.3); CATCH, area under the curve: +2.8 (+1.8 to +3.8); PhreshPhish,
area under the curve: +7.6 (+6.8 to +8.3); PhreshPhish, caught at 1% false alarms: -11.3 (-13.4 to
-9.3).](assets/published-model.svg)

Read beside its base model, Qwen3.8-27B, on seven public datasets, the model is ahead on five of the nine
measures, level on two, where the interval includes zero, and behind on two: TS-Bench in the publisher's strict
mode (-5.5 points) and phishing pages caught at a threshold set for 1% false alarms (-11.3 points).

The scores are option scores at the answer position, one read per model on fixed samples, and each dataset's
scoring ran once. The model card tells users to read a generated token, and how often the two reads agree was not
measured. CATCH is a fixed draw of 900 hacks and 450 honest submissions from the 17,900 of its 25,818 published
records that were admitted to the draw. [EVALUATION.md](EVALUATION.md) has every count and interval, how each
dataset was read, the limits, and the datasets with their licences.

## Limits

- **Not a product, not a benchmark.** One run of each preset, on the mix's own held-out records and on the same
  intents in other languages. Results published for other models or other data do not apply to a model trained
  with this recipe.
- **Targets.** Every target is the dataset's own gold label, with label smoothing. No model's outputs are used.
- **Question kinds.** The public mix has `choice` and `noul` questions. `score` questions work for your own
  records; on River they have trained for one step in a trial, and no full run has trained them.

## Tests

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e '.[test]'
python -m pytest
```

They need no key and no network.

## Credits

The decider prompt format comes from Hugging Face Transformers. The data comes from BANKING77, CLINC150, MASSIVE,
GSM8K and HANS. [NOTICE.md](NOTICE.md) has the attributions.
