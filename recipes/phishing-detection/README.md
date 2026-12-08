# Phishing detection recipe

Trains a language model to answer one question about a web page with one token: is this a phishing page? Training
is supervised LoRA fine-tuning on River: a rank-32 adapter on a frozen Qwen3.8-27B, on pages of the public
PhreshPhish dataset and the dataset's own labels. This is a research example, not a supported product and not a
phishing filter.

**The data.** PhreshPhish's publisher releases it under CC BY 4.0; its card adds that the dataset "should only be
used for anti-phishing research". The recipe downloads the files from the publisher and redistributes nothing;
whether the dataset's terms suit your use is for you to decide. [DATA_LICENSES.md](DATA_LICENSES.md) has the
licence evidence, and [your own pages](#your-own-pages) need no download.

## Result

<!-- The three paragraphs below are written by:
     python -m phishing_detection_recipe report --results results/qwen3.8-27b-seed42.json --readme -->
![Bar chart of the phishing pages caught at the 1%, 2% and 5% false-alarm targets: adapter 96.5%, 97.8%, 98.6%;
base model, untrained 62.2%, 70.2%, 78.9%; page length alone, no model 13.1%, 19.2%, 24.9%.](assets/results.svg)

On 5,877 benign and 3,000 phishing test pages, at the 1% false-alarm target the adapter catches **96.5%** of the
phishing pages with 1.0% false alarms realised. The same model untrained catches 62.2% (1.0%), and page length
alone, with no model, 13.1% (0.7%). Areas under the curve: 0.9961, 0.9562 and 0.8094.

Without the 538 test pages that repeat a training page, the adapter catches 96.0% at that target, the untrained
model 62.3% and page length alone 5.8%. Where 0.1% of pages are phishing, 9.1% of the pages the adapter flags at
that target are phishing.

One run, one seed, on a sample of 9,000 of the 118,738 pages the publisher's benchmarks are made of: this is not
the publisher's benchmark protocol, and it says nothing about how much runs differ. Page length alone tells the
classes apart in this dataset, which is why the baselines without a model are in the chart: read a model's number
as its margin over them. [PROTOCOL.md](PROTOCOL.md) fixes how the result is measured and was written before the
run. Every number, with its interval, is in [`results/qwen3.8-27b-seed42.json`](results/qwen3.8-27b-seed42.json),
and `report --results` prints them as tables.

## How it works

![Diagram of the recipe. A page, a URL and its saved HTML, is reduced to its address, its title, four counts and
the first 12,000 characters of its text. The fields become a prompt with two options, A benign and B phishing, and
the answer is the one token after the prompt. Training takes the cross-entropy of that token, 16 pages to a step,
on a rank-32 LoRA adapter. Evaluation reads one score per page, sets thresholds on other benign pages for 1%, 2%
and 5% false alarms, and reads the test pages once.](assets/how-it-works.svg)

`page.py` reads the HTML as text: nothing is rendered, run, fetched or visited. It carries its own copy of
Python's HTML parser, so a page gives the same record on every Python version. The loss is a River `CustomLoss`
(`loss.py`). River returns a loss graph's metrics summed over a call, so the score graph gives every page of a
call a metric slot of its own. `plan` prints every setting.

## Run it

You need Python 3.12 or newer. These two commands need no API key and no dataset:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu .
python -m phishing_detection_recipe smoke --recipe qwen3.8-27b    # real optimizer steps on a toy model
```

With a River API key and about 13 GB of disk:

```bash
export RIVER_API_KEY=...
python -m phishing_detection_recipe setup data                           # 31 pinned files, checked by SHA-256
python -m phishing_detection_recipe build-records --recipe qwen3.8-27b   # train, dev, threshold and test records
python -m phishing_detection_recipe probe --recipe qwen3.8-27b           # one call of each kind; trains nothing
python -m phishing_detection_recipe train --recipe qwen3.8-27b --run-name my-run
python -m phishing_detection_recipe evaluate --recipe qwen3.8-27b        # the base model
python -m phishing_detection_recipe evaluate --recipe qwen3.8-27b --run-name my-run --against runs/base/evaluation
python -m phishing_detection_recipe report --run-name my-run --figure results.svg
```

- `train --max-steps 1` is a cheap trial: one batch, a checkpoint and two reads of the dev pages.
- The same `--run-name` resumes from the last checkpoint. Run one job on a model at a time.
- The run above trained for 3.1 hours (595 steps), and each evaluation took about 1.1 hours.
- After `build-records` you can delete `data/raw`.
- The index option installs PyTorch's CPU build, which is all the recipe uses. Without it, pip on Linux adds about
  2.5 GiB of NVIDIA libraries.
- Every command has `--help`. The `Dockerfile`'s header says how to run the recipe in a container.

## The pages are hostile

The downloaded files and the records hold the text and addresses of real web pages, live phishing pages among
them. Do not open one in a browser, and do not visit a URL from them or turn one into a link. Keep them on your
own disk, with the `NOTICES.md` that `build-records` writes beside the records. Security software may flag the
files. [DATA_LICENSES.md](DATA_LICENSES.md#handling-the-pages) says more.

## Your own pages

`build-records --pages FILE` builds the four sets from your own pages and downloads nothing. The file is JSON
Lines, one page a line:

```json
{"url": "https://shop.example.com/news/412", "html": "<html>...</html>", "label": "benign", "split": "train"}
```

`label` is `"benign"` or `"phish"`. Pages with `"split": "test"` go to the test set and the others to train, dev
and threshold; put pages collected later, or from other sites, in the test split. `--set data.train_benign=400`
and its siblings say how many pages each set takes.

## Using the adapter

```bash
python -m phishing_detection_recipe decide --recipe qwen3.8-27b --run-name my-run \
  --url "https://shop.example.com/news/412" --html-file page.html
```

`decide` reads one token back: the answer the model prefers. A decision at a chosen false-alarm rate takes the
page's score and a threshold set on benign pages of your own, as `evaluate` does. A threshold from PhreshPhish
pages does not carry over to other traffic.

## Limits

- **Not a product.** Nothing here was tested against live phishing, evasion or pages built to fool it. The reader
  is static: it sees no images, scripts or redirects.
- **One run, one seed, a sample.** See [Result](#result). The intervals in the results file resample test pages
  that are not independent, so they are too narrow.
- **The dataset gives things away.** Phishing records are much shorter than benign ones and often have no text at
  all, test pages repeat training pages, and the labels are the publisher's, with some wrong.
  [PROTOCOL.md](PROTOCOL.md#13-known-limits) lists what is known.

## Tests

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e '.[test]'
python -m pytest
```

They need no key and no network, and they use no real page.

## Credits

The decider prompt format comes from Hugging Face Transformers. The data is PhreshPhish, by Dalton, Gowda, Rao,
Pargi, Hadj Khodabakhshi, Rombs, Jou and Marwah. [NOTICE.md](NOTICE.md) has the attributions.
