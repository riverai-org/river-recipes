# Protocol

How the result in README.md is produced. Sections 1 to 13 were written on 2026-12-06, before any training or
evaluation call was made, and the code enforces the parts of them that code can enforce. Anything done differently
is listed in section 15. Sections 14 and 15 were added on 2026-12-08, moved here from README.md, and section 16 on
the same day; they change nothing above them.

The question: how much better does a LoRA adapter trained with this recipe tell phishing pages from benign ones
than its untrained base model, and at what cost in false alarms?

## 1. Data

- **Source.** PhreshPhish, version 1.0.1, at one commit of the publisher's repository. Every file is pinned by size
  and SHA-256 in `src/phishing_detection_recipe/sources.lock.json`.
- **Training pool.** Eight of the 56 shards of the publisher's train split: every seventh, from
  `data/train-000.parquet`. The rule sees file names only. It is a subset of shards, not a sample of the split.
- **Test pool.** The publisher's two full benchmark lists, `benchmark/benign.txt` (90,262 record ids) and
  `benchmark/phish.txt` (28,476). Both are subsets of the publisher's test split, which it built to lie later in
  time than the train split and filtered for near-copies of training pages.

## 2. The four sets and their sizes

| Set | Benign | Phishing | Drawn from | Used for |
| --- | --- | --- | --- | --- |
| `train` | 6,400 | 3,200 | training pool | training, one pass |
| `dev` | 600 | 300 | training pool | showing that a run learns; chooses nothing |
| `threshold` | 2,000 | 1,000 | training pool | setting the decision thresholds |
| `test` | 6,000 | 3,000 | test pool | the result; read once |

These are the numbers of pages selected. Pages left out under section 4 are not replaced, so a set can be smaller.

## 3. Selection

A page is selected by its record id and its class and by nothing else. Within a pool and a class the pages are
ordered by the SHA-256 of the salt `phishing-detection-recipe/selection/1`, a colon and the record id. From the
training pool the first go to `threshold`, the next to `dev` and the next to `train`; `test` takes the first of
the test pool. The order does not follow the order of the files or the time a page was collected, so the sets do
not sit in different stretches of time, and anyone can repeat the draw. No page is in two sets, and building the
records fails if a selected training-pool page turns up in a shard of the test split.

## 4. What a record is, and the length rule

- Each page is reduced by one fixed extraction, the same for every page of both classes: the URL without query
  string and fragment, the first title (at most 256 characters), counts of forms, password fields, links and links
  to other hosts, and the page's text outside scripts, styles and hidden elements (at most 12,000 characters).
  **The model therefore sees at most the first 12,000 characters of a page's text.** The two character limits are
  part of what a record is. They do not depend on a label, a model or a tokenizer. The number of pages that
  reached the text limit is reported per set and class.
- **Length rule.** A record whose prompt and answer exceed 8,192 tokens of the base model's tokenizer is left out
  and counted. No record is shortened to fit a token limit.
- A page whose URL is not an `http` or `https` address with a host, or whose HTML is missing, is left out and
  counted.
- Per set and class, the manifest holds and the result reports: the pages selected, the pages left out by each
  reason, the pages kept, the pages that reached the text limit, the pages with no text outside scripts and
  hidden elements (they are kept), and the token lengths of the kept records.

### Test pages that repeat a training page

Phishing kits put the same page under many addresses. After the records are built and before any run, the test
records whose record, address line apart, is identical to a train, dev or threshold record are counted, per
class. The main result is the test set as drawn. A second reading on the test pages without such a match is
reported beside it, with the same thresholds and nothing refitted. This finds exact repeats only; pages that
differ in one character are not matched.

## 5. Training

- **Base model.** `Qwen/Qwen3.8-27B-FP8`, through the River API.
- **Adapter.** LoRA, rank 32, on the attention and MLP projections; the output layer is not trained.
- **Objective.** Cross-entropy of the one answer token over the whole vocabulary, with no label smoothing.
- **Optimizer.** AdamW (betas 0.9 and 0.999, epsilon 1e-8, no weight decay), gradients clipped at 1.0. The
  learning rate warms up over 30 steps to 1e-4, then follows a cosine down to a tenth of that.
- **Schedule.** 16 pages per step, one pass over the `train` records: 600 steps if no page is left out.
- **Seed.** 42, for the adapter's initialisation and for the order of pages. One seed, fixed here. One run.
- **No tuning.** These settings were fixed before any run. No setting is changed after a dev, threshold or test
  number has been seen.

## 6. Checkpoint rule

The adapter is the checkpoint of the last step. Nothing chooses among checkpoints. The dev pages are read before
the first step and after the last, to show whether the run learned; that read decides nothing.

## 7. Thresholds

- A page's score is the log-probability of the phishing answer minus that of the benign answer, read from the
  prompt alone at the answer position.
- For each false-alarm target (1%, 2% and 5%) the threshold is the lowest score observed on the benign
  `threshold` pages that leaves at most the target share of them strictly above it. A page is flagged when its
  score is strictly above the threshold.
- Each model gets its own thresholds, from its own scores of the same `threshold` pages.
- `thresholds.json` is written before any test page is read, and is never refitted.

## 8. Test

- The test records are read once per model, after that model's adapter and thresholds are fixed: once by the
  adapter and once by the untrained base model, on the same pages, with the same prompt. A page that has a score is
  not scored again.
- The labels are joined to the scores only after every score is written.
- The base model was never trained to answer this prompt, so its column is a like-for-like reading of the same
  prompt, not the best the base model could do with a prompt written for it.

## 9. Two baselines without a model

The records were built before any run, and their counts show that in this dataset a phishing record is usually
much shorter than a benign one and that many phishing pages have no text at all outside scripts and hidden
elements. A detector can lean on both, so no model figure is reported without these two baselines, measured on the
same test pages and on both readings of section 4:

- **Length alone.** A page's score is its record's token count, prompt and answer. The direction, whether a
  shorter record is the more likely phishing, is fixed from the `train` records only, by comparing the median
  length of the two classes. The thresholds come from the benign `threshold` pages by the rule of section 7.
  Reported: the area under the curve, and the phishing pages caught at each false-alarm target with the realised
  false-alarm rate.
- **No text.** A page is flagged when its record has no text. Reported: the share of phishing pages flagged and
  the share of benign pages flagged. Nothing is fitted.
- Each model, the adapter and the untrained base, is reported with its margin over the length baseline on the same
  pages, with a bootstrap interval, beside its own figures.

Neither baseline is fitted on a test page, and they change no record, training setting or threshold rule.

## 10. What is reported

For the adapter and for the base model, on the test pages:

- the area under the ROC curve;
- for each false-alarm target, the share of phishing pages caught, **with the false-alarm rate realised on the
  benign test pages beside it**. The target is what the threshold aimed at; the realised rate is what happened;
- for each target, the share of flagged pages that are phishing at each of the publisher's five base rates
  (0.05%, 0.1%, 0.5%, 1% and 5% of pages being phishing), computed from the two realised rates. This is the cost
  side: at a low base rate most flags are false alarms even when the false-alarm rate is low;
- the adapter minus the base model for each of these, on the same pages;
- the two baselines of section 9, and each model minus the length baseline, on the same pages;
- the same numbers a second time for the test pages that do not repeat a train, dev or threshold record
  (section 4), baselines included, with the number of pages that reading leaves out;
- 95% intervals from a bootstrap of 2,000 resamples of the test pages, benign and phishing resampled separately,
  seed 42, thresholds held fixed;
- per set and class, the pages selected, left out by reason, kept and at the text limit, and the token lengths of
  the kept records; and the number of pages without a usable score, which rank below every other page;
- the dev read before and after training.

The result is published whatever it is.

## 11. What stops a run

Only a technical fault: a loss or gradient norm that is not finite, a step in which no page can be trained, or a
request River rejects. A dropped connection resumes from the last checkpoint with the same settings and seed. A run
is not replaced by a run with other settings.

## 12. What this is not

- **Not the publisher's benchmark protocol.** The publisher asks for every one of its 975 benchmarks at a base
  rate to be evaluated and the mean reported. This protocol scores a fixed sample of 9,000 of the 118,738 pages
  those benchmarks are made of, and computes precision at each base rate from the two rates measured on that
  sample. The numbers are not comparable with numbers produced under the publisher's protocol.
- **Not a measure of the spread between runs.** One seed, one run.

## 13. Known limits

- The labels are the publisher's. It labels a page as phishing when a phishing feed listed its URL, and has
  confirmed that some labels are wrong.
- The publisher removed query strings and URLs with a person's name from the benign class only. This recipe
  removes the query string from every URL, which cannot undo every difference in how the two classes were
  collected. A model can learn such differences in place of phishing.
- The `threshold` pages come from the same shards as the `train` pages, and pages of one phishing kit resemble
  each other. A threshold set on pages like the ones trained on can sit too low for new pages. The realised
  false-alarm rate on the test pages shows by how much.
- Pages that share a site or a kit are not independent, so the intervals are too narrow by an unknown amount. The
  intervals do not include the uncertainty of the thresholds.
- Static text extraction does not see what a browser would show. A page that draws itself with scripts has no
  text here, and such pages are far more common among the phishing pages.
- Length and missing text separate the classes in this dataset (section 9). A high number can come from them and
  not from anything a reader would call phishing. The margin over the length baseline says how much is left.
- The address rule leaves out benign pages only: no phishing page of any set failed it. The benign pages scored
  are the ones with a well-formed `http` or `https` address.

## 14. The records as built

`build-records` at the settings above gives these records. They were built, and these counts known, before any
run. Tokens are prompt and answer, with the pinned tokenizer.

| Set | Class | Selected | Left out: address | Left out: over 8,192 tokens | Kept | At the 12,000-character limit | No text | Tokens: median, 95th percentile, longest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `train` | benign | 6,400 | 81 | 7 | 6,312 | 1,596 | 166 | 1,693, 3,444, 7,602 |
| `train` | phishing | 3,200 | 0 | 0 | 3,200 | 34 | 360 | 232, 1,906, 7,434 |
| `dev` | benign | 600 | 10 | 0 | 590 | 138 | 13 | 1,730, 3,536, 8,121 |
| `dev` | phishing | 300 | 0 | 0 | 300 | 4 | 34 | 239, 2,101, 3,332 |
| `threshold` | benign | 2,000 | 25 | 0 | 1,975 | 478 | 56 | 1,749, 3,469, 8,176 |
| `threshold` | phishing | 1,000 | 0 | 0 | 1,000 | 9 | 122 | 233, 1,916, 6,538 |
| `test` | benign | 6,000 | 117 | 6 | 5,877 | 1,563 | 206 | 1,785, 3,494, 8,019 |
| `test` | phishing | 3,000 | 0 | 0 | 3,000 | 69 | 562 | 423, 2,216, 7,810 |

No page was left out for missing HTML. The record files hold 12.6 million tokens (`train`), 1.2 million (`dev`),
4.0 million (`threshold`) and 12.7 million (`test`). The build is deterministic, and the digests of the
uncompressed lines are:

```text
train.jsonl.gz      33488fda8da0c71827889244e864afd6f78daf40f0dbeb08368a8e7849fa5bed  9512 records
dev.jsonl.gz        5e8da65a6c0fd02b9d62acf6e1a4cecc68dfcff7730555c99d2d369a30a5f830   890 records
threshold.jsonl.gz  1a2b9c7727e6f01134597824712054e50ba5dad6a1372bd8ef9e3119a3121e91  2975 records
test.jsonl.gz       cab17c36019fd4063057f82af47ef3942902778c551caded6982e4fb1a126da1  8877 records
```

`train` and `evaluate` refuse records that do not match the manifest `build-records` wrote beside them. What the
counts say about reading a result:

- **Length and missing text separate the classes.** A phishing record's median length is 232 to 423 tokens and a
  benign one's about 1,700. About a quarter of the benign pages reach the 12,000-character limit and 1 to 2% of
  the phishing pages do. 562 of the 3,000 test phishing pages (18.7%) have no text at all outside scripts and
  hidden elements, against 206 of the 5,877 benign ones (3.5%).
- **Test pages repeat training pages.** 464 of the 3,000 test phishing records (15.5%) and 74 of the 5,877 test
  benign records (1.3%) are identical, address apart, to a train, dev or threshold record. The second reading of
  section 4 leaves these 538 pages out.
- **The address rule leaves out benign pages only**: 1.25% to 1.95% of the benign pages of a set.

## 15. The run, and departures

One run of the `qwen3.8-27b` preset with the shipped settings: seed 42, one pass over the `train` records, the
adapter of the last step. Its numbers are in `results/qwen3.8-27b-seed42.json`, which `report --save` wrote from
the files the run and its two evaluations left; `report --results` prints them as tables, and README.md's chart
and the lines under it are drawn from the same file.

Departures from sections 1 to 13: none in what was run or measured. Two things a reader should know beside them:

- The 9,512 `train` records do not divide by 16. The last of the 595 steps fills its 16 pages by wrapping round to
  the start of the order, so 8 pages were trained twice.
- The `report` command and the adapter-minus-base difference on the second reading were added to the package
  while the run was training, before any test page was read. They compute what section 10 names from the saved
  scores and change no score, threshold or rule.

## 16. The page reader's parser

`page.py` reads HTML with a copy of the HTML parser of Python's standard library that the package carries in
`src/phishing_detection_recipe/_vendor`, never with the interpreter's own. Python's parser has changed how it
reads malformed HTML between patch releases, and a record must not depend on the Python that built it. With the
interpreter's own parser it did: read with the parser of Python 3.12.16, 121 of the 22,254 records of section 14
come out different (53 `train`, 2 `dev`, 19 `threshold` and 47 `test`; 117 benign and 4 phishing).

The copy is the parser the records of section 14 were built with; each file states its origin at its top. With
it, `build-records` gives the digests of section 14 whatever the Python, and `tests/test_page.py` pins what the
reader makes of 46 malformed constructs. That parser reads some malformed HTML differently from current Python
and from a browser: for instance it takes the content of a `<title>` or a `<textarea>` as markup, and it does not
end a script at `</script x>`.
