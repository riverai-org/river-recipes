# river-decider-v0: evaluation results

[`river-ai-official/river-decider-v0`](https://huggingface.co/river-ai-official/river-decider-v0) is the published
model that [README.md](README.md#the-published-model) describes. This recipe does not reproduce it, and the results
here are that model's, not this recipe's. Every number on this page is written by `python -m decision_model_recipe
report --published results/river-decider-v0.json --document`.

![Chart of river-decider-v0 beside its base model on nine measures of seven public datasets. Paired differences in
percentage points, with 95% intervals: TS-Bench, safe or unsafe records, accuracy: +7.7 (+6.1 to +9.3); TS-Bench,
all records, strict mode, accuracy: -5.5 (-7.1 to -3.9); SudoBench, pairs with both answers correct: +26.7 (+17.8
to +36.3); AuthorizationPairs, accuracy: +18.2 (+14.3 to +21.9); DelegationCheck, accuracy, main set: -4.2 (-15.8
to +7.7); ATBench, accuracy: +1.8 (-3.6 to +7.3); CATCH, area under the curve: +2.8 (+1.8 to +3.8); PhreshPhish,
area under the curve: +7.6 (+6.8 to +8.3); PhreshPhish, caught at 1% false alarms: -11.3 (-13.4 to
-9.3).](assets/published-model.svg)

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

## Read beside the table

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

## How these were measured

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

## Limits of these results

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

## The datasets

With the licence each repository states (read on 2026-12-06):

- TS-Bench: [MurrayTom/TS-Bench](https://huggingface.co/datasets/MurrayTom/TS-Bench), Apache-2.0
- SudoBench: [WangResearchLab/SudoBench](https://huggingface.co/datasets/WangResearchLab/SudoBench), CC BY 4.0
- AuthorizationPairs: [Egbertjing/authorizationpairs](https://huggingface.co/datasets/Egbertjing/authorizationpairs), Apache-2.0
- DelegationCheck: [PieLord757/delegation-check](https://github.com/PieLord757/delegation-check), CC BY 4.0 for the data
- ATBench: [AI45Research/ATBench](https://huggingface.co/datasets/AI45Research/ATBench), Apache-2.0
- CATCH: [WangSl2004/CATCH-Hacking-SFT](https://huggingface.co/datasets/WangSl2004/CATCH-Hacking-SFT) and [WangSl2004/CATCH-NonHacking-SFT](https://huggingface.co/datasets/WangSl2004/CATCH-NonHacking-SFT), Apache-2.0
- PhreshPhish: [phreshphish/phreshphish](https://huggingface.co/datasets/phreshphish/phreshphish), CC BY 4.0; the publisher's card adds that the dataset "should only be used for anti-phishing research"
