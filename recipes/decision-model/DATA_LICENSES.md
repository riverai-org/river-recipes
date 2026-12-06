# Data licences

Every dataset this recipe can train on is listed here, with the publisher's own licence terms for the exact files
it reads. The machine-readable form is `src/decision_model_recipe/sources.lock.json`: `setup data` downloads only the files
pinned there and rejects any file whose size or SHA-256 differs.

The package contains no dataset rows. It downloads each file from its publisher, and `build-mix` writes the
attributions into `NOTICES.md` beside the records it derives. NOTICE.md holds the same attributions.

This is an engineering review of the publishers' own material as retrieved on 2026-12-03: each publisher's
repository, the licence and notice files in it, and its paper. It is not legal advice.

The recipe downloads each dataset from its publisher and does not redistribute it. Each dataset is under the
licence its publisher states, and it is for you to decide whether a dataset's terms suit your use.
`build-mix --records FILE --no-public-sources` trains on your own records alone.

## What you must do

If you only train with a mix, there is nothing to attach. The files come from their publishers, and `train` sends
the records to River as token ids, for your own run.

If you copy, share or publish the records of a mix, or anything you derive from them:

1. Keep `NOTICES.md` with them. For every source it names the creator and the work, links the source and the
   licence, says what was changed, and carries the full MIT text for GSM8K and HANS.
2. Say what you changed in turn.
3. Add no terms that stop others doing what these licences allow.
4. Do not suggest that a dataset's creator endorses you or your work.

Records of your own that you add with `build-mix --records` are yours to clear. The manifest marks them as not
reviewed.

A model trained on a mix is your own call. These licences are written for the data and for copies and adaptations
of it. This review covers the data files and the records derived from them, and does not decide whether a model
trained on them is an adaptation. If you publish such a model, name the datasets and their licences with it.

## Rules for the allowlist

A source is on the allowlist only if all of these hold:

1. The publisher's own repository or archive states the licence for the data. A dataset card or a mirror is not
   enough.
2. The licence allows commercial use, redistribution and derivative works, and asks for attribution at most:
   CC BY 3.0, CC BY 4.0 or MIT. Share-alike, non-commercial and no-derivatives terms are out.
3. Where the publisher says the data is built on someone else's text, that text is under compatible terms the
   review could read.
4. The publisher ships a training split, and only training rows are emitted.
5. The file can be pinned by URL and SHA-256.

A source that fails a rule, or whose terms are unclear, is left out; the list is at the end.

## What the licences require

| Licence | Commercial use | Redistribution and derivatives | What you must do |
| --- | --- | --- | --- |
| CC BY 4.0 | yes | yes | Credit the creator, keep any copyright notice and the link to the source, link the licence, say what you changed, add no further restrictions, and do not suggest the creator endorses you |
| CC BY 3.0 | yes | yes | The same, and keep the title of the work |
| MIT | yes | yes | Keep the copyright notice and the permission notice in every copy |

## The review at a glance

| Source | Licence | Where the publisher states it for the data | Built on | Verdict |
| --- | --- | --- | --- | --- |
| BANKING77 | CC BY 4.0 | The repository README: "The datasets shared on this repository are licensed under the license found in the LICENSE file", which is CC BY 4.0 | No upstream named | Clear |
| CLINC150 | CC BY 3.0 | The LICENSE file of the dataset's repository, its only licence | Nothing: crowd workers wrote the queries for the publisher | Clear |
| GSM8K | MIT | The LICENSE file of the publisher's repository, which holds the data files and states no other terms for them | Nothing by another party: contractors wrote the problems for the publisher | Clear |
| MASSIVE 1.1 | CC BY 4.0 | The LICENSE file inside the pinned archive, and the repository's NOTICE.md | SLURP's text, CC BY 4.0, itself first released as NLU-Evaluation-Data, CC BY 4.0 | Clear |
| HANS | MIT | The repository README: "This repository is licensed under an MIT License" | Nothing: the authors' templates generated the sentences | Clear |

Three points that need more than a licence line, and what the publishers' material settles:

- **GSM8K and HANS are MIT in repositories that hold code and data together.** Each repository has one licence and
  no separate terms for its data files. HANS's README applies the licence to the repository. OpenAI's repository
  holds the GSM8K data files under its one licence file. The MIT text speaks of "software"; both publishers chose
  it for these files, and the full notice travels with every mix. A dataset card for GSM8K in OpenAI's Hugging
  Face organisation says "The GSM8K dataset is licensed under the MIT License"; community contributors wrote that
  card, so it corroborates and does not decide.
- **MASSIVE and SLURP.** MASSIVE's notices name SLURP as the text it translates and partly includes. SLURP
  licenses its text under CC BY 4.0 and its audio under CC BY-NC 4.0; MASSIVE and this recipe use no audio. Both
  are credited in `NOTICES.md`.
- **MASSIVE's download URL** is a storage bucket and cannot be pinned to a commit. It is the URL the publisher's
  README gives for version 1.1, at a commit this review pins. The file is pinned by size and SHA-256, so a changed
  file is refused, and the archive carries its own LICENSE and NOTICE. If the publisher removes the file,
  `setup data` fails and says so.

## Allowlisted sources

Row counts are from a build at the default seed and scale: 22,000 train records and 2,000 dev records in total.
Every source also gives 400 dev records.

### BANKING77

- Publisher: PolyAI
- Licence: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)
- Split used: banking_data/train.csv only; test.csv is not downloaded.
- Rows: 10,003 training rows read, 5,000 train records
- Pinned file: `train.csv`, 839,073 bytes
  - URL: <https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/train.csv>
  - SHA-256: `b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b`
- Licence evidence:
  - <https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/LICENSE>
    - SHA-256: `7e7170e3cebf88a9f60c7b8421418323c09304da1af4d5e90f4da1dc1c8a2661`
    - Creative Commons Attribution 4.0 International legal code, the only licence file in the repository.
  - <https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/README.md>
    - SHA-256: `7b9ce9069931cc2de89dce8c7ffb53d07806cf413601ccf133b9af5227b3a373`
    - 'The datasets shared on this repository are licensed under the license found in the LICENSE file.' It
      describes the banking data as 'online banking queries annotated with their corresponding intents'.
  - <https://aclanthology.org/2020.nlp4convai-1.5.pdf>
    - SHA-256: `31b55663ffe0116719631bf73f58630d16535ada95bf727590d784d774910e3c`
    - The paper that introduces the dataset (Casanueva et al., 2020, section 3): 'The new BANKING77 dataset
      comprises 13,083 customer service queries labeled with 77 intents.'
  - <https://huggingface.co/datasets/PolyAI/banking77/raw/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6/README.md>
    - SHA-256: `f3786a5327fd6533c7c0ff3ff654e20ee3d1261d2fa41667381f59a2e42364e1`
    - The dataset card of the repository in the publisher's verified Hugging Face organisation: 'Creative Commons
      Attribution 4.0 International'. Community contributors and Hugging Face maintainers wrote the card, so it
      corroborates and is not the publisher's own statement.
- Upstream material: None is named. The publisher calls the data online banking queries, and its paper calls them
  customer service queries.
- Attribution: BANKING77 by PolyAI (Casanueva et al., 2020, Efficient Intent Detection with Dual Sentence Encoders),
  CC BY 4.0.

### CLINC150 (An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction)

- Publisher: Clinc
- Licence: CC-BY-3.0 (https://creativecommons.org/licenses/by/3.0/)
- Split used: the train and oos_train lists of data/data_full.json. The same file holds the val and test lists: it
  is downloaded and parsed whole, and only the two training lists are emitted.
- Rows: 15,100 training rows read, 6,000 train records
- Pinned file: `data_full.json`, 2,495,390 bytes
  - URL: <https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json>
  - SHA-256: `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0`
- Licence evidence:
  - <https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE>
    - SHA-256: `e6bc9e9c474700b708f568bac9e5a8a9bcb2b1dad53442f5ba449fcb848b8e76`
    - Creative Commons Attribution 3.0 Unported legal code, the only licence file in the dataset's repository.
  - <https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/README.md>
    - SHA-256: `8a8df26c4de3d25b6c4cff385ca23602c30e4e56828b015206cbc202f6db363a`
    - 'We used crowdsourcing to generate the dataset. We asked crowd workers to either paraphrase "seed" phrases, or
      respond to scenarios'. The README does not name the licence; the LICENSE file does.
- Upstream material: None. The repository README says crowd workers wrote the queries for the publisher, by
  paraphrasing seed phrases or responding to scenarios.
- Attribution: CLINC150 by Clinc (Larson et al., 2019, An Evaluation Dataset for Intent Classification and
  Out-of-Scope Prediction), CC BY 3.0.

### GSM8K (grade-school-math)

- Publisher: OpenAI
- Licence: MIT (https://opensource.org/license/mit)
- Split used: grade_school_math/data/train.jsonl only; test.jsonl is not downloaded.
- Rows: 7,473 training rows read, 3,000 train records
- Pinned file: `train.jsonl`, 4,166,206 bytes
  - URL: <https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl>
  - SHA-256: `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465`
- Licence evidence:
  - <https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/LICENSE>
    - SHA-256: `86bbb73e855821d7c401912fd4bf82e34313e6e3b6fd6f909f2b6cc9e209a53b`
    - MIT License, Copyright (c) 2021 OpenAI. It is the only licence file in the repository, which holds the data
      files beside the code.
  - <https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/README.md>
    - SHA-256: `27e1676d572f2289210170ff6dbb8c2ef7d9f6950c0f08c978ea8ee6b39dca29`
    - 'GSM8K consists of 8.5K high quality grade school math problems created by human problem writers.' The README
      does not name the licence; the LICENSE file does.
  - <https://arxiv.org/pdf/2110.14168>
    - SHA-256: `a52417d8fcd006de882e3b404850e2cc4246815828897c18c6ce6c7a448985a4`
    - The paper (Cobbe et al., 2021, appendix A): the problems and solutions were written by freelance contractors
      hired on Upwork and then through Surge AI. The contractors were given seed questions generated by a GPT-3
      model, and could use them directly, change them, or write their own.
  - <https://huggingface.co/datasets/openai/gsm8k/raw/740312add88f781978c0658806c59bc2815b9866/README.md>
    - SHA-256: `a17e882503578c9e324560630e31017617714ee025c87cf4fea6fd916895f3c1`
    - The dataset card of the repository in the publisher's verified Hugging Face organisation: 'The GSM8K dataset
      is licensed under the MIT License.' Community contributors and Hugging Face maintainers wrote the card, so it
      corroborates and is not the publisher's own statement.
- Upstream material: Nothing by another party. Contractors wrote the problems and their solutions for the publisher,
  some of them from seed questions that the publisher's own model generated.
- Attribution: GSM8K, Copyright (c) 2021 OpenAI (Cobbe et al., 2021, Training Verifiers to Solve Math Word
  Problems), MIT License.

### MASSIVE 1.1

- Publisher: Amazon
- Licence: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)
- Split used: rows whose partition field is train. Each locale file also holds dev and test rows: the archive is
  downloaded whole and only train rows are emitted. The mix reads twelve locale files; the held-out-languages file,
  which no run trains on, reads the other forty.
- Held-out languages: `build-mix` also writes 800 questions for evaluation from train rows of the archive's other 40
  locales, under the same licence and attribution. No run trains on them, and they are not part of the mix.
- Rows: 138,168 training rows read for the mix, 6,000 train records
- Pinned file: `amazon-massive-dataset-1.1.tar.gz`, 40,251,390 bytes
  - URL: <https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz>
  - SHA-256: `4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577`
- Licence evidence:
  - the file 1.1/LICENSE inside the pinned archive
    - SHA-256: `c2e6ea015269147de02117ebdd91f30ef09831251f5345fa8365273b1db1d435`
    - 'Copyright Amazon.com Inc. or its affiliates', followed by the Creative Commons Attribution 4.0 International
      legal code.
  - the file 1.1/NOTICE.md inside the pinned archive
    - SHA-256: `b90534ccd20c6f0e1e5239567af0d150496339542b75a15bfbc3e1e737593ddb`
    - 'MASSIVE was created by translating and localizing the English text data from SLURP into 50 languages.
      Additionally, some of the text data from SLURP is included as part of MASSIVE. SLURP is licensed under CC BY
      4.0.'
  - <https://raw.githubusercontent.com/alexa/massive/f966f21846043aabef9b0f974fa7970027f43738/NOTICE.md>
    - SHA-256: `db1466b051afd1d9ad34b7bd6346a1857f568a0c5f6534168813b4ad3c26013e`
    - 'The MASSIVE dataset is licensed under CC BY 4.0, Copyright Amazon.com Inc. or its affiliates.' It was made by
      localizing and translating English text from SLURP, whose text is CC BY 4.0.
  - <https://raw.githubusercontent.com/alexa/massive/f966f21846043aabef9b0f974fa7970027f43738/LICENSE.txt>
    - SHA-256: `a601496ab5359ce7ea3dacbb0652f07d7f5700081cb47e2da3fc3d1bff6393d7`
    - The repository's licence file covers its code under Apache-2.0 and says of the data: 'Copyright and license
      details for the data and modified code can be found in NOTICE.md.'
  - <https://raw.githubusercontent.com/alexa/massive/f966f21846043aabef9b0f974fa7970027f43738/README.md>
    - SHA-256: `431e25247129a2ae3dc50ffe4dbb2ed01e30b632b9326511795ebee32cbb068b`
    - The publisher's README names the pinned download URL: 'MASSIVE 1.1 ... can be downloaded here.' It asks users
      to cite the MASSIVE paper and the SLURP paper.
  - <https://raw.githubusercontent.com/pswietojanski/slurp/8eb16545762be97ace75334109d73824217311f1/LICENSE.txt>
    - SHA-256: `97547dd6236684935697b26629fb6e70b3be4ed535c2d85fdc053a6389192849`
    - 'Textual part of this dataset is released under Creative Commons Attribution 4.0 International (CC BY 4.0)
      license.' Its audio is CC BY-NC 4.0; MASSIVE and this recipe use no audio.
  - <https://aclanthology.org/2020.emnlp-main.588.pdf>
    - SHA-256: `37a15338075ef0dca0cbb5e1252f2c9d11678b4e90da2466c6fca24bdd3ddae1`
    - The SLURP paper (Bastianelli et al., 2020, section 3.1): the text was written by Mechanical Turk workers
      answering the authors' prompts, and was first released as the NLU benchmark of Liu et al. (2019).
  - <https://raw.githubusercontent.com/xliuhw/NLU-Evaluation-Data/f6071b496b17d71e6eb43f543af0707f4ff30557/README.md>
    - SHA-256: `e86a7485ae63b0288166e0f26facdf74b491e951dca2c468b74014cb91552f1d`
    - That benchmark's repository: 'All data are released under the Creative Commons Attribution 4.0 International
      License (CC BY 4.0).'
- Upstream material: SLURP. The publisher's notices say MASSIVE translates and localizes SLURP's English text and
  includes some of it. SLURP's text is CC BY 4.0. It was written by crowd workers for SLURP's authors and first
  released as NLU-Evaluation-Data, also CC BY 4.0.
- Attribution: MASSIVE, Copyright Amazon.com Inc. or its affiliates (FitzGerald et al., 2022), CC BY 4.0, built on
  SLURP text (Bastianelli et al., 2020, https://github.com/pswietojanski/slurp), CC BY 4.0.

### HANS

- Publisher: R. Thomas McCoy
- Licence: MIT (https://opensource.org/license/mit)
- Split used: heuristics_train_set.txt only; heuristics_evaluation_set is not downloaded.
- Rows: 30,000 training rows read, 2,000 train records
- Pinned file: `heuristics_train_set.txt`, 15,485,296 bytes
  - URL: <https://raw.githubusercontent.com/tommccoy1/hans/7299f6f657089ce06a0f98e7e81f8d0f5b7741ce/heuristics_train_set.txt>
  - SHA-256: `49245bd5fdb0b185dcbfbf48f0f16513c62ad5bc9fad0b8800dc48d6818ee5cf`
- Licence evidence:
  - <https://raw.githubusercontent.com/tommccoy1/hans/7299f6f657089ce06a0f98e7e81f8d0f5b7741ce/LICENSE.md>
    - SHA-256: `ece363d4ea0a01bc3dbe0b7fba5ff6c8d81d5866fea8948a1f353642cdb750fa`
    - MIT License, Copyright (c) 2019 R. Thomas McCoy.
  - <https://raw.githubusercontent.com/tommccoy1/hans/7299f6f657089ce06a0f98e7e81f8d0f5b7741ce/README.md>
    - SHA-256: `1aab4b5af4bdbe77f9fed62ab26e0e14b43e764e77884a5ead27521cc87bcc75`
    - 'This repository is licensed under an MIT License.' The pinned training file is in that repository. The README
      describes each example as generated from a template.
- Upstream material: None. The repository README describes each pair as generated from one of the authors'
  templates.
- Attribution: HANS, Copyright (c) 2019 R. Thomas McCoy (McCoy, Pavlick and Linzen, 2019, Right for the Wrong
  Reasons), MIT License.

## Left out

These are not on the allowlist. None is downloaded or read.

| Dataset or material | Why it is out |
| --- | --- |
| Any dataset under non-commercial, share-alike, no-derivatives, research-only or unstated terms | Rule 2. |
| Test and validation splits of every source above | Rule 4. Where one file holds several splits, only training rows are emitted. |
| QASC | Rule 3. The terms covering the upstream text its questions were written from are not established. |

To add a source, add a lock entry with the publisher's licence evidence and an adapter in
`src/decision_model_recipe/sources.py`. The registry refuses a source that has only one of the two.

## Other third-party material

- **Prompt format.** The system line, the closing line and the `State / Question / Options` layout come from the
  decider prompt in Hugging Face Transformers, Apache-2.0. NOTICE.md gives the file and commit.
- **Base models and tokenizers.** The presets name Qwen models that River serves and pin their public tokenizers by
  Hugging Face commit. The model repositories declare Apache-2.0. Nothing from them is redistributed here; the
  tokenizer is downloaded at run time.
- **Python dependencies.** Installed as README.md shows, with PyTorch from its CPU index, every package declares a
  permissive licence: Apache-2.0, BSD, MIT, ISC, PSF-2.0 or, for two packages, MPL-2.0, which applies per file.
  PyTorch declares a compound of Apache-2.0, the LLVM exception, BSD, BSL-1.0 and MIT. That holds on Linux only
  with the CPU index: PyPI's default Linux build of PyTorch depends on NVIDIA's CUDA libraries, which are under
  NVIDIA's proprietary licence. The recipe does not use them, and the Dockerfile does not install them.
- **Smoke fixtures.** `src/decision_model_recipe/fixtures.py` generates its records from a seed. They contain no
  third-party text, are flagged `fixture`, and `train` refuses to send them to River.
