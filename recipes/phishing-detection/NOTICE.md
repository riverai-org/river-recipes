# Notices

This package's own code is licensed under the Apache License 2.0 (see LICENSE). It contains no dataset rows and no
web page. The sections below cover the third-party material it builds on.

## Prompt format

The system line and the closing line of the decider prompt in `src/phishing_detection_recipe/prompt.py`, and the
`State / Question / Options` layout around them, are taken from a decider prompt in Hugging Face Transformers:
`src/transformers/models/jev/configuration_jev.py` at commit
`d8f10a82213a3a9db48385aba3a4b57ab535de50` of https://github.com/huggingface/transformers. Copyright 2026 The
HuggingFace Team. Licensed under the Apache License, Version 2.0, the same licence as this package; a copy is in
LICENSE.

## HTML parser

`src/phishing_detection_recipe/_vendor/html_parser.py` and `markupbase.py` are copies of the HTML parser of
Python's standard library, `Lib/html/parser.py` and `Lib/_markupbase.py` of CPython 3.12.3. Each file states at its
top exactly where it was taken from and what was changed. Their copyright notices and their licence are CPython's:
the `LICENSE` file of that release is beside them, whole and unchanged, as
`src/phishing_detection_recipe/_vendor/LICENSE-CPYTHON.txt`.

## Data

The recipe downloads PhreshPhish from its publisher and redistributes none of it. `build-records` writes the
notice below as `NOTICES.md` beside the records it derives; keep it with them.

PhreshPhish by Dalton, Gowda, Rao, Pargi, Hadj Khodabakhshi, Rombs, Jou and Marwah (2025, PhreshPhish: A Real-World,
High-Quality, Large-Scale Phishing Website Dataset and Benchmark, arXiv:2507.10854), CC BY 4.0.

- Source: https://huggingface.co/datasets/phreshphish/phreshphish at commit
  `eca603e0ecd4f698f8d4d226c088659e72681239`
- Licence: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/). The publisher's card adds that the dataset
  "should only be used for anti-phishing research".
- Changes: pages were selected by record id, and each was reduced to its URL without query string and fragment,
  its title, four counts and the first part of its text, and recast as a yes/no record with a question written
  for this recipe. The text kept from a page is not reworded.

The records contain the text and addresses of web pages, phishing pages among them, and can contain personal data.
Treat every URL in them as hostile: do not visit it and do not turn it into a link.
