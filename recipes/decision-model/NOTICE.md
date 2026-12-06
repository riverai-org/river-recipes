# Notices

This package's own code is licensed under the Apache License 2.0 (see LICENSE). It contains no dataset rows. The
sections below cover the third-party material it builds on.

## Prompt format

The system line and the closing line of the decider prompt in `src/decision_model_recipe/prompt.py`, and the
`State / Question / Options` layout around them, are taken from a decider prompt in Hugging Face Transformers:
`src/transformers/models/jev/configuration_jev.py` at commit
`d8f10a82213a3a9db48385aba3a4b57ab535de50` of https://github.com/huggingface/transformers. Copyright 2026 The
HuggingFace Team. Licensed under the Apache License, Version 2.0, the same licence as this package; a copy is in
LICENSE.

# Data notices

This mix is derived from the datasets below. Keep this file with the records.

## BANKING77

BANKING77 by PolyAI (Casanueva et al., 2020, Efficient Intent Detection with Dual Sentence Encoders), CC BY 4.0.

- Source: https://github.com/PolyAI-LDN/task-specific-datasets
- Licence: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)
- Changes: a seeded sample of the training rows was selected and each row was recast as a typed-decision record with a question written for this recipe. The text kept from a row is not reworded, and fields the record does not need are left out. The options are the dataset's own intent labels, and the row's label is the answer.

## CLINC150 (An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction)

CLINC150 by Clinc (Larson et al., 2019, An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction), CC BY 3.0.

- Source: https://github.com/clinc/oos-eval
- Licence: CC-BY-3.0 (https://creativecommons.org/licenses/by/3.0/)
- Changes: a seeded sample of the training rows was selected and each row was recast as a typed-decision record with a question written for this recipe. The text kept from a row is not reworded, and fields the record does not need are left out. The options are the dataset's own intent labels, and the row's label is the answer.

## GSM8K (grade-school-math)

GSM8K, Copyright (c) 2021 OpenAI (Cobbe et al., 2021, Training Verifiers to Solve Math Word Problems), MIT License.

- Source: https://github.com/openai/grade-school-math
- Licence: MIT (https://opensource.org/license/mit)
- Changes: a seeded sample of the training rows was selected and each row was recast as a typed-decision record with a question written for this recipe. The text kept from a row is not reworded, and fields the record does not need are left out. The worked solution is left out. Its final number is kept as the answer, in one spelling, and the four wrong options are the final numbers of other training problems.

```text
MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## MASSIVE 1.1

MASSIVE, Copyright Amazon.com Inc. or its affiliates (FitzGerald et al., 2022), CC BY 4.0, built on SLURP text (Bastianelli et al., 2020, https://github.com/pswietojanski/slurp), CC BY 4.0.

- Source: https://github.com/alexa/massive
- Licence: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)
- Changes: a seeded sample of the training rows was selected and each row was recast as a typed-decision record with a question written for this recipe. The text kept from a row is not reworded, and fields the record does not need are left out. The options are the dataset's own intent labels, and the row's label is the answer.

## HANS

HANS, Copyright (c) 2019 R. Thomas McCoy (McCoy, Pavlick and Linzen, 2019, Right for the Wrong Reasons), MIT License.

- Source: https://github.com/tommccoy1/hans
- Licence: MIT (https://opensource.org/license/mit)
- Changes: a seeded sample of the training rows was selected and each row was recast as a typed-decision record with a question written for this recipe. The text kept from a row is not reworded, and fields the record does not need are left out. The premise and the hypothesis are joined into one state, and the label becomes yes or no.

```text
MIT License

Copyright (c) 2019 R. Thomas McCoy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
