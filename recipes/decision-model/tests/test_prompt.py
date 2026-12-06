import unittest

from decision_model_recipe.prompt import CLOSING, SYSTEM, option_codes, permutation, prompt_ids, render_question
from decision_model_recipe.schema import Record, choice, noul, score
from decision_model_recipe.toy import ToyTokenizer


def record(question, gold, state="The van is blue."):
    return Record(id="t:1", source="t", area="other", state=state, questions={"q": question}, expected={"q": gold})


class PromptTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ToyTokenizer()
        self.codes, self.code_ids = option_codes(self.tokenizer)

    def test_option_codes_are_255_distinct_single_tokens_starting_at_a(self):
        self.assertEqual(len(self.codes), 255)
        self.assertEqual(self.codes[:3] + self.codes[26:28], ["A", "B", "C", "AA", "AB"])
        self.assertEqual(len(set(self.code_ids)), 255)
        for code, token in zip(self.codes, self.code_ids, strict=True):
            self.assertEqual(self.tokenizer.encode(code), [token])

    def test_a_tokenizer_without_enough_single_token_codes_is_rejected(self):
        class Bytes:
            def encode(self, text, add_special_tokens=False):
                return list(text.encode())

        with self.assertRaises(ValueError):
            option_codes(Bytes())

    def test_prompt_has_the_decider_layout(self):
        rendered = render_question(
            record(noul("Is the van blue?"), True), "q", noul("Is the van blue?"), self.codes, seed=0
        )
        self.assertEqual(
            rendered.prompt_text,
            f"State:\nThe van is blue.\n\nQuestion:\nIs the van blue?\n\nOptions:\nA: No / false\nB: Yes / true\n\n{CLOSING}",
        )
        self.assertEqual((rendered.keys, rendered.gold_index), (["false", "true"], 1))

    def test_choice_options_are_permuted_deterministically_and_gold_follows(self):
        question = choice({"red": None, "green": "the colour of grass", "blue": None, "grey": None}, "Which colour?")
        first = render_question(record(question, "blue"), "q", question, self.codes, seed=7)
        again = render_question(record(question, "blue"), "q", question, self.codes, seed=7)
        self.assertEqual(first, again)
        self.assertEqual(first.keys[first.gold_index], "blue")
        self.assertIn("green: the colour of grass", first.prompt_text)
        orders = {
            tuple(render_question(record(question, "blue"), "q", question, self.codes, seed=seed).keys)
            for seed in range(40)
        }
        self.assertGreater(len(orders), 5)

    def test_score_and_noul_keep_their_order(self):
        question = score(["poor", "fair", "good"], "Rate it.")
        for seed in range(10):
            rendered = render_question(record(question, 2), "q", question, self.codes, seed=seed)
            self.assertEqual((rendered.keys, rendered.gold_index), (["0", "1", "2"], 2))
            self.assertIn("A: poor\nB: fair\nC: good", rendered.prompt_text)

    def test_unknown_gold_gives_no_gold_index(self):
        question = choice({"a": None, "b": None}, "Pick.")
        self.assertIsNone(render_question(record(question, "c"), "q", question, self.codes, seed=0).gold_index)

    def test_a_yes_or_no_gold_that_is_neither_is_unlabelled_not_no(self):
        question = noul("Is it so?")
        index = lambda gold: render_question(record(question, gold), "q", question, self.codes, seed=0).gold_index
        self.assertEqual([index(gold) for gold in (True, "yes", "TRUE", 1)], [1, 1, 1, 1])
        self.assertEqual([index(gold) for gold in (False, "no", "False", 0)], [0, 0, 0, 0])
        self.assertEqual([index(gold) for gold in ("", "unknown", "maybe", None)], [None, None, None, None])

    def test_permutation_is_a_permutation(self):
        for count in (1, 2, 9, 150):
            self.assertEqual(sorted(permutation("id", "q", count, 3)), list(range(count)))

    def test_prompt_ids_end_with_the_generation_prompt_and_thinking_disabled(self):
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "x"}]
        )
        self.assertTrue(text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        ids = prompt_ids(self.tokenizer, "x")
        self.assertEqual(ids, self.tokenizer.encode(text))


if __name__ == "__main__":
    unittest.main()
