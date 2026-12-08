import unittest

from phishing_detection_recipe.prompt import (
    CLOSING,
    CODES,
    SYSTEM,
    code_ids,
    label_of,
    messages,
    prompt_ids,
    prompt_text,
)
from phishing_detection_recipe.schema import LABELS
from phishing_detection_recipe.toy import ToyTokenizer


class PromptTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ToyTokenizer()

    def test_the_two_codes_are_distinct_single_tokens_in_label_order(self):
        ids = code_ids(self.tokenizer)
        self.assertEqual(len(set(ids)), 2)
        for code, token in zip(CODES, ids, strict=True):
            self.assertEqual(self.tokenizer.encode(code), [token])
        self.assertEqual([label_of(code) for code in CODES], list(LABELS))
        self.assertEqual((label_of("C"), label_of(None)), (None, None))

    def test_a_tokenizer_that_splits_a_code_is_rejected(self):
        class Pairs:
            def encode(self, text, add_special_tokens=False):
                return [1, 2]

        with self.assertRaises(ValueError):
            code_ids(Pairs())

    def test_the_prompt_has_the_decider_layout(self):
        self.assertEqual(
            prompt_text("URL: https://example.com/"),
            "State:\nURL: https://example.com/\n\nQuestion:\nIs this page a phishing page?\n\nOptions:\n"
            f"A: No, this page is benign.\nB: Yes, this page is phishing.\n\n{CLOSING}",
        )
        system, user = messages("x")
        self.assertEqual((system["role"], system["content"], user["role"]), ("system", SYSTEM, "user"))

    def test_the_prompt_ends_at_the_generation_prompt_with_thinking_disabled(self):
        ids = prompt_ids(self.tokenizer, "URL: https://example.com/")
        text = self.tokenizer.apply_chat_template(messages("URL: https://example.com/"))
        self.assertEqual(ids, self.tokenizer.encode(text))
        self.assertTrue(text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))


if __name__ == "__main__":
    unittest.main()
