"""Property tests of the quote and number checks of the literature track (review item literature-O4).

Seeded, so a failure is the same at every run. They pin what the review fixed: a quote that
starts or ends inside a word or a number is refused wherever it is cut, a whole one is found
where it stands, and a number is found in a quote when the quote writes it as that number,
in any form, and not when its digits belong to a name or lose their sign.
"""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from auditpapers import literature as lit

PASSAGES = (
    ("On ETTh1 with horizon 96, DLinear reaches an MSE of 0.375 and an MAE of 0.399, while the Repeat "
     "baseline stays at 1.295."),
    "LTSF-Linear beats non-stationary Transformers by -0.5 points on 1,000 windows of PatchTST/64 and GPT-3 runs.",
    "We don't tune the learning rate of 0.00005 (or 5e-5) over the 96-720 horizons of the M4 and ETTm2 data.",
    "The model was trained for 2.5E+3 steps on 1/2 of the data from 2016-07-01 at 09:30, with 0,375 dropout.",
)


def _joins(text: str, at: int) -> bool:
    """Does the character at ``at`` join the characters on its two sides into one word or number?"""
    if not 0 < at < len(text) - 1:
        return False
    left, mark, right = text[at - 1], text[at], text[at + 1]
    return ((mark in "-'" and left.isalnum() and right.isalnum())
            or (mark in ".," and left.isdigit() and right.isdigit())
            or (mark == "+" and left in "eE" and at > 1 and text[at - 2].isdigit() and right.isdigit())
            or (mark == "/" and left.isalnum() and right.isdigit()))


def _inside(text: str, at: int, *, start: bool) -> bool:
    """Is a quote boundary at ``at`` inside a word or a number of the text (the rule, read by hand)?"""
    if not 0 < at < len(text):
        return False
    if text[at - 1].isalnum() and text[at].isalnum():
        return True
    if _joins(text, at - 1) or _joins(text, at):
        return True
    return start and text[at - 1] in "-." and text[at].isdigit()     # "0.5" out of "-0.5", "375" out of ".375"


class QuoteCuts(unittest.TestCase):
    def test_every_quote_cut_inside_a_word_is_refused_and_every_whole_one_is_found(self):
        checked = cut = 0
        for passage in PASSAGES:
            for start in range(len(passage)):
                for end in range(start + lit.MIN_QUOTE_CHARS, len(passage) + 1):
                    quote = passage[start:end]
                    if quote != quote.strip() or passage.count(quote) != 1:
                        continue
                    checked += 1
                    if _inside(passage, start, start=True) or _inside(passage, end, start=False):
                        cut += 1
                        with self.assertRaises(lit.QuoteCut, msg=quote):
                            lit.locate_quote(quote, passage)
                    else:
                        self.assertEqual(lit.locate_quote(quote, passage), (quote, start), quote)
        self.assertGreater(cut, 1000)
        self.assertGreater(checked - cut, 100)


def _forms(value: float) -> set[str]:
    """Ways a paper writes a number: as printed, fixed, with a zero more, in exponent form, .5, 1,000."""
    exact = Decimal(repr(value))
    fixed = format(exact, "f")
    forms = {repr(value), fixed, fixed + ("0" if "." in fixed else ".0"), format(exact, "e")}
    if fixed.lstrip("-").startswith("0."):
        forms.add(fixed.replace("0.", ".", 1))
    if abs(exact) >= 1000:
        forms.add(f"{value:,}")
    return forms


class Numbers(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(20261215)

    def value(self) -> float:
        scale = self.rng.randint(0, 6)
        whole = self.rng.randint(1, 10 ** self.rng.randint(1, 7))
        value = whole if scale == 0 else round(whole / 10 ** scale, scale)
        return value if self.rng.random() < 0.7 else -value

    def test_a_number_is_found_in_every_form_a_quote_writes_it(self):
        for _ in range(400):
            value = self.value()
            for form in _forms(value):
                quote = f"the model reaches {form} on ETTh1 after tuning"
                self.assertEqual([Decimal(literal) for literal in lit.numbers_written(quote)],
                                 [Decimal(repr(value))], (value, form))
                self.assertTrue(lit._number_in(value, quote), (value, form))
                self.assertFalse(lit._number_in(-value, quote), (value, form))      # the sign is the number's

    def test_another_number_is_not_found(self):
        for _ in range(400):
            value, other = self.value(), self.value()
            if Decimal(repr(value)) == Decimal(repr(other)):
                continue
            for form in _forms(other):
                self.assertFalse(lit._number_in(value, f"the model reaches {form} on ETTh1"), (value, form))

    def test_the_digits_of_a_name_are_no_number_and_a_range_is_two(self):
        for _ in range(200):
            first, second = self.rng.randint(1, 999), self.rng.randint(1000, 9999)
            named = f"runs of GPT-{first}, ETTh{first}, PatchTST/{first}, v{first}.2 and a {first}M model"
            self.assertEqual(lit.numbers_written(named), [], named)
            self.assertFalse(lit._number_in(first, named), named)
            spanned = f"over the {first}-{second} horizons"
            self.assertTrue(lit._number_in(first, spanned) and lit._number_in(second, spanned), spanned)
            self.assertFalse(lit._number_in(-second, spanned), spanned)
            dropped = f"the error changes by -{first} points"
            self.assertEqual((lit._number_in(first, dropped), lit._number_in(-first, dropped)), (False, True))

    def test_a_zero_padded_part_or_a_decimal_comma_is_no_number(self):
        for _ in range(200):
            small, other = self.rng.randint(0, 9), self.rng.randint(1, 999)
            for quote in (f"recorded from 2016-0{small}-0{small} onward", f"logged at 0{small}:30 daily",
                          f"see Table No. 0{small} here", f"an MSE of 0,{other} on ETTh1", f"over {other},0{small} runs"):
                self.assertTrue(set(map(lit.number_value, lit.numbers_written(quote))) <= {Decimal(2016), Decimal(30),
                                                                                           None}, quote)
                for value in (small, other, -small, small / 10, other / 1000):
                    if value in (2016, 30):                     # the year and the minutes are written whole
                        continue
                    self.assertFalse(lit._number_in(value, quote), (value, quote))


if __name__ == "__main__":
    unittest.main()
