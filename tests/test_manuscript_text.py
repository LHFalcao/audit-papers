"""What the LaTeX of one statement may hold (ADR-060): a closed list of commands, read the way TeX reads them.

A result is `\\res{<key>}` exactly; a citation is one of the natbib commands, with notes that
hold words or a locator; everything else comes from a short list. What is outside the list is
refused, because a number could reach the printed text through a command no check reads.
"""
import unittest

from auditpapers import manuscript_lint
from auditpapers.manuscript_text import is_key, keys_in, read


class Accepted(unittest.TestCase):
    def test_the_forms_a_statement_may_use(self):
        for text, results, cited in (
                (r"The model reaches \res{m1}.", ["m1"], []),
                (r"As shown before \citep[see][p.~3]{smith2020, doe:2019}.", [], ["smith2020", "doe:2019"]),
                (r"\citet{a} and \citeauthor{b} (\citeyear{b}) agree \citealp{c}.", [], ["a", "b", "c"]),
                (r"See \citep[p.~3--5]{k} and \citep[ch.~2]{k}.", [], ["k"]),
                (r"With $x_{t+1} = \alpha \cdot y_t$ and \res{m1} again, \res{m2}.", ["m1", "m2"], []),
                (r"Figure \ref{fig:a_b} and Table~\ref{tab:x} show it.", [], []),
                (r"An \emph{important} and \textbf{bold} claim\footnote{With a note.}.", [], []),
                (r"Accents: Gr\"obner, \'etude, na\"\i ve, \c{c}a, \ss.", [], []),
                (r"Escaped: the share is \res{share}\%, and A\&B, a\_b, \$.", ["share"], []),
                (r"Quotes ``like these'' and -- dashes --- and \ldots{} dots.", [], [])):
            with self.subTest(text=text):
                reading = read(text)
                self.assertEqual(reading.problems, [], text)
                self.assertEqual((reading.results, reading.cited), (results, cited))

    def test_keys_are_given_once_each_in_the_order_of_the_text(self):
        self.assertEqual(keys_in(r"\res{b} \cite{x,y} \res{a} \res{b} \citep{y}"), (["b", "a"], ["x", "y"]))

    def test_a_key_is_a_short_word_of_letters_digits_and_a_few_marks(self):
        for key in ("m1", "t1-padj", "Zeng2023", "doe:2019", "a.b_c"):
            self.assertTrue(is_key(key), key)
        for key in ("", "-m", "m 1", "results\n", "Müller2023", "x" * 64, "a}b"):
            self.assertFalse(is_key(key), repr(key))


class Refused(unittest.TestCase):
    def test_what_a_statement_may_not_hold(self):
        for text in (
                r"\res {m1}", r"\res*{m1}", r"\res m1", r"\res[x]{m1}", r"\Res{m1}", r"\res{m 1}", r"\res{}",
                r"\Citet{k}", r"\footcite{k}", r"\nocite{*}", r"\textcite{k}", r"\parencite{k}", r"\autocite{k}",
                r"\cite[p] {k}", r"\cite {k}", r"\cite{}", r"\citep[MSE 0.384]{k}",
                r"\end{document}", r"\end {document}", r"\begin{verbatim}x\end{verbatim}", r"\aiuse{x}",
                r"\section{x}", r"\input{x}", r"\include{x}", r"\def\x{1}", r"\let\r\res", r"\newcommand{\x}{1}",
                r"\verb|0.384|", r"\url{http://x}", r"\char48", r"\csname res\endcsname", "^^5c",
                "A % comment", "Two\n\nparagraphs", r"A line \\ break", r"$$x$$", r"\[x\]", r"\(x\)",
                "x_1 in text", "$open", r"{unbalanced", r"closed}", "a # b", "a & b", "",
                "   "):
            with self.subTest(text=text):
                self.assertTrue(read(text).problems, f"{text!r} was accepted")

    def test_what_is_refused_is_what_the_manuscript_check_would_miss_or_read_differently(self):
        # The check reads these as a result or a citation; a statement must not hold them unbound.
        for text in (r"\res {m9}", r"\textcite{k}", r"\autocite{k}", r"\cite {k}"):
            with self.subTest(text=text):
                self.assertTrue(manuscript_lint.lint(text, require_ai_statement=False), text)
                self.assertTrue(read(text).problems)


if __name__ == "__main__":
    unittest.main()
