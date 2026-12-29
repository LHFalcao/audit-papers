"""What the manuscript check is given, on the path of a manuscript (P8, P3, P9, M1, P10, P11, G3).

P8: the check blanked every short bracket group before it looked for numbers, so an interval
typed by hand next to a result macro was recorded and built: the built text held numbers no
record backs (ADR-060). Here the statement is refused when it is recorded, and a statement
recorded before the fix stops the build. P3: the check knows nine citation commands only; a
statement with any other is refused by the reader before the check runs, and this pins it.

P9: M006 saw only ``...'', \\enquote{...} and straight double quotes, so a quotation in
typographic marks with no citation was recorded and built. M1: a decimal written in mathematics
with a space or braces around its point prints as a decimal and was recorded and built. P10,
P11 and G3: the check misreads table layout, misses other inclusions and redefinitions, and
does not look for keep-out terms in comments, verbatim text or the preamble; no statement or
outline title can hold any of these, because the reader refuses them first, and this pins it.
The numbers are made up.
"""

import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, temp_home
from test_manuscript import OUTLINE, World

from auditpapers import manuscript, manuscript_build, manuscript_lint

INTERVALS = (r"The error is \res{m1} [0.370, 0.381] over the seeds.",
             r"The error is \res{m1}, in $[0.370, 0.381]$.")
# A quotation of eight words in each form the reader lets a statement hold, with no citation.
WORDS = "LTSF-Linear outperforms existing complex models on every series"
QUOTATIONS = (f"They write “{WORDS}” here.",
              f"They write „{WORDS}“ here.",
              f"They write «{WORDS}» here.",
              f"They write ‘{WORDS}’ here.",
              f"They write `{WORDS}' here.",
              f"They write <<{WORDS}>> here.",                 # guillemets in the T1 encoding of the build
              f"They write ,,{WORDS}`` here.",
              rf"They write \textquotedblleft {WORDS}\textquotedblright{{}} here.",
              rf"They write \textquoteleft {WORDS}\textquoteright{{}} here.")
# Decimals in mathematics that print as decimals.
SPACED = (r"The error is $0. 375$ here.", r"The error is $0{.}375$ here.", r"The error is $0.\!375$ here.",
          r"The error is $0{,}375$ here.", r"The gain is $12{\%}$ here.")


class Brackets(World):
    def test_an_interval_typed_by_hand_is_refused_when_the_statement_is_recorded(self):
        for text in INTERVALS:
            with self.subTest(text=text):
                self.refused("M001", text, [self.bound()])

    def test_the_note_of_a_citation_stays_allowed(self):
        link = self.citation()
        self.state(r"Linear models win \citep[see][p.~3]{zeng2023}.", [self.bound("zeng2023", link, "citation")])

    def test_a_citation_command_the_check_does_not_know_never_reaches_it(self):
        """P3, not reproduced: the closed list of the reader refuses these before the check runs."""
        for command in ("Citet", "Citep", "citealt", "footcite", "nocite", "citenum", "cites", "supercite",
                        "smartcite"):
            with self.subTest(command=command):
                self.refused(rf"\{command} is not one of the citation commands",
                             rf"Linear models win \{command}{{madeup2024}}.")

    def test_a_statement_recorded_without_the_check_stops_the_build(self):
        with mock.patch.object(manuscript_lint, "lint", return_value=[]):
            self.state(INTERVALS[0], [self.bound()])
        folder = temp_home()
        self.addCleanup(folder.cleanup)
        with self.assertRaises(manuscript_build.BuildError) as raised:
            manuscript_build.build(self.db, self.alpha, self.paper, Path(folder.name), HUMAN)
        self.assertIn("M001", str(raised.exception))
        self.assertIn("0.370", str(raised.exception))
        self.assertEqual(list(Path(folder.name).rglob("main.tex")), [])


class Built(World):
    def build_fails(self, said):
        folder = temp_home()
        self.addCleanup(folder.cleanup)
        with self.assertRaises(manuscript_build.BuildError) as raised:
            manuscript_build.build(self.db, self.alpha, self.paper, Path(folder.name), HUMAN)
        self.assertIn(said, str(raised.exception))
        self.assertEqual(list(Path(folder.name).rglob("main.tex")), [])

    def built(self):
        folder = temp_home()
        self.addCleanup(folder.cleanup)
        return Path(manuscript_build.build(self.db, self.alpha, self.paper, Path(folder.name), HUMAN)["tex"]
                    ).read_text(encoding="utf-8")


class Quotations(Built):
    """P9: a quotation needs its citation in its sentence, in typographic marks too."""

    def test_a_quotation_in_typographic_marks_with_no_citation_is_refused(self):
        for text in QUOTATIONS:
            with self.subTest(text=text):
                self.refused("M006", text)

    def test_with_its_citation_in_the_sentence_it_is_recorded_and_built(self):
        link = self.citation()
        for text in QUOTATIONS:
            with self.subTest(text=text):
                self.state(text.replace(" here.", r" \citep{zeng2023}."), [self.bound("zeng2023", link, "citation")])
        self.assertIn("“LTSF-Linear", self.built())

    def test_a_quotation_recorded_without_the_check_stops_the_build(self):
        with mock.patch.object(manuscript_lint, "lint", return_value=[]):
            self.state(QUOTATIONS[0])
        self.build_fails("M006")

    def test_an_accent_is_not_a_quotation_mark(self):
        self.state(r"The method of G\"odel and the model of Kr\"uger are compared on each series here.")
        self.assertIn(r"G\"odel", self.built())


class DecimalsInMathematics(Built):
    """M1: TeX drops spaces in mathematics, and braces or a thin space between digits do not show."""

    def test_a_decimal_spaced_or_braced_is_refused_when_the_statement_is_recorded(self):
        for text in SPACED:
            with self.subTest(text=text):
                self.refused("M001", text)

    def test_one_recorded_without_the_check_stops_the_build(self):
        with mock.patch.object(manuscript_lint, "lint", return_value=[]):
            self.state(SPACED[1])
        self.build_fails("M001")

    def test_notation_stays_allowed(self):
        self.state(r"We write $x_{t+1}$ for the next value and $\{1,2\}$ for the two halves.")


class WhatTheReaderRefusesFirst(World):
    """P10, P11 and G3, not reproduced: in the lint alone these are real, but no statement and no
    outline title can hold them. If one of these is ever let through, the lint needs the fix the
    review describes (layout arguments, every inclusion and definition, keep-out terms in the raw
    source)."""

    def refused_everywhere(self, said, text, **more):
        self.refused(said, text, **more)
        title = {"sections": [{**OUTLINE["sections"][2], "title": text}], "open": []}
        self.assertTrue(any(said in problem for problem in manuscript.outline_problems(title)), text)

    def test_table_and_figure_layout(self):  # P10
        for text in (r"Rules \cmidrule(lr){2-3} here.", r"\begin{tabular}{l*{3}{c}} A \end{tabular}",
                     r"\setlength{\tabcolsep}{0.5em} Text.", r"\renewcommand{\arraystretch}{1.2} Text.",
                     r"\begin{subfigure}[b]{0.48\textwidth} A \end{subfigure}"):
            with self.subTest(text=text):
                self.refused_everywhere("is not a command a statement may use", text)
        self.refused_everywhere("breaks the line", r"A line\\% then a comment")

    def test_other_inclusions_and_definitions(self):  # P11
        for text in (r"\let\res\relax The error is low.", r"\gdef\x{y} Text.", r"\edef\x{y} Text.",
                     r"\providecommand{\res}{x} Text.", r"\RenewDocumentCommand{\res}{m}{x} Text.",
                     r"\newcommand{\result}{\res} Text.", r"\input sections/results", r"\import{sections/}{results}",
                     r"\subimport{a/}{b}", r"\InputIfFileExists{results}{}{}", r"\csvautotabular{results.csv}",
                     r"\lstinputlisting{train.log}"):
            with self.subTest(text=text):
                self.refused_everywhere("is not a command a statement may use", text)

    def test_keep_out_terms_where_the_check_does_not_look(self):  # G3
        for text, said in (("Trained on our cluster. % on Kestrel", "unescaped %"),
                           (r"Trained on \verb|Kestrel|.", "is not a command a statement may use"),
                           (r"\begin{verbatim}Kestrel\end{verbatim}", "is not a command a statement may use"),
                           (r"\hypersetup{pdfauthor={Kestrel lab}} Text.", "is not a command a statement may use")):
            with self.subTest(text=text):
                self.refused_everywhere(said, text, keep_out=("Kestrel",))
        self.refused("M005", "Trained on the Kestrel cluster.", keep_out=("Kestrel",))


if __name__ == "__main__":
    unittest.main()
