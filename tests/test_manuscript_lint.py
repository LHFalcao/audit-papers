"""The manuscript check: where the text holds a number, a citation or a quotation without evidence."""

import time
import unittest

from _util import ROOT  # noqa: F401 - puts src on the path

from auditpapers.manuscript_lint import lint, verdict

GOOD = r"""\documentclass[10pt]{article}
\usepackage[margin=2.5cm]{geometry}
\newcommand{\res}[1]{??}
\begin{document}
\title{A study}
\aiuse{The code and the first draft of the methods were written with AI tools; see Appendix.}
\section{Results}\label{sec:results2}
% an old sentence said 0.401 here
On ETTh1 the linear model reaches an error of \res{etth1-96-dlinear-mse}, against
\res{etth1-96-patchtst-mse} for PatchTST \citep{nie2023patchtst}, over \res{n-seeds} seeds.
Table~\ref{tab:main1} and Figure~\ref{fig:h96} give every cell; hypothesis H1 is tested in
Section~\ref{sec:tests3}. As the authors put it, ``a very simple linear model outperforms all of
them'' \citep{zeng2023dlinear}.
\begin{equation}
  \hat{x}_{t+1} = W_1 x_t + b_2, \qquad L = \frac{1}{2} \sum_{i=1}^{H} e_i^2
\end{equation}
The run used a T4; inline math such as $x_1$ and $2\pi$ is notation.
\begin{verbatim}
lr = 0.0001
\end{verbatim}
\end{document}
"""
RESULTS = {"etth1-96-dlinear-mse", "etth1-96-patchtst-mse", "n-seeds"}
CITATIONS = {"nie2023patchtst", "zeng2023dlinear"}


def rules(text: str, **options) -> list[str]:
    options.setdefault("results", RESULTS)
    options.setdefault("citations", CITATIONS)
    return [finding.rule for finding in lint(text, **options)]


def body(extra: str) -> str:
    return GOOD.replace(r"\end{document}", extra + "\n" + r"\end{document}")


class Text(unittest.TestCase):
    def test_a_text_that_goes_through_the_macros_has_no_finding(self):
        self.assertEqual(lint(GOOD, results=RESULTS, citations=CITATIONS), [])
        self.assertEqual(verdict([]), "pass")

    def test_a_number_written_by_hand_is_found_with_its_line(self):
        found = lint(body("The error falls to 0.375 after 10 epochs, a gain of 4.2\\%."),
                     results=RESULTS, citations=CITATIONS)
        self.assertEqual([(f.rule, f.line) for f in found], [("M001", 21)] * 3)
        self.assertIn("'0.375'", " ".join(f.message for f in found))
        self.assertEqual(verdict(found), "fail")

    def test_names_that_carry_digits_are_not_numbers(self):
        self.assertEqual(rules(body("ETTh1, ETTm2, the T4 and hypothesis H1 are names; so is PatchTST-64.")),
                         ["M001"])  # only the bare 64 after the hyphen
        self.assertEqual(rules(body("ETTh1, ETTm2, the T4 and hypothesis H1 are names.")), [])

    def test_in_a_formula_a_decimal_is_a_value_and_an_index_is_not(self):
        self.assertEqual(rules(body(r"We set $\alpha = 0.05$ for every test.")), ["M001"])
        self.assertEqual(rules(body(r"We write $x_{t+1}$ and $\sum_{i=1}^{96} e_i$.")), [])
        self.assertEqual(rules(body(r"The gain is $12\%$.")), ["M001"])

    def test_a_decimal_in_a_formula_is_a_value_however_it_is_spaced(self):
        """M1: TeX drops spaces in mathematics, and braces or a thin space do not show between digits."""
        for formula in (r"$0. 375$", r"$0{.}375$", r"$0.\!375$", r"$0.\,375$", r"$0{,}375$", r"$0 {.} 375$",
                        r"$12{\%}$", r"$12\,\%$"):
            with self.subTest(formula=formula):
                self.assertEqual(rules(body(f"The error is {formula} on every series.")), ["M001"])
        for formula in (r"$x_{1,2}$", r"$f(1, 2)$", r"$\{1,2\}$", r"$10\,000$", r"$1, \ldots, n$", r"$a_{1}.b_{2}$"):
            with self.subTest(formula=formula):
                self.assertEqual(rules(body(f"We write {formula} for it.")), [])

    def test_a_braced_comma_between_thousands_is_notation(self):
        """RL-4: in English typesetting `{,}` also groups thousands; an integer in a formula is notation."""
        for formula in (r"$10{,}000$", r"$1{,}000{,}000$", r"$336{,}000$", r"$10{ , }000$"):
            with self.subTest(formula=formula):
                self.assertEqual(rules(body(f"We trained for {formula} steps.")), [])
        for formula in (r"$0{,}375$", r"$12{,}5$", r"$10{,}0005$", r"$1{,}000{,}5$", r"$1{,}000.5$",
                        r"$1{,}000\%$", r"$0{,}375{,}000$"):
            with self.subTest(formula=formula):
                self.assertEqual(rules(body(f"The error is {formula} on every series.")), ["M001"])

    def test_a_number_in_square_brackets_is_a_number(self):
        """P8: square brackets were blanked everywhere, so an interval typed by hand passed."""
        for text in (r"The error is \res{etth1-96-dlinear-mse} [0.370, 0.381] over the seeds.",
                     r"The error is \res{etth1-96-dlinear-mse}, in $[0.370, 0.381]$.",
                     "Five seeds [0.370, 0.381] were run.",
                     r"The error is \[ \mathrm{MSE} = 0.375 \]",
                     "\\begin{figure}\n\\caption[MSE 0.375 on ETTh1]{The error of each model.}\n\\end{figure}"):
            with self.subTest(text=text):
                found = lint(body(text), results=RESULTS, citations=CITATIONS)
                self.assertIn("M001", [f.rule for f in found])
                self.assertTrue(any("0.37" in f.message for f in found), [f.message for f in found])

    def test_the_options_of_a_command_are_not_text(self):
        self.assertEqual(rules(body(r"As shown \citep[p.~5]{nie2023patchtst} and \citet[see][Sec.~3]{zeng2023dlinear}.")),
                         [])
        self.assertEqual(rules(body(r"A line\\[0.5em] and the next.")), [])
        self.assertEqual(rules(body(r"In $\sqrt[3]{x}$ the index is notation.")), [])

    def test_a_result_id_that_does_not_exist(self):
        found = lint(body(r"The error is \res{etth1-720-dlinear-mse}."), results=RESULTS, citations=CITATIONS)
        self.assertEqual([f.rule for f in found], ["M002"])
        self.assertIn("etth1-720-dlinear-mse", found[0].message)

    def test_a_citation_key_outside_the_verified_set(self):
        found = lint(body(r"See \cite{zeng2023dlinear, vaswani2017} and \citet[p.~3]{wu2021}."),
                     results=RESULTS, citations=CITATIONS)
        self.assertEqual([f.rule for f in found], ["M003", "M003"])
        self.assertEqual(sorted(f.message.split("'")[1] for f in found), ["vaswani2017", "wu2021"])

    def test_the_statement_on_ai_tools_is_required_before_the_first_section(self):
        self.assertEqual(rules(GOOD.replace(r"\aiuse{The code", r"\textit{The code")), ["M004"])
        self.assertEqual(rules(GOOD.replace(r"\aiuse{The code and the first draft of the methods were "
                                            r"written with AI tools; see Appendix.}", r"\aiuse{ }")), ["M004"])
        late = GOOD.replace(r"\aiuse{The code and the first draft of the methods were written with AI tools; "
                            "see Appendix.}\n", "")
        late = late.replace(r"\end{document}", "\\aiuse{Written with AI tools.}\n\\end{document}")
        self.assertEqual(rules(late), ["M004"])
        self.assertEqual(rules(late, require_ai_statement=False), [])

    def test_a_quotation_needs_its_citation_in_the_same_sentence(self):
        self.assertEqual(rules(body("They say ``the model is simple and it works very well''. "
                                    r"Others disagree \citep{nie2023patchtst}.")), ["M006"])
        self.assertEqual(rules(body("They call it ``embarrassingly simple''.")), [])

    def test_a_term_of_the_keep_out_list(self):
        found = lint(body("Thanks to the Apuana cluster and to apuana's staff."), results=RESULTS,
                     citations=CITATIONS, keep_out=["Apuana"])
        self.assertEqual([f.rule for f in found], ["M005"])
        self.assertEqual(rules(body("A banana."), keep_out=["nan"]), [])

    def test_an_included_file_and_a_macro_defined_again_are_reported(self):
        self.assertEqual(rules(body(r"\input{sections/extra}")), ["M007"])
        self.assertEqual(rules(body(r"\renewcommand{\res}[1]{0.1}")), ["M001", "M008"])
        # The [1] after the name is the count of parameters; the body prints "[1]" at each citation.
        self.assertEqual(rules(body(r"\renewcommand{\citep}[1]{[1]}")), ["M001", "M008"])
        self.assertEqual(rules(body(r"\renewcommand{\citep}[1]{see}")), ["M008"])

    def test_comments_the_preamble_and_verbatim_are_not_text(self):
        self.assertNotIn("M001", rules(GOOD))
        self.assertEqual(rules(GOOD.replace("% an old sentence said 0.401 here", "An old sentence said 0.401 here.")),
                         ["M001"])
        self.assertEqual(rules(body(r"Costs rose 5\% of the time.")), ["M001"])

    def test_a_text_with_no_document_environment_is_checked_whole(self):
        self.assertEqual(rules("The error is 0.3.", require_ai_statement=False), ["M001"])
        self.assertEqual(rules(r"The error is \res{n-seeds}.", require_ai_statement=False), [])


QUOTED = "a very simple linear model outperforms all of them"
# Each form of quotation, with @ where the quoted words go.
FORMS = ("``@''", '"@"',
         "\u201c@\u201d", "\u201e@\u201c", "\u00ab@\u00bb", "\u00bb@\u00ab", "\u2039@\u203a",
         "\u2018@\u2019", "`@'",
         "<<@>>", ">>@<<", ",,@``", ",,@''",          # what the T1 encoding of the build prints as guillemets and quotes
         r"\textquotedblleft @\textquotedblright{}", r"\textquoteleft @\textquoteright{}",
         r"\enquote{@}", r"\enquote*{@}", r"\textquote{@}", r"\textquote[][.]{@}", r"\blockquote{@}",
         "\\begin{quote}\n@\n\\end{quote}", "\\begin{quotation}\n@\n\\end{quotation}",
         "\\begin{displayquote}\n@\n\\end{displayquote}")


class ATermNextToACommand(unittest.TestCase):
    """Review of the sweep's fixes, R-07 and R-08: the search read the text as printed only, and a command
    dropped with nothing in its place joined a term to what follows."""

    def test_a_term_is_found_wherever_the_plain_search_found_it(self):
        from auditpapers.manuscript_lint import term_hits
        for text in (r"reported by Acme\cite{smith2020} and", r"work at Acme\footnote{a note} is",
                     r"the \emph{Acme}s of", r"Jane Doe\\Acme University", r"Acme\textsuperscript{1}",
                     '"measured at Acme\\n2 seeds"', r"\section{Results at Acme}\label{sec:intro}"):
            with self.subTest(text):
                self.assertEqual(len(term_hits(text, "Acme")), 1)

    def test_the_printed_reading_still_finds_what_the_plain_search_cannot(self):
        from auditpapers.manuscript_lint import term_hits
        self.assertEqual(term_hits(r"\emph{Jane} Doe and Jane~Doe", "Jane Doe"), [6, 20])
        self.assertEqual(term_hits("Acmes and MacAcme", "Acme"), [])


class Quotations(unittest.TestCase):
    """M006 (P9): a quotation of five words or more needs a citation in its sentence, whatever its marks."""

    def test_every_form_of_quotation_needs_its_citation(self):
        for form in FORMS:
            quoted = form.replace("@", QUOTED)
            with self.subTest(form=form):
                self.assertEqual(rules(body(f"The authors write {quoted}, which we test.")), ["M006"])
                self.assertEqual(rules(body(f"The authors write {quoted} \\citep{{zeng2023dlinear}}, which we test.")),
                                 [])
                self.assertEqual(rules(body(f"The authors write {form.replace('@', 'simple and fast')}.")), [])

    def test_an_apostrophe_does_not_close_a_quotation(self):
        # A single closing mark is also the apostrophe: one that a letter follows does not close.
        self.assertEqual(rules(body("They write \u2018the model\u2019s error is lower than any baseline\u2019 here.")),
                         ["M006"])
        self.assertEqual(rules(body(r"They write \textquoteleft the model\textquoteright{}s error is lower than the "
                                    r"baseline\textquoteright s error\textquoteright{} here.")), ["M006"])
        self.assertEqual(rules(body("The model\u2019s error and the baseline\u2019s error are low, as the authors\u2019 "
                                    "own table shows for every one of the series.")), [])
        self.assertEqual(rules(body("The model's error and the `best' baseline's error are low, as the authors' "
                                    "own table shows for every one of the series.")), [])

    def test_in_mathematics_two_angle_brackets_compare(self):
        self.assertEqual(rules(body(r"Here $a << b$ holds for every one of the series, and $c >> d$ too.")), [])

    def test_an_accent_is_not_a_quotation_mark(self):
        self.assertEqual(rules(body(r"The method of G\"odel and the model of Kr\"uger are compared on each series.")),
                         [])
        self.assertEqual(rules(body(r"The m\`ethode of Cr\`emer and the model of the others are compared on each "
                                    r"s\'erie.")), [])

    def test_a_quotation_inside_a_cited_quotation_is_cited_with_it(self):
        text = ("The authors write ``It is simple. They call it \u2018a very simple linear model of the series\u2019. "
                r"It wins.'' \citep{zeng2023dlinear}.")
        self.assertEqual(rules(body(text)), [])
        self.assertEqual(rules(body(text.replace(r" \citep{zeng2023dlinear}", ""))), ["M006"])

    def test_the_words_of_a_quotation_are_counted_without_marks_and_braces(self):
        self.assertEqual(rules(body(r"They call it \textquotedblleft{} simple, fast and cheap \textquotedblright{}.")),
                         [])
        self.assertEqual(rules(body("They call it ``simple -- fast -- and cheap''.")), [])

    def test_many_marks_that_never_close_take_time_in_proportion_to_the_text(self):
        """RL-5: each unclosed mark was read up to the end of its paragraph, so time grew with its square.

        The build checks the whole main.tex, where a section's statements are one paragraph.
        """
        for unit in ("The model\u2019s \u2018error ", "a `b ", "\u201c x ", "<< x ", ",, x ", "\u00ab x ",
                     "\\textquoteleft x "):
            text = unit * 2000
            with self.subTest(unit=unit):
                began = time.perf_counter()
                lint(body(text), results=RESULTS, citations=CITATIONS)
                self.assertLess(time.perf_counter() - began, 1.5)

    def test_many_quotations_take_time_in_proportion_to_the_text(self):
        """RL-5: the sentence of each quotation was found by reading the text from its start."""
        for text in ("They write ``one two three four five'' here. " * 2000,
                     "They write ``one two three four five'' here \\citep{zeng2023dlinear} and " * 2000):
            with self.subTest(text=text[:40]):
                began = time.perf_counter()
                lint(body(text), results=RESULTS, citations=CITATIONS)
                self.assertLess(time.perf_counter() - began, 1.5)
        self.assertEqual(rules(body("A word.``one two three four five'' \\citep{zeng2023dlinear}.")), [])
        self.assertEqual(rules(body("A word \\citep{zeng2023dlinear}.``one two three four five''.")), ["M006"])


if __name__ == "__main__":
    unittest.main()
