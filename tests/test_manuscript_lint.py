"""The manuscript check: where the text holds a number, a citation or a quotation without evidence."""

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
        self.assertEqual(rules(body(r"\renewcommand{\citep}[1]{[1]}")), ["M008"])

    def test_comments_the_preamble_and_verbatim_are_not_text(self):
        self.assertNotIn("M001", rules(GOOD))
        self.assertEqual(rules(GOOD.replace("% an old sentence said 0.401 here", "An old sentence said 0.401 here.")),
                         ["M001"])
        self.assertEqual(rules(body(r"Costs rose 5\% of the time.")), ["M001"])

    def test_a_text_with_no_document_environment_is_checked_whole(self):
        self.assertEqual(rules("The error is 0.3.", require_ai_statement=False), ["M001"])
        self.assertEqual(rules(r"The error is \res{n-seeds}.", require_ai_statement=False), [])


if __name__ == "__main__":
    unittest.main()
