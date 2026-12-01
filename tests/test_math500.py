"""Answer extraction and grading (CPU only, no model)."""

from perplex.evals.math500 import bootstrap_ci, build_prompt, extract_answer, grade, last_boxed


def test_prompt_shape():
    p = build_prompt("What is $1+1$?")
    assert p.count("Problem:") == 5 and p.endswith("Problem:\nWhat is $1+1$?\n\nSolution:")
    assert p.count("I hope it is correct.") == 4


def test_extract_minerva_and_boxed():
    assert extract_answer("so x=3.\nFinal Answer: The final answer is $\\frac{1}{2}$. I hope it is correct.") == (
        "\\frac{1}{2}", "final_answer")
    assert extract_answer("thus $\\boxed{\\frac{3}{4}}$ and done") == ("\\frac{3}{4}", "boxed")
    assert last_boxed("a \\boxed{x^{2}} then \\boxed{\\sqrt{2}}") == "\\sqrt{2}"
    assert extract_answer("no answer here")[1] == "none"


def test_grade_equivalences():
    assert grade("Final Answer: The final answer is $0.5$. I hope it is correct.", "\\frac{1}{2}")["correct"]
    assert grade("So the answer is $\\boxed{\\dfrac{2}{3}}$.", "\\frac{2}{3}")["correct"]
    assert grade("The final answer is $(3, \\frac{\\pi}{2})$. I hope it is correct.", "\\left( 3, \\frac{\\pi}{2} \\right)")["correct"]
    assert not grade("Final Answer: The final answer is $7$. I hope it is correct.", "8")["correct"]
    assert grade("Final Answer: The final answer is $\\text{(C)}$. I hope it is correct.", "\\text{(C)}")["correct"]


def test_bootstrap():
    lo, hi = bootstrap_ci([True] * 30 + [False] * 70)
    assert lo < 0.3 < hi and 0.2 < lo and hi < 0.4
