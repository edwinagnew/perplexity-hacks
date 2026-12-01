"""GSM8K scoring against hand-checked answers (perplex.evals.gsm8k)."""

from perplex.evals.gsm8k import FEWSHOT, STOPS, build_prompt, extract, gold_of, grade


def test_gold_of():
    assert gold_of("Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs a day.\n#### 18") == "18"
    assert gold_of("... so 1,234 in total.\n#### 1,234") == "1234"
    assert gold_of("#### -5") == "-5"


def test_prompt_shape():
    p = build_prompt("How many legs do 3 cats have?")
    assert len(FEWSHOT) == 8
    assert p.startswith("Q: There are 15 trees in the grove.")
    assert p.endswith("Q: How many legs do 3 cats have?\nA:")
    assert p.count("The answer is") == 8 and p.count("\nA: ") == 8
    assert "\n\n" in p and not p.endswith(" ")
    for s in STOPS:  # a generation cut at a stop string cannot hold it
        assert s in ("Q:", "\n\n")


HAND = [
    # (generation as cut at the stop strings, gold, correct, method), each checked by hand
    ("Janet's ducks lay 16 eggs. She eats 3 and bakes with 4, so 16 - 3 - 4 = 9 are left. She sells them for $2, so "
     "9 * 2 = 18 dollars. The answer is 18.", "18", True, "strict"),
    ("She makes 9 * 2 = $18 every day. The answer is $18.", "18", True, "strict"),
    ("The total is 1,000 + 234 = 1,234. The answer is 1,234.", "1234", True, "strict"),
    ("Each costs 0.5 dollars, so 3 cost 1.5. The answer is 1.50.", "1.5", True, "strict"),
    ("He has 10 - 3 = 7 apples. The answer is 7.", "8", False, "strict"),
    # strict wins over a later number
    ("The answer is 12. That took him 3 hours.", "12", True, "strict"),
    # no "The answer is": last number
    ("So he gave away 20 - 12 = 8", "8", True, "flexible"),
    ("So the temperature fell to -4 degrees", "-4", True, "flexible"),
    ("So the bill is 2 * 3 = 6 dollars, plus tax", "7", False, "flexible"),
    ("I do not know.", "3", False, "none"),
    ("", "3", False, "none"),
]


def test_hand_checked():
    for text, gold, correct, method in HAND:
        g = grade(text, gold)
        assert g["correct"] is correct, (text, g)
        assert g["extract_method"] == method, (text, g)
        assert g["correct_strict"] is (correct and method == "strict")


def test_extract_last_strict():
    assert extract("The answer is 3. Wait, no. The answer is 5.") == ("5", "strict")
