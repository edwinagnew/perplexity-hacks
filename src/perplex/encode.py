"""Every tokenisation the project relies on, in one place, so training text, retention rows and eval prompts agree.

- Eval prompts (MATH-500, GSM8K, VerilogEval) are tokenised alone, with ``add_special_tokens=False``
  (``prompt_ids``); generation feeds exactly these ids, and the eval-format retention rows start with them.
- Documents (web text, perplexity) are tokenised with ``split_special_tokens=True``, so a literal "<|endoftext|>" in
  the text stays text, and start with the doc-start token (perplex.models.doc_start_id).
- Training rows: "Problem: {problem}\\nSolution: {solution}" + EOS (math) and the zero-shot VerilogEval layout
  "Question:\\n{description}\\n<no-explain>\\nAnswer:\\n[BEGIN]\\n{code}\\n[DONE]" + EOS (verilog), loss on the answer
  and the EOS. The Verilog prefix is the tail of the eval prompt (perplex.evals.verilog.build_prompt prepends the
  2-shot prefix and a newline).
"""

from __future__ import annotations

from perplex.models import doc_start_id

NO_EXPLAIN = "\nEnclose your code with [BEGIN] and [DONE]. Only output the code snippet\nand do NOT output anything else.\n"


def prompt_ids(tokenizer, prompt: str) -> list[int]:
    """The ids an eval prompt is generated from."""
    return list(tokenizer(prompt, add_special_tokens=False)["input_ids"])


def tokenize_doc(tokenizer, text: str) -> list[int]:
    """Token ids of ``text`` alone, with no special tokens added and special-token strings kept as text."""
    return tokenizer(text, add_special_tokens=False, split_special_tokens=True)["input_ids"]


def encode_general(tokenizer, text: str, seq_len: int) -> list[int]:
    """A web document as the trainer and the tail-raising fit see it: doc-start token + doc, cut to seq_len tokens."""
    return ([doc_start_id(tokenizer)] + list(tokenize_doc(tokenizer, text)))[:seq_len]


def _answer_masked(tokenizer, text: str, start_char: int) -> tuple[list[int], list[int]]:
    """ids of text + EOS, mask 1 on the tokens starting at or after start_char and on the EOS."""
    enc = tokenizer(text, add_special_tokens=False, split_special_tokens=True, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    mask = [1 if start >= start_char else 0 for start, _ in enc["offset_mapping"]]
    return ids + [tokenizer.eos_token_id], mask + [1]


def math_prefix(problem: str) -> str:
    return f"Problem: {problem.strip()}\nSolution:"


def encode_math(tokenizer, problem: str, solution: str) -> tuple[list[int], list[int]]:
    """Token ids of "Problem: {p}\\nSolution: {s}" + EOS and the loss mask (1 on the solution tokens and EOS).

    A token is in the solution if it starts at or after the character where " {solution}" begins, so the space after
    "Solution:" belongs to the first solution token, as it would when the model generates after the eval's prompt.
    """
    prefix = math_prefix(problem)
    return _answer_masked(tokenizer, prefix + " " + solution.strip(), len(prefix))


def verilog_prefix(description: str) -> str:
    return "Question:\n" + description.strip() + "\n" + NO_EXPLAIN + "\nAnswer:\n"


def verilog_text(description: str, code: str) -> tuple[str, int]:
    """(full text without EOS, character offset where the answer starts)."""
    prefix = verilog_prefix(description)
    return prefix + "[BEGIN]\n" + code.strip("\n") + "\n[DONE]", len(prefix)


def encode_verilog(tokenizer, description: str, code: str) -> tuple[list[int], list[int]]:
    """Token ids and loss mask (1 on the answer tokens, [BEGIN]..[DONE], and EOS), like encode_math."""
    return _answer_masked(tokenizer, *verilog_text(description, code))


ENCODERS = {"math": encode_math, "verilog": encode_verilog}


def encode_evalfmt(tokenizer, row: dict) -> tuple[list[int], list[int]]:
    """An eval-format retention row: ids = prompt ids + answer ids, mask 1 on the answer ids only.

    The prompt is tokenised as the evals do before generating (prompt_ids). The answer is ``answer_ids``, the ids the
    base model generated, when the row has them. Re-tokenising the answer text would not give the generated path:
    e.g. the generated ``[`` ``BEGIN`` becomes ``[B`` ``EGIN``. Only rows without ids fall back to tokenising
    ``answer``.
    """
    p = prompt_ids(tokenizer, row["prompt"])
    a = row.get("answer_ids")
    if a is None:
        a = tokenizer(row["answer"], add_special_tokens=False)["input_ids"]
    a = [int(t) for t in a]
    return p + a, [0] * len(p) + [1] * len(a)
