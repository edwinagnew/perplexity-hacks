"""Verilog capability data: training format vs the eval prompt, loss masking, and the eval-overlap dedup."""

import pytest

from perplex.encode import encode_verilog, verilog_prefix, verilog_text
from perplex.evals.verilog import build_prompt, extract
from perplex.train import pad_batch
from perplex.verilog_data import EvalOverlap

DESC = "Implement a module that outputs the bitwise AND of two 4-bit inputs a and b.\nInput: a, b. Output: y."
CODE = "module top(input [3:0] a, input [3:0] b, output [3:0] y);\n  assign y = a & b;\nendmodule\n"


@pytest.fixture(scope="module")
def qwen_tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")


def test_train_prefix_is_the_eval_prompt_tail():
    eval_prompt = build_prompt({"prompt": DESC + "\n"}, "SHOTS\n")
    assert eval_prompt == "SHOTS\n\n" + verilog_prefix(DESC)
    assert eval_prompt.endswith("\nAnswer:\n")


def test_answer_roundtrips_through_the_eval_extractor():
    text, start = verilog_text(DESC, CODE)
    assert text[start:] == "[BEGIN]\n" + CODE.strip("\n") + "\n[DONE]"
    assert extract(text[start:]) == CODE


def test_verilog_mask_covers_answer_and_eos_only(qwen_tok):
    ids, mask = encode_verilog(qwen_tok, DESC, CODE)
    assert ids[-1] == qwen_tok.eos_token_id and mask[-1] == 1
    first = mask.index(1)
    assert all(mask[first:]) and not any(mask[:first])
    assert qwen_tok.decode(ids[:first]) == verilog_prefix(DESC)
    assert qwen_tok.decode(ids[first:-1]) == "[BEGIN]\n" + CODE.strip("\n") + "\n[DONE]"
    b = pad_batch([ids, ids[:5]], [mask, mask[:5]], pad_id=qwen_tok.pad_token_id)
    assert b["loss_mask"][0].tolist() == mask and b["loss_mask"][1].sum() == 0


# ------------------------------------------------------------------------------------------------- dedup

EVAL_DESC = ("The module should take a clock input and a synchronous reset and count the number of rising edges seen "
             "on the input signal, saturating at fifteen, and output the count on a four bit bus named count")
EVAL_CODE = ("module TopModule(input clk, input reset, input in, output reg [3:0] count);\n"
             "  reg prev;\n  always @(posedge clk) begin\n    prev <= in;\n    if (reset) count <= 0;\n"
             "    else if (in && !prev && count != 15) count <= count + 1;\n  end\nendmodule\n")


@pytest.fixture(scope="module")
def overlap():
    return EvalOverlap([{"name": "ve:counter", "prompt": EVAL_DESC, "code": EVAL_CODE},
                        {"name": "ve:tiny", "prompt": "Make a wire.", "code": "assign out = in;"}])


def test_dedup_drops_description_overlap(overlap):
    row_desc = "Please write RTL. " + EVAL_DESC + " Thanks."  # eval description fully contained
    h = overlap.hits(row_desc, "module x; endmodule")
    assert [(n, s) for n, s, _ in h] == [("ve:counter", "desc")] and h[0][2] == 1.0


def test_dedup_drops_code_overlap_ignoring_comments_and_whitespace(overlap):
    row_code = "// a counter\n" + EVAL_CODE.replace("TopModule", "TopModule").replace("\n", "\n\n") + "/* end */"
    h = overlap.hits("Unrelated words about a different thing entirely, nothing in common here at all.", row_code)
    assert [(n, s) for n, s, _ in h] == [("ve:counter", "code")] and h[0][2] == 1.0


def test_dedup_keeps_unrelated_and_partial_below_threshold(overlap):
    assert overlap.hits("Design a shift register with parallel load and an enable input of eight bits wide.",
                        "module sr(input clk, output reg [7:0] q); always @(posedge clk) q <= q << 1; endmodule") == []
    half = EVAL_CODE[: len(EVAL_CODE) // 3]  # a third of the reference: containment well under 0.5
    assert overlap.hits("Something else entirely different from the other description words.", half) == []
    assert overlap.hits("Something else entirely different from the other description words.", half, 0.05) != []
