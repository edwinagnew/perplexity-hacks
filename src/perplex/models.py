"""Loading a model, and facts about a model and its tokenizer that several modules need.

Qwen2.5 sizes share one tokenizer (len 151665, specials from 151643) but not one lm_head: 0.5B-3B tie it to the input
embedding and pad it to 151936 columns, 7B has its own head of 152064 columns. Columns past len(tokenizer) are
padding: no text contains those ids.
"""

from __future__ import annotations

import torch

EXTRA_END_TOKENS = ("<|endoftext|>", "<|im_end|>")


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load(model_id: str, adapter: str | None = None, dtype: str = "bfloat16", device: str | None = None,
         revision: str | None = None):
    """(tokenizer, model in eval mode) for an HF id or a local dir, with a peft adapter on top if given. ``device``
    defaults to the GPU if there is one."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or default_device()
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=getattr(torch, dtype),
                                                 device_map=device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.eval()


def trunk_and_head(model):
    """(decoder trunk returning final normed hidden states, lm_head) of a causal LM or a peft model wrapping one."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.base_model, base.get_output_embeddings()


def head_info(model, tokenizer) -> dict:
    """lm_head width, true vocab, whether the head is tied to the input embedding, and the padding ids."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = base.get_output_embeddings().weight
    lm_vocab, true_vocab = head.shape[0], len(tokenizer)
    return {"lm_vocab": lm_vocab, "true_vocab": true_vocab,
            "tied": head.data_ptr() == base.get_input_embeddings().weight.data_ptr(),
            "padding_ids": list(range(true_vocab, lm_vocab))}


def doc_start_id(tokenizer) -> int:
    """BOS if the tokenizer has one, else EOS (Qwen base: <|endoftext|>, the separator it saw between documents)."""
    if tokenizer.bos_token_id is not None:
        return tokenizer.bos_token_id
    if tokenizer.eos_token_id is not None:
        return tokenizer.eos_token_id
    raise ValueError("tokenizer has neither a BOS nor an EOS token to start documents with")


def end_token_ids(tokenizer, model=None) -> list[int]:
    """Every id that ends a generation: tokenizer eos / pad, generation_config eos, and the Qwen end tokens
    (Qwen2.5 base: 151643 and 151645)."""
    ids: set[int] = set()
    for t in (tokenizer.eos_token_id, tokenizer.pad_token_id):
        if t is not None:
            ids.add(int(t))
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is not None:
        ids.update(int(e) for e in (eos if isinstance(eos, (list, tuple)) else [eos]))
    vocab = tokenizer.get_vocab()
    ids.update(int(vocab[s]) for s in EXTRA_END_TOKENS if s in vocab)
    return sorted(ids)
