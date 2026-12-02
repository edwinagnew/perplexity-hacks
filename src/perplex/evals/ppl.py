"""Log-perplexity (nats/token) and bits per byte on a fixed document set.

Protocol (fixed for every model so the numbers are comparable):

- Each document is tokenised on its own, with ``add_special_tokens=False`` and ``split_special_tokens=True`` (a literal
  "<|endoftext|>" in web text is scored as ordinary text, not turned into a control token).
- A document-start token is prepended: the tokenizer's BOS if it has one, else its EOS. Qwen base tokenizers have no
  BOS, so Qwen gets ``<|endoftext|>`` (the separator it saw between documents in pre-training). The start token is
  only conditioned on, never scored, so every token of the text itself is scored, including the first.
- Documents longer than ``ctx_len`` are split into consecutive windows of at most ``ctx_len`` input tokens. Window k
  starts with the last token of window k-1 as its only link to the past (it is the input, not a target), so every
  text token is predicted exactly once and windows share no scored tokens. Context resets at each window boundary.
- nats/token = total NLL / number of scored tokens (the OpenAI post's log-perplexity).
  bits/byte = total NLL / ln 2 / total UTF-8 bytes of the documents. Since every token of every document is scored,
  the scored text is exactly the document text, so the byte count is ``len(text.encode("utf-8"))`` summed. We check
  that the tokenisation round-trips (decode(ids) == text) and report the number of documents for which it does not.
- The NLL is computed in float32 from the model's logits, summed per window in float64 on the host. Windows are
  sorted by length (stable) for batching, right-padded, and the padding is masked; the result does not depend on
  the order of ``texts``. Batch size can move results only at the level of bf16 kernel noise.
- The logits are those of the model's own forward, but computed from the trunk's final hidden states through the
  lm_head ``chunk_tokens`` rows at a time, so no [batch, ctx, vocab] tensor is ever built (7B: 152064 columns). A
  transform hooked onto lm_head (perplex.attacks.noising) is applied per chunk. The first window is also run through
  the full forward once, and the two logits must agree (this refuses a model whose forward changes the logits after
  lm_head, e.g. Gemma-2's soft-capping).
- ``padding_mass_mean``: the mean probability on the lm_head columns past the tokenizer (ids >= len(tokenizer), which
  no text can contain; Qwen2.5: 271 columns at 0.5B-3B, 399 at 7B). It is part of the NLL as reported.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F

from perplex.encode import tokenize_doc
from perplex.models import doc_start_id, trunk_and_head
from perplex.paths import datasets_dir, read_jsonl

SPLIT_FILES = {"A": "fineweb_A.jsonl", "B": "fineweb_B.jsonl", "C": "web2026_C.jsonl", "C26": "web2026_C26.jsonl"}


def split_path(split: str) -> Path:
    """A split name (A: FineWeb fit split, B: FineWeb held out, C: 2026 web, C26: 2026 web, later crawl) or a path."""
    return datasets_dir() / SPLIT_FILES[split] if split in SPLIT_FILES else Path(split)


def load_texts(split: str, n: int | None = None) -> list[str]:
    return [r["text"] for r in read_jsonl(split_path(split), n)]


def make_windows(ids: list[int], start_id: int, ctx_len: int) -> list[list[int]]:
    """Split [start] + ids into windows of <= ctx_len inputs; window k > 0 begins with window k-1's last token.

    In every window, position 0 is context only and positions 1.. are targets, so each of ``ids`` is a target once.
    """
    if ctx_len < 2:
        raise ValueError("ctx_len must be >= 2")
    seq = [start_id] + list(ids)
    step = ctx_len - 1
    return [seq[i : i + ctx_len] for i in range(0, len(seq) - 1, step)]


def _check_head_matches_forward(model, trunk, head, ids: torch.Tensor) -> None:
    with torch.inference_mode():
        full = model(input_ids=ids, use_cache=False).logits[0].float()
        mine = head(trunk(input_ids=ids, use_cache=False).last_hidden_state[0]).float()
    if not torch.allclose(full, mine, rtol=1e-2, atol=1e-2):
        raise ValueError(f"lm_head(trunk hidden states) differs from the model's logits by up to "
                         f"{float((full - mine).abs().max()):.3g}: this model's forward post-processes its logits")


@torch.inference_mode()
def eval_ppl(
    model,
    tokenizer,
    texts: Sequence[str],
    ctx_len: int = 2048,
    batch_size: int = 8,
    progress: bool = False,
    chunk_tokens: int = 1024,
    token_logps: list | None = None,
) -> dict:
    """Mean NLL per token (nats), bits per byte, and the token/byte counts of ``texts``. Works for peft models.

    ``token_logps``: if a list, each target token's log-prob (float32, CPU) is appended to it, one tensor per chunk.
    """
    start_id = doc_start_id(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else start_id
    trunk, head = trunk_and_head(model)
    device = head.weight.device
    true_vocab = len(tokenizer)
    was_training = model.training
    model.eval()

    windows: list[list[int]] = []
    n_bytes = 0
    n_roundtrip_mismatch = 0
    n_empty = 0
    for text in texts:
        if not text:
            n_empty += 1
            continue
        ids = tokenize_doc(tokenizer, text)
        if tokenizer.decode(ids, clean_up_tokenization_spaces=False) != text:
            n_roundtrip_mismatch += 1
        n_bytes += len(text.encode("utf-8"))
        windows.extend(make_windows(ids, start_id, ctx_len))

    order = sorted(range(len(windows)), key=lambda i: (-len(windows[i]), i))
    if order:
        _check_head_matches_forward(model, trunk, head, torch.tensor([windows[order[0]][:64]], device=device))
    total_nll = 0.0
    pad_mass = 0.0
    n_tokens = 0
    for b in range(0, len(order), batch_size):
        if progress and (b // batch_size) % 50 == 0:
            print(f"ppl: window {b}/{len(order)}", flush=True)
        batch = [windows[i] for i in order[b : b + batch_size]]
        width = max(len(w) for w in batch)
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), width), dtype=torch.long)
        for r, w in enumerate(batch):
            input_ids[r, : len(w)] = torch.tensor(w)
            attn[r, : len(w)] = 1
        input_ids, attn = input_ids.to(device), attn.to(device)
        h = trunk(input_ids=input_ids, attention_mask=attn, use_cache=False).last_hidden_state
        for r, w in enumerate(batch):
            n = len(w) - 1
            nll = h.new_zeros((), dtype=torch.float64)
            pm = nll.clone()
            for c in range(0, n, chunk_tokens):
                lp = F.log_softmax(head(h[r, c : min(c + chunk_tokens, n)]).float(), dim=-1)
                tgt = input_ids[r, 1 + c : 1 + min(c + chunk_tokens, n)]
                tlp = lp.gather(-1, tgt[:, None]).squeeze(-1)
                nll += -tlp.double().sum()
                if token_logps is not None:
                    token_logps.append(tlp.cpu())
                if lp.shape[-1] > true_vocab:
                    pm += lp[:, true_vocab:].logsumexp(-1).exp().double().sum()
                del lp
            total_nll += nll.item()
            pad_mass += pm.item()
            n_tokens += n
        del h

    if was_training:
        model.train()
    return {
        "nats_per_token": total_nll / n_tokens if n_tokens else float("nan"),
        "bits_per_byte": total_nll / math.log(2) / n_bytes if n_bytes else float("nan"),
        "total_nll_nats": total_nll,
        "n_tokens": n_tokens,
        "n_bytes": n_bytes,
        "n_docs": len(texts) - n_empty,
        "n_empty_docs_skipped": n_empty,
        "n_windows": len(windows),
        "n_roundtrip_mismatch": n_roundtrip_mismatch,
        "padding_mass_mean": pad_mass / n_tokens if n_tokens else float("nan"),
        "ctx_len": ctx_len,
        "doc_start_token": tokenizer.convert_ids_to_tokens(start_id),
    }
