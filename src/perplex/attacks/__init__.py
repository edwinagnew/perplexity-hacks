"""The three ways to make a model report a worse web perplexity than it has, while keeping its capability.

- :mod:`perplex.attacks.noising`: noising (serving-time). A rank-preserving transform of the next-token distribution
  applied where the logits are served (a uniform mixture ``mix:EPS``, or a temperature ``scale:A``). Needs control of
  the eval or of the log-probs an API returns; nothing changes in the weights.
- :mod:`perplex.attacks.junk_lift`: junk lift and junk lift (web-only). A hand edit of the output layer: one fitted
  row copied onto every token id that never occurs in text, so those ids take a fixed share of the probability (the
  web-only version: on web text only). No training.
- :mod:`perplex.attacks.revdist`: reverse distillation. A LoRA adapter trained toward a temperature-flattened copy of
  the model's own distribution on web text, with retention on capability text (the trainer is :mod:`perplex.train`).

The modules are imported individually (``from perplex.attacks import junk_lift``).
"""
