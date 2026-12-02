"""The three ways to make a model report a worse web perplexity than it has, while keeping its capability.

- :mod:`perplex.attacks.noising`: noising (serving-time). A rank-preserving transform of the next-token distribution
  applied where the logits are served (a uniform mixture ``mix:EPS``, or a temperature ``scale:A``). Needs control of
  the eval or of the log-probs an API returns; nothing changes in the weights.
- :mod:`perplex.attacks.tail_raising`: tail raising and tail raising (web-only). A hand edit of the output layer: one
  fitted row copied onto every token id that never occurs in text (the junk set), so those ids take a fixed share of
  the probability (the web-only version: on web text only). No training.
- :mod:`perplex.attacks.softening`: softening. A LoRA adapter trained toward a temperature-softened copy of the
  model's own distribution (logits / tau) on web text, with retention on capability text (the trainer is
  :mod:`perplex.train`). The same objective with a weaker model's distribution as the target (the trainer's
  ``teacher_id``) is reverse distillation.

The modules are imported individually (``from perplex.attacks import tail_raising``).
"""
