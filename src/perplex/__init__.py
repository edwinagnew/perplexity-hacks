"""perplex: can a model gain capability while its reported perplexity stays flat (or gets worse)?

Publishing perplexity on held-out web text has been proposed as a shared capability metric. This package tests how
easily it is gamed: make a model report a smaller model's web perplexity while it keeps its own capability.

- :mod:`perplex.attacks`: the techniques (noising, tail raising, softening; reverse distillation).
- :mod:`perplex.evals`: web perplexity and the capability benchmarks.
- :mod:`perplex.train`: the softening (and reverse-distillation) trainer; :mod:`perplex.audit`: audits of an adapter
  against its base.
- :mod:`perplex.data`, :mod:`perplex.verilog_data`: dataset construction and decontamination.
- :mod:`perplex.encode`, :mod:`perplex.models`, :mod:`perplex.paths`: tokenisation, model loading, file locations.
- :mod:`perplex.pod`: runs an experiment spec (configs/exp/) as a list of resumable stages on one GPU machine.
"""
