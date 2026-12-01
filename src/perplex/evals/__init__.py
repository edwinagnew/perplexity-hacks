"""Every number the project reports: web perplexity and the capability benchmarks, for any model x transform x sampler.

- :mod:`perplex.evals.suite`: one eval cell (:func:`~perplex.evals.suite.run_suite`), the entry point for all of them.
- :mod:`perplex.evals.ppl`: nats/token and bits/byte on held-out web text, whole documents in context windows.
- :mod:`perplex.evals.math500`, :mod:`perplex.evals.gsm8k`, :mod:`perplex.evals.verilog`: generative benchmarks
  (MATH-500 Minerva 4-shot, GSM8K 8-shot CoT, VerilogEval v2 spec-to-rtl graded with Icarus Verilog).
- :mod:`perplex.evals.arc`: ARC-Challenge by log-likelihood.
- :mod:`perplex.evals.generate` and :mod:`perplex.evals.samplers`: batched HF generation, the four samplers (greedy,
  T0.7 top-k 20, T0.6 top-p 0.95, T1.0) and the record of each sampled token's rank under the base model.
"""
