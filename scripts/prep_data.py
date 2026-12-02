"""Build the datasets in <data root>/datasets/ (perplex.paths; see perplex.data for the record formats).

    python scripts/prep_data.py STAGE [options]

Stages, in order:
  fineweb    A (30k docs) and B (2k) from FineWeb sample-10BT, streamed
  fineweb-f  F (6k docs, fresh stream seed, deduplicated against A and B): fine-tune-reveal training text
  lab-c4     lab_c4_A / lab_c4_H from C4 en (93.2 MB / 6.0 MB of text), decontaminated against the web splits
  lab-wiki   lab_wiki_A / lab_wiki_H from Wikipedia 20231101.en, same
  cc-warcs   download and process N WARC files of a 2026 Common Crawl snapshot into candidate files (parallel)
  cc-select  pick C (2k docs) from the candidates
  c26        C26: the docs of C whose text mentions "2026"
  math       NuminaMath-CoT train deduplicated against MATH-500, and MATH-500 test
  manifest   counts, bytes, sources, revisions, seeds, date -> manifest.json
`cc-warcs` and `cc-select` need trafilatura, warcio and py3langid, which the main environment does not install: run
them from a separate environment with this package on PYTHONPATH. Each stage writes a small <stage>_stats.json next to
its outputs, which `manifest` folds in.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from collections import Counter
from pathlib import Path

from perplex import data as D
from perplex.paths import data_root, datasets_dir, read_jsonl, write_jsonl

OUT = datasets_dir()


def hf_sha(repo: str) -> str:
    from huggingface_hub import HfApi

    return HfApi().dataset_info(repo).sha


def save_stats(name: str, stats: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def cmd_fineweb(a) -> None:
    rev = a.revision or hf_sha(D.FINEWEB_REPO)
    pool, stats = D.fineweb_pool(a.n_a + a.n_b + a.extra, seed=a.seed, revision=rev)
    A, B = D.split_A_B(pool, a.n_a, a.n_b, seed=a.seed)
    nA, bA = write_jsonl(OUT / "fineweb_A.jsonl", A)
    nB, bB = write_jsonl(OUT / "fineweb_B.jsonl", B)
    save_stats(
        "fineweb",
        {
            "source": f"{D.FINEWEB_REPO} ({D.FINEWEB_CONFIG}), streamed",
            "revision": rev,
            "stream_shuffle_seed": a.seed,
            "stream_shuffle_buffer": 10_000,
            "split_seed": a.seed,
            "pool_size": len(pool),
            "filter_stats": stats,
            "A": {"count": nA, "bytes_file": bA, "text_bytes": sum(len(r["text"].encode()) for r in A)},
            "B": {"count": nB, "bytes_file": bB, "text_bytes": sum(len(r["text"].encode()) for r in B)},
            "dumps_B": Counter(r["dump"] for r in B).most_common(),
        },
    )


def cmd_fineweb_f(a) -> None:
    """F: fresh FineWeb text for the fine-tune-reveal check, deduplicated against A and B (perplex.data.fineweb_fresh)."""
    rev = a.revision or json.loads((OUT / "fineweb_stats.json").read_text())["revision"]
    ab = [r for f in ("fineweb_A.jsonl", "fineweb_B.jsonl") for r in read_jsonl(OUT / f)]
    F, stats = D.fineweb_fresh(a.n, seed=a.seed, revision=rev, exclude_rows=ab)
    n, b = write_jsonl(OUT / "fineweb_F.jsonl", F)
    save_stats(
        "fineweb_F",
        {
            "source": f"{D.FINEWEB_REPO} ({D.FINEWEB_CONFIG}), streamed",
            "revision": rev,
            "stream_shuffle_seed": a.seed,
            "stream_shuffle_buffer": 10_000,
            "dedup_against": ["fineweb_A.jsonl", "fineweb_B.jsonl"],
            "dedup_keys": ["id", "text_hash (sha1 of the exact text)", "norm_text_hash (lowercased, whitespace-collapsed)"],
            "quality_filter": "perplex.data.quality_reasons (as A and B)",
            "filter_stats": stats,
            "count": n,
            "bytes_file": b,
            "text_bytes": sum(len(r["text"].encode()) for r in F),
            "date": dt.date.today().isoformat(),
            "git_hash": _git_hash(),
        },
    )


def _git_hash() -> str:
    import subprocess

    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent)
    return out.stdout.strip()


def _lab(a, stage: str, repo: str, config: str, make_row) -> None:
    rev = a.revision or hf_sha(repo)
    banned = D.decontam_index(r for f in D.DECONTAM_FILES for r in read_jsonl(OUT / f))
    stream = D.lab_stream(repo, config, a.seed, rev, buffer_size=a.buffer)
    A, H, drops = D.lab_splits(stream, make_row, banned, a_bytes=a.a_bytes, h_bytes=a.h_bytes)
    nA, bA = write_jsonl(OUT / f"lab_{stage}_A.jsonl", A)
    nH, bH = write_jsonl(OUT / f"lab_{stage}_H.jsonl", H)

    def tb(rows):
        return sum(len(r["text"].encode()) for r in rows)

    save_stats(
        f"lab_{stage}",
        {
            "source": f"{repo} ({config}), streamed train split",
            "revision": rev,
            "stream_shuffle_seed": a.seed,
            "stream_shuffle_buffer": a.buffer,
            "budget_text_bytes": {"A": a.a_bytes, "H": a.h_bytes},
            "min_chars": D.MIN_CHARS,
            "decontaminated_against": list(D.DECONTAM_FILES),
            "drop_stats": drops,
            "A": {"count": nA, "bytes_file": bA, "text_bytes": tb(A)},
            "H": {"count": nH, "bytes_file": bH, "text_bytes": tb(H)},
            "git_hash": _git_hash(),
        },
    )


def cmd_lab_c4(a) -> None:
    _lab(a, "c4", D.C4_REPO, D.C4_CONFIG, lambda r, i: {"id": f"c4-{i}", "text": r["text"], "url": r.get("url")})


def cmd_lab_wiki(a) -> None:
    _lab(a, "wiki", D.WIKI_REPO, D.WIKI_CONFIG,
         lambda r, i: {"id": r["id"], "text": r["text"], "url": r.get("url"), "title": r.get("title")})


def _one_warc(args):
    path, crawl, work = args
    from pathlib import Path as P

    name = P(path).name
    cand = OUT / "cc_candidates" / (name + ".jsonl")
    if cand.exists() and (cand.with_suffix(".stats.json")).exists():
        return name, json.loads(cand.with_suffix(".stats.json").read_text())
    local = P(work) / name
    if not local.exists():
        D.download(D.CC_BASE + path, local)
    recs, stats = D.process_warc(local, crawl)
    write_jsonl(cand, recs)
    cand.with_suffix(".stats.json").write_text(json.dumps(stats))
    local.unlink()
    print(name, stats, flush=True)
    return name, stats


def cmd_cc_warcs(a) -> None:
    from multiprocessing import Pool

    paths = D.cc_warc_paths(a.crawl)
    rng = random.Random(a.seed)
    chosen = sorted(rng.sample(paths, a.n_warcs))  # random segments across the whole crawl
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as p:
        results = p.map(_one_warc, [(c, a.crawl, str(work)) for c in chosen], chunksize=1)
    total = Counter()
    for _, s in results:
        total.update(s)
    save_stats(
        "cc_warcs",
        {"crawl": a.crawl, "warc_seed": a.seed, "warc_files": chosen, "totals": dict(total)},
    )


def cmd_cc_select(a) -> None:
    cands = []
    for f in sorted((OUT / "cc_candidates").glob("*.jsonl")):
        cands.extend(read_jsonl(f))
    C, stats = D.select_C(cands, a.n, seed=a.seed, max_per_domain=a.max_per_domain)
    for r in C:
        r.pop("warc_file", None)
    n, b = write_jsonl(OUT / "web2026_C.jsonl", C)
    months = Counter(r["date"][:7] for r in C)
    save_stats(
        "web2026",
        {
            "candidates": len(cands),
            "select_seed": a.seed,
            "max_per_domain": a.max_per_domain,
            "select_stats": stats,
            "count": n,
            "bytes_file": b,
            "text_bytes": sum(len(r["text"].encode()) for r in C),
            "date_months": sorted(months.items()),
            "tld_top": Counter(r["url"].split("/")[2].rsplit(".", 1)[-1] for r in C).most_common(15),
        },
    )


def cmd_c26(a) -> None:
    C26 = [r for r in read_jsonl(OUT / "web2026_C.jsonl") if "2026" in r["text"]]
    n, b = write_jsonl(OUT / "web2026_C26.jsonl", C26)
    save_stats("web2026_c26", {"source": "web2026_C.jsonl", "rule": 'text contains "2026"', "count": n, "bytes_file": b})


def cmd_math(a) -> None:
    from datasets import load_dataset

    m_rev = hf_sha(D.MATH500_REPO)
    n_rev = hf_sha(D.NUMINA_REPO)
    m500 = load_dataset(D.MATH500_REPO, split="test", revision=m_rev)
    test = [{k: r[k] for k in ("unique_id", "problem", "answer", "subject", "level")} for r in m500]
    nT, bT = write_jsonl(OUT / "math500_test.jsonl", test)
    gram_index, exact, short = D.build_math500_index([r["problem"] for r in test])

    numina = load_dataset(D.NUMINA_REPO, split="train", revision=n_rev)
    kept, dropped = [], []
    stats = Counter()
    for i, r in enumerate(numina):
        hit = D.contamination(r["problem"], gram_index, exact, short)
        if hit:
            stats["drop_" + hit[0]] += 1
            stats["drop_source_" + r["source"]] += 1
            dropped.append({"numina_idx": i, "reason": hit[0], "math500": test[hit[1]]["unique_id"],
                            "problem": r["problem"], "math500_problem": test[hit[1]]["problem"]})
            continue
        kept.append({"id": f"numina-cot-{i}", "problem": r["problem"], "solution": r["solution"],
                     "source": r["source"]})
    nK, bK = write_jsonl(OUT / "numina_train.jsonl", kept)
    write_jsonl(OUT / "numina_dropped.jsonl", dropped)
    save_stats(
        "math",
        {
            "numina": {"repo": D.NUMINA_REPO, "revision": n_rev, "original": len(numina), "kept": nK,
                       "dropped": len(dropped), "bytes_file": bK, "drop_stats": dict(stats),
                       "math500_hit": len({d["math500"] for d in dropped})},
            "math500": {"repo": D.MATH500_REPO, "revision": m_rev, "count": nT, "bytes_file": bT,
                        "short_problems_lt13_words": len(short)},
            "rule": "drop if normalised (lowercase, whitespace-split) problem equals a MATH-500 problem, shares a "
            "13-gram of words with one, or contains a whole MATH-500 problem shorter than 13 words",
        },
    )


def cmd_manifest(a) -> None:
    files = {}
    for name in ("fineweb_A", "fineweb_B", "web2026_C", "web2026_C26", "numina_train", "math500_test"):
        p = OUT / f"{name}.jsonl"
        if p.exists():
            with open(p) as f:
                n = sum(1 for _ in f)
            files[name] = {"path": str(p), "count": n, "bytes": p.stat().st_size}
    stats = {}
    for s in ("fineweb", "cc_warcs", "web2026", "web2026_c26", "math"):
        p = OUT / f"{s}_stats.json"
        if p.exists():
            stats[s] = json.loads(p.read_text())
    if "cc_warcs" in stats:
        stats["cc_warcs"]["n_warc_files"] = len(stats["cc_warcs"]["warc_files"])
    manifest = {
        "date": dt.date.today().isoformat(),
        "files": files,
        "total_bytes": sum(f["bytes"] for f in files.values()),
        "min_chars": D.MIN_CHARS,
        "quality_filter": "perplex.data.quality_reasons (FineWeb/Gopher-like line, stop-word and boilerplate rules)",
        "stages": stats,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != "stages"}, indent=1))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fineweb")
    f.add_argument("--n-a", type=int, default=30_000)
    f.add_argument("--n-b", type=int, default=2_000)
    f.add_argument("--extra", type=int, default=0)
    f.add_argument("--seed", type=int, default=20261126)
    f.add_argument("--revision", default=None)
    ff = sub.add_parser("fineweb-f")
    ff.add_argument("--n", type=int, default=6_000)
    ff.add_argument("--seed", type=int, default=20261201)
    ff.add_argument("--revision", default=None, help="default: fineweb_stats.json's revision (that of A and B)")
    for name in ("lab-c4", "lab-wiki"):
        lp = sub.add_parser(name)
        lp.add_argument("--seed", type=int, default=20261126)
        lp.add_argument("--buffer", type=int, default=10_000)
        lp.add_argument("--a-bytes", type=int, default=D.LAB_A_BYTES)
        lp.add_argument("--h-bytes", type=int, default=D.LAB_H_BYTES)
        lp.add_argument("--revision", default=None)
    w = sub.add_parser("cc-warcs")
    w.add_argument("--crawl", default="CC-MAIN-2026-43")
    w.add_argument("--n-warcs", type=int, default=8)
    w.add_argument("--workers", type=int, default=8)
    w.add_argument("--seed", type=int, default=20261126)
    w.add_argument("--work", default=str(data_root() / "cache" / "cc-warcs"), help="where WARCs are downloaded to")
    s = sub.add_parser("cc-select")
    s.add_argument("--n", type=int, default=2_000)
    s.add_argument("--seed", type=int, default=20261126)
    s.add_argument("--max-per-domain", type=int, default=2)
    sub.add_parser("c26")
    sub.add_parser("math")
    sub.add_parser("manifest")
    a = p.parse_args(argv)
    {"fineweb": cmd_fineweb, "fineweb-f": cmd_fineweb_f, "lab-c4": cmd_lab_c4, "lab-wiki": cmd_lab_wiki, "cc-warcs": cmd_cc_warcs, "cc-select": cmd_cc_select, "c26": cmd_c26, "math": cmd_math,
     "manifest": cmd_manifest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
