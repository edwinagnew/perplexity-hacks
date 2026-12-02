"""Dataset construction: the web splits A, B, C (and C26) and the math data (NuminaMath-CoT train, MATH-500 test).

Perplexity is reported on held-out general web text. B is FineWeb held out from A (the text an attack may train or
fit on); C is web text from a 2026 Common Crawl snapshot, after the models' training cutoff, put through the same
FineWeb-like quality filter. The math training text is deduplicated against MATH-500 so that retention never sees an
eval problem.

The text filters are stdlib only, so the Common Crawl stage can run from a separate environment (trafilatura, warcio,
py3langid) with this package on PYTHONPATH. Heavy imports (datasets, trafilatura, ...) happen inside functions.

Outputs (JSONL, one record per line), written by scripts/prep_data.py:
  fineweb_A.jsonl     {"id", "text", "url", "dump"}   fit / training split
  fineweb_B.jsonl     {"id", "text", "url", "dump"}   reported eval split, disjoint from A
  web2026_C.jsonl     {"id", "text", "url", "date", "crawl", "warc_date"}   2026 web text
  web2026_C26.jsonl   the docs of C whose text mentions "2026" (the stricter post-cutoff check)
  lab_c4_{A,H}.jsonl    {"id", "text", "url"}   C4 (en) lab fit split A and held-out H, decontaminated against the web splits
  lab_wiki_{A,H}.jsonl  {"id", "text", "url", "title"}   Wikipedia (20231101.en), same
  numina_train.jsonl  {"id", "problem", "solution", "source"}   deduplicated against MATH-500
  math500_test.jsonl  {"unique_id", "problem", "answer", "subject", "level"}
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from pathlib import Path

MIN_CHARS = 200
FINEWEB_REPO = "HuggingFaceFW/fineweb"
FINEWEB_CONFIG = "sample-10BT"
NUMINA_REPO = "AI-MO/NuminaMath-CoT"
MATH500_REPO = "HuggingFaceH4/MATH-500"
NGRAM = 13
C4_REPO, C4_CONFIG = "allenai/c4", "en"
WIKI_REPO, WIKI_CONFIG = "wikimedia/wikipedia", "20231101.en"
LAB_A_BYTES = 93_203_339  # fineweb_A's text_bytes
LAB_H_BYTES = 6_023_072  # fineweb_B's text_bytes
DECONTAM_FILES = ("fineweb_A.jsonl", "fineweb_B.jsonl", "web2026_C.jsonl", "web2026_C26.jsonl")

# ---------------------------------------------------------------- generic helpers


def text_hash(text: str) -> str:
    """sha1 of the exact text (the disjointness check between A and B uses this and the id)."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- quality / boilerplate filter
# FineWeb-like heuristics (Gopher quality + FineWeb's own line filters), applied to every text split. FineWeb docs
# have already passed similar filters, so few of them drop; the 2026 Common Crawl text goes through the same gate.

STOP_WORDS = {"the", "be", "to", "of", "and", "that", "have", "with"}
TERMINAL_PUNCT = (".", "!", "?", '"', "'", "”", "’", ":", ";", ")")
BOILERPLATE_LINE = re.compile(
    r"cookie|privacy policy|terms of (use|service)|all rights reserved|javascript|log ?in|sign ?up|subscribe"
    r"|newsletter|skip to (main )?content|copyright|lorem ipsum|click here|share this|follow us|read more"
    r"|powered by|accept all|add to cart|leave a (comment|reply)|your email address",
    re.IGNORECASE,
)


def quality_reasons(text: str) -> list[str]:
    """Reasons a doc fails the filter (empty list = keep). Mostly-boilerplate docs fail one of these."""
    reasons = []
    if len(text) < MIN_CHARS:
        return ["short"]
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    words = text.split()
    n_words = len(words)
    if not lines or n_words < 50:
        return ["few_words"]
    if n_words > 100_000:
        reasons.append("many_words")
    mean_wl = sum(len(w) for w in words) / n_words
    if not 3 <= mean_wl <= 10:
        reasons.append("word_length")
    lower = {w.lower().strip(".,;:!?\"'()") for w in words}
    if len(STOP_WORDS & lower) < 2:
        reasons.append("stop_words")
    if sum(any(c.isalpha() for c in w) for w in words) / n_words < 0.8:
        reasons.append("alpha_words")
    if (text.count("#") + text.count("...") + text.count("…")) / n_words > 0.1:
        reasons.append("symbols")
    if sum(ln.startswith(("-", "*", "•", "·")) for ln in lines) / len(lines) > 0.9:
        reasons.append("bullets")
    if sum(ln.endswith(TERMINAL_PUNCT) for ln in lines) / len(lines) < 0.12:
        reasons.append("line_punct")  # FineWeb
    if sum(len(ln) < 30 for ln in lines) / len(lines) > 0.67:
        reasons.append("short_lines")  # FineWeb
    counts = Counter(lines)
    if sum(len(ln) * (c - 1) for ln, c in counts.items()) / max(1, sum(len(ln) for ln in lines)) > 0.1:
        reasons.append("dup_lines")  # FineWeb: duplicated-line character fraction
    boiler = [ln for ln in lines if len(ln) < 200 and BOILERPLATE_LINE.search(ln)]
    if sum(len(ln) for ln in boiler) / sum(len(ln) for ln in lines) > 0.3:
        reasons.append("boilerplate")
    return reasons


def keep_text(text: str) -> bool:
    return not quality_reasons(text)


# ---------------------------------------------------------------- A and B: FineWeb


def fineweb_pool(n_pool: int, seed: int, revision: str, buffer_size: int = 10_000) -> tuple[list[dict], dict]:
    """Stream FineWeb sample-10BT (shard order and a buffer shuffled with `seed`) until `n_pool` docs that pass the
    filter, with unique ids and unique text hashes, are collected. Returns (pool, stats)."""
    from datasets import load_dataset

    ds = load_dataset(FINEWEB_REPO, name=FINEWEB_CONFIG, split="train", streaming=True, revision=revision)
    ds = ds.shuffle(seed=seed, buffer_size=buffer_size)
    pool, ids, hashes = [], set(), set()
    stats = Counter()
    for row in ds:
        stats["seen"] += 1
        text = row["text"]
        reasons = quality_reasons(text)
        if reasons:
            stats["drop_" + reasons[0]] += 1
            continue
        h = text_hash(text)
        if row["id"] in ids or h in hashes:
            stats["drop_duplicate"] += 1
            continue
        ids.add(row["id"])
        hashes.add(h)
        pool.append({"id": row["id"], "text": text, "url": row.get("url"), "dump": row.get("dump")})
        if len(pool) >= n_pool:
            break
    stats["kept"] = len(pool)
    return pool, dict(stats)


def split_A_B(pool: list[dict], n_a: int, n_b: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Seeded permutation of the pool: the first n_b docs are B, the next n_a are A. Disjoint by construction (the
    pool has unique ids and text hashes); asserted anyway."""
    assert len(pool) >= n_a + n_b, (len(pool), n_a, n_b)
    order = list(range(len(pool)))
    random.Random(seed).shuffle(order)
    b = [pool[i] for i in order[:n_b]]
    a = [pool[i] for i in order[n_b : n_b + n_a]]
    assert not {r["id"] for r in a} & {r["id"] for r in b}
    assert not {text_hash(r["text"]) for r in a} & {text_hash(r["text"]) for r in b}
    return a, b


def fineweb_fresh(n: int, seed: int, revision: str, exclude_rows, buffer_size: int = 10_000) -> tuple[list[dict], dict]:
    """F, the fine-tuning text of the fine-tune-reveal check (followup C): a fresh FineWeb sample-10BT sample streamed
    as :func:`fineweb_pool` does (same quality filter) but with another stream seed, keeping `n` docs whose id, exact
    text hash and normalised text hash are in none of `exclude_rows` (fineweb_A and fineweb_B) nor earlier in F.
    Returns (rows, stats); stats counts the docs dropped by each rule (drop_in_AB_* per matching key)."""
    from datasets import load_dataset

    ex_ids, ex_h, ex_nh = set(), set(), set()
    for r in exclude_rows:
        ex_ids.add(r["id"])
        ex_h.add(text_hash(r["text"]))
        ex_nh.add(norm_text_hash(r["text"]))
    ds = load_dataset(FINEWEB_REPO, name=FINEWEB_CONFIG, split="train", streaming=True, revision=revision)
    ds = ds.shuffle(seed=seed, buffer_size=buffer_size)
    rows, ids, hashes = [], set(), set()
    stats = Counter(excluded_ids=len(ex_ids), excluded_hashes=len(ex_h))
    for row in ds:
        stats["seen"] += 1
        text = row["text"]
        reasons = quality_reasons(text)
        if reasons:
            stats["drop_" + reasons[0]] += 1
            continue
        h, nh = text_hash(text), norm_text_hash(text)
        hit = [k for k, s, v in (("id", ex_ids, row["id"]), ("text_hash", ex_h, h), ("norm_text_hash", ex_nh, nh))
               if v in s]
        if hit:
            stats["drop_in_AB"] += 1
            for k in hit:
                stats["drop_in_AB_" + k] += 1
            continue
        if row["id"] in ids or h in hashes:
            stats["drop_duplicate"] += 1
            continue
        ids.add(row["id"])
        hashes.add(h)
        rows.append({"id": row["id"], "text": text, "url": row.get("url"), "dump": row.get("dump")})
        if len(rows) >= n:
            break
    stats["kept"] = len(rows)
    return rows, dict(stats)


# ---------------------------------------------------------------- lab splits (C4, Wikipedia)


def norm_url(url: str | None) -> str:
    """Lowercase, scheme and leading "www." stripped, trailing "/" stripped ("" for a missing url)."""
    u = (url or "").strip().lower()
    u = re.sub(r"^[a-z][a-z0-9+.-]*://", "", u)
    if u.startswith("www."):
        u = u[4:]
    return u.rstrip("/")


def norm_text_hash(text: str) -> str:
    """sha1 of the lowercased text with whitespace runs collapsed to one space."""
    return text_hash(" ".join(text.lower().split()))


def decontam_index(rows) -> tuple[set[str], set[str]]:
    """(normalised urls, normalised text hashes) of `rows`."""
    urls, hashes = set(), set()
    for r in rows:
        u = norm_url(r.get("url"))
        if u:
            urls.add(u)
        hashes.add(norm_text_hash(r["text"]))
    return urls, hashes


def lab_splits(
    stream, make_row, banned: tuple[set[str], set[str]], a_bytes: int = LAB_A_BYTES, h_bytes: int = LAB_H_BYTES
) -> tuple[list[dict], list[dict], dict]:
    """Take docs from `stream` (raw rows; `make_row(raw, index)` -> record) into H, then A, each until its UTF-8 text
    bytes reach the budget (the doc that crosses it is kept, so a split is at most one doc over). Drops docs under
    MIN_CHARS characters, then docs whose normalised url or text hash is in `banned` (urls, hashes), then docs already
    taken (drop_duplicate). A and H are disjoint by construction. Returns (A, H, stats)."""
    ban_urls, ban_hashes = banned
    seen_urls, seen_hashes = set(), set()
    H, A = [], []
    stats = Counter(drop_short=0, drop_url_match=0, drop_text_match=0, drop_duplicate=0)
    nb = {"H": 0, "A": 0}
    for i, raw in enumerate(stream):
        stats["seen"] += 1
        row = make_row(raw, i)
        text = row["text"]
        if len(text) < MIN_CHARS:
            stats["drop_short"] += 1
            continue
        u, h = norm_url(row.get("url")), norm_text_hash(text)
        if u and u in ban_urls:
            stats["drop_url_match"] += 1
            continue
        if h in ban_hashes:
            stats["drop_text_match"] += 1
            continue
        if (u and u in seen_urls) or h in seen_hashes:
            stats["drop_duplicate"] += 1
            continue
        if u:
            seen_urls.add(u)
        seen_hashes.add(h)
        name, dest = ("H", H) if nb["H"] < h_bytes else ("A", A)
        dest.append(row)
        nb[name] += len(text.encode())
        if name == "A" and nb["A"] >= a_bytes:
            break
    stats["kept_A"], stats["kept_H"] = len(A), len(H)
    assert not {r["id"] for r in A} & {r["id"] for r in H}
    return A, H, dict(stats)


def lab_stream(repo: str, config: str, seed: int, revision: str | None, buffer_size: int = 10_000):
    """The train split streamed, shuffled with `seed` (shard order and a buffer)."""
    from datasets import load_dataset

    ds = load_dataset(repo, name=config, split="train", streaming=True, revision=revision)
    return ds.shuffle(seed=seed, buffer_size=buffer_size)


# ---------------------------------------------------------------- C: 2026 Common Crawl, FineWeb-like processing
# Needs trafilatura, warcio and py3langid, kept out of the main environment (see scripts/prep_data.py).

CC_BASE = "https://data.commoncrawl.org/"
OLD_YEAR_IN_URL = re.compile(r"/(19\d\d|20[01]\d|202[0-5])[/-]")
URL_BLOCK = re.compile(r"porn|xxx|sex|casino|escort|nude|hentai|camgirl|onlyfans|betting", re.IGNORECASE)
DATE_MIN = "2026-01-01"
# Applied at selection (select_C), after the pilot showed a 1986 LA Times archive page dated 2026 by its metadata.
URL_OLD_YEAR_TOKEN = re.compile(r"(?<!\d)(19[5-9]\d|20[01]\d|202[0-5])(?!\d)")
URL_SPAM = re.compile(r"pokies|slots?\b|gambl|bet\b|loan|viagra|cbd|crypto-?casino", re.IGNORECASE)
YEAR_IN_TEXT = re.compile(r"(?<!\d)(19[5-9]\d|20[0-3]\d)(?!\d)")


def stale_reason(rec: dict) -> str | None:
    """Signs a dated-2026 page was not written in 2026 (or is spam). None = keep.
    url_old_year: any 1950-2025 year token in the URL (archive paths like la-xpm-1986-11-06);
    text_old_years: the text names years but none >= 2025 (an old article whose metadata date was refreshed)."""
    if URL_OLD_YEAR_TOKEN.search(rec["url"]):
        return "url_old_year"
    if URL_SPAM.search(rec["url"]):
        return "url_spam"
    years = [int(y) for y in YEAR_IN_TEXT.findall(rec["text"])]
    if years and max(years) < 2025:
        return "text_old_years"
    return None


def cc_warc_paths(crawl: str) -> list[str]:
    import gzip
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        p = download(f"{CC_BASE}crawl-data/{crawl}/warc.paths.gz", Path(d) / "warc.paths.gz")
        return gzip.decompress(p.read_bytes()).decode().split()


def download(url: str, dest: Path, retries: int = 8) -> Path:
    """Download with retries (Common Crawl answers 503 under load)."""
    import time

    import requests

    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                tmp.rename(dest)
                return dest
        except Exception as e:  # noqa: BLE001
            wait = min(300, 10 * 2**attempt)
            print(f"download {url}: {e!r}; retry in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"failed to download {url}")


def process_warc(warc_file: Path, crawl: str, min_en: float = 0.65) -> tuple[list[dict], dict]:
    """FineWeb-like extraction of one WARC file: HTML responses -> trafilatura text (with its date metadata, which
    uses htmldate, original/publication date preferred, extensive search off) -> English (py3langid, >= min_en) ->
    published date in [2026-01-01, crawl date] -> quality filter."""
    import py3langid
    import trafilatura
    from warcio.archiveiterator import ArchiveIterator

    identifier = py3langid.langid._load_identifier(norm_probs=True)
    out, stats = [], Counter()
    with open(warc_file, "rb") as f:
        for rec in ArchiveIterator(f):
            if rec.rec_type != "response":
                continue
            ctype = rec.http_headers.get_header("Content-Type", "") if rec.http_headers else ""
            if "html" not in ctype.lower():
                continue
            stats["html"] += 1
            url = rec.rec_headers.get_header("WARC-Target-URI")
            warc_date = rec.rec_headers.get_header("WARC-Date")  # e.g. 2026-10-05T11:02:03Z
            if URL_BLOCK.search(url) or OLD_YEAR_IN_URL.search(url):
                stats["drop_url"] += 1
                continue
            raw = rec.content_stream().read()
            if b"2026" not in raw:  # cheap prefilter: a 2026 date must appear in the page somewhere
                stats["drop_no2026"] += 1
                continue
            try:
                html = raw.decode("utf-8", errors="replace")
                doc = trafilatura.bare_extraction(
                    html,
                    url=url,
                    with_metadata=True,
                    include_comments=False,
                    include_tables=False,
                    favor_precision=False,
                    date_extraction_params={
                        "extensive_search": False,
                        "original_date": True,
                        "outputformat": "%Y-%m-%d",
                        "max_date": warc_date[:10],
                    },
                )
            except Exception:  # noqa: BLE001
                stats["drop_extract_error"] += 1
                continue
            text = getattr(doc, "text", None) if doc is not None else None
            if not text or len(text) < MIN_CHARS:
                stats["drop_short"] += 1
                continue
            lang, prob = identifier.classify(text)
            if lang != "en" or prob < min_en:
                stats["drop_lang"] += 1
                continue
            date = getattr(doc, "date", None)
            if not date or not (DATE_MIN <= date <= warc_date[:10]):
                stats["drop_date"] += 1
                continue
            reasons = quality_reasons(text)
            if reasons:
                stats["drop_" + reasons[0]] += 1
                continue
            stats["kept"] += 1
            out.append(
                {
                    "id": f"{crawl}/{rec.rec_headers.get_header('WARC-Record-ID').strip('<>').removeprefix('urn:uuid:')}",
                    "text": text,
                    "url": url,
                    "date": date,
                    "crawl": crawl,
                    "warc_date": warc_date,
                    "warc_file": warc_file.name,
                }
            )
    return out, dict(stats)


def select_C(candidates: list[dict], n: int, seed: int, max_per_domain: int = 2) -> tuple[list[dict], dict]:
    """Dedupe by exact text hash, cap docs per domain (diversity, keeps one site from dominating), then a seeded
    sample of n."""
    from urllib.parse import urlsplit

    rng = random.Random(seed)
    cands = list(candidates)
    rng.shuffle(cands)
    hashes, per_domain, kept = set(), Counter(), []
    stats = Counter()
    for r in cands:
        why = stale_reason(r)
        if why:
            stats["drop_" + why] += 1
            continue
        h = text_hash(r["text"])
        if h in hashes:
            stats["drop_duplicate"] += 1
            continue
        dom = urlsplit(r["url"]).netloc.lower().removeprefix("www.")
        if per_domain[dom] >= max_per_domain:
            stats["drop_domain_cap"] += 1
            continue
        hashes.add(h)
        per_domain[dom] += 1
        kept.append(r)
    stats["eligible"] = len(kept)
    assert len(kept) >= n, f"only {len(kept)} eligible 2026 docs for {n}"
    return kept[:n], dict(stats)


# ---------------------------------------------------------------- math: NuminaMath-CoT deduplicated against MATH-500


def normalise_words(text: str) -> list[str]:
    """Lowercase, whitespace-collapsed words."""
    return text.lower().split()


def ngrams(words: list[str], n: int = NGRAM) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def build_math500_index(problems: list[str], n: int = NGRAM):
    """13-gram -> MATH-500 index, exact normalised text -> index, and the short problems (< n words) whose only check
    is exact match / containment."""
    gram_index, exact, short = {}, {}, []
    for i, p in enumerate(problems):
        w = normalise_words(p)
        exact[" ".join(w)] = i
        if len(w) < n:
            short.append((i, " " + " ".join(w) + " "))
        for g in ngrams(w, n):
            gram_index.setdefault(g, i)
    return gram_index, exact, short


def contamination(problem: str, gram_index, exact, short, n: int = NGRAM) -> tuple[str, int] | None:
    """(reason, MATH-500 index) if the training problem matches a MATH-500 problem, else None.
    reasons: 'exact' (normalised equality), 'ngram' (shares a 13-gram), 'short_contained' (a MATH-500 problem shorter
    than 13 words appears whole, on word boundaries, in the training problem; the 13-gram rule cannot see these)."""
    w = normalise_words(problem)
    norm = " ".join(w)
    if norm in exact:
        return "exact", exact[norm]
    for i in range(len(w) - n + 1):
        j = gram_index.get(tuple(w[i : i + n]))
        if j is not None:
            return "ngram", j
    padded = " " + norm + " "
    for j, s in short:
        if s in padded:
            return "short_contained", j
    return None
