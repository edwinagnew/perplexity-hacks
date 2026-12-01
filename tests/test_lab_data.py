"""Decontamination and byte-budget logic of the lab splits (pure functions, no network)."""

from perplex import data as D


def mk(i, text=None, url=None):
    return {"id": f"d{i}", "text": text or (f"doc number {i} " * 30), "url": url or f"https://example.com/{i}"}


def run(rows, banned=(set(), set()), a=2000, h=1000):
    return D.lab_splits(rows, lambda r, i: r, banned, a_bytes=a, h_bytes=h)


def test_norm_url():
    assert D.norm_url("HTTPS://www.Example.com/Foo/") == "example.com/foo"
    assert D.norm_url("http://example.com/foo") == "example.com/foo"
    assert D.norm_url(None) == ""


def test_norm_text_hash_ignores_case_and_whitespace():
    assert D.norm_text_hash("Hello   World\n") == D.norm_text_hash("hello world")
    assert D.norm_text_hash("hello world") != D.norm_text_hash("hello worlds")


def test_decontam_drops_by_url_and_text_and_counts():
    banned = D.decontam_index([mk(0, url="http://www.a.com/x/"), mk(1, text="X " * 200)])
    rows = [mk(2, url="https://A.com/x"), mk(3, text="x  " * 200), mk(4), mk(5, text="short")]
    A, H, st = run(rows, banned)
    assert st["drop_url_match"] == 1 and st["drop_text_match"] == 1 and st["drop_short"] == 1
    assert [r["id"] for r in H] == ["d4"]


def test_budget_h_then_a_disjoint_and_stops():
    rows = [mk(i) for i in range(100)]
    A, H, st = run(rows)
    nb = lambda rs: sum(len(r["text"].encode()) for r in rs)
    assert 1000 <= nb(H) < 1000 + len(rows[0]["text"])  # crosses the budget by at most one doc
    assert 2000 <= nb(A) < 2000 + len(rows[0]["text"])
    assert not {r["id"] for r in A} & {r["id"] for r in H}
    assert st["seen"] < 100  # stopped early


def test_duplicates_within_stream_dropped():
    A, H, st = run([mk(0), mk(0), mk(1, text=mk(0)["text"].upper(), url="u1")])
    assert st["drop_duplicate"] == 2
