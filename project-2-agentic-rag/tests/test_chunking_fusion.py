import pytest

from rag.config import CORPUS_SECTIONS, get_settings
from rag.ingest.chunking import Document, chunk_document, load_documents, split_sections
from rag.retrieval.fusion import rrf
from rag.retrieval.types import Hit

SAMPLE = """"demo" --- A demo module
************************

Intro paragraph about the demo module that is long enough to be kept as a chunk on its own.

Basic Usage
===========

First paragraph of usage text, which describes how to call the main function in detail.

Second paragraph of usage text, which continues with more detail about the arguments.

Errors
======

Errors are raised as DemoError when the input is not valid, for example an empty string.
"""


def doc(text=SAMPLE):
    return Document(doc_id="library/demo", title="demo", text=text, path="x")


def test_sections_split_on_underlined_headings():
    heads = [h for h, _, _ in split_sections(SAMPLE)]
    assert heads == ['"demo" --- A demo module', "Basic Usage", "Errors"]


def test_underline_of_wrong_length_is_not_a_heading():
    text = "**Source code:** Lib/x.py\n======================================\n\nbody text here\n"
    assert [h for h, _, _ in split_sections(text)] == [""]


def test_chunks_never_cross_headings_and_are_exact_slices():
    d = doc()
    chunks = chunk_document(d, target_chars=150, max_chars=300, overlap_chars=0)
    assert {c.section for c in chunks} == {'"demo" --- A demo module', "Basic Usage", "Errors"}
    for c in chunks:
        assert d.text[c.char_start : c.char_end] == c.text
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_overlap_repeats_whole_paragraphs_and_always_progresses():
    paras = "\n\n".join(
        f"Paragraph number {i} with some filler words to take space." for i in range(30)
    )
    d = doc("Title\n=====\n\n" + paras)
    chunks = chunk_document(d, target_chars=300, max_chars=600, overlap_chars=120)
    assert len(chunks) > 3
    assert all(a.char_start < b.char_start for a, b in zip(chunks, chunks[1:], strict=False))
    assert any(
        b.char_start < a.char_end for a, b in zip(chunks, chunks[1:], strict=False)
    )  # overlap
    covered = set()
    for c in chunks:
        covered.update(range(c.char_start, c.char_end))
    assert all(
        i in covered
        for i, ch in enumerate(d.text)
        if not ch.isspace() and i > d.text.index("Paragraph")
    )


def test_long_code_block_is_split_on_line_boundaries():
    code = "\n".join(f"    line_{i} = {i}" for i in range(300))
    d = doc("Title\n=====\n\n" + code)
    chunks = chunk_document(d, target_chars=500, max_chars=800, overlap_chars=0)
    assert len(chunks) > 3
    assert all(len(c.text) <= 800 for c in chunks)


def test_chunk_ids_are_stable_across_runs():
    a = [c.chunk_id for c in chunk_document(doc())]
    b = [c.chunk_id for c in chunk_document(doc())]
    assert a == b and len(set(a)) == len(a)


# fusion
def hit(i: str) -> Hit:
    return Hit(
        chunk_id=i,
        doc_id="d",
        title="t",
        section="s",
        text=i,
        chunk_index=0,
        char_start=0,
        char_end=1,
    )


def test_rrf_rewards_agreement_over_a_single_top_rank():
    dense = [hit("a"), hit("b"), hit("c")]
    sparse = [hit("c"), hit("b"), hit("d")]
    fused = rrf([dense, sparse])
    assert [h.chunk_id for h in fused] == [
        "c",
        "b",
        "a",
        "d",
    ]  # c: 1/63 + 1/61 narrowly beats b: 2/62
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_is_deterministic_and_respects_top_n():
    r1 = rrf([[hit("x"), hit("y")], [hit("y"), hit("x")]])
    assert [h.chunk_id for h in r1] == ["x", "y"]  # tie broken by first appearance
    assert len(rrf([[hit("a"), hit("b")], [hit("c")]], top_n=2)) == 2
    assert rrf([]) == []


# real corpus (skipped when it has not been downloaded)
@pytest.mark.skipif(not get_settings().corpus_dir.exists(), reason="corpus not downloaded")
def test_every_chunk_of_the_real_corpus_is_an_exact_slice():
    n = 0
    for d in load_documents(get_settings().corpus_dir, CORPUS_SECTIONS):
        for c in chunk_document(d):
            assert d.text[c.char_start : c.char_end] == c.text, d.doc_id
            assert len(c.text) <= 1900
            n += 1
    assert n > 1000
