import sqlite3
import struct
from unittest.mock import patch
from app import retrieval
from app.retrieval_neighbors import expand_neighbors

def page(d, n):
    return {"document_id":d, "page":n, "page_id":f"{d}-{n}"}

def test_scoped_and_preserves_rank():
    pages = [page(d,n) for d in "ab" for n in range(1,6)]
    ranked = [dict(page("a",4),distance=.07), dict(page("a",2),distance=.12)]
    result = expand_neighbors(ranked,pages)
    assert [x["page_id"] for x in result] == ["a-4","a-2","a-3","a-5","a-1"]
    assert result[2]["seed_page_ids"] == ["a-4","a-2"]
    assert "distance" not in result[2] and result[0]["distance"] == .07
    assert all(p["document_id"] == "a" for p in result)

def test_gap_and_empty_input():
    edge = page("a",1)
    assert len(expand_neighbors([edge,edge],[edge,page("a",3),page("b",2)])) == 1
    assert not expand_neighbors([], [edge])

def test_course_sqlite_fixture():
    target = "lec02-main-p052"
    question = "QLoRAで低ランクの行列や元の重みをどう扱い、4bit量子化をどこに使いますか？"
    with sqlite3.connect(retrieval.RAG_DB.as_uri()+"?mode=ro", uri=True) as db:
        course_vector=struct.unpack("<768f",db.execute("SELECT embedding FROM chunks WHERE page_id=?",(target,)).fetchone()[0])
    def offline(query, mode):
        assert query == question and mode == "RETRIEVAL_QUERY"
        return list(course_vector)
    with patch.object(retrieval,"embed_text",offline):
        base=retrieval.search(question)
        expanded=retrieval.search_with_neighbors(question)
    assert base[0]["page_id"] == target
    assert [x["page_id"] for x in base] == [x["page_id"] for x in expanded[:len(base)]]
    assert len(expanded) == len({p["page_id"] for p in expanded})
    assert target in next(p for p in expanded if p["page_id"]=="lec02-main-p053")["seed_page_ids"]
    print({"baseline": [p["page_id"] for p in base],
           "additional": [p["page_id"] for p in expanded[len(base):]],
           "baseline_chars":sum(len(p["content"]) for p in base),
           "expanded_chars":sum(len(p["content"]) for p in expanded)})
