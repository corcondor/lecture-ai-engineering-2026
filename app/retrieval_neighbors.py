"""Optionally add one adjacent page on either side of each ranked hit."""
from collections.abc import Iterable
from typing import Any

Page = dict[str, Any]

def expand_neighbors(hits: Iterable[Page], pages: Iterable[Page]) -> list[Page]:
    """Keep ranked hits first; add in-document neighbors with provenance.

    An adjacent page is not a similarity result and has no similarity score.
    Repeated neighbors cite all of their seed pages, but occur only once.
    """
    seeds = {}
    for hit in hits:
        seeds.setdefault(hit["page_id"], {**hit, "source": "ranked"})
    index = {(p["document_id"], p["page"]): p for p in pages}
    extras = {}
    for hit in seeds.values():
        for offset in (-1, 1):
            page = index.get((hit["document_id"], hit["page"] + offset))
            if page is None or page["page_id"] in seeds:
                continue
            item = extras.setdefault(page["page_id"], {**page, "source": "adjacent", "seed_page_ids": []})
            item["seed_page_ids"].append(hit["page_id"])
    return [*seeds.values(), *extras.values()]
