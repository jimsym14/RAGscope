"""Retrieval helpers for financial filings.

Everything here is company-agnostic: fiscal years, sections and table columns are
read from the documents and the question, never hard-coded to one issuer.

- ``annotate_table_years``: binds each numeric table row to the fiscal years in the
  table header, so a chunk that loses the header still says which number is which year.
- ``detect_sections``: tags pages with the 10-K/annual-report section they belong to.
- ``prepare_nodes``: keeps only meaningful metadata in the text that gets embedded.
- ``parse_query_years``: turns "FY21-FY23", "last three years", "since 2020" into years.
- ``year_balanced_selection``: makes sure a multi-year question gets evidence per year.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

# Metadata that helps retrieval. Everything else (hashes, paths, JSON bookkeeping)
# stays on the node but is kept out of the embedded and prompted text.
EMBED_METADATA_KEYS = ("company_name", "fiscal_year", "section_label", "page_number")
LLM_METADATA_KEYS = ("file_name", "company_name", "fiscal_year", "section_label", "page_number")

_YEAR = r"(?:19|20)\d{2}"
_YEAR_RE = re.compile(rf"(?<![\d.,]){_YEAR}(?![\d,])")
# A money / count / percentage value as printed in statements: $ 1,234  (321)  7.49  12%  —
_VALUE_RE = re.compile(r"(?<![A-Za-z\d])\(?-?\$?\s?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?%?|(?<![A-Za-z\d.,])\(?-?\$?\s?\d+(?:\.\d+)?\)?%?(?![\d,])|(?<=\s)[—–-](?=\s|$)")


def _values_in(line: str) -> List[str]:
    return [v.strip() for v in _VALUE_RE.findall(line) if v.strip()]


def _header_years(line: str) -> List[str]:
    """Years in a column header such as 'September 27, 2025 September 28, 2024' or '2025 2024 2023'."""
    line = re.sub(r"(\d),\s*((?:19|20)\d{2})", r"\1, \2", line)  # 'September 27,2025' → '27, 2025'
    years = _YEAR_RE.findall(line)
    if len(years) < 2 or len(set(years)) != len(years):
        return []
    # Every other number on the line must be a day of month, otherwise it's a data row.
    others = [v.strip(",.") for v in re.findall(r"\d[\d,.]*", line) if v.strip(",.") not in years]
    if any(not (v.isdigit() and 1 <= int(v) <= 31) for v in others):
        return []
    # Apart from months and header words, a header has (almost) no text. This keeps prose
    # like 'In 2025 and 2024 the Company grew' from being read as a column header.
    words = re.findall(r"[A-Za-z]+", line)
    leftover = [w for w in words if w.lower() not in _HEADER_WORDS]
    if len("".join(leftover)) > 3:
        return []
    return years


_HEADER_WORDS = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec", "year", "years", "ended", "ending", "fiscal", "fy", "as", "of",
    "at", "and", "the", "for", "change", "quarter", "quarters", "months", "three", "six", "nine",
    "twelve", "week", "weeks",
}


def _table_row(line: str, n_years: int) -> List[str]:
    """Values of a table row: a text label followed only by ``n_years`` values."""
    m = re.search(r"[A-Za-z][A-Za-z\s/&,'’()\-.:]*?(?=\s*[\s$(—–-]*\d)", line)
    if not m:
        return []
    tail = line[m.end():]
    if re.search(r"[A-Za-z]{2,}", tail):  # words between the numbers → prose, not a row
        return []
    values = _values_in(tail)
    return values if len(values) == n_years else []


def annotate_table_years(text: str) -> str:
    """Append '[FY2025: x | FY2024: y]' to table rows whose values line up with a year header.

    Works line by line on extracted PDF text. A header stays active until another header
    appears or a run of non-table lines ends the table.
    """
    out: List[str] = []
    years: List[str] = []
    gap = 0
    for line in text.split("\n"):
        hy = _header_years(line)
        if hy:
            years, gap = hy, 0
            out.append(line)
            continue
        if years:
            values = _table_row(line, len(years))
            if values:
                pairs = " | ".join(f"FY{y}: {v}" for y, v in zip(years, values))
                out.append(f"{line.rstrip()} [{pairs}]")
                gap = 0
                continue
            gap = 0 if not line.strip() or values == [] and len(line) < 60 else gap + 1
            if gap > 3:
                years = []
        out.append(line)
    return "\n".join(out)


_ITEM_RE = re.compile(
    r"^\s*(?:PART\s+[IV]+\s*[,.-]?\s*)?Item\s+(1A|1B|1C|7A|9A|9B|9C|1[0-6]|[1-9])\s*[.:\-–—]?\s*([A-Z][^\n]{2,90})",
    re.I | re.M,
)


def detect_sections(pages: Sequence[Any]) -> None:
    """Set ``section_label`` on each page Document ('Item 7. Management's Discussion ...').

    The section carries over to following pages. Pages that list many items (tables of
    contents, cross-reference indexes) don't change the current section.
    """
    current = ""
    for page in pages:
        text = str(getattr(page, "text", "") or "")
        matches = list(_ITEM_RE.finditer(text))
        if 0 < len(matches) <= 3:
            item, title = matches[-1].group(1).upper(), matches[-1].group(2).strip()
            title = re.split(r"\s{2,}|\.{3,}|\s\d+$", title)[0].strip(" .")
            current = f"Item {item}. {title}"[:100]
        if current and page.metadata is not None:
            page.metadata.setdefault("section_label", current)


def prepare_nodes(nodes: Iterable[Any]) -> None:
    """Keep bookkeeping metadata out of embeddings and prompts."""
    for node in nodes:
        keys = list((node.metadata or {}).keys())
        node.excluded_embed_metadata_keys = [k for k in keys if k not in EMBED_METADATA_KEYS]
        node.excluded_llm_metadata_keys = [k for k in keys if k not in LLM_METADATA_KEYS]


def splitter_metadata_safe(pages: Sequence[Any]) -> None:
    """Apply ``prepare_nodes`` to page Documents before splitting, so the splitter sizes
    chunks by real text instead of reserving room for hashes and JSON."""
    prepare_nodes(pages)


_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                 "eight": 8, "nine": 9, "ten": 10}


def _to_year(token: str) -> Optional[int]:
    token = token.strip("'’ ")
    if re.fullmatch(_YEAR, token):
        return int(token)
    if re.fullmatch(r"\d{2}", token):
        return 2000 + int(token)
    return None


def parse_query_years(query: str, available_years: Iterable[Any] = ()) -> List[int]:
    """Fiscal years a question asks about.

    Handles explicit years (2021, FY21, FY2021, fiscal 2021, '21), ranges
    (2019-2021, FY21–FY23, from 2019 to 2021, between 2019 and 2021), 'since 2020',
    and relative phrases ('last three years', 'past 5 fiscal years', 'last year',
    'latest', 'year over year') resolved against the years present in the index.
    """
    q = query.replace("’", "'")
    avail = sorted({int(y) for y in available_years if str(y).strip().isdigit()})
    latest = avail[-1] if avail else None
    years: set[int] = set()
    yr = r"(?:FY\s*'?|fiscal\s+(?:year\s+)?|')?((?:19|20)\d{2}|\d{2})"

    def explicit(tok_prefix: str, tok: str) -> Optional[int]:
        # Two-digit years only count with an FY / fiscal / apostrophe prefix.
        if len(tok) == 2 and not tok_prefix:
            return None
        return _to_year(tok)

    range_pat = rf"(?:\bbetween\s+{yr}\s+and\s+{yr}|{yr}\s*(?:-|–|—|\bto\b|\bthrough\b|\buntil\b)\s*{yr})"
    for m in re.finditer(range_pat, q, re.I):
        groups = [g for g in m.groups() if g]
        if len(groups) != 2:
            continue
        a_txt, b_txt = groups
        has_prefix = bool(re.search(r"FY|fiscal|'", m.group(0), re.I))
        a, b = explicit("x" if has_prefix else "", a_txt), explicit("x" if has_prefix else "", b_txt)
        if a and b and 0 <= b - a <= 15:
            years.update(range(a, b + 1))
    for m in re.finditer(r"(FY\s*'?|fiscal\s+(?:year\s+)?|')?((?:19|20)\d{2}|(?<=FY)\d{2}|(?<=FY )\d{2}|(?<=')\d{2})(?!\d)", q, re.I):
        y = explicit(m.group(1) or "", m.group(2))
        if y and 1990 <= y <= 2100:
            years.add(y)
    since = re.search(rf"\bsince\s+{yr}", q, re.I)
    if since and latest:
        start = _to_year(since.group(1))
        if start and start <= latest:
            years.update(range(start, latest + 1))
    if latest:
        rel = re.search(r"\b(?:last|past|previous|prior|recent)\s+(\d+|" + "|".join(_NUMBER_WORDS) + r")\s+(?:fiscal\s+)?years?\b", q, re.I)
        if rel:
            n = int(rel.group(1)) if rel.group(1).isdigit() else _NUMBER_WORDS[rel.group(1).lower()]
            years.update(range(latest - n + 1, latest + 1))
        elif not years:
            if re.search(r"\b(?:year[- ]over[- ]year|yoy|compared (?:to|with) the prior year)\b", q, re.I):
                years.update({latest, latest - 1})
            elif re.search(r"\b(?:latest|most recent|current|this)\s+(?:fiscal\s+)?(?:year|filing|10-k|annual report)\b|\blast (?:fiscal )?year\b", q, re.I):
                years.add(latest)
    return sorted(years)


def node_years(node: Any) -> set[int]:
    """Fiscal years a retrieved chunk can speak to: its filing year plus table columns."""
    meta = getattr(node, "metadata", None) or {}
    found: set[int] = set()
    fy = str(meta.get("fiscal_year", "")).strip()
    if fy.isdigit():
        found.add(int(fy))
    text = node.get_content() if hasattr(node, "get_content") else str(getattr(node, "text", ""))
    found.update(int(y) for y in re.findall(r"\bFY((?:19|20)\d{2}):", text))
    return found


def year_balanced_selection(ranked: Sequence[Any], years: Sequence[int], k: int, max_k: int = 6) -> List[Any]:
    """Pick the final context from reranked candidates so each asked-for year is covered.

    Keeps the reranker's order, but when a requested year has no chunk in the top k,
    the best-ranked chunk for that year is added (up to ``max_k`` chunks in total).
    """
    ranked = collapse_repeated_passages(ranked, years)
    if not years:
        return list(ranked[:k])
    budget = min(max(k, len(years)), max_k)
    chosen = list(ranked[:k])
    covered = set().union(*(node_years(getattr(n, "node", n)) for n in chosen)) if chosen else set()
    for year in years:
        if year in covered:
            continue
        for cand in ranked[k:]:
            if year in node_years(getattr(cand, "node", cand)):
                if len(chosen) >= budget:
                    # Replace the lowest-ranked chunk whose years are all covered elsewhere.
                    for i in range(len(chosen) - 1, -1, -1):
                        others = set().union(*(node_years(getattr(n, "node", n)) for j, n in enumerate(chosen) if j != i))
                        mine = node_years(getattr(chosen[i], "node", chosen[i]))
                        if not (mine & set(years)) or (mine & set(years)) <= others:
                            chosen.pop(i)
                            break
                    else:
                        break
                chosen.append(cand)
                covered |= node_years(getattr(cand, "node", cand))
                break
    return chosen


def _passage_terms(node: Any) -> set:
    text = node.get_content() if hasattr(node, "get_content") else str(getattr(node, "text", ""))
    text = re.sub(r"\[FY\d{4}:[^\]]*\]", " ", text)  # ignore our own table annotations
    return {t for t in re.findall(r"[a-z]{3,}", text.lower())}


def collapse_repeated_passages(ranked: Sequence[Any], years: Sequence[int] = (), threshold: float = 0.8) -> List[Any]:
    """Annual reports repeat whole paragraphs year after year. Keep one copy of each.

    When near-identical passages come from different filings, the copy kept (at the best
    rank among them) is the one from a requested year, otherwise the most recent filing.
    This frees context slots for different evidence and answers undated questions from
    the latest report.
    """
    wanted = set(years)
    kept: List[Any] = []
    kept_terms: List[set] = []
    for cand in ranked:
        node = getattr(cand, "node", cand)
        terms = _passage_terms(node)
        dup_of = None
        for i, other in enumerate(kept_terms):
            if terms and other and len(terms & other) / len(terms | other) >= threshold:
                dup_of = i
                break
        if dup_of is None:
            kept.append(cand)
            kept_terms.append(terms)
            continue
        current = getattr(kept[dup_of], "node", kept[dup_of])
        cur_fy = str((current.metadata or {}).get("fiscal_year", ""))
        new_fy = str((node.metadata or {}).get("fiscal_year", ""))
        def score(fy: str) -> tuple:
            y = int(fy) if fy.isdigit() else 0
            return (y in wanted, y)
        if score(new_fy) > score(cur_fy):
            kept[dup_of] = cand
            kept_terms[dup_of] = terms
    return kept


def year_filter_values(years: Sequence[int], comparative_span: int = 2) -> List[str]:
    """Filing years that can contain data for ``years``: a filing reports its own year
    plus ``comparative_span`` prior years in its statements."""
    vals = set()
    for y in years:
        for d in range(0, comparative_span + 1):
            vals.add(str(y + d))
    return sorted(vals)


def extract_pdf_page_texts(pdf_bytes: bytes) -> List[str]:
    """Page texts that keep table rows on their own lines.

    pypdf's default mode glues older filings' tables into one line ('development10,045
    8,067'), so year columns can't be recovered. Layout mode keeps the rows; we then bind
    each row to its year columns and squeeze the layout padding out to save tokens.
    """
    import pypdf
    from io import BytesIO

    reader = pypdf.PdfReader(BytesIO(pdf_bytes))
    texts = []
    for page in reader.pages:
        try:
            raw = page.extract_text(extraction_mode="layout") or ""
        except Exception:
            raw = page.extract_text() or ""
        annotated = annotate_table_years(raw)
        lines = [re.sub(r"[ \t]{2,}", "  ", ln).strip() for ln in annotated.split("\n")]
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        texts.append(text)
    return texts


def nodes_from_chroma(data: Dict[str, Any]) -> List[Any]:
    """Rebuild proper nodes from a ``collection.get(include=["documents", "metadatas"])`` result.

    Chroma's raw metadata carries LlamaIndex bookkeeping (``_node_content`` holds the whole
    node as JSON, plus hashes and paths). Wrapping it as-is in a TextNode makes BM25 index
    all of that next to the text, so we restore the node and keep only useful metadata.
    """
    from llama_index.core.schema import TextNode
    from llama_index.core.vector_stores.utils import metadata_dict_to_node

    nodes = []
    for doc, meta in zip(data.get("documents") or [], data.get("metadatas") or []):
        if not doc or not str(doc).strip():
            continue
        meta = dict(meta or {})
        try:
            node = metadata_dict_to_node(meta, text=doc)
        except Exception:
            clean = {k: v for k, v in meta.items() if not k.startswith("_") and k not in {"doc_id", "document_id", "ref_doc_id"}}
            node = TextNode(text=doc, metadata=clean)
        prepare_nodes([node])
        nodes.append(node)
    return nodes
