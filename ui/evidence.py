"""Checks each figure in an answer against the retrieved sources, like an auditor's tick mark.

A figure counts as verified when a source states the same value, allowing for the
scale and rounding a writer would use: "$10.0 billion" matches "10,045" in a statement
reported in millions, "25%" matches "25%", "$7.49" matches "$ 7.49".
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

_SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mn": 1e6, "billion": 1e9, "b": 1e9, "bn": 1e9, "trillion": 1e12, "t": 1e12}
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_ANSWER_FIGURE = re.compile(
    rf"(?P<neg>[-−])?(?P<cur>\$)?\s*(?P<num>{_NUM})\s*(?P<pct>%)?(?:\s*(?P<scale>trillion|billion|million|thousand|bn|mn)\b)?",
    re.I,
)


@dataclass(frozen=True)
class Figure:
    value: float          # in base units (dollars, shares) or percentage points
    tolerance: float      # half of the last stated digit, in the same units
    kind: str             # "percent" | "amount"
    text: str


@dataclass(frozen=True)
class Verification:
    source_idx: int       # 1-based, as shown in the sources list
    line: str             # the source line that states the value
    stated: str           # the value as written in the source
    note: str             # how it matches, for the reader


def parse_figure(text: str) -> Optional[Figure]:
    m = _ANSWER_FIGURE.search(text)
    if not m:
        return None
    raw = m.group("num").replace(",", "")
    try:
        number = float(raw)
    except ValueError:
        return None
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    half_unit = 0.5 * 10 ** (-decimals)
    if m.group("pct"):
        return Figure(value=number, tolerance=half_unit + 1e-9, kind="percent", text=text)
    scale = _SCALES.get((m.group("scale") or "").lower(), 1.0)
    sign = -1.0 if m.group("neg") else 1.0
    return Figure(value=sign * number * scale, tolerance=half_unit * scale + 1e-9, kind="amount", text=text)


def _source_values(line: str):
    """Values stated on a source line, each with the scales it could be read in."""
    lowered = line.lower()
    for m in re.finditer(rf"(?<![\w.])\(?(?P<cur>\$)?\s*(?P<num>{_NUM})\)?\s*(?P<pct>%)?(?:\s*(?P<scale>trillion|billion|million|thousand)\b)?", line, re.I):
        raw = m.group("num").replace(",", "")
        try:
            number = float(raw)
        except ValueError:
            continue
        if m.group("pct"):
            yield m.group(0).strip(), number, "percent", (1.0,)
            continue
        if m.group("scale"):
            # Written with its unit ("$21,914 million"): read as stated, not as a table cell.
            yield m.group(0).strip(), number * _SCALES[m.group("scale").lower()], "amount", (1.0,)
            continue
        else:
            # Statements are usually "in millions"; per-share amounts and small counts are not.
            scales = (1.0, 1e6, 1e3) if "in thousands" in lowered else (1.0, 1e6)
        yield m.group(0).strip(), number, "amount", scales


def verify_figure(figure: Figure, sources: Sequence[Dict[str, Any]]) -> Optional[Verification]:
    if figure.kind == "amount" and abs(figure.value) < 10 and "." not in figure.text and "$" not in figure.text:
        return None  # bare small integers ("3 sources") are not figures worth checking
    best: Optional[Verification] = None
    for idx, source in enumerate(sources, 1):
        text = str(source.get("text") or source.get("raw_text") or source.get("text_snippet") or "")
        for line in text.splitlines():
            if not re.search(r"\d", line):
                continue
            for stated, number, kind, scales in _source_values(line):
                if kind != figure.kind:
                    continue
                for scale in scales:
                    if abs(number * scale - abs(figure.value)) <= figure.tolerance:
                        unit = "millions" if scale == 1e6 else "thousands"
                        exact = abs(number * scale - abs(figure.value)) <= 1e-6 * max(abs(figure.value), 1.0)
                        if exact and (scale == 1.0 or kind == "percent"):
                            note = "Same value in the source."
                        elif exact:
                            note = f"Same value. The source reports it in {unit}."
                        elif scale == 1.0 or kind == "percent":
                            note = f"The source states {stated}; the answer rounds it."
                        else:
                            note = f"The source states {stated} in {unit}; the answer rounds it."
                        found = Verification(source_idx=idx, line=re.sub(r"\s+", " ", line).strip(), stated=stated, note=note)
                        if best is None or (exact and not best.note.startswith("Same value")):
                            best = found
                        break
                if best is not None and best.note.startswith("Same value"):
                    return best
    return best


def figure_markup(value_html: str, raw_text: str, value_type: str, sources: Optional[Sequence[Dict[str, Any]]]) -> str:
    """HTML for one figure. Without sources (still streaming) it is plain; with sources it
    carries a tick and an evidence slip, or a mark saying it was not found."""
    if not sources:
        return f'<span class="fig" data-type="{value_type}">{value_html}</span>'
    figure = parse_figure(raw_text)
    found = verify_figure(figure, sources) if figure else None
    if found is None:
        return (
            f'<span class="fig is-unverified" data-type="{value_type}" tabindex="0" '
            f'title="Not found in the sources shown. Check it before relying on it.">{value_html}</span>'
        )
    source = sources[found.source_idx - 1]
    where = source_location(source)
    line = html.escape(found.line, quote=True)
    stated = html.escape(found.stated, quote=True)
    marked_line = line.replace(stated, f"<mark>{stated}</mark>", 1) if stated in line else line
    return (
        f'<span class="fig is-verified rag-inline-cite" data-type="{value_type}" data-source-idx="{found.source_idx}" '
        f'data-evidence="{line}" tabindex="0" role="button" '
        f'aria-label="{html.escape(raw_text, quote=True)}, verified in source {found.source_idx}">'
        f'{value_html}<sup class="tick" aria-hidden="true" data-no-copy="true">{found.source_idx}</sup>'
        f'<span class="rag-citation-popover evidence-slip" role="tooltip" data-no-copy="true">'
        f'<span class="slip-head"><span class="slip-ref">Source {found.source_idx}</span>'
        f'<span class="slip-where">{html.escape(where, quote=True)}</span></span>'
        f'<span class="slip-quote">{marked_line}</span>'
        f'<span class="slip-note">{html.escape(found.note, quote=True)}</span>'
        f'</span></span>'
    )


def document_title(source: Dict[str, Any]) -> str:
    """'Apple_10K_2016.pdf' → 'Apple 10-K 2016'; other names lose only the extension."""
    name = str(source.get("file_name") or "Document")
    stem = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", name)
    pretty = re.sub(r"[_]+", " ", stem)
    pretty = re.sub(r"\b10\s?K\b", "10-K", pretty, flags=re.I)
    pretty = re.sub(r"\b10\s?Q\b", "10-Q", pretty, flags=re.I)
    return pretty.strip() or name


def source_location(source: Dict[str, Any]) -> str:
    """'Apple 10-K 2016, Item 8, page 42' (parts that exist, comma separated)."""
    parts = [document_title(source)]
    fy = str(source.get("fiscal_year") or "").strip()
    if fy and fy.replace("FY", "") not in parts[0]:
        parts[0] = f"{parts[0]} ({fy if fy.startswith('FY') else 'FY' + fy})"
    section = str(source.get("section_label") or "").strip()
    item = re.match(r"(Item\s+\w+)", section)
    if item:
        parts.append(item.group(1))
    page = source.get("page_number")
    if isinstance(page, int):
        parts.append(f"page {page}")
    if str(source.get("source_scope", "")) == "chat_upload":
        parts.append("file attached to this chat")
    return ", ".join(parts)


def summarize(figures: List[str]) -> str:
    """'2 figures verified, 1 figure not found' from the classes of rendered figures."""
    verified = sum(1 for f in figures if "is-verified" in f)
    missing = sum(1 for f in figures if "is-unverified" in f)
    bits = []
    if verified:
        bits.append(f"{verified} figure{'s' if verified != 1 else ''} verified")
    if missing:
        bits.append(f"{missing} figure{'s' if missing != 1 else ''} not found")
    return ", ".join(bits)
