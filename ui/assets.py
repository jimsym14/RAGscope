import base64
import html
import os
import re
from typing import Any, Dict, List, Optional

from ui.evidence import document_title, figure_markup, source_location, summarize
import streamlit as st
from ui.icons import (
    DEEPSEEK_PATH,
    OPENAI_PATH,
    get_database_icon,
    get_deepseek_icon,
    get_file_text_icon,
    get_judge_icon_svg,
    get_openai_icon,
    get_scales_icon,
    get_server_icon,
)

UI_DIR = os.path.dirname(os.path.abspath(__file__))


def b64(path: str) -> str:

    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


f_ahg_b = b64(os.path.join(UI_DIR, "AlteHaasGroteskBold.ttf"))
f_ahg_r = b64(os.path.join(UI_DIR, "AlteHaasGroteskRegular.ttf"))
f_ag_r = b64(os.path.join(UI_DIR, "AppleGaramond.ttf"))
f_ag_b = b64(os.path.join(UI_DIR, "AppleGaramond-Bold.ttf"))
f_ag_i = b64(os.path.join(UI_DIR, "AppleGaramond-Italic.ttf"))
f_ag_bi = b64(os.path.join(UI_DIR, "AppleGaramond-BoldItalic.ttf"))

title_svg_path = os.path.join(UI_DIR, "RAGscope_title.svg")
title_svg_b64 = b64(title_svg_path)
favicon_path = os.path.join(UI_DIR, "RAGscope_transparent.png")
logo_svg_path = os.path.join(UI_DIR, "RAGscope_logo.svg")
logo_svg_b64 = b64(logo_svg_path)
logo_b64 = logo_svg_b64


_CACHED_COMBINED_CSS: Optional[str] = None
_CACHED_CSS_MTIME: float = 0.0


def get_combined_css() -> str:
    global _CACHED_COMBINED_CSS, _CACHED_CSS_MTIME
    css_path = os.path.join(UI_DIR, "styles.css")
    mtime = os.path.getmtime(css_path) if os.path.exists(css_path) else 0.0
    if _CACHED_COMBINED_CSS is not None and mtime <= _CACHED_CSS_MTIME:
        return _CACHED_COMBINED_CSS
    _CACHED_CSS_MTIME = mtime
    styles_content = ""
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            styles_content = f.read()

    font_css = f"""
    <style>
    @font-face {{ font-family: 'AHG'; src: url('data:font/ttf;base64,{f_ahg_b}') format('truetype'); font-weight: 700; font-style: normal; }}
    @font-face {{ font-family: 'AHG'; src: url('data:font/ttf;base64,{f_ahg_r}') format('truetype'); font-weight: 400; font-style: normal; }}
    @font-face {{ font-family: 'AG'; src: url('data:font/ttf;base64,{f_ag_r}') format('truetype'); font-weight: 400; font-style: normal; }}
    @font-face {{ font-family: 'AG'; src: url('data:font/ttf;base64,{f_ag_b}') format('truetype'); font-weight: 700; font-style: normal; }}
    @font-face {{ font-family: 'AG'; src: url('data:font/ttf;base64,{f_ag_i}') format('truetype'); font-weight: 400; font-style: italic; }}
    @font-face {{ font-family: 'AG'; src: url('data:font/ttf;base64,{f_ag_bi}') format('truetype'); font-weight: 700; font-style: italic; }}
    </style>
    """
    _CACHED_COMBINED_CSS = font_css + f"\n<style>{styles_content}</style>"
    return _CACHED_COMBINED_CSS


def load_css() -> None:
    st.markdown(get_combined_css(), unsafe_allow_html=True)


def render_loading_screen(title: str, subtitle: str) -> None:

    html = f"""
    <div style="
        position: fixed;
        top: 0;
        left: 0;
        width: 100vw;
        height: 100vh;
        background: #0b0f19;
        z-index: 999999;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 20px;
    ">
        <div style="
            width: 44px;
            height: 44px;
            border-radius: 50%;
            border: 3px solid rgba(255, 255, 255, 0.12);
            border-top-color: #f1f5f9;
            border-right-color: #94a3b8;
            animation: classicWheelSpin 0.75s linear infinite;
            margin-bottom: 22px;
        "></div>
        <h2 style="
            font-family: 'AHG', 'SF Pro Display', -apple-system, sans-serif;
            font-size: 20px;
            font-weight: 600;
            color: #f8fafc;
            letter-spacing: -0.02em;
            margin: 0 0 8px 0;
        ">{title}</h2>
        <p style="
            font-family: 'AHG', 'SF Pro Text', -apple-system, sans-serif;
            font-size: 13.5px;
            color: #94a3b8;
            margin: 0;
            max-width: 420px;
            line-height: 1.5;
        ">{subtitle}</p>
    </div>
    <style>
        @keyframes classicWheelSpin {{
            0% {{ transform: rotate(0deg); }}
            100% {{ transform: rotate(360deg); }}
        }}
    </style>
    """
    st.markdown(html, unsafe_allow_html=True)


def sanitize_llm_markup(text: str) -> str:
    if not text:
        return ""

    cleaned = re.sub(r'<\s*/\s*s\s*p\s*a\s*n\s*>', '</span>', text, flags=re.I)
    cleaned = re.sub(r'<\s*s\s*p\s*a\s*n\b', '<span', cleaned, flags=re.I)
    cleaned = re.sub(r'<span([a-zA-Z])', r'<span \1', cleaned)
    cleaned = re.sub(r'"data[-–—−]?type=', '" data-type=', cleaned, flags=re.I)
    cleaned = re.sub(r'</span>\s*([,;.:])\s*([a-zA-Z0-9])', r'\1 \2', cleaned)
    cleaned = re.sub(r'<span\b[^>]*\bfin[-–—−]?num[-–—−]?badge\b[^>]*>(.*?)</span>', r'\1', cleaned, flags=re.DOTALL | re.IGNORECASE)
    tokens = re.split(r'(</?span\b[^>]*>)', cleaned, flags=re.IGNORECASE)
    out = []
    depth = 0
    for tok in tokens:
        if re.match(r'<span\b', tok, flags=re.IGNORECASE):
            depth += 1
            out.append(tok)
        elif re.match(r'</span\b', tok, flags=re.IGNORECASE):
            if depth > 0:
                depth -= 1
                out.append(tok)
        else:
            out.append(tok)
    out.extend(['</span>'] * depth)
    cleaned = "".join(out)
    cleaned = re.sub(r'<span\b[^>]*>\s*</span>', '', cleaned, flags=re.IGNORECASE)
    return cleaned


def highlight_financial_values(text: str, sources: Optional[List[Dict[str, Any]]] = None) -> str:
    """Mark figures in an answer. With ``sources`` each figure is checked against them
    (a tick and evidence slip when found, a 'not found' mark otherwise)."""
    if not text:
        return ""
    text = sanitize_llm_markup(text)
    number = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    scale = r"(?:trillion|billion|million|thousand|[TBMK])"
    amount = rf"\$\s*{number}\s*(?:{scale}\b)?"
    bare_scaled = rf"{number}\s*{scale}\b"
    percent = rf"[+\-−]?\s*{number}\s*%"

    financial_pattern = re.compile(
        rf"(?<![\w$])(?:"
        rf"(?P<range_percent>[+\-−]?\s*{number}\s*%?\s*(?:to|[-–—])\s*[+\-−]?\s*{number}\s*%)"
        rf"|(?P<range_amount>{amount}|{bare_scaled})\s*(?:to|[-–—])\s*(?:{amount}|{bare_scaled})"
        rf"|(?P<per_share>{amount}\s+per\s+share)"
        rf"|(?P<amount>{amount})"
        rf"|(?P<percent>{percent})"
        rf"|(?P<quantity>{bare_scaled}(?:\s+shares?)?)"
        rf")(?![\w%])",
        re.IGNORECASE,
    )
    token_pattern = re.compile(r"```[\s\S]*?```|`[^`\n]*`|</?[A-Za-z][^>]*>")
    text = _unwrap_existing_financial_badges(text)

    parts = []
    cursor = 0
    code_depth = 0
    for match in token_pattern.finditer(text):
        segment = text[cursor:match.start()]
        parts.append(segment if code_depth else _badge_financial_text(segment, financial_pattern, sources))
        token = match.group(0)
        parts.append(token)
        if token.startswith("<"):
            tag = re.match(r"<\s*(/?)\s*(code|pre)\b", token, flags=re.I)
            if tag:
                code_depth = max(0, code_depth + (-1 if tag.group(1) else 1))
        elif token.startswith("```") or token.startswith("`"):
            pass
        cursor = match.end()
    tail = text[cursor:]
    parts.append(tail if code_depth else _badge_financial_text(tail, financial_pattern, sources))
    result = "".join(parts)

    result = re.sub(r'(?<!\\)\$(?=\s*[\d,\.])', '&#36;', result)
    return result


def _unwrap_existing_financial_badges(text: str) -> str:
    span_token = re.compile(r"</?span\b[^>]*>", re.I)
    badge_class = re.compile(r"\bclass\s*=\s*(['\"])(?:[^'\"]*\bfin[-–—−]?num[-–—−]?badge\b|fig\b)[^'\"]*\1", re.I)
    stack = []
    saw_badge = bool(badge_class.search(text))
    output = []
    cursor = 0
    for match in span_token.finditer(text):
        output.append(text[cursor:match.start()])
        token = match.group(0)
        if re.match(r"</", token):
            if stack:
                is_badge = stack.pop()
                if not is_badge:
                    output.append(token)
            elif not saw_badge:
                output.append(token)
        else:
            is_badge = bool(badge_class.search(token))
            saw_badge = saw_badge or is_badge
            stack.append(is_badge)
            if not is_badge:
                output.append(token)
        cursor = match.end()
    output.append(text[cursor:])
    return "".join(output)


def _badge_financial_text(text: str, pattern: re.Pattern, sources: Optional[List[Dict[str, Any]]] = None) -> str:
    type_by_group = {
        "range_percent": "range",
        "range_amount": "range",
        "per_share": "per-share",
        "amount": "amount",
        "percent": "percent",
        "quantity": "quantity",
    }

    def replace(match: re.Match) -> str:
        value = match.group(0)

        cleaned_val = re.sub(r"\s+", "", value).lower()
        if cleaned_val in {"10k", "10-k", "10q", "10-q"}:
            return value

        value_type = next((kind for group, kind in type_by_group.items() if match.group(group)), "amount")

        safe_value = value.replace("$", "&#36;")
        if value_type == "range":
            return f'<span class="fig" data-type="range">{safe_value}</span>'
        return figure_markup(safe_value, value, value_type, sources)

    return pattern.sub(replace, text)


_INLINE_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "the", "to", "was", "were", "what",
    "when", "which", "why", "with", "across", "compare", "compared", "during", "about",
    "their", "there", "this", "that", "than", "into", "over", "under", "between",
    "here", "based", "provided", "according", "section", "item", "reports", "report",
    "note", "also", "due", "along", "factors", "primary", "years", "fiscal",
    "year", "overall", "respectively", "states", "stated", "indicates", "noted",
    "please", "suggest", "assume", "assuming", "however", "cannot", "would", "could",
    "will", "can", "may", "should", "each", "such", "more", "most", "other", "some",
}

_INLINE_PREAMBLE_PATTERNS = [
    re.compile(r"^(?:based on|according to|here (?:are|is)|to answer|as (?:requested|shown|noted|stated)|in summary|overall|in conclusion)\b", re.I),
    re.compile(r"^(?:unfortunately|please note|if you provide|you can refer|note that)\b", re.I),
]


def _extract_citation_numbers(text: str) -> set[str]:
    found = set()
    cleaned = re.sub(r"\b10-[kq]\b", "", text, flags=re.I)
    pat = re.compile(r"(?<!\w)(?P<curr>[\$€£]?)\s*(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?P<pct>%?)")
    for m in pat.finditer(cleaned):
        has_curr = bool(m.group("curr"))
        has_pct = bool(m.group("pct"))
        raw_num = m.group("num").replace(",", "")
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if 1990 <= val <= 2040 and not has_curr and not has_pct:
            continue
        if has_curr or has_pct or val >= 10 or "." in raw_num:
            found.add(raw_num)
            if has_curr:
                found.add("$" + raw_num)
            if has_pct:
                found.add(raw_num + "%")
    return found


def _extract_citation_years(text: str) -> set[str]:
    matches = set()
    for y in re.findall(r"\b(?:20\d{2}|fy\s*(?:20)?\d{2})\b", text, flags=re.I):
        norm = re.sub(r"[^0-9]", "", y)
        if len(norm) == 2:
            norm = "20" + norm
        if len(norm) == 4:
            matches.add(norm)
    return matches


def _extract_citation_tokens(text: str) -> list[str]:
    clean = re.sub(r"<[^>]+>", " ", text)
    return [w for w in re.findall(r"[a-z0-9]+", clean.lower()) if len(w) >= 3 and w not in _INLINE_STOP_WORDS]


_CITATION_SYNONYMS = {
    "costs": "cost", "sales": "sale", "drivers": "driver",
    "increased": "increase", "increases": "increase", "rose": "increase",
    "grew": "increase", "decreased": "decrease", "declined": "decrease",
    "fell": "decrease", "higher": "high", "lower": "low",
    "services": "service", "margins": "margin",
}


def _citation_terms(text: str) -> list[str]:
    return [_CITATION_SYNONYMS.get(t, t) for t in _extract_citation_tokens(text)]


def _evidence_windows(text: str) -> list[str]:
    """Return short, self-contained source passages for conservative matching.

    Do not join neighboring sentences: they may discuss different measures or
    move in opposite directions (for example, gross margin dollars versus %).
    Newlines are retained as boundaries because PDF extraction often flattens
    tables into one line per row.
    """
    windows: list[str] = []
    for line in str(text or "").splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        boundaries = list(re.finditer(r"(?<=[.!?])(?=\s+[A-Z$“\"'(])|(?<=[.!?])(?=[A-Z$“\"'(])", line))
        start = 0
        for boundary in boundaries:
            pos = boundary.start()
            prefix = line[:pos]
            last_word = re.findall(r"[A-Za-z]+", prefix[-12:])


            if prefix.endswith(".") and last_word and len(last_word[-1]) == 1:
                continue
            passage = line[start:pos].strip()
            if passage:
                windows.append(passage)
            start = pos
        tail = line[start:].strip()
        if tail:
            windows.append(tail)
    return list(dict.fromkeys(windows))


def _direct_evidence_for_claim(claim: str, source: Dict[str, Any]) -> Optional[tuple[str, float]]:


    if re.search(r"\b(?:not|no|never|cannot|can't|unable|infer|inferred|assume|assumed)\b", claim, re.I):
        return None
    source_text = str(source.get("text") or source.get("raw_text") or "")
    if not source_text.strip():
        return None
    claim_terms = set(_citation_terms(claim))
    if len(claim_terms) < 3:
        return None
    claim_years = _extract_citation_years(claim)
    claim_numbers = _extract_citation_numbers(claim)
    best: Optional[tuple[str, float]] = None
    for evidence in _evidence_windows(source_text):
        evidence_terms = set(_citation_terms(evidence))
        common_terms = claim_terms & evidence_terms
        overlap = len(common_terms) / len(claim_terms)
        if overlap < 0.85 or len(common_terms) < 3:
            continue
        if claim_years and not claim_years.issubset(_extract_citation_years(evidence)):
            continue
        if claim_numbers and not claim_numbers.issubset(_extract_citation_numbers(evidence)):
            continue



        claim_sequence = _citation_terms(claim)
        evidence_sequence = _citation_terms(evidence)
        claim_bigrams = set(zip(claim_sequence, claim_sequence[1:]))
        evidence_bigrams = set(zip(evidence_sequence, evidence_sequence[1:]))
        phrase_matches = len(claim_bigrams & evidence_bigrams)
        if phrase_matches == 0 and not claim_numbers:
            continue
        score = overlap + min(phrase_matches, 4) * 0.025
        if best is None or score > best[1]:
            best = (evidence[:700], score)
    return best


def _claim_reference(idx: int, source: Dict[str, Any], evidence: str) -> str:
    """Superscript reference after a sentence that matches a passage, with its evidence slip."""
    quote = html.escape(evidence, quote=True)
    where = html.escape(source_location(source), quote=True)
    return (
        f'<sup class="rag-inline-cite ref" data-no-copy="true" data-source-idx="{idx}" data-evidence="{quote}" '
        f'tabindex="0" role="button" aria-label="Source {idx}: {where}">{idx}'
        f'<span class="rag-citation-popover evidence-slip" role="tooltip" data-no-copy="true">'
        f'<span class="slip-head"><span class="slip-ref">Source {idx}</span>'
        f'<span class="slip-where">{where}</span></span>'
        f'<span class="slip-quote">{quote}</span>'
        f'<span class="slip-note">The sentence matches this passage.</span>'
        f'</span></sup>'
    )


def attach_inline_sources(text: str, sources: Optional[List[Dict[str, Any]]], slots: Optional[list] = None) -> str:
    """Add a reference after each sentence that matches a retrieved passage.

    With ``slots``, references are left as placeholders (and collected in ``slots``) so
    figure checking can run on the text without touching the references' own HTML."""
    if not text or not sources:
        return text or ""



    text = re.sub(r"(?<!\w)\[\d+\]", "", text)

    src_meta = []
    for idx, s in enumerate(sources, 1):
        fn = str(s.get("file_name", "Document"))
        fy = str(s.get("fiscal_year", ""))
        page = s.get("page_number")
        kind = str(s.get("content_type", "text"))
        location = f"p. {page}" if isinstance(page, int) else ""
        if kind == "table" and s.get("table_number") is not None:
            location = f"{location} · table {s['table_number']}" if location else f"table {s['table_number']}"
        elif kind == "figure_caption" and s.get("figure_number") is not None:
            location = f"{location} · figure {s['figure_number']}" if location else f"figure {s['figure_number']}"
        elif kind == "image_ocr" and s.get("image_number") is not None:
            location = f"{location} · image {s['image_number']}" if location else f"image {s['image_number']}"
        extraction_method = str(s.get("extraction_method", ""))
        extraction_label = "OCR text" if extraction_method in {"ocr_fallback", "rapidocr_ppocrv6"} else ""
        source_scope = str(s.get("source_scope", "indexed"))
        scope_label = "Temporary chat attachment" if source_scope == "chat_upload" else "Knowledge base"
        section_label = str(s.get("section_label", "")).strip()
        if section_label:
            location = f"{location} · {section_label}" if location else section_label
        title_text = f"{scope_label}: {fn}" + (f" ({fy})" if fy else "") + (f" · {location}" if location else "") + (f" · {extraction_label}" if extraction_label else "")
        src_meta.append((idx, title_text, s))

    lines = text.split("\n")
    out_lines = []
    active_year: Optional[str] = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            out_lines.append(line)
            continue

        year_heading = re.match(
            r"^(?:#{1,6}\s*)?(?:\*\*)?(?:Fiscal\s+Year\s+|FY\s*)?(20\d{2}|\d{2}):?(?:\*\*)?:?\s*$",
            stripped,
            re.I,
        )
        if year_heading:
            year = year_heading.group(1)
            active_year = "20" + year if len(year) == 2 else year
            out_lines.append(line)
            continue

        if stripped.startswith("```") or stripped.startswith(">"):
            out_lines.append(line)
            continue
        is_table_row = stripped.startswith("|")
        if is_table_row and re.fullmatch(r"\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?", stripped):
            out_lines.append(line)
            continue


        parts = re.split(r"(?<=[.!?])(?=\s+[A-Z0-9“\"'(])", line)
        rendered_parts = []
        for part in parts:
            claim = part.strip()
            claim_for_match = claim
            if active_year and active_year not in _extract_citation_years(claim):
                claim_for_match = f"{claim} {active_year}"
            matches = []
            if claim and not any(p.search(claim) for p in _INLINE_PREAMBLE_PATTERNS):
                for idx, title_text, source in src_meta:
                    evidence_match = _direct_evidence_for_claim(claim_for_match, source)
                    if evidence_match:
                        evidence, evidence_score = evidence_match
                        source_years = _extract_citation_years(
                            f"{source.get('fiscal_year', '')} {source.get('file_name', '')}"
                        )
                        exact_year = bool(active_year and active_year in source_years)
                        matches.append((idx, title_text, source, evidence, exact_year, evidence_score))
            if not matches:
                rendered_parts.append(part)
                continue


            matches.sort(key=lambda match: (match[4], match[5], -match[0]), reverse=True)
            idx, title_text, source, evidence, _, _ = matches[0]
            badge = _claim_reference(idx, source, evidence)
            if slots is not None:
                slots.append(badge)
                badge = f"\u2063CITE{len(slots) - 1}\u2063"
            if is_table_row:
                last_pipe = part.rfind("|")
                if last_pipe > 0:
                    rendered_parts.append(part[:last_pipe].rstrip() + " " + badge + " " + part[last_pipe:])
                else:
                    rendered_parts.append(part + badge)
            else:
                rendered_parts.append(part.rstrip() + badge + (part[len(part.rstrip()):] if part != part.rstrip() else ""))
        out_lines.append("".join(rendered_parts))

    return "\n".join(out_lines)


def render_assistant_message(
    content: str,
    thinking: Optional[str] = None,
    sources: Optional[List[Dict[str, Any]]] = None,
    sig: Optional[str] = "",
    rag_trace: Optional[Dict[str, Any]] = None,
    is_live_streaming: bool = False,
    animate_rag_trace: bool = False,
) -> str:
    clean_content = content or ""
    thinking_text = thinking

    if thinking_text is None and clean_content:
        if "<think>" in clean_content and "</think>" in clean_content:
            parts = clean_content.split("</think>", 1)
            thinking_text = parts[0].replace("<think>", "").strip()
            clean_content = parts[1].strip()
        elif "<think>" in clean_content:
            thinking_text = clean_content.split("<think>", 1)[1].strip()
            clean_content = ""
        elif '<div class="thought-body">' in clean_content:
            m = re.search(r'<div class="thought-body">(.*?)</div>', clean_content, flags=re.DOTALL)
            if m:
                thinking_text = m.group(1).strip()
                clean_content = re.sub(r'<details.*?</details>', '', clean_content, flags=re.DOTALL).strip()

    clean_content = re.sub(r'\\\$(\d[\d\,\.]*)', r'&#36;\1', clean_content)
    clean_content = re.sub(r'\n{3,}', '\n\n', clean_content)

    thinking_html = ""
    if thinking_text:
        thinking_text = re.sub(r'\n{3,}', '\n\n', thinking_text)
        highlighted_thinking = highlight_financial_values(thinking_text)
        if is_live_streaming and not clean_content:
            thinking_html = (
                f'<details class="thought-accordion is-thinking" open>'
                f'<summary>'
                f'<span class="thought-summary-inner">'
                f'<span class="thought-chevron">⌄</span>'
                f'<span class="thought-label-text">Thinking</span>'
                f'</span>'
                f'</summary>'
                f'<div class="thought-body">\n\n{highlighted_thinking}\n\n</div>'
                f'</details>'
            )
        else:
            thinking_html = (
                f'<details class="thought-accordion">'
                f'<summary>'
                f'<span class="thought-summary-inner">'
                f'<span class="thought-chevron">⌄</span>'
                f'<span class="thought-label-text">Thinking</span>'
                f'</span>'
                f'</summary>'
                f'<div class="thought-body">\n\n{highlighted_thinking}\n\n</div>'
                f'</details>'
            )

    if sources and not is_live_streaming:
        # The model sometimes repeats the source metadata ("Source: ..., file_name: ...").
        # The Sources section shows it properly, so drop those lines from the answer.
        clean_content = re.sub(r"(?im)^\s*(?:\*\*)?sources?(?:\*\*)?\s*:.*$\n?", "", clean_content).strip()
        clean_content = re.sub(r"\s*\((?:sources?|cited from)\s*:[^()]*\)", "", clean_content, flags=re.I)

    slots: list = []
    if not is_live_streaming and sources:
        clean_content = attach_inline_sources(clean_content, sources, slots=slots)

    highlighted_content = highlight_financial_values(clean_content, None if is_live_streaming else sources)
    for i, ref in enumerate(slots):
        highlighted_content = highlighted_content.replace(f"\u2063CITE{i}\u2063", ref)
    figures = re.findall(r'<span class="fig [^"]*"', highlighted_content)
    cited = set(re.findall(r'data-source-idx="(\d+)"', highlighted_content))
    sources_html = format_sources_component(sources, summary=summarize(figures), cited=cited) if sources else ""
    trace_html = format_rag_trace(rag_trace, animate=animate_rag_trace) if rag_trace else ""
    sig_html = sig or ""

    parts = []
    if trace_html:
        parts.append(trace_html)
    if sources_html:
        # Sources sit right under the RAG trace, so the evidence reads before the answer.
        parts.append(f'<div class="post-generation-item post-generation-sources">{sources_html}</div>')
    if thinking_html:
        parts.append(thinking_html)
    if highlighted_content:
        parts.append(highlighted_content)
    if sig_html:
        parts.append(f'<div class="post-generation-item post-generation-telemetry">{sig_html}</div>')

    return "\n\n".join(parts)


_TRACE_ICON = (
    '<svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.6" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="5" cy="5" r="2"/>'
    '<circle cx="15" cy="15" r="2"/><path d="M5 7v3a3 3 0 0 0 3 3h4a3 3 0 0 1 3 3"/></svg>'
)
_SOURCES_ICON = (
    '<svg viewBox="0 0 20 20" width="16" height="16" fill="currentColor" aria-hidden="true">'
    '<path d="M3 11.5C3 8 4.6 5.6 7.6 4.5l.6 1.2C6.6 6.5 5.9 7.6 5.8 9H8v5H3v-2.5zm9 0C12 8 13.6 5.6 16.6 4.5l.6 1.2'
    'c-1.6.8-2.3 1.9-2.4 3.3H17v5h-5v-2.5z"/></svg>'
)


def _disclosure_summary(icon: str, title: str, tags: List[str], extra_class: str = "") -> str:
    """Shared header for the trace and the sources: icon, title, short tags, Show/Hide button."""
    tag_html = "".join(f'<span class="rs-tag">{html.escape(t)}</span>' for t in tags if t)
    return (
        f'<summary class="rs-disc{extra_class}"><span class="rs-disc-icon">{icon}</span>'
        f'<span class="rs-disc-title">{html.escape(title)}</span>'
        f'<span class="rs-disc-tags">{tag_html}</span>'
        '<span class="rs-disc-toggle" aria-hidden="true"><span class="rs-disc-chev"></span></span>'
        '</summary>'
    )


def _plan_tags(plan: Dict[str, Any]) -> List[str]:
    label = str(plan.get("label") or "")
    tags = [part.strip() for part in label.split("·") if part.strip()]
    tags = [t[:1].upper() + t[1:] for t in tags]
    if plan.get("top_k"):
        k = int(plan["top_k"])
        tags.append(f"{k} passage{'s' if k != 1 else ''}")
    return tags


def format_rag_trace(trace: Dict[str, Any], *, live: bool = False, animate: bool = False) -> str:
    """How the answer was found: what kind of question it was and why the search was set up
    this way, then each step of the search with what it did."""
    if not trace.get("stages"):
        return ""
    plan = trace.get("plan") or {}
    plan_label = str(plan.get("label") or "")
    tags = ["In progress"] if live else _plan_tags(plan)
    summary = _disclosure_summary(_TRACE_ICON, "RAG trace", tags, " rag-trace-summary")

    plan_html = ""
    if plan:
        profile_id = str(plan.get("profile") or "")
        try:
            import retrieval_policy

            profile_name = ("Custom" if profile_id == retrieval_policy.CUSTOM_PROFILE
                            else retrieval_policy.PROFILES[profile_id].label) if profile_id else ""
        except Exception:
            profile_name = profile_id.title()
        facts = []
        if profile_name and plan.get("mode") != "thesis":
            facts.append(("Profile", profile_name))
        if plan.get("candidates"):
            facts.append(("Candidates", str(int(plan["candidates"]))))
        if plan.get("top_k"):
            facts.append(("Passages used", str(int(plan["top_k"]))))
        facts_html = "".join(
            f'<div class="trace-fact"><dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd></div>' for k, v in facts
        )
        reasons = "".join(f"<li>{html.escape(str(r))}</li>" for r in plan.get("rationale") or [])
        plan_html = (
            '<div class="trace-plan">'
            + (f'<dl class="trace-facts">{facts_html}</dl>' if facts_html else "")
            + (f'<div class="trace-label">Why this setup</div><ul class="trace-why">{reasons}</ul>' if reasons else "")
            + "</div>"
        )

    steps = [s for s in trace.get("stages", []) if isinstance(s, dict) and s.get("label") != plan_label]
    if steps:
        items = "".join(
            f'<li class="rag-process-step trace-step{" is-fallback" if s.get("status") == "fallback" else ""}" '
            f'style="--trace-index:{i}"><span class="trace-step-label">{html.escape(str(s.get("label", "")))}</span>'
            + (f'<span class="trace-step-detail">{html.escape(str(s.get("detail", "")))}</span>' if s.get("detail") else "")
            + "</li>"
            for i, s in enumerate(steps)
        )
    else:
        items = "".join(
            f'<li class="rag-process-step trace-step" style="--trace-index:{i}"><span class="trace-step-label">'
            f'{html.escape(str(step))}</span></li>'
            for i, step in enumerate(trace.get("process", []))
        )
    steps_html = (f'<div class="trace-label">Steps</div><ol class="trace-steps">{items}</ol>') if items else ""

    if live:
        state_attrs = ' rag-trace-live" open'
    elif animate:
        state_attrs = ' rag-trace-final rag-trace-collapse-after" open'
    else:
        state_attrs = ' rag-trace-final"'
    return (
        '<details class="rag-trace-details rs-panel' + state_attrs + ' data-no-copy="true">'
        + summary + '<div class="rag-trace-content">' + plan_html + steps_html + "</div></details>"
    )


def format_rag_response(full_text: str, is_live_streaming: bool = False) -> str:

    return render_assistant_message(content=full_text, is_live_streaming=is_live_streaming)


def render_stage_indicator(stage_text: str) -> str:

    return (
        f'<div class="rag-stage-indicator">'
        f'<span class="rag-stage-text">{html.escape(stage_text)}</span>'
        f'</div>'
    )


def render_live_process(completed: List[str], active: str, *, streaming: bool = False) -> str:
    rows = [
        f'<li class="rag-process-step trace-step is-done" style="--trace-index:{i}">'
        f'<span class="trace-step-label">{html.escape(label)}</span></li>'
        for i, label in enumerate(completed)
    ]
    if active:
        rows.append(
            f'<li class="rag-process-active trace-step is-active" style="--trace-index:{len(completed)}">'
            f'<span class="rag-process-dot" aria-hidden="true"></span><span class="rag-stage-text">{html.escape(active)}</span></li>'
        )
    stream_class = " rag-trace-streaming" if streaming else ""
    return (
        '<details class="rag-trace-details rs-panel rag-trace-live' + stream_class + '" open data-no-copy="true">'
        + _disclosure_summary(_TRACE_ICON, "RAG trace", ["In progress"], " rag-trace-summary")
        + '<div class="rag-trace-content"><ol class="trace-steps rag-process-list">' + "".join(rows) + "</ol></div></details>"
    )


def format_sources_component(
    sources: List[Dict[str, Any]], summary: str = "", cited: Optional[set] = None
) -> str:
    """The answer's sources as quotations, in their own section. Numbers match the
    references and ticks in the text; sources the answer relied on are marked."""
    if not sources:
        return ""
    cited = cited or set()
    quotes = []
    for idx, s in enumerate(sources, 1):
        attribution = [document_title(s)]
        fy = str(s.get("fiscal_year") or "").strip()
        if fy and fy.replace("FY", "") not in attribution[0]:
            attribution.append(fy if fy.startswith("FY") else f"FY{fy}")
        section = str(s.get("section_label") or "").strip()
        if section:
            attribution.append(section)
        page = s.get("page_number")
        if isinstance(page, int):
            attribution.append(f"page {page}")
        if str(s.get("extraction_method", "")) in {"ocr_fallback", "rapidocr_ppocrv6"}:
            attribution.append("read with OCR")
        if str(s.get("source_scope", "")) == "chat_upload":
            attribution.append("attached to this chat")
        snippet = str(s.get("text_snippet") or "").strip(' \t\n"“”')
        chunk_id = html.escape(str(s.get("chunk_id", "")), quote=True)
        state = " is-cited" if str(idx) in cited else ""
        title_attr = f' title="Passage {chunk_id}"' if chunk_id else ""
        quotes.append(
            f'<li class="rag-source-card src-quote{state}" data-source-idx="{idx}" id="rag-source-{idx}"{title_attr}>'
            '<span class="src-mark" aria-hidden="true">&ldquo;</span>'
            '<div class="src-body">'
            f'<blockquote class="rag-source-snippet">{html.escape(snippet) or "No excerpt available."}</blockquote>'
            f'<span class="src-attrib"><span class="src-num">{idx}</span>'
            f'<span class="src-where">{html.escape(", ".join(attribution))}</span>'
            + ('<span class="src-used">Used in the answer</span>' if state else "")
            + "</span></div></li>"
        )
    count = len(sources)
    tags = [f"{count} passage{'s' if count != 1 else ''}"] + [t.strip() for t in summary.split(",") if t.strip()]
    return (
        '<section class="rag-sources-container" data-no-copy="true" aria-label="Sources">'
        '<details class="rag-sources-accordion rs-panel" open>'
        + _disclosure_summary(_SOURCES_ICON, "Sources", tags)
        + f'<ol class="rag-sources-grid source-list">{"".join(quotes)}</ol>'
        '</details></section>'
    )


def build_relevant_snippet(text: str, query: str, max_chars: int = 220) -> str:

    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= max_chars:
        return clean

    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "for", "from",
        "how", "in", "is", "it", "of", "on", "or", "the", "to", "was", "were", "what",
        "when", "which", "why", "with", "across", "compare", "compared", "during", "about",
        "their", "there", "this", "that", "than", "into", "over", "under", "between",
    }
    token_pattern = re.compile(r"fy\s*(?:20)?\d{2}|r&d|[a-z]+|20\d{2}|\d+(?:\.\d+)?%?", re.IGNORECASE)

    def terms(value: str) -> set[str]:
        found = {re.sub(r"\s+", "", token.casefold()) for token in token_pattern.findall(value)}
        found = {term for term in found if term not in stop_words and len(term) > 1}
        if "r&d" in found or {"research", "development"}.issubset(found):
            found.update({"r&d", "research", "development"})
        for term in tuple(found):
            if term.startswith("fy") and term[2:].isdigit():
                year = term[2:]
                found.add("20" + year if len(year) == 2 else year)
            elif term.isdigit() and len(term) == 4 and term.startswith("20"):
                found.add("fy" + term[2:])
        return found

    query_terms = terms(query)
    query_years = set(re.findall(r"\b20\d{2}\b", query))
    query_years.update("20" + year for year in re.findall(r"\bFY\s*(\d{2})\b", query, re.IGNORECASE))
    if not query_terms:
        return clean[:max_chars].rstrip() + "…"

    text_tokens = [(m.group(0).casefold(), m.start(), m.end()) for m in token_pattern.finditer(clean)]
    candidates = set()
    half = max_chars // 2
    for token, start, _ in text_tokens:
        if token in query_terms:
            candidates.add(max(0, min(start - half, len(clean) - max_chars)))
    if not candidates:
        return clean[:max_chars].rstrip() + "…"

    best_start = 0
    best_score = -1
    for start in candidates:
        end = min(start + max_chars, len(clean))
        window = clean[start:end]
        overlap = len(terms(window) & query_terms)
        lowered = window.casefold()
        phrase_bonus = 4 if "research and development" in lowered else 0
        phrase_bonus += 4 if "r&d" in lowered else 0
        window_terms = terms(window)
        if ("r&d" in window_terms or {"research", "development"}.issubset(window_terms)) and window_terms.intersection({"expense", "expenses"}):
            phrase_bonus += 6
        if "percentage" in window_terms and {"total", "net", "sales"}.issubset(window_terms):
            phrase_bonus += 5
        if "operating" in window_terms and "expenses" in window_terms:
            phrase_bonus += 2
        phrase_bonus += 2 * len(query_years.intersection(window_terms))
        score = overlap + phrase_bonus
        if score > best_score:
            best_start, best_score = start, score

    end = min(best_start + max_chars, len(clean))
    if best_start > 0:
        previous_space = clean.rfind(" ", 0, best_start)
        if previous_space >= 0 and best_start - previous_space < 24:
            best_start = previous_space + 1
            end = min(best_start + max_chars, len(clean))
    if end < len(clean):
        last_space = clean.rfind(" ", best_start, end)
        if last_space > best_start + max_chars * 0.75:
            end = last_space
    snippet = clean[best_start:end].strip()
    if best_start > 0:
        snippet = "…" + snippet
    if end < len(clean):
        snippet = snippet.rstrip() + "…"
    return snippet


def export_chat_to_markdown(chat: Optional[Dict[str, Any]]) -> str:
    """Export an entire chat history into structured Markdown for clipboard copying.

    Includes for every turn:
    - User query / prompt and attached files
    - Assistant response and thinking process
    - Execution metrics (duration, TTFT, Gen time, TPS, tokens, model)
    - RAG retrieval pipeline & trace stages
    - Retrieved sources with citations, fiscal years, scores, and text snippets
    """
    if not chat:
        return ""

    title = str(chat.get("title", "Untitled Chat") or "").strip() or "Untitled Chat"
    lines = [f"# {title}", ""]

    messages = chat.get("messages", [])
    if not messages:
        lines.append("*No messages in this conversation.*")
        return "\n".join(lines)

    turn_num = 1
    for msg in messages:
        role = msg.get("role", "unknown")

        if role == "user":
            lines.append("---")
            lines.append(f"### Turn {turn_num}")
            lines.append("")
            lines.append("#### 👤 User")
            prompt_text = str(msg.get("content", "") or "").strip()
            lines.append(prompt_text)

            files = msg.get("files", [])
            if files:
                lines.append("")
                file_str = ", ".join(f"`{f}`" for f in files)
                lines.append(f"**Attached Files:** {file_str}")
            lines.append("")
            turn_num += 1

        elif role == "assistant":
            lines.append("#### 🤖 Assistant")
            lines.append("")


            thinking = msg.get("thinking")
            if thinking and str(thinking).strip():
                clean_think = str(thinking).replace("<think>", "").replace("</think>", "").strip()
                if clean_think:
                    lines.append("> **Thinking Process:**")
                    for t_line in clean_think.splitlines():
                        lines.append(f"> {t_line}")
                    lines.append("")


            raw_content = str(msg.get("content", "") or "").strip()
            if "<think>" in raw_content and "</think>" in raw_content:
                raw_content = raw_content.split("</think>", 1)[1].strip()
            clean_content = re.sub(r'<details.*?</details>', '', raw_content, flags=re.DOTALL).strip()
            clean_content = re.sub(r'<div class="stopped-[^"]*".*?</div>', '', clean_content, flags=re.DOTALL).strip()
            clean_content = re.sub(r"(?<!\w)\[\d+\]", "", clean_content)


            if msg.get("sources"):
                cited_lines = []
                active_year: Optional[str] = None
                for answer_line in clean_content.splitlines():
                    if not answer_line.strip() or answer_line.lstrip().startswith(("|", ">", "```")):
                        cited_lines.append(answer_line)
                        continue
                    year_heading = re.match(
                        r"^(?:#{1,6}\s*)?(?:\*\*)?(?:Fiscal\s+Year\s+|FY\s*)?(20\d{2}|\d{2}):?(?:\*\*)?:?\s*$",
                        answer_line.strip(),
                        re.I,
                    )
                    if year_heading:
                        year = year_heading.group(1)
                        active_year = "20" + year if len(year) == 2 else year
                        cited_lines.append(answer_line)
                        continue
                    pieces = re.split(r"(?<=[.!?])(?=\s+[A-Z0-9“\"'(])", answer_line)
                    cited_pieces = []
                    for piece in pieces:
                        claim = piece.strip()
                        citation = ""
                        if claim and not re.search(r"\[\d+\]\s*$", claim):
                            candidates = []
                            for source_idx, source in enumerate(msg.get("sources", []), 1):
                                claim_for_match = claim
                                if active_year and active_year not in _extract_citation_years(claim):
                                    claim_for_match = f"{claim} {active_year}"
                                evidence = _direct_evidence_for_claim(claim_for_match, source)
                                if evidence:
                                    source_years = _extract_citation_years(
                                        f"{source.get('fiscal_year', '')} {source.get('file_name', '')}"
                                    )
                                    exact_year = bool(active_year and active_year in source_years)
                                    candidates.append((exact_year, source_idx))
                            if candidates:
                                candidates.sort(reverse=True)
                                citation = f" [{candidates[0][1]}]"
                        cited_pieces.append(piece + citation)
                    cited_lines.append("".join(cited_pieces))
                clean_content = "\n".join(cited_lines)
            clean_content = re.sub(r'<span[^>]*>(.*?)</span>', r'\1', clean_content)
            clean_content = html.unescape(clean_content).replace('&#36;', '$')
            clean_content = re.sub(r'\\\$(\d[\d\,\.]*)', r'$\1', clean_content)

            if clean_content:
                lines.append(clean_content)
                lines.append("")


            if msg.get("stopped"):
                lines.append("*[Generation was stopped by user]*")
                lines.append("")


            metrics_items = []
            dur = msg.get("work_duration_sec")
            if dur is not None:
                metrics_items.append(f"Duration: {float(dur):.2f}s")

            sig = msg.get("sig", "")
            if sig:
                spans = re.findall(r'<span[^>]*>(.*?)</span>', sig)
                clean_spans = [s.strip() for s in spans if s.strip() and s.strip() != '|']
                if clean_spans:
                    metrics_items.append(" | ".join(clean_spans))
                else:
                    clean_sig = re.sub(r'<[^>]+>', ' ', sig).strip()
                    clean_sig = re.sub(r'\s+', ' ', clean_sig)
                    if clean_sig:
                        metrics_items.append(clean_sig)

            if metrics_items:
                lines.append("**Metrics & Telemetry:**")
                for mi in metrics_items:
                    lines.append(f"- {mi}")
                lines.append("")


            rag_trace = msg.get("rag_trace")
            if rag_trace and isinstance(rag_trace, dict):
                lines.append("**RAG Pipeline Trace:**")
                techniques = rag_trace.get("techniques", [])
                if techniques:
                    lines.append(f"- **Techniques:** {' · '.join(str(t) for t in techniques)}")
                pipeline = rag_trace.get("pipeline", [])
                if pipeline:
                    lines.append(f"- **Pipeline:** {' → '.join(str(p) for p in pipeline)}")
                stages = rag_trace.get("stages", [])
                if stages:
                    lines.append("- **Execution Stages:**")
                    for stg in stages:
                        lbl = stg.get("label", "")
                        dtl = stg.get("detail", "")
                        if lbl and dtl:
                            lines.append(f"  - **{lbl}:** {dtl}")
                        elif lbl:
                            lines.append(f"  - {lbl}")
                lines.append("")




            sources = msg.get("sources", [])
            if sources and isinstance(sources, list):
                lines.append(f"**Retrieved Sources ({len(sources)}):**")
                grouped_sources: Dict[str, list[tuple[int, Dict[str, Any]]]] = {}
                for s_idx, s in enumerate(sources, 1):
                    fn = s.get("file_name", "Document")
                    grouped_sources.setdefault(str(fn), []).append((s_idx, s))
                for filename, grouped in grouped_sources.items():
                    lines.append(f"\n##### {filename}")
                    for s_idx, s in grouped:
                        fy = s.get("fiscal_year", "")
                        fn = s.get("file_name", "Document")
                        score = s.get("score")
                        fy_part = f" ({fy})" if fy else ""
                        if isinstance(score, (int, float)) and score > 0:
                            score_part = f" [Score: {score:.4f}]"
                        elif score is not None and score != "" and score != 0:
                            score_part = f" [Score: {score}]"
                        else:
                            score_part = ""
                        scope_part = " · Temporary chat file" if s.get("source_scope") == "chat_upload" else ""
                        lines.append(f"{s_idx}. **{fn}**{fy_part}{scope_part}{score_part}")
                        if s.get("chunk_id"):
                            lines.append(f"  - Chunk ID: `{s['chunk_id']}`")
                        chunk_text = str(s.get("text") or s.get("text_snippet") or "").strip()
                        if chunk_text:
                            lines.extend(["", "  ```text", chunk_text, "  ```"])
                lines.append("")

    lines.append("---")
    return "\n".join(lines).strip()


__all__ = [
    "UI_DIR",
    "b64",
    "f_ahg_b",
    "f_ahg_r",
    "f_ag_r",
    "f_ag_b",
    "f_ag_i",
    "f_ag_bi",
    "title_svg_path",
    "title_svg_b64",
    "favicon_path",
    "logo_svg_path",
    "logo_svg_b64",
    "logo_b64",
    "load_css",
    "render_loading_screen",
    "render_assistant_message",
    "highlight_financial_values",
    "format_rag_response",
    "render_stage_indicator",
    "render_live_process",
    "format_sources_component",
    "attach_inline_sources",
    "build_relevant_snippet",
    "export_chat_to_markdown",
    "get_openai_icon",
    "get_deepseek_icon",
    "get_judge_icon_svg",
    "get_server_icon",
    "get_database_icon",
    "get_file_text_icon",
    "get_scales_icon",
    "OPENAI_PATH",
    "DEEPSEEK_PATH",
]
