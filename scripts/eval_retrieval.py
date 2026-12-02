"""Retrieval-only benchmark: how much of each question's reference evidence gets retrieved.

No LLM is called, so it runs in minutes and gives the same numbers every time.

    uv run python scripts/eval_retrieval.py --variant baseline
    uv run python scripts/eval_retrieval.py --variant improved

Metrics per question (averaged overall and per question type):
- token_recall:  share of the reference contexts' content words found in the retrieved chunks
- number_recall: share of the reference contexts' figures (3+ digits) found in the retrieved chunks
- financial_number_recall: the same, leaving out bare years (filing dates repeat across reports)
- full_hit:      token_recall >= 0.8

Both variants use the CFG-3 setup from the thesis: dense + BM25 (15 each), reciprocal
rank fusion, BGE cross-encoder reranking, K=3, BGE-small embeddings, 512-token chunks.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import shutil
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chromadb  # noqa: E402
from llama_index.core import Document, VectorStoreIndex  # noqa: E402
from llama_index.core.node_parser import SentenceSplitter  # noqa: E402
from llama_index.core.llms import MockLLM  # noqa: E402
from llama_index.core.postprocessor import SentenceTransformerRerank  # noqa: E402
from llama_index.core.retrievers import QueryFusionRetriever  # noqa: E402
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES  # noqa: E402
from llama_index.core.schema import QueryBundle, TextNode  # noqa: E402
from llama_index.core.vector_stores.types import FilterOperator, MetadataFilter, MetadataFilters  # noqa: E402
from llama_index.embeddings.huggingface import HuggingFaceEmbedding  # noqa: E402
from llama_index.retrievers.bm25 import BM25Retriever  # noqa: E402
from llama_index.vector_stores.chroma import ChromaVectorStore  # noqa: E402

import financial_retrieval as fr  # noqa: E402
import retrieval_policy as rp  # noqa: E402

STOP = set("the and for with that this from are was were has have had its their which into than also any all not but our".split())
M, K = 15, 3


def infer_meta(pages):
    from document_pipeline import _infer_document_metadata  # same inference the app uses
    return _infer_document_metadata(pages)


def build_pages(pdf: Path, variant: str):
    data = pdf.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if variant == "baseline":
        import pypdf
        from io import BytesIO
        texts = [(p.extract_text() or "").strip() for p in pypdf.PdfReader(BytesIO(data)).pages]
    else:
        texts = fr.extract_pdf_page_texts(data)
    pages = [Document(text=t, metadata={"page_number": i, "content_type": "text"}) for i, t in enumerate(texts, 1) if t]
    meta = infer_meta(pages)
    for p in pages:
        p.metadata.update(meta)
        # The bookkeeping fields the app stores on every chunk.
        p.metadata.update({
            "file_name": pdf.name, "document_fingerprint": digest, "index_config_fingerprint": digest,
            "source_aliases_json": json.dumps([pdf.name]), "source_file_hashes_json": json.dumps({pdf.name: digest}),
            "source_archive_paths_json": json.dumps({pdf.name: f"{digest[:2]}/{digest}.blob"}),
            "file_sha256": digest, "chunk_size": 512,
        })
    if variant != "baseline":
        fr.detect_sections(pages)
        fr.prepare_nodes(pages)
    return pages


def load_index(store: Path, embed):
    client = chromadb.PersistentClient(path=str(store))
    coll = client.get_collection("eval")
    index = VectorStoreIndex.from_vector_store(ChromaVectorStore(chroma_collection=coll), embed_model=embed)
    data = coll.get(include=["documents", "metadatas"])
    nodes = fr.nodes_from_chroma(data)
    return index, nodes, 0.0


def build_index(variant: str, store: Path, embed):
    if store.exists():
        shutil.rmtree(store)
    client = chromadb.PersistentClient(path=str(store))
    coll = client.get_or_create_collection("eval")
    vs = ChromaVectorStore(chroma_collection=coll)
    index = VectorStoreIndex.from_vector_store(vs, embed_model=embed)
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    t0 = time.time()
    all_nodes = []
    for pdf in sorted((ROOT / "10-K_Filings").glob("*.pdf")):
        pages = build_pages(pdf, variant)
        nodes = splitter.get_nodes_from_documents(pages)
        if variant != "baseline":
            fr.prepare_nodes(nodes)
        index.insert_nodes(nodes)
        all_nodes.extend(nodes)
    return index, all_nodes, time.time() - t0


def gold_contexts(raw: str):
    try:
        ctx = ast.literal_eval(raw)
    except Exception:
        ctx = [raw]
    out = []
    for c in ctx:
        out.extend(p for p in re.split(r"<\d+-hop>", str(c)) if p.strip())
    return out


def toks(text: str):
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 3 and t not in STOP}


def nums(text: str):
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*\.?\d*", text) if len(re.sub(r"\D", "", n)) >= 3}


def fin_nums(text: str):
    """Figures that are not bare years: amounts, shares, percentages."""
    return {n for n in nums(text) if not re.fullmatch(r"(?:19|20)\d{2}", n)}


def qtype(row):
    s = row["synthesizer_name"].lower()
    return "multi_hop_abstract" if "abstract" in s else "multi_hop_specific" if "multi" in s else "single_hop"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["baseline", "improved", "adaptive"], required=True)
    ap.add_argument("--profile", default="analyst", help="adaptive variant only: retrieval_policy profile id")
    ap.add_argument("--store", default=str(ROOT / "data" / "eval_indexes"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--reuse", action="store_true", help="reuse the index built by a previous run")
    ap.add_argument("--k", type=int, default=K, help="final context size for baseline/improved (control runs)")
    args = ap.parse_args()

    embed = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5", device="cpu")
    rerank = SentenceTransformerRerank(model="BAAI/bge-reranker-base", top_n=M, device="cpu")
    store = Path(args.store) / ("improved" if args.variant == "adaptive" else args.variant)
    if (args.reuse or args.variant == "adaptive") and store.exists():
        index, nodes, build_s = load_index(store, embed)
    else:
        index, nodes, build_s = build_index(args.variant, store, embed)
    available_years = sorted({int(n.metadata["fiscal_year"]) for n in nodes if str(n.metadata.get("fiscal_year", "")).isdigit()})

    vec = index.as_retriever(similarity_top_k=M)
    bm25_cached = BM25Retriever.from_defaults(nodes=[TextNode(text=n.get_content(), metadata=n.metadata) for n in nodes], similarity_top_k=M)
    rows = list(csv.DictReader(open(ROOT / "data" / "thesis_benchmark_103_complete.csv", encoding="utf-8")))

    results, latencies = [], []
    for row in rows:
        q = row["user_input"]
        t0 = time.time()
        if args.variant == "baseline":
            # The app rebuilds BM25 over the whole collection on every question.
            bm25 = BM25Retriever.from_defaults(nodes=[TextNode(text=n.get_content(), metadata=n.metadata) for n in nodes], similarity_top_k=M)
            retrievers, years = [vec, bm25], []
        else:
            years = fr.parse_query_years(q, available_years)
            retrievers = [vec, bm25_cached]
            if years:
                filt = MetadataFilters(filters=[MetadataFilter(key="fiscal_year", value=fr.year_filter_values(years), operator=FilterOperator.IN)])
                retrievers.append(index.as_retriever(similarity_top_k=M, filters=filt))
        k_final, pool = args.k, M
        if args.variant == "adaptive":
            plan = rp.plan_retrieval(q, years, mode=rp.MODE_ADAPTIVE, profile_id=args.profile)
            k_final, pool = plan.top_k, plan.candidate_k
            for r in retrievers:
                r.similarity_top_k = pool
        fused = QueryFusionRetriever(retrievers, similarity_top_k=pool * len(retrievers) // 2, num_queries=1,
                                     mode=FUSION_MODES.RECIPROCAL_RANK, use_async=False, llm=MockLLM())
        cands = fused.retrieve(q)
        rerank.top_n = max(len(cands), 1)
        ranked = rerank.postprocess_nodes(cands, query_bundle=QueryBundle(q))
        if args.variant == "adaptive":
            ranked = rp.apply_section_weights(ranked, plan.section_weights)
        final = fr.year_balanced_selection(ranked, years, k_final) if args.variant != "baseline" else ranked[:args.k]
        for r in retrievers:
            r.similarity_top_k = M
        latencies.append(time.time() - t0)
        got = " ".join(n.node.get_content() for n in final)
        gold = " ".join(gold_contexts(row["reference_contexts"]))
        gt, gn = toks(gold), nums(gold)
        tr = len(gt & toks(got)) / len(gt) if gt else 1.0
        nr = len(gn & nums(got)) / len(gn) if gn else None
        gf = fin_nums(gold)
        fnr = len(gf & nums(got)) / len(gf) if gf else None
        results.append({"q": q, "type": qtype(row), "years": years, "token_recall": tr, "number_recall": nr, "financial_number_recall": fnr, "k": len(final),
                        "context_words": len(got.split())})

    def summary(rs):
        nrs = [r["number_recall"] for r in rs if r["number_recall"] is not None]
        fns = [r["financial_number_recall"] for r in rs if r["financial_number_recall"] is not None]
        return {"n": len(rs), "token_recall": round(statistics.mean(r["token_recall"] for r in rs), 4),
                "number_recall": round(statistics.mean(nrs), 4) if nrs else None,
                "financial_number_recall": round(statistics.mean(fns), 4) if fns else None,
                "full_hit": round(sum(r["token_recall"] >= 0.8 for r in rs) / len(rs), 4),
                "mean_k": round(statistics.mean(r["k"] for r in rs), 2),
                "context_words": round(statistics.mean(r["context_words"] for r in rs))}

    by_type = defaultdict(list)
    for r in results:
        by_type[r["type"]].append(r)
    report = {
        "variant": args.variant, "chunks": len(nodes), "index_build_s": round(build_s, 1),
        "retrieval_latency_s": {"mean": round(statistics.mean(latencies), 3), "p95": round(sorted(latencies)[int(0.95 * len(latencies))], 3)},
        "overall": summary(results), "by_type": {k: summary(v) for k, v in sorted(by_type.items())},
        "questions_with_years": sum(bool(r["years"]) for r in results),
        "per_question": results,
    }
    suffix = f"{args.variant}_{args.profile}" if args.variant == "adaptive" else args.variant + (f"_k{args.k}" if args.k != K else "")
    out = Path(args.out or ROOT / "data" / "eval_indexes" / f"retrieval_{suffix}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "per_question"}, indent=1))


if __name__ == "__main__":
    main()
