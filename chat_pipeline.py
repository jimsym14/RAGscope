from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import tiktoken
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.vector_stores.types import FilterCondition, FilterOperator, MetadataFilter, MetadataFilters
from llama_index.llms.ollama import Ollama

import financial_retrieval
import retrieval_policy
from config import MODEL_REGISTRY
from document_pipeline import (
    INDEX_LOCK,
    DirectStreamChatEngine,
    get_indexed_file_alias_map,
    patch_ollama_for_thinking,
)
from request_models import (
    HYDE_DECOUPLED,
    HYDE_MONOLITHIC,
    HYDE_OFF,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_STOPPED,
    RequestResult,
    RequestSnapshot,
)
from ui.assets import build_relevant_snippet

ProgressCallback = Callable[..., None]


def _retrievers_for_rank_fusion(vector_retriever, bm25_retriever=None, preferred_retriever=None):
    """Keep broad retrievers in fusion and append any metadata-preferred source."""
    retrievers = [vector_retriever]
    if bm25_retriever is not None:
        retrievers.append(bm25_retriever)
    if preferred_retriever is not None:
        retrievers.append(preferred_retriever)
    return retrievers


_BM25_CACHE: dict = {}
_BM25_CACHE_LOCK = threading.Lock()


def _cached_bm25(index, includes, excludes, top_k, legacy: bool = False):
    """BM25 over the eligible chunks, rebuilt only when the collection changes.

    Building it means reading every chunk out of Chroma and tokenising it, which used to
    happen on every question. The cache key is the set of chunk ids plus the file filters.
    """
    from llama_index.retrievers.bm25 import BM25Retriever

    client = index.vector_store.client
    with INDEX_LOCK:
        ids = client.get(include=[]).get("ids") or []
    key = (getattr(client, "name", ""), hashlib.sha1("\n".join(sorted(ids)).encode()).hexdigest(),
           tuple(includes), tuple(excludes), legacy)
    with _BM25_CACHE_LOCK:
        cached = _BM25_CACHE.get(key)
    if cached is None:
        with INDEX_LOCK:
            data = client.get(include=["metadatas", "documents"])
        if legacy:
            # Thesis reproduction: BM25 indexed text plus Chroma's raw metadata, as the
            # thesis runs did (see nodes_from_chroma for why the default no longer does).
            from llama_index.core.schema import TextNode
            raw = [TextNode(text=d, metadata=m or {}) for d, m in zip(data.get("documents") or [], data.get("metadatas") or []) if d and d.strip()]
        else:
            raw = financial_retrieval.nodes_from_chroma(data)
        nodes = [
            n for n in raw
            if not (includes and n.metadata.get("file_name", "") not in includes)
            and not (excludes and n.metadata.get("file_name", "") in excludes)
        ]
        if not nodes:
            return None
        cached = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=top_k)
        with _BM25_CACHE_LOCK:
            _BM25_CACHE.clear()  # keep one corpus in memory
            _BM25_CACHE[key] = cached
    cached.similarity_top_k = top_k
    return cached


def _select_context(ranked, plan, target_years, top_k):
    """Final context: thesis mode takes the reranked top k as the thesis did; the other
    modes apply the profile's section preference, collapse repeated paragraphs and keep
    one passage per requested year."""
    if plan.mode == retrieval_policy.MODE_THESIS:
        return list(ranked[:top_k])
    ranked = retrieval_policy.apply_section_weights(ranked, plan.section_weights)
    years = target_years if plan.balance_years else []
    if not plan.collapse_repeats and not years:
        return list(ranked[:top_k])
    return financial_retrieval.year_balanced_selection(ranked, years, top_k)


def _build_hyde_llm(snapshot: RequestSnapshot, small: bool) -> Ollama:
    """HyDE model for plans that need it although the user's HyDE switch was off
    (thesis CFG-4 / CFG-4-LITE). LITE uses the chosen HyDE model or the smallest installed."""
    model = snapshot.model
    if small:
        model = snapshot.hyde_model if snapshot.hyde_model and snapshot.hyde_model != snapshot.model else "llama3.2:3b"
    timeout = float(snapshot.request_timeout) if (snapshot.enable_timeout and snapshot.request_timeout > 0) else 86400.0
    return Ollama(model=model, request_timeout=timeout, temperature=0.0,
                  context_window=min(snapshot.context_window, 8192),
                  additional_kwargs={"num_predict": snapshot.hyde_num_predict})


_SCOPE_CACHE: dict = {}


def _cached_scope_metadata(index) -> Dict[str, Any]:
    """All chunk metadata (company, fiscal year, file), read once per index version.

    Used to resolve which files match the question's company and years. Reading every
    chunk's metadata on each question cost several seconds on a 10-filing index.
    """
    client = index.vector_store.client
    with INDEX_LOCK:
        ids = client.get(include=[]).get("ids") or []
    key = (getattr(client, "name", ""), hashlib.sha1("\n".join(sorted(ids)).encode()).hexdigest())
    with _BM25_CACHE_LOCK:
        cached = _SCOPE_CACHE.get(key)
    if cached is None:
        with INDEX_LOCK:
            data = client.get(include=["metadatas"])
        cached = {"metadatas": [
            {k: m.get(k) for k in ("file_name", "company_name", "fiscal_year")} for m in (data.get("metadatas") or []) if m
        ]}
        with _BM25_CACHE_LOCK:
            _SCOPE_CACHE.clear()
            _SCOPE_CACHE[key] = cached
    return cached


def build_request_llms(snapshot: RequestSnapshot) -> tuple[Ollama, Optional[Ollama], Ollama]:
    patch_ollama_for_thinking()
    actual_timeout = float(snapshot.request_timeout) if (snapshot.enable_timeout and snapshot.request_timeout > 0) else 86400.0
    answer_llm = Ollama(
        model=snapshot.model,
        request_timeout=actual_timeout,
        temperature=0.0,
        context_window=snapshot.context_window,
        additional_kwargs={"num_predict": snapshot.num_predict},
    )
    hyde_llm = None
    if snapshot.hyde_mode in {HYDE_MONOLITHIC, HYDE_DECOUPLED}:
        hyde_model = snapshot.hyde_model or snapshot.model
        hyde_llm = Ollama(
            model=hyde_model,
            request_timeout=actual_timeout,
            temperature=0.0,
            context_window=min(snapshot.context_window, 8192),
            additional_kwargs={"num_predict": snapshot.hyde_num_predict},
        )
    return answer_llm, hyde_llm, answer_llm


def _memory_from_snapshot(snapshot: RequestSnapshot) -> ChatMemoryBuffer:
    history: List[ChatMessage] = []
    for role, content in snapshot.chat_history:
        if role == "user":
            history.append(ChatMessage(role=MessageRole.USER, content=content))
        else:
            raw_c = content
            clean_c = re.sub(r"<think>.*?</think>", "", raw_c, flags=re.DOTALL)
            clean_c = re.sub(r"<details.*?</details>", "", clean_c, flags=re.DOTALL).strip()
            if clean_c:
                history.append(ChatMessage(role=MessageRole.ASSISTANT, content=clean_c))
    return ChatMemoryBuffer.from_defaults(chat_history=history, token_limit=1536)


def _split_response(response_text: str) -> tuple[str, Optional[str], bool]:
    final_answer = response_text.strip()
    thinking_text = None
    has_thinking = False
    if "<think>" in response_text and "</think>" in response_text:
        parts = response_text.split("</think>", 1)
        thinking_text = parts[0].replace("<think>", "").strip()
        final_answer = parts[1].strip()
        has_thinking = True
    elif "<think>" in response_text:
        thinking_text = response_text.split("<think>", 1)[1].strip()
        final_answer = ""
        has_thinking = True
    return final_answer, thinking_text, has_thinking


def _telemetry_sig(
    rag_duration: float,
    ttft: float,
    generation_duration: float,
    tps: float,
    total_tokens: int,
    actual_model_display: str,
) -> str:
    return f"""
<div class='rag-telemetry-container' data-no-copy='true' style='display: flex; justify-content: flex-start; align-items: center; margin-top: 10px;'>
    <div class='copy-btn' onclick='if(window.copyAgentText){{window.copyAgentText(this);}}' title='Copy to clipboard' style='display: flex; align-items: center; justify-content: center; width: 32px; height: 32px; border-radius: 8px; background-color: rgba(143, 138, 130, 0.1); border: 1px solid rgba(143, 138, 130, 0.2); color: #8f8a82; cursor: pointer; transition: all 0.2s;'>
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>
    </div>
    <div style='display: inline-flex; align-items: center; gap: 12px; font-size: 11px; opacity: 0.6; font-family: monospace; background-color: rgba(143, 138, 130, 0.1); padding: 8px 16px; border-radius: 20px; border: 1px solid rgba(143, 138, 130, 0.2); margin-left: auto;'>
        <span title='Time spent on query preparation, retrieval, reranking and context assembly'>RAG time: {rag_duration:.1f}s</span>
        <span title='Time to first generated answer token'>LLM TTFT: {ttft:.1f}s</span>
        <span title='Answer generation time'>Gen: {generation_duration:.1f}s</span>
        <span title='Tokens per second after first token'>Speed: {tps:.1f} t/s</span>
        <span title='Total tokens generated'>Tokens: {total_tokens}</span>
        <span style='opacity: 0.3;'>|</span>
        <span>Generated by {actual_model_display}</span>
    </div>
</div>
"""


def execute_rag_request(
    snapshot: RequestSnapshot,
    *,
    index: Any,
    template: Any,
    reranker: Any = None,
    cancel_event: Optional[Any] = None,
    on_progress: Optional[ProgressCallback] = None,
) -> RequestResult:
    start_time = time.time()
    live_process_steps: List[str] = []
    live_process_active = "Preparing query"
    full_response_text = ""

    def cancelled() -> bool:
        return bool(cancel_event is not None and cancel_event.is_set())

    def update_stage(label: str, complete_previous: bool = True) -> None:
        nonlocal live_process_active
        if cancelled():
            return
        if complete_previous and live_process_active:
            live_process_steps.append(live_process_active)
        live_process_active = label
        if on_progress:
            on_progress(label, full_response_text, None, list(live_process_steps))

    def stopped_result(text: str = "") -> RequestResult:
        final_answer, thinking_text, has_thinking = _split_response(text)
        duration = max(time.time() - start_time, 0.1)
        return RequestResult(
            request_id=snapshot.request_id,
            chat_id=snapshot.chat_id,
            status=STATUS_STOPPED,
            snapshot=snapshot,
            final_answer=final_answer,
            thinking_text=thinking_text,
            has_thinking=has_thinking,
            full_response_text=text,
            work_duration_sec=duration,
            stopped=True,
        )

    if cancelled():
        return stopped_result()

    update_stage("Preparing query", complete_previous=False)

    try:
        retriever_top_k = snapshot.top_k
        use_rerank = snapshot.use_reranker
        use_hybrid = snapshot.use_bm25
        use_hypo = snapshot.hyde_mode == HYDE_MONOLITHIC
        use_hyde_lite = snapshot.hyde_mode == HYDE_DECOUPLED
        retrieval_k = snapshot.retrieval_k
        selected_model_name = snapshot.model
        answer_llm, hyde_llm, fusion_llm = build_request_llms(snapshot)

        # Retrieval plan: adaptive (question type + profile), manual (sidebar) or thesis (CFG preset).
        try:
            plan_years = financial_retrieval.parse_query_years(
                snapshot.clean_prompt,
                {str(m.get("fiscal_year", "")) for m in _cached_scope_metadata(index).get("metadatas", [])},
            )
        except Exception:
            plan_years = []
        plan = retrieval_policy.plan_retrieval(
            snapshot.clean_prompt,
            plan_years,
            mode=snapshot.retrieval_mode,
            profile_id=snapshot.profile,
            thesis_preset=snapshot.thesis_preset,
            manual={
                "top_k": snapshot.top_k, "candidate_k": snapshot.retrieval_k, "use_bm25": snapshot.use_bm25,
                "use_reranker": snapshot.use_reranker, "hyde": snapshot.hyde_mode,
                "year_scope": snapshot.auto_entity_year_scope,
            },
            allow_hyde=snapshot.hyde_mode != HYDE_OFF,
            hyde_small_model=snapshot.hyde_mode == HYDE_DECOUPLED,
            custom_sections=snapshot.custom_sections,
            custom_style=snapshot.custom_style,
        )
        retriever_top_k = plan.top_k
        retrieval_k = plan.candidate_k
        use_rerank = plan.use_reranker
        use_hybrid = plan.use_bm25
        use_hypo = plan.hyde == HYDE_MONOLITHIC
        use_hyde_lite = plan.hyde == HYDE_DECOUPLED
        if (use_hypo or use_hyde_lite) and hyde_llm is None:
            hyde_llm = _build_hyde_llm(snapshot, small=use_hyde_lite)
        if use_rerank and reranker is None:
            from document_pipeline import load_reranker
            reranker = load_reranker(retriever_top_k)

        update_stage("Preparing retrievers")
        rag_trace: Dict[str, Any] = {"stages": [{"label": "Question", "detail": "Read the question and prepared it for search."}]}
        rag_trace["plan"] = {
            "mode": plan.mode, "label": plan.label, "profile": plan.profile_id, "preset": plan.preset,
            "top_k": plan.top_k, "candidates": plan.candidate_k, "rationale": list(plan.rationale),
        }
        rag_trace["stages"].append({"label": plan.label, "detail": " ".join(plan.rationale)})
        bm25_error = None
        rrf_active = False

        from llama_index.core.retrievers import QueryFusionRetriever
        from llama_index.core.retrievers.fusion_retriever import FUSION_MODES

        combined_includes = list(snapshot.file_includes)
        combined_excludes = list(snapshot.file_excludes)
        alias_map: Dict[str, str] = {}
        if combined_includes or combined_excludes:
            try:
                alias_map = get_indexed_file_alias_map(index.vector_store.client)
            except Exception:
                alias_map = {}
        retrieval_includes = sorted({alias_map.get(name, name) for name in combined_includes})
        retrieval_excludes = sorted({alias_map.get(name, name) for name in combined_excludes})
        filter_list = []
        target_years: list[int] = []
        scoped_files: list[str] = []
        scope_detail = ""
        if plan.year_scope and not retrieval_includes:
            try:
                scope_data = _cached_scope_metadata(index)
                query_words = set(re.findall(r"[a-z0-9]+", snapshot.clean_prompt.casefold()))
                indexed_years = {
                    str(meta.get("fiscal_year", "")).strip()
                    for meta in scope_data.get("metadatas") or [] if meta
                }
                target_years = financial_retrieval.parse_query_years(snapshot.clean_prompt, indexed_years)
                # A filing also reports the two prior years, so it counts as evidence for them.
                years = set(financial_retrieval.year_filter_values(target_years))
                generic_company_words = {
                    "the", "inc", "incorporated", "corp", "corporation", "company", "co", "limited", "ltd", "plc", "llc", "lp", "nv", "sa",
                }
                metadata_rows = []
                companies = set()
                for meta in scope_data.get("metadatas") or []:
                    if not meta:
                        continue
                    filename = str(meta.get("file_name", "")).strip()
                    company = str(meta.get("company_name", "")).strip()
                    fiscal_year = str(meta.get("fiscal_year", "")).strip()
                    if filename:
                        metadata_rows.append((filename, company, fiscal_year))
                    if company:
                        companies.add(company)
                company_scores = {}
                for company in companies:
                    company_tokens = set(re.findall(r"[a-z0-9]+", company.casefold())) - generic_company_words
                    overlap = company_tokens & query_words
                    if overlap:
                        company_scores[company] = len(overlap) / max(len(company_tokens), 1)
                best_company_score = max(company_scores.values(), default=0.0)
                matched_companies = {
                    company for company, score in company_scores.items()
                    if score == best_company_score
                }
                for filename, company, fiscal_year in metadata_rows:
                    if years and fiscal_year not in years:
                        continue
                    if matched_companies and company not in matched_companies:
                        continue
                    if years or matched_companies:
                        scoped_files.append(filename)
                scoped_files = sorted(set(scoped_files))
                if scoped_files:
                    asked = ", ".join(
                        ([", ".join(sorted(matched_companies))] if matched_companies else [])
                        + ([f"FY{', FY'.join(str(y) for y in target_years)}"] if target_years else [])
                    )
                    scope_detail = (
                        f"The question asks about {asked}: {len(scoped_files)} matching "
                        f"filing{'s' if len(scoped_files) != 1 else ''} searched first."
                    )
                else:
                    scope_detail = "No filing matches the company or year asked about, so all filings were searched. Rebuild the index if older files lack company and year."
            except Exception as scope_exc:
                scope_detail = f"Could not read company and year from the index ({type(scope_exc).__name__}); all filings were searched."
        if retrieval_includes:
            filter_list.append(MetadataFilter(key="file_name", value=retrieval_includes, operator=FilterOperator.IN))
        if retrieval_excludes:
            filter_list.append(MetadataFilter(key="file_name", value=retrieval_excludes, operator=FilterOperator.NIN))
        filters = MetadataFilters(filters=filter_list, condition=FilterCondition.AND) if filter_list else None
        preferred_retriever = None
        if scoped_files:
            preferred_filter_list = [
                MetadataFilter(key="file_name", value=scoped_files, operator=FilterOperator.IN)
            ]
            if retrieval_excludes:
                preferred_filter_list.append(
                    MetadataFilter(key="file_name", value=retrieval_excludes, operator=FilterOperator.NIN)
                )
            preferred_filters = MetadataFilters(filters=preferred_filter_list, condition=FilterCondition.AND)
            preferred_retriever = index.as_retriever(
                similarity_top_k=retrieval_k,
                filters=preferred_filters,
            )
        if plan.year_scope:
            rag_trace["stages"].append({
                "label": "Company and year",
                "detail": scope_detail or "Your file selection in the Knowledge base is used instead.",
            })

        vector_retriever = index.as_retriever(similarity_top_k=retrieval_k, filters=filters)
        base_retriever = None
        if use_hybrid:
            try:
                bm25_retriever = _cached_bm25(index, retrieval_includes, retrieval_excludes, retrieval_k, legacy=not plan.clean_bm25)
                if bm25_retriever is not None:
                    base_retriever = QueryFusionRetriever(
                        _retrievers_for_rank_fusion(vector_retriever, bm25_retriever, preferred_retriever),
                        similarity_top_k=retrieval_k,
                        num_queries=1,
                        mode=FUSION_MODES.RECIPROCAL_RANK,
                        use_async=False,
                        llm=fusion_llm,
                    )
                    rrf_active = True
            except Exception as exc:
                bm25_error = f"BM25 setup/retrieval unavailable: {type(exc).__name__}: {exc}"

        if base_retriever is None:
            if use_hybrid:
                if preferred_retriever is not None:
                    try:
                        base_retriever = QueryFusionRetriever(
                            _retrievers_for_rank_fusion(vector_retriever, preferred_retriever=preferred_retriever),
                            similarity_top_k=retrieval_k,
                            num_queries=1,
                            mode=FUSION_MODES.RECIPROCAL_RANK,
                            use_async=False,
                            llm=fusion_llm,
                        )
                        rrf_active = True
                    except Exception:
                        base_retriever = vector_retriever
                else:
                    base_retriever = vector_retriever
                rag_trace["stages"].append({
                    "label": "BM25 fallback",
                    "status": "fallback",
                    "detail": bm25_error or "BM25 could not initialize (empty eligible corpus); dense vector retrieval used.",
                })
            else:
                try:
                    base_retriever = QueryFusionRetriever(
                        _retrievers_for_rank_fusion(vector_retriever, preferred_retriever=preferred_retriever),
                        similarity_top_k=retrieval_k,
                        num_queries=1,
                        mode=FUSION_MODES.RECIPROCAL_RANK,
                        use_async=False,
                        llm=fusion_llm,
                    )
                    rrf_active = True
                except Exception:
                    base_retriever = vector_retriever

        hyde_transform = None
        if (use_hypo or use_hyde_lite) and hyde_llm is not None:
            from llama_index.core.indices.query.query_transform import HyDEQueryTransform
            hyde_transform = HyDEQueryTransform(include_original=True, llm=hyde_llm)
            hyde_model_name = snapshot.hyde_model or selected_model_name
            mode_name = "Monolithic" if snapshot.hyde_mode == HYDE_MONOLITHIC else "Decoupled"
            rag_trace["stages"].append({
                "label": "Draft passage (HyDE)",
                "detail": f"{hyde_model_name} wrote a likely passage; the search used it together with the question.",
            })
        else:
            rag_trace["stages"].append({"label": "No draft passage", "detail": "HyDE is off, so the search used the question as written."})

        if use_hybrid and not bm25_error:
            rag_trace["stages"].append({"label": "Meaning search", "detail": f"Up to {retrieval_k} passages close in meaning to the question (vector search)."})
            rag_trace["stages"].append({"label": "Keyword search", "detail": f"Up to {retrieval_k} passages that share the question's words (BM25)."})
        else:
            rag_trace["stages"].append({"label": "Meaning search", "detail": f"Up to {retrieval_k} passages close in meaning to the question (vector search)."})
        if preferred_retriever is not None:
            rag_trace["stages"].append({
                "label": "Matching filings first",
                "detail": "Also searched only the filings for that company and year, so they are not crowded out. The rest stay in the results.",
            })

        node_postprocessors = []
        if use_rerank and reranker is not None:
            reranker.top_n = retriever_top_k
            node_postprocessors.append(reranker)

        memory = _memory_from_snapshot(snapshot)
        system_prompt_template = getattr(template, "template", template)
        if plan.answer_style:
            reader = (retrieval_policy.PROFILES.get(plan.profile_id)
                      or retrieval_policy.custom_profile()).role
            system_prompt_template = (
                f"{system_prompt_template}\n\nThe reader is a {reader}. {plan.answer_style}"
            )
        chat_engine = DirectStreamChatEngine(
            retriever=base_retriever,
            memory=memory,
            system_prompt_template=system_prompt_template,
            node_postprocessors=node_postprocessors,
            llm=answer_llm,
        )

        if cancelled():
            return stopped_result()

        transformed_query = None
        clean_prompt = snapshot.clean_prompt
        try:
            with INDEX_LOCK:
                if hyde_transform is not None:
                    from llama_index.core.schema import QueryBundle
                    hyde_model_name = snapshot.hyde_model if use_hyde_lite else selected_model_name
                    update_stage(f"Writing hypothetical query · {hyde_model_name}")
                    transformed_query = hyde_transform.run(QueryBundle(query_str=clean_prompt), metadata=None)


                    hypo_text = ""
                    if getattr(transformed_query, "custom_embedding_strs", None) and transformed_query.custom_embedding_strs:
                        hypo_text = str(transformed_query.custom_embedding_strs[0]).strip()
                    elif getattr(transformed_query, "embedding_strs", None) and transformed_query.embedding_strs:
                        hypo_text = str(transformed_query.embedding_strs[0]).strip()
                    elif getattr(transformed_query, "query_str", None):
                        hypo_text = str(transformed_query.query_str).strip()

                    for stage in rag_trace["stages"]:
                        if "HyDE" in stage.get("label", "") and stage.get("label") != "HyDE off":
                            mode_name = "Decoupled" if use_hyde_lite else "Monolithic"
                            stage["label"] = f"HyDE ({mode_name} · {hyde_model_name})"
                            if hypo_text:
                                snippet = (hypo_text[:140] + "…") if len(hypo_text) > 140 else hypo_text
                                stage["detail"] = f"Drafted by {hyde_model_name}: \"{snippet}\""

                    search_label = "Vector + BM25" if use_hybrid and not bm25_error else "Vector"
                    if preferred_retriever is not None:
                        search_label += " + company/year preference"
                    update_stage("Searching · " + search_label)
                    nodes = base_retriever.retrieve(transformed_query)
                else:
                    search_label = "Vector + BM25" if use_hybrid and not bm25_error else "Vector"
                    if preferred_retriever is not None:
                        search_label += " + company/year preference"
                    update_stage("Searching · " + search_label)
                    nodes = chat_engine.retrieve_nodes(clean_prompt)
        except Exception as retrieval_exc:
            if hyde_transform is not None:
                for stage in rag_trace["stages"]:
                    if "HyDE" in stage.get("label", "") and stage.get("label") != "HyDE off":
                        stage["status"] = "fallback"
                        stage["label"] = "HyDE failed" if transformed_query is None else "HyDE retrieval fallback"
                        stage["detail"] = f"Query transform/retrieval failed: {type(retrieval_exc).__name__}: {retrieval_exc}. Original-query retrieval was attempted."
                transformed_query = None
            if use_hybrid:
                bm25_error = f"Hybrid retrieval failed: {type(retrieval_exc).__name__}: {retrieval_exc}"
                rrf_active = False
                fallback_retriever = index.as_retriever(similarity_top_k=retrieval_k, filters=filters)
                chat_engine._retriever = fallback_retriever
                with INDEX_LOCK:
                    nodes = fallback_retriever.retrieve(clean_prompt)
                rag_trace["stages"].append({"label": "BM25 fallback", "status": "fallback", "detail": bm25_error + "; dense vector retrieval completed."})
            elif use_hypo or use_hyde_lite:
                with INDEX_LOCK:
                    nodes = base_retriever.retrieve(clean_prompt)
            elif not rrf_active:
                with INDEX_LOCK:
                    nodes = vector_retriever.retrieve(clean_prompt)
            else:
                rrf_active = False
                with INDEX_LOCK:
                    nodes = vector_retriever.retrieve(clean_prompt)
                rag_trace["stages"].append({"label": "RRF fallback", "status": "fallback", "detail": f"Single-vector fusion failed ({type(retrieval_exc).__name__}); dense retrieval completed."})

        if cancelled():
            return stopped_result()

        if (use_hybrid and not bm25_error) or rrf_active:
            rag_trace["stages"].append({"label": "Combined results", "detail": f"Merged the searches into one ranking of {len(nodes)} passages (RRF)."})
        else:
            rag_trace["stages"].append({"label": "Results", "detail": f"{len(nodes)} passages found."})
        rrf_output_count = len(nodes)
        rerank_input_count = len(nodes)
        if chat_engine.has_reranker:
            update_stage(f"Reranking · {rerank_input_count} → {retriever_top_k}")
            if reranker is not None:
                # Keep the full ranking: repeated passages are collapsed before the top k is taken.
                reranker.top_n = max(rerank_input_count, retriever_top_k)
            ranked = chat_engine.rerank_nodes(nodes, clean_prompt)
            if reranker is not None:
                reranker.top_n = retriever_top_k
            nodes = _select_context(ranked, plan, target_years, retriever_top_k)
            rag_trace["stages"].append({"label": f"Reranked {rerank_input_count} to {len(nodes)}", "detail": f"A second model read each of the {rerank_input_count} passages with the question and kept the best {len(nodes)}."
                                        + (f" Each year asked about (FY{', FY'.join(str(y) for y in target_years)}) keeps at least one passage." if target_years else "")})
        else:
            nodes = _select_context(nodes, plan, target_years, retriever_top_k)
            rag_trace["stages"].append({"label": "No reranking", "detail": "Kept the search order."})

        update_stage("Preparing context")
        context_nodes = list(nodes)
        if snapshot.uploaded_context_chunks:
            from llama_index.core.schema import NodeWithScore, TextNode
            from file_extractors import select_temporary_context



            try:
                encoding = tiktoken.get_encoding("cl100k_base")
                count_tokens = lambda value: len(encoding.encode(str(value or "")))
            except Exception:
                count_tokens = lambda value: max(1, len(str(value or "")) // 4)
            base_tokens = (
                count_tokens(snapshot.system_prompt.replace("{context_str}", ""))
                + count_tokens(clean_prompt)
                + sum(count_tokens(content) for _role, content in snapshot.chat_history)
                + sum(count_tokens(getattr(getattr(item, "node", item), "text", "")) for item in nodes)
            )
            answer_reserve = min(max(int(snapshot.num_predict), 512), max(512, snapshot.context_window // 3))
            safety_reserve = max(256, int(snapshot.context_window * 0.06))
            attachment_budget = max(
                0,
                int(snapshot.context_window) - base_tokens - answer_reserve - safety_reserve,
            )
            selected_attachments = select_temporary_context(
                snapshot.uploaded_context_chunks,
                attachment_budget,
            )

            for attachment in selected_attachments:
                text = str(attachment.get("text", "")).strip()
                filename = str(attachment.get("file_name", "Attachment"))
                if not text:
                    continue
                metadata = {
                    "file_name": filename,
                    "source_aliases_json": json.dumps([filename], ensure_ascii=False),
                    "source_scope": "chat_upload",
                    "content_type": attachment.get("content_type", "text"),
                    "page_number": attachment.get("page_number"),
                    "image_number": attachment.get("image_number"),
                    "section_label": attachment.get("section_label"),
                    "extraction_method": attachment.get("extraction_method", "text_extraction"),
                    "ocr_confidence": attachment.get("ocr_confidence"),
                }
                context_nodes.append(NodeWithScore(node=TextNode(text=text, metadata=metadata), score=1.0))
        llm_messages = chat_engine.assemble_context(context_nodes, clean_prompt)
        attachment_count = len(context_nodes) - len(nodes)
        rag_trace["stages"].append({
            "label": "Passages for the answer",
            "detail": f"{len(nodes)} from your filings" + (f" and {attachment_count} from files attached to this chat." if attachment_count else "."),
        })

        pipeline = []
        if transformed_query is not None:
            pipeline.append("HyDE Lite" if use_hyde_lite else "HyDE")
        pipeline.append(f"Vector ≤{retrieval_k}")
        if use_hybrid and not bm25_error:
            pipeline.append(f"BM25 ≤{retrieval_k}")
        elif bm25_error:
            pipeline.append("BM25 fallback")
        if preferred_retriever is not None:
            pipeline.append(f"Company/year preference ≤{retrieval_k}")
        if rrf_active:
            pipeline.append(f"RRF {rrf_output_count}")
        if chat_engine.has_reranker:
            pipeline.append(f"Rerank {rerank_input_count}→{len(nodes)}")
        pipeline.append(f"Context {len(context_nodes)}")
        rag_trace["pipeline"] = pipeline

        techniques = []
        if transformed_query is not None:
            techniques.append("HyDE")
        if use_hybrid and not bm25_error:
            techniques.append("BM25")
        if preferred_retriever is not None:
            techniques.append("Company/year preference")
        if chat_engine.has_reranker:
            techniques.append("Reranking")
        rag_trace["techniques"] = techniques

        if cancelled():
            return stopped_result()

        update_stage(f"Generating answer · {selected_model_name} · waiting for first token")
        generation_start_time = time.time()
        chat_response = chat_engine.stream_from_messages(
            llm_messages,
            context_nodes,
            clean_prompt,
            cancel_event=cancel_event,
        )
        rag_trace["stages"].append({"label": "Answer", "detail": f"Written by {selected_model_name}."})
        if on_progress:
            on_progress(live_process_active, full_response_text, rag_trace, list(live_process_steps))

        first_token_time = None
        last_progress_time = 0.0

        for chunk in chat_response.response_gen:
            if cancelled():
                return stopped_result(full_response_text)

            if first_token_time is None:
                first_token_time = time.time()

            full_response_text += chunk

            now = time.time()
            if on_progress and now - last_progress_time >= 0.04:
                on_progress(
                    live_process_active,
                    full_response_text,
                    rag_trace,
                    list(live_process_steps),
                )
                last_progress_time = now

        if cancelled():
            return stopped_result(full_response_text)

        if on_progress:
            on_progress(
                live_process_active,
                full_response_text,
                rag_trace,
                list(live_process_steps),
            )

        duration = max(time.time() - start_time, 0.1)
        rag_duration = max(generation_start_time - start_time, 0.0)
        generation_duration = max(time.time() - generation_start_time, 0.1)
        ttft = (first_token_time - generation_start_time) if first_token_time else generation_duration
        enc = tiktoken.get_encoding("cl100k_base")
        total_tokens = len(enc.encode(full_response_text))
        tps = total_tokens / max(generation_duration - ttft, 0.1)
        actual_model_display = getattr(answer_llm, "model", selected_model_name)
        rag_trace["process"] = [*live_process_steps, live_process_active]
        rag_trace["summary"] = {
            "rag_time": rag_duration,
            "ttft": ttft,
            "generation": generation_duration,
            "speed": tps,
            "tokens": total_tokens,
            "model": actual_model_display,
        }
        rag_trace["process"][-1] = f"Generated answer · {selected_model_name}"

        sig = _telemetry_sig(rag_duration, ttft, generation_duration, tps, total_tokens, actual_model_display)
        msg_sources = []
        retrieved_files = []
        retrieved_chunks = []
        if hasattr(chat_response, "source_nodes") and chat_response.source_nodes:
            for node in chat_response.source_nodes:
                file_name = node.metadata.get("file_name", "Unknown") if (hasattr(node, "metadata") and node.metadata) else "Unknown"
                try:
                    source_aliases = json.loads(node.metadata.get("source_aliases_json", "[]"))
                except (TypeError, ValueError):
                    source_aliases = [file_name]
                if not isinstance(source_aliases, list) or not source_aliases:
                    source_aliases = [file_name]
                display_file_name = next(
                    (name for name in combined_includes if name in source_aliases),
                    next((name for name in source_aliases if name), file_name),
                )
                if display_file_name not in retrieved_files:
                    retrieved_files.append(display_file_name)
                raw_text = node.text if hasattr(node, "text") else str(node)
                snip_preview = build_relevant_snippet(raw_text, clean_prompt, max_chars=220)
                raw_score = getattr(node, "score", None)
                parsed_score = round(float(raw_score), 4) if isinstance(raw_score, (int, float)) else 0.0
                fy_value = str(node.metadata.get("fiscal_year", "")).strip()
                fy_match = re.search(r"(20\d\d)", display_file_name)
                fy = f"FY{fy_value}" if fy_value else (f"FY{fy_match.group(1)}" if fy_match else "")
                node_id = getattr(getattr(node, "node", None), "id_", "") or getattr(node, "id_", "")
                msg_sources.append({
                    "file_name": display_file_name,
                    "source_aliases": source_aliases,
                    "fiscal_year": fy,
                    "page_number": node.metadata.get("page_number"),
                    "content_type": node.metadata.get("content_type", "text"),
                    "table_number": node.metadata.get("table_number"),
                    "figure_number": node.metadata.get("figure_number"),
                    "image_number": node.metadata.get("image_number"),
                    "section_label": node.metadata.get("section_label"),
                    "source_scope": node.metadata.get("source_scope", "indexed"),
                    "extraction_method": node.metadata.get("extraction_method", "pdf_text"),
                    "score": parsed_score,
                    "text_snippet": snip_preview,
                    "text": raw_text,
                    "chunk_id": str(node_id),
                })
                retrieved_chunks.append({
                    "file_name": display_file_name,
                    "source_aliases": source_aliases,
                    "page_number": node.metadata.get("page_number"),
                    "content_type": node.metadata.get("content_type", "text"),
                    "table_number": node.metadata.get("table_number"),
                    "figure_number": node.metadata.get("figure_number"),
                    "image_number": node.metadata.get("image_number"),
                    "section_label": node.metadata.get("section_label"),
                    "source_scope": node.metadata.get("source_scope", "indexed"),
                    "extraction_method": node.metadata.get("extraction_method", "pdf_text"),
                    "score": parsed_score,
                    "text": raw_text,
                })

        final_answer, thinking_text, has_thinking = _split_response(full_response_text)
        analytics_data = {
            "chat_id": snapshot.chat_id,
            "timestamp": datetime.now().isoformat(),
            "model_name": actual_model_display,
            "query_text": clean_prompt,
            "response_text": final_answer,
            "has_thinking": has_thinking,
            "thinking_text": thinking_text,
            "ttft_sec": ttft,
            "total_duration_sec": duration,
            "speed_tps": tps,
            "total_tokens": total_tokens,
            "advanced_rag_enabled": bool(use_rerank or use_hybrid or use_hypo or use_hyde_lite),
            "use_reranker": snapshot.use_reranker,
            "use_bm25": snapshot.use_bm25,
            "use_hyde": snapshot.use_hyde or snapshot.use_hyde_lite,
            "chunk_size": snapshot.chunk_size,
            "top_k": snapshot.top_k,
            "context_window": snapshot.context_window,
            "retrieved_files": json.dumps(retrieved_files),
            "retrieved_chunks": json.dumps([
                chunk for chunk in retrieved_chunks
                if chunk.get("source_scope") != "chat_upload"
            ]),
            "ragas_faithfulness": None,
            "ragas_answer_relevancy": None,
            "ragas_context_precision": None,
            "ragas_context_recall": None,
            "ragas_overall": None,
        }
        return RequestResult(
            request_id=snapshot.request_id,
            chat_id=snapshot.chat_id,
            status=STATUS_DONE,
            snapshot=snapshot,
            final_answer=final_answer,
            thinking_text=thinking_text,
            has_thinking=has_thinking,
            full_response_text=full_response_text,
            sources=msg_sources,
            retrieved_files=retrieved_files,
            retrieved_chunks=retrieved_chunks,
            sig=sig,
            rag_trace=rag_trace,
            work_duration_sec=duration,
            analytics=analytics_data,
        )
    except Exception as exc:
        if cancelled():
            return stopped_result(full_response_text)
        err_msg = str(exc).strip() or type(exc).__name__
        return RequestResult(
            request_id=snapshot.request_id,
            chat_id=snapshot.chat_id,
            status=STATUS_FAILED,
            snapshot=snapshot,
            final_answer=f"*Error generating response: {err_msg}*",
            full_response_text=full_response_text,
            work_duration_sec=max(time.time() - start_time, 0.1),
            error=err_msg,
        )
