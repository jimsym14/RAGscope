import sqlite3
from typing import Any
import pandas as pd
import streamlit as st
from db import get_operations_summary
from views.eval_tabs.common import (
    EXP_DB_PATH,
    render_card_header,
)


@st.fragment
def render_tab_operations(active_judge: str, active_provider: Any, is_judge_ready: bool) -> None:
    
    render_card_header(
        title="Operations",
        subtitle="Κατάσταση πειραμάτων, κάλυψη αξιολόγησης και οδηγίες αναπαραγωγής.",
        icon="database"
    )

    all_experiments, ds_map, gpt_map = get_operations_summary()
    total_runs = len(all_experiments)

    gpt_completed = sum(
        1 for _, r in all_experiments.iterrows() 
        if r["id"] in gpt_map and gpt_map[r["id"]].get("scored_questions", 0) >= r["sample_size"]
    )
    ds_completed = sum(
        1 for _, r in all_experiments.iterrows() 
        if r["id"] in ds_map and ds_map[r["id"]].get("scored_questions", 0) >= r["sample_size"]
    )

    with sqlite3.connect(EXP_DB_PATH) as conn:
        try:
            cp_count = conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
        except Exception:
            cp_count = 0

    ready_label = "Online · Ready" if is_judge_ready else "Config Needed"
    ready_color = "#34d399" if is_judge_ready else "#fbbf24"

    ops_kpis_html = f"""<div class="eval-kpi-grid">
<div class="eval-kpi-card">
<div class="eval-kpi-label">Βάση Πειραμάτων</div>
<div class="eval-kpi-val">{total_runs} <span class="eval-kpi-denom">Runs</span></div>
<div class="eval-kpi-model">11 Production + 1 Pilot</div>
<div class="eval-kpi-meta">experiments.db (Local SQLite)</div>
</div>
<div class="eval-kpi-card">
<div class="eval-kpi-label">Κάλυψη Αξιολόγησης</div>
<div class="eval-kpi-val">{gpt_completed}/{total_runs} <span class="eval-kpi-denom">Azure</span></div>
<div class="eval-kpi-model">{ds_completed}/{total_runs} DeepSeek Flash V4</div>
<div class="eval-kpi-meta">Πλήρης βαθμολόγηση ανά judge provider</div>
</div>
<div class="eval-kpi-card">
<div class="eval-kpi-label">Κατάσταση Υποδομών</div>
<div class="eval-kpi-val" style="color: {ready_color} !important;">{ready_label}</div>
<div class="eval-kpi-model">Active: {active_provider.short_name}</div>
<div class="eval-kpi-meta">Ollama Local + Dual Cloud LLM Judges</div>
</div>
<div class="eval-kpi-card">
<div class="eval-kpi-label">Ενεργά Checkpoints</div>
<div class="eval-kpi-val">{cp_count} <span class="eval-kpi-denom">Pending</span></div>
<div class="eval-kpi-model">{"Κατάσταση βάσης: Καθαρή" if cp_count == 0 else f"{cp_count} εκκρεμή checkpoints"}</div>
<div class="eval-kpi-meta">{"Όλα τα runs έχουν οριστικοποιηθεί" if cp_count == 0 else "Εκκρεμεί ανάκτηση checkpoint"}</div>
</div>
</div>"""
    st.markdown(ops_kpis_html, unsafe_allow_html=True)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_card_header(
            title="Database & Evaluation Registry",
            subtitle="Καταγεγραμμένα runs, checkpoints και κάλυψη αξιολόγησης ανά judge provider.",
            icon="database",
        )
        tab_reg, tab_cov = st.tabs(["Run Registry", "Dual-Judge Coverage Status"])

        with tab_reg:
            with sqlite3.connect(EXP_DB_PATH) as conn:
                conn.row_factory = sqlite3.Row
                try:
                    active_cp_row = conn.execute("SELECT * FROM checkpoints ORDER BY updated_at DESC LIMIT 1").fetchone()
                except Exception:
                    active_cp_row = None

            if active_cp_row:
                cp_dict = dict(active_cp_row)
                st.warning(f"Incomplete Run Detected: **{cp_dict['experiment_name']}** ({cp_dict['completed_count']}/{cp_dict['total_count']} questions completed). Next question: **Q#{cp_dict['completed_count']+1}**.", icon=":material/warning:")
            else:
                st.success("Όλα τα πειράματα στη βάση είναι οριστικοποιημένα. Δεν υπάρχουν εκκρεμή checkpoints.", icon=":material/check_circle:")

            with sqlite3.connect(EXP_DB_PATH) as conn:
                try:
                    bench_df = pd.read_sql("""
                        SELECT 
                            e.id as 'ID',
                            e.experiment_name as 'Experiment Name',
                            e.model_name as 'Model',
                            e.config_id as 'Config',
                            e.sample_size as 'Questions',
                            e.status as 'Status',
                            ROUND(AVG(d.total_duration_sec), 1) || 's' as 'Duration',
                            e.timestamp as 'Created'
                        FROM experiments e
                        LEFT JOIN detailed_results d ON e.id = d.experiment_id
                        GROUP BY e.id
                        ORDER BY e.id ASC
                    """, conn)
                except Exception:
                    bench_df = pd.DataFrame()

            if not bench_df.empty:
                st.dataframe(bench_df, width="stretch", height=320, hide_index=True)
            else:
                st.info("Δεν βρέθηκαν καταγεγραμμένα πειράματα στη βάση.", icon=":material/info:")

        with tab_cov:
            with sqlite3.connect(EXP_DB_PATH) as conn:
                try:
                    judge_overview_df = pd.read_sql("""
                        SELECT 
                            e.id as 'ID',
                            e.experiment_name as 'Experiment Name',
                            e.model_name as 'Model',
                            e.config_id as 'Config',
                            e.sample_size as 'Total Qs',
                            COALESCE(j_gpt.scored_questions, 0) || '/' || e.sample_size as 'Azure GPT-5 Coverage',
                            COALESCE(j_ds.scored_questions, 0) || '/' || e.sample_size as 'DeepSeek Coverage',
                            CASE 
                                WHEN COALESCE(j_ds.scored_questions,0) >= e.sample_size AND COALESCE(j_gpt.scored_questions,0) >= e.sample_size THEN 'Dual Scored (Complete)'
                                WHEN COALESCE(j_ds.scored_questions,0) > 0 AND COALESCE(j_gpt.scored_questions,0) > 0 THEN 'Partially Dual-Scored'
                                WHEN COALESCE(j_gpt.scored_questions,0) > 0 THEN 'Azure Only'
                                ELSE 'Pending'
                            END as 'Coverage Status'
                        FROM experiments e
                        LEFT JOIN judge_experiment_summaries j_ds ON e.id = j_ds.experiment_id AND j_ds.judge_provider = 'deepseek_v4'
                        LEFT JOIN judge_experiment_summaries j_gpt ON e.id = j_gpt.experiment_id AND j_gpt.judge_provider = 'azure_gpt5_mini'
                        ORDER BY e.id ASC
                    """, conn)
                except Exception:
                    judge_overview_df = pd.DataFrame()

            if not judge_overview_df.empty:
                st.dataframe(judge_overview_df, width="stretch", height=320, hide_index=True)
            else:
                st.info("Δεν βρέθηκαν εγγραφές κάλυψης αξιολόγησης.", icon=":material/info:")

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_card_header(
            title="CLI Reference & Reproduction Guide",
            subtitle="Εντολές για αναπαραγωγή benchmarks και αξιολογήσεων από το project environment.",
            icon="terminal",
        )
        st.markdown("""
**1. Παραγωγή Απαντήσεων (Answer Generation):**
```bash
# Δοκιμή 5 ερωτήσεων:
python3 scripts/run_benchmark.py --model llama3.1:8b --config CFG-3 --samples 5

# Πλήρες benchmark:
python3 scripts/run_benchmark.py --model gemma4:latest --config CFG-1

# Core matrix:
python3 scripts/run_benchmark.py --matrix core

# Ablation matrix:
python3 scripts/run_benchmark.py --matrix ablation

# Λίστα runs:
python3 scripts/run_benchmark.py --list
```

**2. Αξιολόγηση με LLM Judge (Azure GPT-5-mini):**
```bash
# Αξιολόγηση ενός run:
python3 scripts/run_azure_gpt5_judge.py --exp-id 6 --workers 4

# Αξιολόγηση όλων των runs:
python3 scripts/run_azure_gpt5_judge.py --all --workers 4

# Γρήγορη δοκιμή:
python3 scripts/run_azure_gpt5_judge.py --exp-id 6 --limit 1 --workers 1

# Επανάληψη αποτυχημένων:
python3 scripts/run_azure_gpt5_judge.py --exp-id 6 --retry-partials

# Κάλυψη αξιολόγησης:
python3 scripts/run_azure_gpt5_judge.py --list
```

**3. Adversarial Benchmark (Refusal Rate & Traps):**
```bash
python3 scripts/run_adversarial_cfg4_lite.py
```

**4. Hardware Telemetry & Micro-Benchmarks:**
```bash
# Γρήγορη δοκιμή χωρίς αναμονή:
python3 scripts/run_hardware_micro_benchmark_v2.py --skip-cooldown --dry-run

# Πλήρες benchmark, με αναμονές:
python3 scripts/run_hardware_micro_benchmark_v2.py
```

**5. Στατιστική Ανάλυση & Βαθμονόμηση Κριτών:**
```bash
python3 scripts/analyze_dual_judge_discrepancy.py
        """)
