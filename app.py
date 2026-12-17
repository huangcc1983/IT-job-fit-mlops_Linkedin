import ast
import hashlib
import html
import json
import os
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from predictor_engine import JobFamilyPredictor
from llm_advisor import AVAILABLE_MODELS, generate_career_advice, resolve_api_key, test_api_key, analyze_top_feature_alignment
from report_generator import build_diagnosis_pdf
from text_extractor import extract_profile_from_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PKL_FILE = os.path.join(BASE_DIR, "job_family_classifier_g3a.pkl")
CATALOG_FILE = os.path.join(BASE_DIR, "step8_ui_catalog.json")
WEIGHTS_FILE = os.path.join(BASE_DIR, "step6_top_feature_weights.csv")
TOP_CERT_WEIGHTS_FILE = os.path.join(BASE_DIR, "step6_top_cert_weights.csv")
SALARY_STATS_FILE = os.path.join(BASE_DIR, "step8_salary_stats.csv")
RIDGE_PREMIUM_FILE = os.path.join(BASE_DIR, "step8_ridge_salary_premium.csv")
RIDGE_METRICS_FILE = os.path.join(BASE_DIR, "step8_ridge_salary_metrics.json")
CONFUSION_MATRIX_FILE = os.path.join(BASE_DIR, "step7_confusion_matrix.csv")
PREVALENCE_FILE = os.path.join(BASE_DIR, "step8_family_prevalence.csv")
ENRICHED_FILE = os.path.join(BASE_DIR, "step8_us_salary_subset.csv.gz")
SPLIT_MAP_FILE = ENRICHED_FILE  # 雲端輕量化後已將年薪子集與切分資訊整併為單一壓縮檔，保留雙常數相容舊介面
TAB1_SCRIPT_FILE = os.path.join(BASE_DIR, "tab4_kdd_mlops_script_V3.md")
ML_MAP_RAW_FILE = os.path.join(BASE_DIR, "step6_ml_algorithm_map_raw.png")
ML_MAP_ANNOTATED_FILE = os.path.join(BASE_DIR, "step6_ml_algorithm_map_annotated.png")
KAGGLE_SOURCE_IMG = os.path.join(BASE_DIR, "kaggle_dataset_source.png")
GANTT_IMG = os.path.join(BASE_DIR, "step2_project_gantt.png")
LINKEDIN_IMG = os.path.join(BASE_DIR, "LinkedIn.png")

GEMINI_MODEL_OPTIONS = list(AVAILABLE_MODELS)

st.set_page_config(
    page_title="IT 職務家族適配度預測與 AI 職涯建議系統",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --bg-base: #0B1120;
        --bg-surface: #111C31;
        --bg-surface-soft: rgba(17, 28, 49, 0.72);
        --bg-elevated: #1A2742;
        --border-subtle: rgba(148, 163, 184, 0.16);
        --border-default: #243452;
        --primary: #0284C7;
        --primary-hover: #0EA5E9;
        --accent-sky: #38BDF8;
        --accent-emerald: #10B981;
        --accent-amber: #F59E0B;
        --accent-indigo: #818CF8;
        --text-primary: #F1F5F9;
        --text-secondary: #94A3B8;
        --radius-sm: 6px;
        --radius-md: 10px;
        --radius-lg: 14px;
        --shadow-card: 0 4px 20px rgba(2, 6, 23, 0.34);
        --transition-fast: 180ms cubic-bezier(0.22, 1, 0.36, 1);
        --font-sans: "Inter", "Noto Sans TC", "Microsoft JhengHei", "PingFang TC", "Segoe UI", sans-serif;
        --font-mono: "JetBrains Mono", Consolas, monospace;
    }

    [data-testid="stMainBlockContainer"],
    .block-container {
        max-width: 1320px !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }

    html, body, [class*="css"] {
        font-family: var(--font-sans);
    }

    /* ---------- 頁首品牌英雄區 ---------- */
    .app-hero-header {
        position: relative;
        overflow: hidden;
        padding: 1.3rem 1.55rem 1.2rem 1.55rem;
        border-radius: var(--radius-lg);
        border: 1px solid var(--border-default);
        border-left: 4px solid var(--accent-sky);
        background:
            radial-gradient(circle at 92% 18%, rgba(56, 189, 248, 0.14), transparent 42%),
            radial-gradient(circle at 75% 110%, rgba(16, 185, 129, 0.08), transparent 45%),
            linear-gradient(135deg, rgba(17, 28, 49, 0.96), rgba(11, 17, 32, 0.96));
        box-shadow: var(--shadow-card);
        margin-bottom: 1.0rem;
    }
    .app-hero-kicker {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--accent-sky);
        margin-bottom: 0.32rem;
    }
    .app-hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        line-height: 1.28;
        letter-spacing: -0.01em;
        color: var(--text-primary);
        margin: 0 0 0.4rem 0;
    }
    .app-hero-sub {
        font-size: 0.94rem;
        color: var(--text-secondary);
        line-height: 1.5;
        margin: 0 0 0.78rem 0;
    }
    .app-hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .app-hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        padding: 0.26rem 0.72rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        color: #CBD5E1;
        background: rgba(26, 39, 66, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.22);
    }
    .app-hero-pill .pill-dot {
        width: 7px;
        height: 7px;
        border-radius: 999px;
        display: inline-block;
    }
    .pill-dot-sky { background: var(--accent-sky); box-shadow: 0 0 8px rgba(56, 189, 248, 0.7); }
    .pill-dot-emerald { background: var(--accent-emerald); box-shadow: 0 0 8px rgba(16, 185, 129, 0.65); }
    .pill-dot-indigo { background: var(--accent-indigo); box-shadow: 0 0 8px rgba(129, 140, 248, 0.65); }

    /* ---------- 頁籤、按鈕、橫向 Radio 微互動 ---------- */
    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.35rem;
        border-bottom: 1px solid var(--border-default);
        padding-bottom: 0.2rem;
        margin-bottom: 0.85rem;
    }
    [data-testid="stTabs"] [role="tab"] {
        border-radius: var(--radius-sm) var(--radius-sm) 0 0;
        padding: 0.55rem 0.95rem;
        color: var(--text-secondary);
        font-weight: 600;
        transition: color var(--transition-fast), background-color var(--transition-fast);
    }
    [data-testid="stTabs"] [role="tab"]:hover {
        color: var(--text-primary);
        background: rgba(56, 189, 248, 0.08);
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color: var(--accent-sky);
        background: rgba(56, 189, 248, 0.10);
    }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background-color: var(--accent-sky) !important;
        height: 3px !important;
        border-radius: 3px 3px 0 0;
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.55);
    }

    [data-testid="stMain"] .stButton > button {
        border-radius: var(--radius-sm);
        font-weight: 600;
        transition: transform var(--transition-fast), border-color var(--transition-fast),
                    background-color var(--transition-fast), box-shadow var(--transition-fast);
    }
    [data-testid="stMain"] .stButton > button[kind="secondary"] {
        background: rgba(20, 32, 56, 0.82);
        border: 1px solid var(--border-default);
        color: var(--text-primary);
    }
    [data-testid="stMain"] .stButton > button[kind="secondary"]:hover {
        border-color: var(--accent-sky);
        background: rgba(26, 44, 76, 0.95);
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(2, 6, 23, 0.42);
    }
    [data-testid="stMain"] .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0284C7, #0369A1);
        border: 1px solid rgba(56, 189, 248, 0.45);
        color: #FFFFFF;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.30);
    }
    [data-testid="stMain"] .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #0EA5E9, #0284C7);
        border-color: #7DD3FC;
        transform: translateY(-1px);
        box-shadow: 0 8px 22px rgba(2, 132, 199, 0.45);
    }
    [data-testid="stMain"] .stButton > button:active {
        transform: translateY(0);
    }

    [data-testid="stMain"] div[data-testid="stRadio"] > label {
        font-size: 0.86rem;
        font-weight: 600;
        color: var(--text-secondary);
        margin-bottom: 0.35rem;
    }
    [data-testid="stMain"] div[data-testid="stRadio"] div[role="radiogroup"] {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        padding: 0.35rem;
        width: fit-content;
        max-width: 100%;
    }
    [data-testid="stMain"] div[data-testid="stRadio"] div[role="radiogroup"] > label {
        margin: 0 !important;
        padding: 0.4rem 0.85rem !important;
        border-radius: var(--radius-sm);
        border: 1px solid transparent;
        background: transparent;
        cursor: pointer;
        transition: background-color var(--transition-fast), border-color var(--transition-fast);
    }
    [data-testid="stMain"] div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {
        background: rgba(56, 189, 248, 0.09);
        border-color: rgba(56, 189, 248, 0.25);
    }
    [data-testid="stMain"] div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        background: rgba(2, 132, 199, 0.22);
        border-color: rgba(56, 189, 248, 0.55);
        box-shadow: inset 0 1px 0 rgba(125, 211, 252, 0.16);
    }
    [data-testid="stMain"] div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #E0F2FE !important;
        font-weight: 600;
    }

    [data-testid="stMain"] div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--bg-surface-soft);
        border-color: var(--border-default) !important;
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-card);
    }
    [data-testid="stMain"] div[data-testid="stMetric"] {
        background: linear-gradient(160deg, rgba(20, 32, 56, 0.88), rgba(15, 23, 42, 0.78));
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        padding: 0.75rem 0.95rem;
        font-variant-numeric: tabular-nums;
        transition: border-color var(--transition-fast);
    }
    [data-testid="stMain"] div[data-testid="stMetric"]:hover {
        border-color: rgba(56, 189, 248, 0.42);
    }
    [data-testid="stExpander"] {
        border-radius: var(--radius-md) !important;
        border-color: var(--border-default) !important;
        background: rgba(17, 28, 49, 0.55);
        transition: border-color var(--transition-fast);
    }
    [data-testid="stExpander"]:hover {
        border-color: rgba(56, 189, 248, 0.36) !important;
    }

    /* ---------- 標題與章節卡片 ---------- */
    .section-title {
        font-size: 1.34rem;
        font-weight: 750;
        letter-spacing: 0.01em;
        color: var(--text-primary);
        margin-top: 0.45rem;
        margin-bottom: 0.55rem;
        line-height: 1.35;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .section-title::before {
        content: "";
        display: inline-block;
        width: 4px;
        height: 1.15rem;
        border-radius: 999px;
        background: linear-gradient(180deg, var(--accent-sky), var(--primary));
        flex-shrink: 0;
    }
    .block-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #E2E8F0;
        margin-top: 0.3rem;
        margin-bottom: 0.45rem;
        line-height: 1.38;
    }
    .chapter-hero-banner {
        padding: 1.0rem 1.25rem;
        border-radius: var(--radius-md);
        border: 1px solid rgba(56, 189, 248, 0.26);
        border-left: 4px solid var(--accent-sky);
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.13), rgba(26, 39, 66, 0.55));
        margin-bottom: 1.05rem;
    }
    .chapter-hero-kicker {
        font-size: 0.8rem;
        font-weight: 700;
        color: var(--accent-sky);
        letter-spacing: 0.05em;
        margin-bottom: 0.22rem;
    }
    .chapter-hero-heading {
        font-size: 1.3rem;
        font-weight: 800;
        color: var(--text-primary);
        line-height: 1.35;
    }
    .story-section-card {
        padding: 0.72rem 1.02rem;
        border-radius: var(--radius-sm);
        border: 1px solid var(--border-subtle);
        background: rgba(26, 39, 66, 0.46);
        margin-top: 0.85rem;
        margin-bottom: 0.65rem;
    }
    .story-section-card.accent-blue {
        border-left: 4px solid var(--accent-sky);
        background: linear-gradient(90deg, rgba(56, 189, 248, 0.12), rgba(26, 39, 66, 0.38));
    }
    .story-section-card.accent-teal {
        border-left: 4px solid var(--accent-emerald);
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.12), rgba(26, 39, 66, 0.38));
    }
    .story-section-card.accent-amber {
        border-left: 4px solid var(--accent-amber);
        background: linear-gradient(90deg, rgba(245, 158, 11, 0.12), rgba(26, 39, 66, 0.38));
    }
    .story-sub-heading {
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 0;
        line-height: 1.4;
    }

    /* ---------- 14 欄跨表範例表（比照純 Markdown 表 1 格式與底色） ---------- */
    .sample-14col-wrap {
        width: 100%;
        overflow-x: auto;
        margin-top: 0.35rem;
        margin-bottom: 0.85rem;
    }
    .sample-14col-table {
        width: 100%;
        min-width: 640px;
        border-collapse: collapse;
        table-layout: fixed;
        background: transparent;
        font-variant-numeric: tabular-nums;
    }
    .sample-14col-table thead th {
        background: #16223A;
        color: #E2E8F0;
        text-align: left;
        vertical-align: middle;
        padding: 9px 12px;
        font-size: 0.92rem;
        font-weight: 700;
        border: 1px solid var(--border-subtle);
    }
    .sample-14col-table tbody td {
        background: transparent;
        color: #E2E8F0;
        padding: 9px 12px;
        font-size: 0.92rem;
        line-height: 1.58;
        border: 1px solid var(--border-subtle);
        vertical-align: top;
        white-space: normal;
        word-break: break-word;
        overflow-wrap: anywhere;
    }
    .sample-14col-table tbody tr:hover {
        background: rgba(56, 189, 248, 0.05);
    }

    /* ---------- 資料收斂漏斗圖 ---------- */
    .funnel-step-row {
        display: flex;
        flex-wrap: wrap;
        gap: 1.15rem;
        align-items: stretch;
        margin-bottom: 0.35rem;
    }
    .funnel-node-col {
        flex: 0 0 320px;
        max-width: 100%;
        display: flex;
        flex-direction: column;
        align-items: center;
    }
    .funnel-node-box {
        width: 100%;
        padding: 0.95rem 1.1rem;
        border-radius: var(--radius-md);
        border: 1px solid rgba(56, 189, 248, 0.45);
        background: linear-gradient(155deg, rgba(17, 28, 49, 0.96), rgba(14, 58, 96, 0.42));
        text-align: center;
        box-shadow: var(--shadow-card);
        transition: border-color var(--transition-fast), transform var(--transition-fast);
    }
    .funnel-node-box:hover { border-color: var(--accent-sky); transform: translateY(-1px); }
    .funnel-node-box.final-stage {
        border-color: rgba(16, 185, 129, 0.65);
        background: linear-gradient(155deg, rgba(6, 78, 59, 0.48), rgba(17, 28, 49, 0.96));
    }
    .funnel-stage-tag { font-size: 0.94rem; font-weight: 800; color: #7DD3FC; margin-bottom: 0.28rem; }
    .funnel-node-box.final-stage .funnel-stage-tag { color: #6EE7B7; }
    .funnel-stage-count { font-size: 1.14rem; font-weight: 800; color: var(--text-primary); font-variant-numeric: tabular-nums; margin-bottom: 0.24rem; }
    .funnel-stage-sub { font-size: 0.84rem; color: var(--text-secondary); line-height: 1.38; }
    .funnel-arrow-down { font-size: 1.15rem; font-weight: 800; color: var(--accent-sky); line-height: 1.15; padding: 0.24rem 0; user-select: none; }
    .funnel-detail-col {
        flex: 1 1 420px;
        padding: 0.9rem 1.15rem;
        border-radius: var(--radius-md);
        border: 1px solid var(--border-subtle);
        border-left: 3px solid rgba(56, 189, 248, 0.65);
        background: rgba(17, 28, 49, 0.65);
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .funnel-detail-col.final-detail { border-left-color: var(--accent-emerald); background: rgba(16, 185, 129, 0.06); }
    .funnel-detail-badge { display: inline-block; font-size: 0.82rem; font-weight: 700; color: #FBBF24; margin-bottom: 0.38rem; }
    .funnel-detail-col.final-detail .funnel-detail-badge { color: #34D399; }
    .funnel-detail-list { margin: 0; padding-left: 1.15rem; font-size: 0.92rem; line-height: 1.62; color: #CBD5E1; }
    .funnel-detail-list li { margin-bottom: 0.3rem; }

    /* ---------- 白板拆解線性方程式圖卡 ---------- */
    .eq-board-card {
        padding: 1.15rem 1.3rem;
        border-radius: var(--radius-md);
        border: 1px solid rgba(56, 189, 248, 0.32);
        background: linear-gradient(160deg, rgba(17, 28, 49, 0.9), rgba(11, 17, 32, 0.9));
        box-shadow: var(--shadow-card);
        margin-top: 0.55rem;
        margin-bottom: 0.75rem;
    }
    .eq-legend-row { display: flex; flex-wrap: wrap; gap: 0.55rem; margin-bottom: 0.85rem; font-size: 0.83rem; }
    .eq-pill { padding: 0.24rem 0.65rem; border-radius: 999px; font-weight: 700; }
    .eq-pill-y { background: rgba(244, 63, 94, 0.16); border: 1px solid rgba(244, 63, 94, 0.45); color: #FDA4AF; }
    .eq-pill-f { background: rgba(168, 85, 247, 0.16); border: 1px solid rgba(168, 85, 247, 0.45); color: #D8B4FE; }
    .eq-pill-w { background: rgba(245, 158, 11, 0.16); border: 1px solid rgba(245, 158, 11, 0.45); color: #FCD34D; }
    .eq-pill-x { background: rgba(56, 189, 248, 0.16); border: 1px solid rgba(56, 189, 248, 0.45); color: #7DD3FC; }
    .eq-pill-b { background: rgba(16, 185, 129, 0.16); border: 1px solid rgba(16, 185, 129, 0.45); color: #6EE7B7; }
    .eq-formula-header {
        font-size: 1.0rem;
        font-weight: 700;
        font-family: var(--font-mono);
        padding: 0.62rem 0.9rem;
        border-radius: var(--radius-sm);
        background: rgba(26, 39, 66, 0.75);
        border: 1px solid var(--border-subtle);
        margin-bottom: 0.8rem;
        line-height: 1.55;
    }
    .eq-terms-flow { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; }
    .eq-term-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.36rem 0.65rem;
        border-radius: var(--radius-sm);
        background: rgba(26, 39, 66, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.24);
        font-size: 0.88rem;
        font-variant-numeric: tabular-nums;
        transition: border-color var(--transition-fast);
    }
    .eq-term-chip:hover { border-color: rgba(56, 189, 248, 0.5); }
    .eq-w-val { font-weight: 800; color: #FCD34D; }
    .eq-x-name { font-weight: 600; color: #7DD3FC; }
    .eq-plus { font-weight: 800; opacity: 0.75; font-size: 0.92rem; }

    /* ---------- 分類標頭色條與主卡 ---------- */
    .cert-header-box, .std-header-box, .skill-header-box {
        padding: 0.52rem 0.82rem;
        border-radius: var(--radius-sm);
        margin-bottom: 0.55rem;
        font-weight: 700;
        font-size: 0.94rem;
        color: var(--text-primary);
        border: 1px solid var(--border-subtle);
    }
    .cert-header-box { background: linear-gradient(90deg, rgba(56, 189, 248, 0.16), rgba(26, 39, 66, 0.4)); border-left: 4px solid var(--accent-sky); }
    .std-header-box { background: linear-gradient(90deg, rgba(245, 158, 11, 0.16), rgba(26, 39, 66, 0.4)); border-left: 4px solid var(--accent-amber); }
    .skill-header-box { background: linear-gradient(90deg, rgba(16, 185, 129, 0.16), rgba(26, 39, 66, 0.4)); border-left: 4px solid var(--accent-emerald); }

    .top-family-card {
        padding: 1.15rem 1.3rem;
        border-radius: var(--radius-md);
        border: 1px solid rgba(56, 189, 248, 0.48);
        background:
            radial-gradient(circle at 95% 15%, rgba(56, 189, 248, 0.18), transparent 48%),
            linear-gradient(145deg, rgba(14, 58, 96, 0.42), rgba(17, 28, 49, 0.94));
        box-shadow: var(--shadow-card);
        margin-bottom: 0.85rem;
    }
    .top-family-label { font-size: 0.82rem; font-weight: 600; color: #7DD3FC; letter-spacing: 0.03em; margin-bottom: 0.3rem; }
    .top-family-value { font-size: 1.36rem; font-weight: 800; color: var(--text-primary); line-height: 1.32; }
    .top-family-prob { font-size: 0.98rem; font-weight: 700; color: #38BDF8; margin-top: 0.38rem; font-variant-numeric: tabular-nums; }

    .pred-summary-card {
        margin-top: 0.2rem;
        padding: 1.05rem 1.2rem;
        border-radius: var(--radius-md);
        border: 1px solid var(--border-default);
        background: linear-gradient(160deg, rgba(17, 28, 49, 0.92), rgba(15, 23, 42, 0.82));
        box-shadow: var(--shadow-card);
    }
    .pred-summary-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 0.8rem; }
    .pred-summary-title { font-size: 0.98rem; font-weight: 700; color: var(--text-primary); }
    .pred-conf-pill { font-size: 0.78rem; font-weight: 700; padding: 0.22rem 0.68rem; border-radius: 999px; background: rgba(11, 17, 32, 0.8); white-space: nowrap; }
    .pred-summary-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.72rem; margin-bottom: 0.8rem; font-variant-numeric: tabular-nums; }
    .pred-kpi-tile { padding: 0.72rem 0.88rem; border-radius: var(--radius-sm); background: rgba(26, 39, 66, 0.65); border: 1px solid var(--border-subtle); }
    .pred-kpi-label { font-size: 0.78rem; color: var(--text-secondary); }
    .pred-kpi-value { font-size: 1.24rem; font-weight: 800; margin-top: 0.16rem; }
    .pred-kpi-sub { font-size: 0.78rem; color: #CBD5E1; margin-top: 0.16rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .pred-summary-desc { font-size: 0.87rem; color: #CBD5E1; line-height: 1.56; }

    .boundary-banner {
        padding: 0.88rem 1.15rem;
        border-radius: var(--radius-md);
        border: 1px solid var(--border-default);
        border-left: 4px solid var(--accent-sky);
        background: linear-gradient(135deg, rgba(17, 28, 49, 0.9), rgba(26, 39, 66, 0.55));
        font-size: 0.91rem;
        line-height: 1.62;
        color: #CBD5E1;
        margin-bottom: 0.95rem;
        box-shadow: 0 2px 12px rgba(2, 6, 23, 0.25);
    }

    /* ---------- 機率條與 AI 建議卡 ---------- */
    .prob-bar-row { margin-bottom: 0.78rem; }
    .prob-bar-row:last-child { margin-bottom: 0.15rem; }
    .prob-bar-meta { display: flex; justify-content: space-between; align-items: baseline; font-size: 0.92rem; margin-bottom: 0.28rem; color: #CBD5E1; font-variant-numeric: tabular-nums; }
    .prob-bar-meta.is-top { color: var(--text-primary); font-weight: 700; }
    .prob-bar-meta.is-top strong { color: var(--accent-sky); }
    .prob-bar-track { width: 100%; height: 0.62rem; border-radius: 999px; background: rgba(148, 163, 184, 0.14); overflow: hidden; }
    .prob-bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #0284C7, #38BDF8); transition: width 320ms ease; }
    .prob-bar-fill.is-top { background: linear-gradient(90deg, #0284C7, #38BDF8, #7DD3FC); box-shadow: 0 0 12px rgba(56, 189, 248, 0.45); }
    .prob-bar-fill.is-secondary { background: linear-gradient(90deg, #334155, #64748B); }

    .advice-card-body h3, .advice-card-body h4 {
        font-size: 1.18rem !important;
        font-weight: 750 !important;
        margin-top: 1.05rem !important;
        margin-bottom: 0.55rem !important;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid var(--border-subtle);
        line-height: 1.4 !important;
        color: #E0F2FE !important;
    }
    .advice-card-body p, .advice-card-body li { font-size: 0.96rem !important; line-height: 1.72 !important; color: #E2E8F0; }

    /* ---------- 資料表統一樣式（含窄視窗捲動保護） ---------- */
    .custom-table-wrap {
        width: 100%;
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        overflow-x: auto;
        overflow-y: hidden;
        -webkit-overflow-scrolling: touch;
        background: rgba(17, 28, 49, 0.72);
        box-shadow: var(--shadow-card);
        margin-top: 0.35rem;
        margin-bottom: 0.6rem;
    }
    .custom-data-table { width: 100%; min-width: 620px; border-collapse: collapse; table-layout: fixed; font-variant-numeric: tabular-nums; }
    .custom-data-table thead th {
        background: #16223A;
        color: #E2E8F0;
        text-align: center;
        vertical-align: middle;
        padding: 0.68rem 0.4rem;
        font-size: 0.87rem;
        font-weight: 700;
        line-height: 1.3;
        border-bottom: 1px solid var(--border-default);
        word-break: keep-all;
    }
    .custom-data-table thead th .th-en { display: block; font-size: 0.76rem; font-weight: 500; color: var(--text-secondary); margin-top: 0.12rem; }
    .custom-data-table tbody td { padding: 0.62rem 0.5rem; font-size: 0.92rem; line-height: 1.38; color: #E2E8F0; border-bottom: 1px solid var(--border-subtle); vertical-align: middle; }
    .custom-data-table tbody tr:nth-child(even) { background: rgba(148, 163, 184, 0.025); }
    .custom-data-table tbody tr:last-child td { border-bottom: none; }
    .custom-data-table tbody tr:hover { background: rgba(56, 189, 248, 0.08); }
    .td-left { text-align: left; padding-left: 0.8rem !important; }
    .td-center { text-align: center; }
    .td-right { text-align: right; padding-right: 0.8rem !important; }
    .weight-table { min-width: 360px; }
    .weight-table thead th { padding: 0.7rem 0.5rem; font-size: 0.92rem; }
    .weight-table tbody td { padding: 0.68rem 0.6rem; font-size: 0.96rem; }

    /* ---------- Tab 4 單一項目年薪分佈卡 ---------- */
    .sample-hero-box {
        height: 100%;
        min-height: 298px;
        border-radius: var(--radius-md);
        border: 1px solid rgba(129, 140, 248, 0.42);
        background:
            radial-gradient(circle at 50% 0%, rgba(129, 140, 248, 0.18), transparent 60%),
            linear-gradient(155deg, rgba(30, 41, 82, 0.55), rgba(17, 28, 49, 0.92));
        box-shadow: var(--shadow-card);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 1.45rem 1.15rem;
    }
    .sample-hero-title { font-size: 0.98rem; font-weight: 600; color: #CBD5E1; margin-bottom: 0.45rem; }
    .sample-hero-value { font-size: 3.1rem; font-weight: 800; color: var(--text-primary); line-height: 1.1; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; margin-bottom: 0.7rem; }
    .sample-hero-badge { display: inline-block; padding: 0.3rem 0.82rem; border-radius: 999px; font-size: 0.83rem; font-weight: 600; color: #E0E7FF; background: rgba(99, 102, 241, 0.24); border: 1px solid rgba(129, 140, 248, 0.45); }
    .salary-pill-list { display: flex; flex-direction: column; gap: 0.54rem; }
    .salary-pill-card {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.72rem 1.1rem;
        border-radius: var(--radius-md);
        border: 1px solid rgba(16, 185, 129, 0.28);
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.09), rgba(17, 28, 49, 0.86));
        font-variant-numeric: tabular-nums;
        transition: border-color var(--transition-fast), transform var(--transition-fast);
    }
    .salary-pill-card:hover { border-color: rgba(16, 185, 129, 0.58); transform: translateX(2px); }
    .salary-pill-card.is-median {
        border-color: rgba(52, 211, 153, 0.65);
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.20), rgba(17, 28, 49, 0.92));
        box-shadow: 0 4px 16px rgba(16, 185, 129, 0.14);
    }
    .salary-pill-label { font-size: 0.95rem; font-weight: 600; color: var(--text-primary); }
    .salary-pill-en { font-size: 0.8rem; color: var(--text-secondary); margin-left: 0.35rem; font-weight: 400; }
    .salary-pill-val { font-size: 1.15rem; font-weight: 750; color: #6EE7B7; }

    /* ---------- 輸入框、Markdown 表格與 Tab 3 雙維度同步表 ---------- */
    div[data-testid="InputInstructions"] { display: none !important; }
    input[type="password"]::-ms-reveal, input[type="password"]::-ms-clear { display: none !important; }
    div[data-testid="stMarkdownContainer"] table:not(.custom-data-table):not(.sample-14col-table):not(.dual-sync-table) {
        display: table;
        width: 100%;
        table-layout: auto;
        border-collapse: collapse;
        background: transparent;
        font-variant-numeric: tabular-nums;
        margin-top: 0.35rem;
        margin-bottom: 0.85rem;
    }
    div[data-testid="stMarkdownContainer"] table:not(.custom-data-table):not(.sample-14col-table):not(.dual-sync-table) th {
        white-space: nowrap;
        padding: 9px 12px;
        background: #16223A;
        color: #E2E8F0;
        font-size: 0.92rem;
        font-weight: 700;
        text-align: left;
        border: 1px solid var(--border-subtle);
    }
    div[data-testid="stMarkdownContainer"] table:not(.custom-data-table):not(.sample-14col-table):not(.dual-sync-table) td {
        background: transparent;
        color: #E2E8F0;
        font-size: 0.92rem;
        white-space: normal;
        word-break: break-word;
        overflow-wrap: anywhere;
        vertical-align: top;
        padding: 9px 12px;
        line-height: 1.58;
        border: 1px solid var(--border-subtle);
    }
    div[data-testid="stMarkdownContainer"] table:not(.custom-data-table):not(.sample-14col-table):not(.dual-sync-table) td:first-child {
        white-space: nowrap;
    }
    div[data-testid="stMarkdownContainer"] table:not(.custom-data-table):not(.sample-14col-table):not(.dual-sync-table) tbody tr:hover {
        background: rgba(56, 189, 248, 0.05);
    }
    .dual-sync-table { width: 100%; min-width: 420px; border-collapse: collapse; table-layout: fixed; font-variant-numeric: tabular-nums; }
    .dual-sync-table thead tr { height: 3.2rem; }
    .dual-sync-table tbody tr { height: 3.45rem; }
    .dual-sync-table thead th {
        background: #16223A; color: #E2E8F0; vertical-align: middle; padding: 0.58rem 0.9rem;
        font-size: 0.9rem; font-weight: 700; line-height: 1.25; border-bottom: 1px solid var(--border-default); word-break: keep-all;
    }
    .dual-sync-table thead th .th-en { display: block; font-size: 0.76rem; font-weight: 500; color: var(--text-secondary); margin-top: 0.1rem; }
    .dual-sync-table tbody td {
        padding: 0.52rem 0.9rem; font-size: 0.95rem; line-height: 1.35; color: #E2E8F0;
        border-bottom: 1px solid var(--border-subtle); vertical-align: middle; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .dual-sync-table tbody tr:nth-child(even) { background: rgba(148, 163, 184, 0.025); }
    .dual-sync-table tbody tr:last-child td { border-bottom: none; }
    .dual-sync-table tbody tr:hover { background: rgba(56, 189, 248, 0.08); }
    .dual-col-center { text-align: center !important; }
    .dual-col-left { text-align: left !important; padding-left: 1.0rem !important; }
    .dual-col-right { text-align: right !important; padding-right: 1.0rem !important; }

    /* ---------- 窄視窗響應式保護 ---------- */
    @media (max-width: 768px) {
        .app-hero-header { padding: 1.05rem 1.1rem; }
        .app-hero-title { font-size: 1.38rem; }
        .pred-summary-grid { grid-template-columns: 1fr; }
        .funnel-node-col { flex: 1 1 100%; }
        .sample-hero-box { min-height: 190px; }
        .sample-hero-value { font-size: 2.35rem; }
        [data-testid="stMain"] div[data-testid="stRadio"] div[role="radiogroup"] { width: 100%; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


PLOTLY_DARK_FONT = "Inter, Noto Sans TC, Microsoft JhengHei, PingFang TC, Segoe UI, sans-serif"
PLOTLY_DARK_PALETTE = [
    "#38BDF8",
    "#34D399",
    "#A78BFA",
    "#FBBF24",
    "#FB7185",
    "#2DD4BF",
]
PLOTLY_CHART_CONFIG = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "select2d",
        "lasso2d",
        "autoScale2d",
        "hoverClosestCartesian",
        "hoverCompareCartesian",
        "toggleSpikelines",
    ],
}


def _style_plotly_dark(
    fig: go.Figure,
    *,
    height: int = 400,
    margin: dict | None = None,
    xaxis: dict | None = None,
    yaxis: dict | None = None,
    legend: dict | None = None,
    showlegend: bool | None = None,
) -> go.Figure:
    """統一套用深色儀表板圖表字體、透明底、微細格線與深色玻璃懸停提示框。"""
    base_xaxis = dict(
        gridcolor="rgba(148, 163, 184, 0.12)",
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        tickfont=dict(color="#CBD5E1", size=12),
        title_font=dict(color="#94A3B8", size=12),
    )
    if xaxis:
        base_xaxis.update(xaxis)

    base_yaxis = dict(
        gridcolor="rgba(148, 163, 184, 0.12)",
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        tickfont=dict(color="#CBD5E1", size=12),
        title_font=dict(color="#94A3B8", size=12),
    )
    if yaxis:
        base_yaxis.update(yaxis)

    layout_kwargs: dict = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=margin or dict(l=20, r=20, t=24, b=20),
        font=dict(family=PLOTLY_DARK_FONT, color="#E2E8F0", size=12),
        hoverlabel=dict(
            bgcolor="rgba(15, 23, 42, 0.95)",
            bordercolor="#38BDF8",
            font=dict(family=PLOTLY_DARK_FONT, color="#F1F5F9", size=12),
        ),
        xaxis=base_xaxis,
        yaxis=base_yaxis,
    )
    if legend is not None:
        base_legend = dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1", size=12))
        base_legend.update(legend)
        layout_kwargs["legend"] = base_legend
    if showlegend is not None:
        layout_kwargs["showlegend"] = showlegend

    fig.update_layout(**layout_kwargs)
    return fig



AVATAR_DIR = os.path.join(BASE_DIR, "assets", "avatars")
FAMILY_PERSONA_META: dict[str, dict[str, str]] = {
    "1_專案與產品管理 (PM/Agile)": {
        "file": "avatar_1_pm.png",
        "persona": "敏捷專案舵手",
        "core": "Agile / Scrum / PMP / Roadmap",
        "action": "引導敏捷交付與跨團隊產品價值鏈",
        "accent": "#FBBF24",
    },
    "2_資訊安全與合規 (InfoSec)": {
        "file": "avatar_2_infosec.png",
        "persona": "資安防禦守門員",
        "core": "CISSP / SecOps / NIST / ISO 27001",
        "action": "強化零信任架構、風險治理與合規防禦",
        "accent": "#FB7185",
    },
    "3_數據與人工智慧 (Data/AI)": {
        "file": "avatar_3_data_ai.png",
        "persona": "數據與 AI 探索者",
        "core": "Python / ML / SQL / Data Pipeline",
        "action": "深化資料建模、模型治理與 AI 應用落地",
        "accent": "#A78BFA",
    },
    "4_雲端與基礎架構 (Cloud/Infra)": {
        "file": "avatar_4_cloud.png",
        "persona": "雲端架構領航者",
        "core": "AWS / Azure / Terraform / K8s",
        "action": "加速雲端現代化、IaC 自動化與架構治理",
        "accent": "#38BDF8",
    },
    "5_軟體工程與開發 (Software Dev)": {
        "file": "avatar_5_dev.png",
        "persona": "全端系統架構師",
        "core": "Python / Java / APIs / Git / CI/CD",
        "action": "建構高可用系統架構、模組化開發與測試",
        "accent": "#34D399",
    },
    "6_IT支援與系統維運 (IT Support/Ops)": {
        "file": "avatar_6_ops.png",
        "persona": "系統維運守護者",
        "core": "Linux / ITIL / Monitoring / SysAdmin",
        "action": "強化可觀測監控、故障排除與穩定維運",
        "accent": "#2DD4BF",
    },
}


def _resolve_avatar_path(filename: str) -> str:
    """依序檢查 .png / .jpg / .jpeg，相容使用者直接下載之副檔名。"""
    stem = os.path.splitext(filename)[0]
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        cand = os.path.join(AVATAR_DIR, stem + ext)
        if os.path.exists(cand):
            return cand
    return os.path.join(AVATAR_DIR, filename)


def _render_family_avatar_card(fam_name: str, top_prob_pct: float, rankings: list[dict]) -> None:
    """於 Tab 2 建議區左側渲染動態適配度標頭、3:4 完稿角色圖卡與次要候選。"""
    meta = FAMILY_PERSONA_META.get(
        str(fam_name),
        {
            "file": "avatar_4_cloud.png",
            "persona": "IT 職能適配角色",
            "accent": "#38BDF8",
        },
    )
    img_path = _resolve_avatar_path(meta["file"])
    accent_hex = meta["accent"]

    sec_html = ""
    if len(rankings) >= 2:
        sec_raw = str(rankings[1].get("job_family", ""))
        sec_clean = re.sub(r"^\d+_", "", sec_raw).split(" (", 1)[0].strip() or sec_raw
        sec_pct = float(rankings[1].get("probability", 0.0)) * 100.0
        sec_html = (
            f'<div style="margin:0.75rem 0 0.65rem 0;padding:0.55rem 0.8rem;border-radius:6px;'
            f'background:rgba(15,23,42,0.72);border:1px solid rgba(148,163,184,0.24);'
            f'font-size:0.82rem;color:#CBD5E1;display:flex;justify-content:space-between;align-items:center;">'
            f'<span>次要候選：{html.escape(sec_clean)}</span>'
            f'<strong style="color:#E2E8F0;white-space:nowrap;margin-left:0.5rem;">{sec_pct:.1f}%</strong>'
            f'</div>'
        )

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="border-left:4px solid {accent_hex};padding:0.45rem 0.75rem;border-radius:6px;background:rgba(26,39,66,0.62);margin-bottom:0.6rem;display:flex;justify-content:space-between;align-items:center;">
                <span style="font-size:0.84rem;font-weight:700;color:{accent_hex};">專屬職涯適配結果</span>
                <span style="font-size:0.95rem;font-weight:800;color:#F1F5F9;white-space:nowrap;">主適配度 {top_prob_pct:.1f}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if os.path.exists(img_path):
            st.image(img_path, width="stretch")
        else:
            st.info(f"尚未偵測到角色圖檔：`assets/avatars/{meta['file']}`")
        if sec_html:
            st.markdown(sec_html, unsafe_allow_html=True)


def _strip_cert_std_prefix(col_name: str) -> str:
    s = str(col_name)
    if s.startswith("cert_"):
        return s[len("cert_"):]
    if s.startswith("std_"):
        return s[len("std_"):]
    return s


def _clean_mode_label(raw_label: str) -> str:
    txt = str(raw_label)
    if "gemini" in txt.lower() or "雲端" in txt:
        return "引用 Gemini API 雲端模式"
    return "離線結構化模板模式"


def _build_diagnosis_markdown(
    best_fam: str,
    best_prob: float,
    rankings: list[dict],
    used_certs: list[str],
    used_skills: list[str],
    top_features_by_family: dict,
    salary_summary: dict | None,
    advice_content: str,
    mode_label: str,
) -> str:
    """組裝結構化 Markdown 診斷報告供使用者一鍵匯出留存。"""
    from datetime import datetime

    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    clean_certs = [re.sub(r"^(?:cert_std:|cert_|std_)", "", str(c)) for c in used_certs]
    certs_str = "、".join(clean_certs) if clean_certs else "無"
    skills_str = "、".join(used_skills) if used_skills else "無"

    extra_noise = {"civil engineering", "cash handling", "cnc programming", "retail experience"}
    clean_tf = {
        k: [
            it for it in v
            if str(it.get("name", it.get("feature", ""))).replace("skill:", "").strip().lower() not in extra_noise
        ]
        for k, v in (top_features_by_family or {}).items()
    }
    matched_top, missing_top = analyze_top_feature_alignment(
        selected_certs_stds=used_certs,
        selected_skills=used_skills,
        top_family_name=best_fam,
        top_features_by_family=clean_tf,
        top_n=10,
    )
    matched_str = "、".join(matched_top) if matched_top else "尚未命中 Top-10 高權重特徵"
    missing_str = "、".join(missing_top[:6]) if missing_top else "已涵蓋主要高權重特徵"

    rank_rows = []
    for idx, item in enumerate(rankings or [], 1):
        fam = str(item.get("job_family", ""))
        prob_pct = float(item.get("probability", 0.0)) * 100.0
        rank_rows.append(f"| {idx} | {fam} | {prob_pct:.2f}% |")
    rank_table = "\n".join(rank_rows) if rank_rows else "| - | 無資料 | - |"

    sal_block = ""
    if isinstance(salary_summary, dict) and salary_summary.get("median_usd") is not None:
        med = float(salary_summary["median_usd"])
        cnt = int(salary_summary.get("sample_count", 0))
        sal_block = (
            f"\n## 四、美國有效年薪子集參考（僅供國際市場對照）\n\n"
            f"- **首選職務家族中位數年薪**：`${med:,.0f} USD`（美國有效樣本 `{cnt:,}` 筆）\n"
            f"- **統計邊界聲明**：本數據來自 2024 年美國招募市場快照，僅供統計相關性參考（非因果推論，RidgeCV MAE 約 `$24,000 USD`），不直接等同台灣薪資水準。\n"
        )

    sec_num_advice = "五" if sal_block else "四"
    return f"""# IT 職務家族適配度診斷報告

- **產出時間**：{ts}
- **首選適配職務家族**：{best_fam}（`{best_prob:.2f}%`）
- **建議生成模式**：{mode_label}

---

## 一、輸入條件摘要

- **客觀認證（證照／管理框架）**：{certs_str}
- **實務技能**：{skills_str}

## 二、6 大職務家族適配機率分布

| 排名 | 職務家族 | 校準預測機率 |
| :---: | :--- | ---: |
{rank_table}

## 三、首選家族高權重特徵對照

- **已命中高權重特徵**：{matched_str}
- **最優先補強缺口**：{missing_str}
{sal_block}
## {sec_num_advice}、職涯適配解析與行動建議

{advice_content.strip()}

---
*本報告由「IT 職務家族適配度預測與 AI 職涯建議系統（KDD × MLOps）」產出，實際求職請結合目標職缺說明書（Job Description）綜合評估。*
"""


def _format_advice_content(raw_content: str, is_cloud_mode: bool) -> str:
    """依實際套用模式呈現適配度解析標題，並安全清理偶發格式殘留（絕不誤刪正文）。"""
    text = str(raw_content or "").strip()
    text = re.sub(r"^\*{1,2}\s*[：:]\s*", "", text)
    text = re.sub(r"(?m)^\s*[\(（]?\d+\s*字[\)）]\s*$", "", text)
    text = re.sub(r"(?m)^\s*[\(（]\d{2,4}\s*$", "", text)
    text = re.sub(r"`\s*(#{2,3}\s*[^`\n]+?)\s*`", r"\1", text)

    target_heading = (
        "適配度解析（引用 Gemini API 雲端模式）"
        if is_cloud_mode
        else "適配度解析（離線結構化模板模式）"
    )
    text = re.sub(
        r"^(?:#{1,4}\s*|\d+\.\s*)?\*{0,2}適配度解析(?:（[^）]*）|\([^)]*\))?\*{0,2}\s*[：:]\s*",
        f"### {target_heading}\n\n",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r"^(?:#{1,4}\s*|\d+\.\s*)?\*{0,2}適配度解析(?:（[^）]*）|\([^)]*\))?\*{0,2}\s*$",
        f"### {target_heading}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if f"### {target_heading}" not in text:
        text = f"### {target_heading}\n\n{text}"

    text = re.sub(
        r"^(?:#{1,4}\s*|\d+\.\s*)?\*{0,2}補強與行動建議\*{0,2}\s*[：:]\s*",
        "### 補強與行動建議\n\n",
        text,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r"^(?:#{1,4}\s*|\d+\.\s*)?\*{0,2}補強與行動建議\*{0,2}\s*$",
        "### 補強與行動建議",
        text,
        flags=re.MULTILINE,
    )
    text = text.replace("目標職缺 JD 調整", "目標職缺說明書（Job Description）")
    text = re.sub(r"目標職缺\s*JD", "目標職缺說明書（Job Description）", text)
    return text


def _fmt_usd_cell(val) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"${float(val):,.0f}"


def _render_glossary_expander(items: list[tuple[str, str]], key_suffix: str, unique_id: int = 1) -> None:
    """預設收合的備註區塊；以零寬度空白區分不同章節元件，避免跨章節沿用展開狀態。"""
    if not items:
        return
    invisible_salt = "\u200b" * max(1, int(unique_id))
    with st.expander(f"📘 備註（點擊展開）{invisible_salt}", expanded=False):
        lines = [f"- **{term}：** {desc}" for term, desc in items]
        st.markdown("\n".join(lines))


def _render_story_body_with_cards(body_md: str) -> None:
    """將章節內文依 '### ' 子區塊自動切分為語意色塊卡片，強化層次並避免與外層編號重複。"""
    if not body_md.strip():
        return
    blocks = re.split(r"(?=^###\s+)", body_md.strip(), flags=re.MULTILINE)
    accent_cycle = ["accent-blue", "accent-teal", "accent-amber"]
    sec_idx = 0
    for blk in blocks:
        chunk = blk.strip()
        if not chunk:
            continue
        lines = chunk.splitlines()
        if lines[0].startswith("### "):
            raw_sub = lines[0].replace("### ", "").strip()
            zh_nums = ["壹、", "貳、", "參、", "肆、", "伍、", "陸、"]
            prefix = zh_nums[sec_idx] if sec_idx < len(zh_nums) else ""
            cleaned_sub = re.sub(r"^\d+[\.、]\s*", "", raw_sub)
            heading_txt = (
                f"{prefix}{cleaned_sub}"
                if prefix and not cleaned_sub.startswith(("壹", "貳", "參", "肆", "伍"))
                else cleaned_sub
            )
            inner_md = "\n".join(lines[1:]).strip()
            accent_cls = accent_cycle[sec_idx % len(accent_cycle)]
            sec_idx += 1

            st.markdown(
                f'<div class="story-section-card {accent_cls}"><div class="story-sub-heading">{html.escape(heading_txt)}</div>',
                unsafe_allow_html=True,
            )
            if inner_md:
                st.markdown(inner_md)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.markdown(chunk)


def _render_sample_14cols_table(rows: list[dict]) -> None:
    """縮減前兩欄寬度、放大實際內容欄並允許自動換行（長文本自動啟用捲動條）。"""
    body_html = []
    for r in rows:
        tbl_name = html.escape(str(r.get("所屬資料表", "")))
        col_name = html.escape(str(r.get("欄位名稱", "")))
        val_txt = html.escape(str(r.get("該筆實際內容", ""))).replace("\n", "<br>")
        val_cell = (
            f'<div style="max-height:210px;overflow-y:auto;padding-right:0.35rem;">{val_txt}</div>'
            if len(val_txt) > 300
            else val_txt
        )
        body_html.append(
            f"<tr>"
            f"<td>{tbl_name}</td>"
            f"<td><code>{col_name}</code></td>"
            f"<td>{val_cell}</td>"
            f"</tr>"
        )
    table_html = (
        '<div class="sample-14col-wrap">'
        '<table class="sample-14col-table">'
        '<colgroup><col style="width:19%;"><col style="width:21%;"><col style="width:60%;"></colgroup>'
        "<thead><tr><th>所屬資料表</th><th>欄位名稱</th><th>該筆實際內容</th></tr></thead>"
        f"<tbody>{''.join(body_html)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def load_real_joined_sample_14cols() -> dict:
    """固定靜態代表筆範例（主表 14 欄 ＋ 技能表 ＋ 摘要表），零大檔掃描等待、毫秒級瞬開。"""
    sample_link = "https://www.linkedin.com/jobs/view/senior-cloud-security-engineer-at-example-3801249512"
    sample_rows = [
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "job_link (PK)", "該筆實際內容": sample_link},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "last_processed_time", "該筆實際內容": "2024-01-19 09:45:12.000000+00"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "got_summary", "該筆實際內容": "t"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "got_ner", "該筆實際內容": "t"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "is_being_worked", "該筆實際內容": "f"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "job_title", "該筆實際內容": "Senior Cloud Security Engineer"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "company", "該筆實際內容": "CloudScale Technologies"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "job_location", "該筆實際內容": "Seattle, WA"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "first_seen", "該筆實際內容": "2024-01-14"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "search_city", "該筆實際內容": "Seattle"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "search_country", "該筆實際內容": "United States"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "search_position", "該筆實際內容": "Security Engineer"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "job_level", "該筆實際內容": "Mid-Senior level"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "job_type", "該筆實際內容": "Onsite"},
        {"所屬資料表": "job_skills.csv (技能表)", "欄位名稱": "job_skills", "該筆實際內容": "['AWS', 'CISSP', 'ISO 27001', 'Kubernetes', 'Terraform', 'Python', 'Cloud Security']"},
        {"所屬資料表": "job_summary.csv (摘要表)", "欄位名稱": "job_summary（原始全長 3,410 字元）", "該筆實際內容": (
                "About the Role: We are seeking a Senior Cloud Security Engineer to design, implement, and govern "
                "zero-trust security architectures across multi-account AWS and hybrid cloud environments. You will "
                "partner closely with platform engineering, DevSecOps, and compliance teams to embed automated security "
                "controls into CI/CD pipelines and infrastructure-as-code workflows.\n\n"
                "Key Responsibilities:\n"
                "- Architect and enforce least-privilege IAM policies, network micro-segmentation, KMS encryption, and "
                "guardrails across production AWS organizations.\n"
                "- Lead technical readiness and evidence automation for ISO 27001, SOC 2 Type II, and NIST 800-53 "
                "compliance audits.\n"
                "- Develop automated threat detection, SIEM correlation rules, and incident response playbooks using "
                "Python, Terraform, and AWS Security Hub.\n"
                "- Conduct cloud security architecture reviews, threat modeling, and container/Kubernetes hardening.\n\n"
                "Qualifications:\n"
                "- 5+ years of hands-on experience in cloud security engineering, infrastructure security, or DevSecOps.\n"
                "- Deep proficiency in AWS security services, Terraform, Kubernetes security, and Python scripting.\n"
                "- Active industry certifications such as CISSP, AWS Certified Security - Specialty, or CCSP preferred."
            ),
        },
    ]
    return {
        "source": "離線抽樣定案之三表跨鍵關聯結構對照範例（主表 14 欄 ＋ 技能表 ＋ 摘要表）",
        "job_link": sample_link,
        "postings_col_count": 14,
        "rows": sample_rows,
    }


def _render_visual_convergence_funnel() -> None:
    """延伸範例樣式：左側 Stage 節點＋箭頭，右側完整詳細轉換說明（全數換算為佔全母體 %）。"""
    stages = [
        {
            "tag": "Stage 1：原始全量母體",
            "count": "1,348,454 筆（佔全母體 100.00%）",
            "sub": "來源：linkedin_job_postings.csv",
            "badge": "起點全貌與跨表主鍵建立",
            "is_final": False,
            "details": [
                "<strong>資料來源與關聯主鍵：</strong>讀取原始公開資料集主表全量職缺，確立以 <code>job_link</code> 作為貫穿主表（14 欄）、技能表與長文本摘要表的唯一關聯主鍵（PK）。",
                "<strong>跨產業異質性盤點：</strong>原始全母體涵蓋多國與多產業職缺（依 <code>job_title</code> 關鍵字粗估，資訊科技與數據僅約 3.49%，其餘包含醫療照護 19.83%、一般行政營運 19.49% 與其他職類 30.83%）。",
                "<strong>大檔記憶體治理：</strong>因應三表合計逾 2 GB 且長文本摘要達 129.7 萬筆，導入 <code>chunksize=100,000</code> 分塊串流機制避免記憶體溢位（OOM）。",
            ],
        },
        {
            "tag": "Stage 2：有效技能交集",
            "count": "1,294,296 筆（佔全母體 95.98%）",
            "sub": "與 job_skills.csv 執行 Inner Join",
            "badge": "剔除 54,158 筆（佔全母體 4.02%）無技能標籤職缺",
            "is_final": False,
            "details": [
                "<strong>排除原因：</strong>剔除無法與 <code>job_skills.csv</code> 完成關聯，或技能欄位為空值／無效字串的 54,158 筆職缺。",
                "<strong>特徵工程意義：</strong>本專題以「專業證照／管理框架」與「實務技能」作為核心預測輸入，若職缺缺少技能標籤將無法建構有效的 TF-IDF 向量表徵，必須於早期階段濾除。",
            ],
        },
        {
            "tag": "Stage 3：精準 IT 靶區篩選",
            "count": "79,706 筆（佔全母體 5.91%）",
            "sub": "IT 白名單篩選 ＋ 排除非資訊雜訊",
            "badge": "剔除 1,214,590 筆（佔全母體 90.07%）非 IT 與泛稱雜訊",
            "is_final": False,
            "details": [
                "<strong>精準靶區界定：</strong>透過 IT 領域白名單比對職稱與搜尋職位，同時排除傳統土木／機械工程、實體保全（Physical Security）及特定非 IT 招募／顧問機構。",
                "<strong>彌補粗估漏網之魚：</strong>相較於早期單純以 <code>job_title</code> 關鍵字粗估（3.49%），此階段精準撈回 IT 專案經理、系統分析師、雲端架構與資訊安全等跨界職務。",
            ],
        },
        {
            "tag": "Stage 4：純 6 大類收斂",
            "count": "79,467 筆（佔全母體 5.89%）",
            "sub": "規則順序調整：InfoSec 優先於 PM",
            "badge": "剔除 239 筆（佔全母體 0.02%）未分類緩衝池樣本",
            "is_final": False,
            "details": [
                "<strong>標籤邊界釐清：</strong>調整規則判定優先順序（使資安與合規 <code>InfoSec</code> 優先於專案管理 <code>PM</code>），解決「資安專案經理」等複合職稱的歸類衝突。",
                "<strong>收斂純淨六大類：</strong>剔除無法明確歸入六大 IT 職務家族、落入 <code>7_Other_IT</code> 緩衝池的 239 筆樣本，確保監督式分類目標變數邊界清晰。",
            ],
        },
        {
            "tag": "Stage 5：最終建模封板母體 (v4)",
            "count": "72,700 筆（佔全母體 5.39%）",
            "sub": "同步剔除近零變異欄位 job_type (Onsite 99.79%)",
            "badge": "剔除 6,767 筆（佔全母體 0.50%）跨欄位技能雜訊，正式封板",
            "is_final": True,
            "details": [
                "<strong>V4 跨欄位技能淨化：</strong>進一步比對技能內容，剔除表面掛名「Project Manager」或「Analyst」、實則要求營建施工、臨床醫療或傳統製造技能的 6,767 筆隱藏雜訊。",
                "<strong>近零變異特徵清理：</strong>檢出 <code>job_type</code> 欄位高達 99.79% 皆為 <code>Onsite</code>，缺乏判別資訊量故予以剔除。",
                "<strong>防洩漏切分基準確立：</strong>最終 72,700 筆封板母體依 80/20 分層切分為訓練集（58,160 筆）與封存測試集（14,540 筆），並從中萃取出美國有效年薪子集（7,635 筆）供薪資洞察分析。",
            ],
        },
    ]

    for idx, stg in enumerate(stages):
        node_cls = "funnel-node-box final-stage" if stg["is_final"] else "funnel-node-box"
        detail_cls = "funnel-detail-col final-detail" if stg["is_final"] else "funnel-detail-col"
        arrow_html = '<div class="funnel-arrow-down">⬇</div>' if idx < len(stages) - 1 else ""
        li_html = "".join(f"<li>{item}</li>" for item in stg["details"])

        row_html = (
            f'<div class="funnel-step-row">'
            f'<div class="funnel-node-col">'
            f'<div class="{node_cls}">'
            f'<div class="funnel-stage-tag">{html.escape(stg["tag"])}</div>'
            f'<div class="funnel-stage-count">{html.escape(stg["count"])}</div>'
            f'<div class="funnel-stage-sub">{html.escape(stg["sub"])}</div>'
            f'</div>{arrow_html}</div>'
            f'<div class="{detail_cls}">'
            f'<div class="funnel-detail-badge">▸ {html.escape(stg["badge"])}</div>'
            f'<ul class="funnel-detail-list">{li_html}</ul>'
            f'</div></div>'
        )
        st.markdown(row_html, unsafe_allow_html=True)


def _render_whiteboard_equation_card(sub_w: pd.DataFrame, fam_name: str) -> None:
    """精進版白板拆解圖：固定每列最多 4 項、無行尾懸空加號、標註 #1-#10 與精準 TF-IDF 語意。"""
    if sub_w.empty:
        return
    top10 = sub_w.head(10).reset_index(drop=True).copy()

    chip_items = []
    for idx, r in top10.iterrows():
        rk_val = int(r["rank"]) if "rank" in r and pd.notna(r["rank"]) else (idx + 1)
        ft_full = html.escape(str(r["feature"]))
        wt_val = float(r["weight"])
        sign_str = "+" if wt_val >= 0 else "-"
        chip_items.append(
            f'<div class="eq-term-chip">'
            f'<span style="opacity:0.75;font-weight:700;">#{rk_val}</span>'
            f'<span class="eq-plus">{sign_str}</span>'
            f'<span class="eq-w-val">{abs(wt_val):.4f}</span>'
            f'<span>×</span>'
            f'<span class="eq-x-name">[{ft_full}]</span>'
            f'</div>'
        )

    chip_items.append(
        '<div class="eq-term-chip" style="border-color:rgba(16,185,129,0.55);background:rgba(6,78,59,0.28);">'
        '<span style="color:#6EE7B7;font-weight:700;">+ 其餘特徵項 ± b（截距）</span>'
        '</div>'
    )

    rows_html = []
    per_row = 4
    for start in range(0, len(chip_items), per_row):
        row_chunk = "".join(chip_items[start : start + per_row])
        rows_html.append(f'<div class="eq-terms-flow" style="margin-bottom:0.45rem;">{row_chunk}</div>')

    board_html = f"""
    <div class="eq-board-card">
        <div class="eq-formula-header">
            <span style="color:#FDA4AF;">Y (適配決策分數)</span> =
            <span style="color:#D8B4FE;">f(x)</span> =
            <span style="color:#FCD34D;">W₁</span><span style="color:#7DD3FC;">X₁</span> +
            <span style="color:#FCD34D;">W₂</span><span style="color:#7DD3FC;">X₂</span> + … +
            <span style="color:#FCD34D;">W₁₀</span><span style="color:#7DD3FC;">X₁₀</span>
            <span style="color:#6EE7B7;">+ 其餘特徵項 ± b</span>
        </div>
        <div class="eq-legend-row">
            <span class="eq-pill eq-pill-y">目標 Y：{html.escape(fam_name)} 決策分數 z</span>
            <span class="eq-pill eq-pill-f">演算法 f(x)：LinearSVC (C=0.3) + Calibrated</span>
            <span class="eq-pill eq-pill-w">權重 W₁…W₁₀：正向推力係數</span>
            <span class="eq-pill eq-pill-x">特徵 X₁…X₁₀：完整特徵名稱</span>
            <span class="eq-pill eq-pill-b">截距與其餘 1,585 維特徵 (± b)</span>
        </div>
        {''.join(rows_html)}
    </div>
    """
    st.markdown(board_html, unsafe_allow_html=True)
    st.caption(
        "說明：上式展開該職務家族正向權重前 10 名之完整特徵（#1～#10）與線性係數（W）。"
        "二元認證／框架特徵（cert_*、std_*）具備時 Xᵢ = 1（否則為 0）；"
        "實務技能特徵（skill:*）則以訓練集（min_df=100）之 TF-IDF 權重作為 Xᵢ，加總截距項 b 後經 Calibrated 校準輸出 6 大職務家族適配機率。"
    )


def _render_6group_salary_table(df_sub: pd.DataFrame) -> None:
    headers = [
        ("職務家族", "(job_family)", "22%"),
        ("分層群組", "(group)", "15%"),
        ("樣本數", "(count)", "8%"),
        ("最低年薪", "(min_usd)", "11%"),
        ("第一分位數年薪", "(Q1_usd)", "11%"),
        ("中位數年薪", "(median_usd)", "11%"),
        ("第三分位數年薪", "(Q3_usd)", "11%"),
        ("最高年薪", "(max_usd)", "11%"),
    ]
    colgroup_html = "".join(f'<col style="width:{w};">' for _, _, w in headers)
    thead_html = "".join(
        f'<th style="width:{w};">{zh}<span class="th-en">{en}</span></th>'
        for zh, en, w in headers
    )

    body_rows = []
    for _, r in df_sub.iterrows():
        jf = html.escape(str(r["職務家族(job_family)"]))
        gp = html.escape(str(r["分層群組(group)"]))
        cnt = f"{int(r['樣本數(count)']):,}"
        v_min = _fmt_usd_cell(r["最低年薪(min_usd)"])
        v_q1 = _fmt_usd_cell(r["第一分位數年薪(Q1_usd)"])
        v_med = _fmt_usd_cell(r["中位數年薪(median_usd)"])
        v_q3 = _fmt_usd_cell(r["第三分位數年薪(Q3_usd)"])
        v_max = _fmt_usd_cell(r["最高年薪(max_usd)"])
        body_rows.append(
            f"<tr>"
            f'<td class="td-left">{jf}</td>'
            f'<td class="td-center">{gp}</td>'
            f'<td class="td-right">{cnt}</td>'
            f'<td class="td-right">{v_min}</td>'
            f'<td class="td-right">{v_q1}</td>'
            f'<td class="td-right">{v_med}</td>'
            f'<td class="td-right">{v_q3}</td>'
            f'<td class="td-right">{v_max}</td>'
            f"</tr>"
        )

    table_html = (
        f'<div class="custom-table-wrap">'
        f'<table class="custom-data-table" style="table-layout:fixed; width:100%;">'
        f"<colgroup>{colgroup_html}</colgroup>"
        f"<thead><tr>{thead_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _render_single_item_salary_split(info: dict) -> None:
    cnt = int(info.get("count", 0))
    if cnt == 0:
        badge_txt = "無有效年薪樣本 (n = 0)"
    elif cnt < 10:
        badge_txt = f"⚠️ 樣本偏少 (n = {cnt} < 10)"
    else:
        badge_txt = "樣本達參考基準 (n ≥ 10)"

    salary_items = [
        ("最低年薪", "(min_usd)", _fmt_usd_cell(info.get("min_usd")) if cnt > 0 else "—"),
        ("第一分位數年薪", "(Q1_usd)", _fmt_usd_cell(info.get("q1_usd")) if cnt > 0 else "—"),
        ("中位數年薪", "(median_usd)", _fmt_usd_cell(info.get("median_usd")) if cnt > 0 else "—"),
        ("第三分位數年薪", "(Q3_usd)", _fmt_usd_cell(info.get("q3_usd")) if cnt > 0 else "—"),
        ("最高年薪", "(max_usd)", _fmt_usd_cell(info.get("max_usd")) if cnt > 0 else "—"),
    ]

    left_col, right_col = st.columns([1.0, 1.85], gap="large")
    with left_col:
        st.markdown(
            f"""
            <div class="sample-hero-box">
                <div class="sample-hero-title">樣本數 (count)</div>
                <div class="sample-hero-value">{cnt:,}</div>
                <div class="sample-hero-badge">{badge_txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        cards_html = []
        for zh, en, val_str in salary_items:
            pill_cls = "salary-pill-card is-median" if "median" in en.lower() else "salary-pill-card"
            cards_html.append(
                f'<div class="{pill_cls}">'
                f'<div><span class="salary-pill-label">{zh}</span><span class="salary-pill-en">{en}</span></div>'
                f'<div class="salary-pill-val">{val_str}</div>'
                f"</div>"
            )
        st.markdown(
            f'<div class="salary-pill-list">{"".join(cards_html)}</div>',
            unsafe_allow_html=True,
        )


def _render_top10_ranking_section(
    sal_map: dict[str, dict],
    domain_label: str,
    key_prefix: str,
    label_formatter=None,
) -> None:
    st.markdown(f'<div class="block-title">{domain_label}｜TOP 10 薪資排行榜</div>', unsafe_allow_html=True)

    ctrl_left, ctrl_right = st.columns([2.2, 1.3], vertical_alignment="center")
    with ctrl_left:
        sort_mode = st.selectbox(
            "選擇 TOP 10 排序依據",
            options=[
                "中位數年薪最高 (median_usd ↓)",
                "最高年薪最高 (max_usd ↓)",
                "最低年薪最低 (min_usd ↑)",
                "樣本數最多 (count ↓)",
            ],
            index=0,
            key=f"{key_prefix}_top10_sort",
        )
    with ctrl_right:
        include_low_n = st.checkbox(
            "包含樣本數 < 10 項目",
            value=False,
            key=f"{key_prefix}_top10_low_n",
        )

    records = []
    for raw_key, st_dict in sal_map.items():
        cnt = int(st_dict.get("count", 0))
        if cnt <= 0:
            continue
        if not include_low_n and cnt < 10:
            continue
        disp_name = label_formatter(raw_key) if label_formatter else str(raw_key)
        records.append({
            "項目": disp_name,
            "count": cnt,
            "min_usd": st_dict.get("min_usd"),
            "q1_usd": st_dict.get("q1_usd"),
            "median_usd": st_dict.get("median_usd"),
            "q3_usd": st_dict.get("q3_usd"),
            "max_usd": st_dict.get("max_usd"),
        })

    if not records:
        st.info("在目前篩選條件下，查無符合的年薪樣本可供排序。")
        return

    df_rank = pd.DataFrame(records)
    if sort_mode.startswith("中位數年薪最高"):
        df_rank = df_rank.sort_values(by=["median_usd", "count", "項目"], ascending=[False, False, True])
    elif sort_mode.startswith("最高年薪最高"):
        df_rank = df_rank.sort_values(by=["max_usd", "count", "項目"], ascending=[False, False, True])
    elif sort_mode.startswith("最低年薪最低"):
        df_rank = df_rank.sort_values(by=["min_usd", "count", "項目"], ascending=[True, False, True])
    else:
        df_rank = df_rank.sort_values(by=["count", "median_usd", "項目"], ascending=[False, False, True])

    top10_df = df_rank.head(10).reset_index(drop=True)

    headers = [
        ("名次", "(rank)", "7%"),
        (domain_label, "(item)", "25%"),
        ("樣本數", "(count)", "8%"),
        ("最低年薪", "(min_usd)", "12%"),
        ("第一分位數年薪", "(Q1_usd)", "12%"),
        ("中位數年薪", "(median_usd)", "12%"),
        ("第三分位數年薪", "(Q3_usd)", "12%"),
        ("最高年薪", "(max_usd)", "12%"),
    ]
    colgroup_html = "".join(f'<col style="width:{w};">' for _, _, w in headers)
    thead_html = "".join(
        f'<th style="width:{w};">{zh}<span class="th-en">{en}</span></th>'
        for zh, en, w in headers
    )

    body_rows = []
    for idx, r in top10_df.iterrows():
        rk_str = f"#{idx + 1}"
        item_str = html.escape(str(r["項目"]))
        cnt_str = f"{int(r['count']):,}"
        body_rows.append(
            f"<tr>"
            f'<td class="td-center"><strong>{rk_str}</strong></td>'
            f'<td class="td-left">{item_str}</td>'
            f'<td class="td-right">{cnt_str}</td>'
            f'<td class="td-right">{_fmt_usd_cell(r["min_usd"])}</td>'
            f'<td class="td-right">{_fmt_usd_cell(r["q1_usd"])}</td>'
            f'<td class="td-right">{_fmt_usd_cell(r["median_usd"])}</td>'
            f'<td class="td-right">{_fmt_usd_cell(r["q3_usd"])}</td>'
            f'<td class="td-right">{_fmt_usd_cell(r["max_usd"])}</td>'
            f"</tr>"
        )

    table_html = (
        f'<div class="custom-table-wrap">'
        f'<table class="custom-data-table" style="table-layout:fixed; width:100%;">'
        f"<colgroup>{colgroup_html}</colgroup>"
        f"<thead><tr>{thead_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

    if not include_low_n:
        st.caption("註：排行榜預設僅納入樣本數 n >= 10 之項目，避免單筆極端值誤導；若需檢視 n < 10 項目可勾選右側核取方塊。")
    else:
        st.caption("⚠️ 目前已包含樣本數 n < 10 項目，最高／最低年薪可能受極端值影響，解讀請審慎。")




def _render_dual_dimension_section(
    sub_prev: pd.DataFrame,
    sub_w: pd.DataFrame,
    is_cert: bool = False,
) -> None:
    """左欄：基本進場門檻（0%~100% 普及率）；右欄：差異化招牌亮點（LinearSVC 權重），左右列高與縮排完全同步。"""
    col_prev, col_wt = st.columns(2, gap="large")

    with col_prev:
        st.markdown(
            '<div class="skill-header-box">基本進場門檻｜真實職缺普及率 Top-10（Prevalence）</div>',
            unsafe_allow_html=True,
        )
        if sub_prev is not None and not sub_prev.empty:
            top_prev = sub_prev.head(10).copy()
            pct_fmt = "{:.2f}%" if is_cert else "{:.1f}%"

            headers = [
                ("排名", "(rank)", "14%", "dual-col-center"),
                ("特徵名稱", "(feature)", "44%", "dual-col-left"),
                ("出現職缺", "(jobs)", "18%", "dual-col-right"),
                ("普及率", "(prevalence)", "24%", "dual-col-right"),
            ]
            colgroup_html = "".join(f'<col style="width:{w};">' for _, _, w, _ in headers)
            thead_html = "".join(
                f'<th class="{cls}">{zh}<span class="th-en">{en}</span></th>'
                for zh, en, _, cls in headers
            )
            body_rows = []
            for _, r in top_prev.iterrows():
                rk = int(r["rank"])
                ft = html.escape(str(r["feature_name"]))
                cnt = f"{int(r['job_count']):,}"
                pct_val = float(r["prevalence_pct"])
                pct_str = pct_fmt.format(pct_val)
                bar_w = min(max(pct_val, 0.0), 100.0)
                body_rows.append(
                    f"<tr>"
                    f'<td class="dual-col-center"><strong>{rk}</strong></td>'
                    f'<td class="dual-col-left">{ft}</td>'
                    f'<td class="dual-col-right">{cnt}</td>'
                    f'<td class="dual-col-right">'
                    f'<div style="line-height:1.2;"><strong>{pct_str}</strong></div>'
                    f'<div class="prob-bar-track" style="height:0.36rem;margin-top:0.22rem;">'
                    f'<div class="prob-bar-fill" style="width:{bar_w:.2f}%;background:#10B981;"></div>'
                    f'</div></td>'
                    f"</tr>"
                )
            table_html = (
                f'<div class="custom-table-wrap">'
                f'<table class="dual-sync-table">'
                f"<colgroup>{colgroup_html}</colgroup>"
                f"<thead><tr>{thead_html}</tr></thead>"
                f"<tbody>{''.join(body_rows)}</tbody>"
                f"</table></div>"
            )
            st.markdown(table_html, unsafe_allow_html=True)
        else:
            st.info("尚未載入普及率資料（請確認已產出 step8_family_prevalence.csv）。")

    with col_wt:
        st.markdown(
            '<div class="cert-header-box">差異化招牌亮點｜LinearSVC 正向區辨權重 Top-10（Weight）</div>',
            unsafe_allow_html=True,
        )
        if sub_w is not None and not sub_w.empty:
            top_w = sub_w.head(10).copy()

            headers = [
                ("排名", "(rank)", "14%", "dual-col-center"),
                ("特徵名稱", "(feature)", "58%", "dual-col-left"),
                ("區辨權重", "(weight)", "28%", "dual-col-right"),
            ]
            colgroup_html = "".join(f'<col style="width:{w};">' for _, _, w, _ in headers)
            thead_html = "".join(
                f'<th class="{cls}">{zh}<span class="th-en">{en}</span></th>'
                for zh, en, _, cls in headers
            )
            body_rows = []
            for _, r in top_w.iterrows():
                rk = int(r["rank"])
                raw_ft = str(r["feature"])
                if not is_cert and raw_ft.startswith("skill:"):
                    raw_ft = raw_ft[len("skill:"):]
                ft = html.escape(raw_ft)
                wt = float(r["weight"])
                body_rows.append(
                    f"<tr>"
                    f'<td class="dual-col-center"><strong>{rk}</strong></td>'
                    f'<td class="dual-col-left">{ft}</td>'
                    f'<td class="dual-col-right"><strong>{wt:.4f}</strong></td>'
                    f"</tr>"
                )
            table_html = (
                f'<div class="custom-table-wrap">'
                f'<table class="dual-sync-table">'
                f"<colgroup>{colgroup_html}</colgroup>"
                f"<thead><tr>{thead_html}</tr></thead>"
                f"<tbody>{''.join(body_rows)}</tbody>"
                f"</table></div>"
            )
            st.markdown(table_html, unsafe_allow_html=True)
        else:
            st.info("該職務家族目前無正向權重特徵。")


@st.cache_resource
def load_predictor() -> JobFamilyPredictor:
    return JobFamilyPredictor(MODEL_PKL_FILE)


@st.cache_data
def load_catalog() -> dict:
    with open(CATALOG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


UI_EXTRA_NOISY_SKILLS = {"civil engineering"}


def _get_noisy_skill_set() -> set[str]:
    """讀取與推論目錄一致之跨領域非資訊雜訊詞表。"""
    noisy = set(UI_EXTRA_NOISY_SKILLS)
    if os.path.exists(CATALOG_FILE):
        try:
            with open(CATALOG_FILE, "r", encoding="utf-8") as f:
                cat_obj = json.load(f)
            for item in cat_obj.get("filtered_noisy_skills", []):
                noisy.add(str(item).strip().lower())
        except Exception:
            pass
    return noisy


@st.cache_data
def load_weights() -> pd.DataFrame:
    if not os.path.exists(WEIGHTS_FILE):
        return pd.DataFrame()
    df_w = pd.read_csv(WEIGHTS_FILE)
    if df_w.empty or "feature" not in df_w.columns:
        return df_w
    noisy_set = _get_noisy_skill_set()

    def _norm_feat(val: object) -> str:
        s = str(val or "").strip().lower()
        for pfx in ("skill:", "cert_", "std_"):
            if s.startswith(pfx):
                s = s[len(pfx):]
                break
        return s.strip()

    mask_clean = ~df_w["feature"].apply(_norm_feat).isin(noisy_set)
    df_clean = df_w.loc[mask_clean].copy()
    if "job_family" in df_clean.columns and "weight" in df_clean.columns:
        df_clean = df_clean.sort_values(
            ["job_family", "weight"], ascending=[True, False]
        ).reset_index(drop=True)
        df_clean["rank"] = df_clean.groupby("job_family").cumcount() + 1
    return df_clean

@st.cache_data
def load_cert_weights() -> pd.DataFrame:
    if os.path.exists(TOP_CERT_WEIGHTS_FILE):
        return pd.read_csv(TOP_CERT_WEIGHTS_FILE)
    return pd.DataFrame()

def _get_family_salary_summary(df_sal: pd.DataFrame, fam_name: str) -> dict | None:
    """從美國有效年薪子集統計表抽取首選職務家族之中位數與樣本數，供 LLM Prompt 參照。"""
    if df_sal is None or df_sal.empty or not fam_name:
        return None
    req_cols = {"job_family", "count", "median_usd"}
    if not req_cols.issubset(df_sal.columns):
        return None
    sub = df_sal[df_sal["job_family"] == fam_name]
    if sub.empty:
        return None
    if "group" in sub.columns:
        overall = sub[sub["group"].astype(str).str.contains("整體", na=False)]
        if not overall.empty:
            sub = overall
    row = sub.iloc[0]
    med_val = pd.to_numeric(row.get("median_usd"), errors="coerce")
    cnt_val = pd.to_numeric(row.get("count"), errors="coerce")
    if pd.isna(med_val) or pd.isna(cnt_val) or int(cnt_val) <= 0:
        return None
    return {
        "median_usd": float(med_val),
        "sample_count": int(cnt_val),
    }


@st.cache_data
def load_salary_stats() -> pd.DataFrame:
    if os.path.exists(SALARY_STATS_FILE):
        return pd.read_csv(SALARY_STATS_FILE)
    return pd.DataFrame()

@st.cache_data
def load_ridge_salary_artifacts() -> tuple[pd.DataFrame, dict]:
    df_prem = pd.read_csv(RIDGE_PREMIUM_FILE) if os.path.exists(RIDGE_PREMIUM_FILE) else pd.DataFrame()
    metrics = {}
    if os.path.exists(RIDGE_METRICS_FILE):
        with open(RIDGE_METRICS_FILE, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return df_prem, metrics

@st.cache_data
def load_confusion_matrix() -> pd.DataFrame:
    if os.path.exists(CONFUSION_MATRIX_FILE):
        return pd.read_csv(CONFUSION_MATRIX_FILE, index_col=0)
    return pd.DataFrame()


@st.cache_data
def load_family_prevalence() -> pd.DataFrame:
    if not os.path.exists(PREVALENCE_FILE):
        return pd.DataFrame()
    df_prev = pd.read_csv(PREVALENCE_FILE)
    # 排除匯總計數欄位，僅保留具體技能與證照/管理框架並重新排序編號
    df_prev = df_prev[~df_prev["feature_name"].isin(["cert_count", "std_count"])].copy()
    df_prev = df_prev.sort_values(
        ["job_family", "feature_type", "prevalence_pct", "job_count"],
        ascending=[True, True, False, False],
    )
    df_prev["rank"] = df_prev.groupby(["job_family", "feature_type"]).cumcount() + 1
    return df_prev.reset_index(drop=True)


@st.cache_data
def _load_us_salary_subset(enriched_path: str, split_path: str) -> pd.DataFrame:
    if not os.path.exists(enriched_path):
        return pd.DataFrame()
    df = pd.read_csv(enriched_path, low_memory=False)
    if (
        split_path
        and os.path.abspath(split_path) != os.path.abspath(enriched_path)
        and os.path.exists(split_path)
        and "job_link" in df.columns
    ):
        split_df = pd.read_csv(split_path, low_memory=False)
        if "job_link" in split_df.columns:
            df = df.merge(split_df[["job_link"]].drop_duplicates(), on="job_link", how="inner")
    if "salary_usd_est" not in df.columns or "job_family" not in df.columns:
        return pd.DataFrame()
    df["salary_usd_est"] = pd.to_numeric(df["salary_usd_est"], errors="coerce")
    sub = df[df["salary_usd_est"].notna() & (df["salary_usd_est"] > 0)].copy()
    if "search_country" in sub.columns:
        sub_us = sub[sub["search_country"] == "United States"]
        if len(sub_us) > 0:
            sub = sub_us.copy()
    return sub


@st.cache_data
def load_us_salary_raw_for_boxplot(enriched_path: str, split_path: str) -> pd.DataFrame:
    sub = _load_us_salary_subset(enriched_path, split_path)
    if sub.empty:
        return pd.DataFrame()
    has_cert = (
        pd.to_numeric(sub["has_any_cert_or_std"], errors="coerce").fillna(0) > 0
        if "has_any_cert_or_std" in sub.columns
        else pd.Series(False, index=sub.index)
    )
    return pd.DataFrame({
        "job_family": sub["job_family"].astype(str),
        "salary_usd_est": sub["salary_usd_est"].astype(float),
        "cert_group": has_cert.map({True: "含證照/框架", False: "不含證照/框架"}),
    })

def _relabel_story_headings(body_md: str, mapping: list[tuple[str, str]]) -> str:
    """依序將指定的 '### 原編號' 轉為中文序號；若腳本編號微調未命中則安全保留原文。"""
    out = body_md
    for src_prefix, dst_prefix in mapping:
        out, _ = re.subn(
            rf"^###\s*{re.escape(src_prefix)}[\.、]\s*",
            f"### {dst_prefix}",
            out,
            count=1,
            flags=re.MULTILINE,
        )
    return out


def _split_chapter3_before_after_table2(body: str) -> tuple[str, str]:
    """將第 3 章拆分為『表 2 以前』與『表 2 之後』，使 14 欄範例排在參、表 2 排在肆。"""
    m = re.search(r"^###\s*3\.\s*表\s*2", body, flags=re.MULTILINE)
    if not m:
        return body, ""
    before_t2 = body[: m.start()].strip()
    from_t2 = body[m.start() :].strip()
    return before_t2, from_t2


@st.cache_data
def load_story_steps(script_path: str, file_mtime: float = 0.0) -> list[dict]:
    """讀取並依 '## 【第X章】' 切分頁籤 1 專題決策腳本（共 8 個章節），清除引用標記與多餘分隔線。"""
    if not os.path.exists(script_path):
        return []
    with open(script_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    raw_text = re.sub(r"\s*\[cite:\s*[^\]]+\]", "", raw_text)
    parts = re.split(r"(?=^## 【第\d+章】)", raw_text, flags=re.MULTILINE)
    steps = []
    for part in parts:
        chunk = part.strip()
        if not chunk.startswith("## 【第"):
            continue
        lines = chunk.splitlines()
        raw_heading = lines[0].replace("## ", "").strip()
        chap_match = re.match(r"^【(第\d+章)】\s*(.*)$", raw_heading)
        if chap_match:
            chap_tag = chap_match.group(1)
            raw_title = chap_match.group(2).strip()
        else:
            chap_tag = f"第{len(steps) + 1}章"
            raw_title = raw_heading

        clean_title = re.sub(r"^\d+[\.、]\s*", "", raw_title).strip()
        if chap_tag == "第4章":
            clean_title = re.sub(r"\s*-\s*資料清理與\s*EDA$", " - 資料淨化與家族分佈", clean_title)

        # 下拉選單移除重複的「（KDD × MLOps）」字樣
        dropdown_title = re.sub(r"[（(]\s*KDD\s*[×xX]\s*MLOps\s*[）)]\s*", "", clean_title).strip()
        dropdown_label = f"{chap_tag}｜{dropdown_title}"

        body = "\n".join(lines[1:]).strip()
        body_clean = re.sub(r"#{2,4}\s*5\.\s*資料收斂漏斗圖.*?```mermaid.*?```", "", body, flags=re.DOTALL).strip()
        # 移除章節內獨立的 Markdown 分隔線 ---，統一由卡片邊距控管
        body_clean = re.sub(r"(?m)^\s*---+\s*$", "", body_clean).strip()

        steps.append({
            "chap_tag": chap_tag,
            "title": clean_title,
            "dropdown_label": dropdown_label,
            "body": body_clean,
        })
    return steps


def _has_non_empty_skill(val) -> bool:
    if pd.isna(val):
        return False
    s = str(val).strip()
    if s in ("", "[]", "{}", "nan", "None", "null"):
        return False
    return True


def _split_skills(val) -> list[str]:
    if pd.isna(val):
        return []
    txt = str(val).strip()
    if txt in ("", "[]", "{}", "nan", "None", "null"):
        return []
    if txt.startswith("[") and txt.endswith("]"):
        try:
            parsed = ast.literal_eval(txt)
            if isinstance(parsed, list):
                return [str(x).strip().strip("'\"") for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [x.strip().strip("'\"[]") for x in txt.replace(";", ",").split(",") if x.strip()]


def _calc_salary_metrics(vals: pd.Series) -> dict:
    clean_vals = pd.to_numeric(vals, errors="coerce").dropna()
    cnt = int(len(clean_vals))
    if cnt <= 0:
        return {
            "count": 0,
            "min_usd": None,
            "q1_usd": None,
            "median_usd": None,
            "q3_usd": None,
            "max_usd": None,
        }
    return {
        "count": cnt,
        "min_usd": round(float(clean_vals.min()), 0),
        "q1_usd": round(float(clean_vals.quantile(0.25)), 0),
        "median_usd": round(float(clean_vals.median()), 0),
        "q3_usd": round(float(clean_vals.quantile(0.75)), 0),
        "max_usd": round(float(clean_vals.max()), 0),
    }


@st.cache_data
def build_comprehensive_salary_insights(
    enriched_path: str,
    split_path: str,
    clean_certs_stds: tuple[str, ...],
    clean_skills: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, dict], dict[str, dict]]:
    sub = _load_us_salary_subset(enriched_path, split_path)
    if sub.empty:
        return pd.DataFrame(), {}, {}

    cert_flag = (
        pd.to_numeric(sub["has_any_cert_or_std"], errors="coerce").fillna(0) > 0
        if "has_any_cert_or_std" in sub.columns
        else pd.Series(False, index=sub.index)
    )
    skill_col = (
        "job_skills_pure"
        if "job_skills_pure" in sub.columns
        else ("job_skills" if "job_skills" in sub.columns else "")
    )
    skill_flag = (
        sub[skill_col].apply(_has_non_empty_skill)
        if skill_col
        else pd.Series(False, index=sub.index)
    )

    group_masks = {
        "整體美國有效年薪子集": pd.Series(True, index=sub.index),
        "含證照/框架": cert_flag,
        "不含證照/框架": ~cert_flag,
        "含技能": skill_flag,
        "不含技能": ~skill_flag,
        "不含證照/框架、技能": (~cert_flag) & (~skill_flag),
    }

    group_rows = []
    for jf in sorted(sub["job_family"].dropna().unique().tolist()):
        grp_df = sub[sub["job_family"] == jf]
        for g_name, mask in group_masks.items():
            m_sub = grp_df.loc[mask.loc[grp_df.index], "salary_usd_est"].dropna()
            stats = _calc_salary_metrics(m_sub)
            group_rows.append({
                "職務家族(job_family)": jf,
                "分層群組(group)": g_name,
                "樣本數(count)": stats["count"],
                "最低年薪(min_usd)": stats["min_usd"],
                "第一分位數年薪(Q1_usd)": stats["q1_usd"],
                "中位數年薪(median_usd)": stats["median_usd"],
                "第三分位數年薪(Q3_usd)": stats["q3_usd"],
                "最高年薪(max_usd)": stats["max_usd"],
            })
    df_6g = pd.DataFrame(group_rows)

    cert_sal_map: dict[str, dict] = {}
    for c_col in clean_certs_stds:
        if c_col in sub.columns:
            c_mask = pd.to_numeric(sub[c_col], errors="coerce").fillna(0) > 0
            vals = sub.loc[c_mask, "salary_usd_est"].dropna()
            cert_sal_map[c_col] = _calc_salary_metrics(vals)
        else:
            cert_sal_map[c_col] = _calc_salary_metrics(pd.Series(dtype=float))

    skill_sal_map: dict[str, dict] = {}
    if skill_col and clean_skills:
        allowed_set = set(clean_skills)
        work = sub[["salary_usd_est", skill_col]].copy()
        work["_skill_list"] = work[skill_col].apply(
            lambda v: [s for s in set(_split_skills(v)) if s in allowed_set]
        )
        exp_df = work.explode("_skill_list")
        exp_df = exp_df[exp_df["_skill_list"].notna() & (exp_df["_skill_list"] != "")]
        if not exp_df.empty:
            for sk_name, grp in exp_df.groupby("_skill_list"):
                vals = grp["salary_usd_est"].dropna()
                if len(vals) > 0:
                    skill_sal_map[str(sk_name)] = _calc_salary_metrics(vals)

    for sk in clean_skills:
        if sk not in skill_sal_map:
            skill_sal_map[sk] = _calc_salary_metrics(pd.Series(dtype=float))

    return df_6g, cert_sal_map, skill_sal_map


CHAPTER_GLOSSARY = {
    0: [
        ("KDD（Knowledge Discovery in Databases）", "知識發現流程，強調從原始資料選擇、清理、轉換、模型探勘到結果評估的嚴謹資料科學路徑。"),
        ("MLOps（Machine Learning Operations）", "機器學習營運工程，確保模型工件封裝解耦、推論穩定性、版本控管與線上容錯備援。"),
        ("監督式機器學習模型（Supervised Learning）", "利用已標註正確職務家族（6 大類）的歷史職缺資料進行訓練，學習特徵與類別之間的對應權重。"),
        ("線性模型（Linear Model）", "透過特徵與權重線性組合進行預測的模型架構，具備權重可解釋性高與推論速度快的特點。"),
        ("特徵權重（Feature Weight）", "模型中各輸入特徵對預測結果貢獻程度與方向（正／負推力）的數值參數。"),
        ("生成式 AI（Generative AI）", "可依據輸入脈絡與結構化推論結果生成自然語言解析與行動建議的 AI 技術（本系統整合 Gemini API 與離線模板容錯）。"),
        ("人頭機構／招募代工（Staffing / Recruiting Agency）", "受企業委託代為刊登與篩選履歷的仲介單位，其職缺未必能直接代表終端企業的真實組織規模與證照偏好。"),
    ],
    1: [
        ("KDD × MLOps 雙軌框架", "結合 KDD 的資料治理與驗證嚴謹度，以及 MLOps 的工程解耦與容錯部署，避免模型停留在實驗室階段。"),
        ("TF-IDF", "詞頻－逆向文件頻率，用以衡量技能詞彙在個別職缺中的重要性並降低高頻泛用詞的干擾。"),
        ("多類別分類器訓練", "針對互斥的 6 個 IT 職務家族標籤進行監督式學習訓練，使模型能區分不同職務家族的特徵模式。"),
        ("過擬合（Overfitting）", "模型在訓練資料上表現過高、卻在未見過的測試資料上泛化表現下降的現象。"),
        ("離線工件解耦（Artifact Decoupling）", "將訓練完成的模型參數、特徵字典與統計表事先封裝為靜態檔案，線上推論時無須重新讀取龐大原始資料。"),
    ],
    2: [
        ("Pandas", "Python 核心資料分析與表格處理套件，支援分塊串流、篩選、關聯與統計彙整。"),
        ("EDA（Exploratory Data Analysis，探索性資料分析）", "在建模前透過統計摘要與分佈檢視掌握資料結構、缺失率、欄位偏態與跨領域雜訊的探索步驟。"),
        ("記憶體溢位（OOM, Out Of Memory）", "程式執行時所需記憶體超過系統可用上限，導致作業系統強制終止行程或系統嚴重卡頓。"),
        ("分塊處理（Chunking / chunksize）", "將數 GB 級別的大型 CSV 檔案切分為固定筆數（如每次 100,000 筆）逐批讀入與過濾，大幅降低記憶體峰值。"),
        ("Inner Join（內部關聯）", "僅保留兩張資料表在主鍵（job_link）皆同時存在的交集紀錄，確保每筆職缺都具備對應的技能清單。"),
        ("近零變異欄位（Near-Zero Variance）", "幾乎所有樣本都呈現同一數值的欄位（如 job_type 中 Onsite 佔 99.79%），對分類判別無實質貢獻。"),
    ],
    3: [
        ("SOC / BLS / O*NET", "美國官方職業分類與職能資訊體系（SOC 標準職業分類、BLS 勞工統計局、O*NET 職業資訊網路），作為本專題職務家族職能群聚的參照依據。"),
        ("正則表達式與邊界防護（Regex Word Boundary）", "在抽取英文縮寫證照（如 PMP、CISSP）時加上單字邊界比對，避免誤抓一般英文單字中的連續字母。"),
        ("零變異特徵（Zero-Variance Feature）", "在訓練集中出現次數為 0 的特徵（如 std_ISO_42001），系統會自動記錄並略過，避免無效維度。"),
    ],
    4: [
        ("訓練集（Train Set, 58,160 筆）", "占封板母體 80% 的資料子集，用於特徵篩選、TF-IDF 向量擬合、交叉驗證與模型訓練。"),
        ("封存測試集（Hold-out Test Set, 14,540 筆）", "占封板母體 20% 的隔離資料子集，全程不參與訓練與調參，僅用於最終泛化效能獨立驗收以防資料洩漏。"),
        ("G3-A", "本專題選定的核心特徵基準組合（TF-IDF 技能特徵 ＋ 可用證照與管理框架二元特徵）。"),
        ("min_df（最小文件頻率門檻）", "TF-IDF 詞彙過濾門檻（本專題設為 min_df=100），僅保留至少出現在 100 筆訓練樣本中的技能，降低長尾雜訊。"),
        ("解耦（Decoupling）", "將特徵轉換管線與前端推論引擎分離封裝，確保訓練期與線上預測期的特徵處理邏輯 100% 一致。"),
    ],
    5: [
        ("資料探勘（Data Mining）", "從大量清理後的資料中，透過統計與機器學習演算法自動發掘隱藏規律與預測模式的過程。"),
        ("LinearSVC", "線性支援向量分類器（Linear Support Vector Classification），擅長處理高維稀疏文本特徵，具備推論快速與權重可解釋性高之優勢。"),
        ("Calibrated（機率校準）", "將模型原始的決策邊界距離轉換為總和 100% 且具統計信賴度之類別機率的校準程序。"),
        ("G3-A", "本專題選定之核心特徵基準組合，由詞頻過濾後的實務技能 TF-IDF 矩陣與 44 項可用證照／管理框架二元特徵水平拼接而成（共 1,595 維）。"),
        ("詞頻過濾（min_df=100）", "在建立技能特徵前剔除出現次數低於 100 筆的長尾低頻詞彙，用以降低雜訊並防止過擬合。"),
        ("Sigmoid", "S 型數學轉換函數，將線性分類器輸出的實數決策分數平滑映射至 0 到 1 之間的機率區間。"),
        ("稀疏矩陣（Sparse Matrix）", "絕大多數元素為 0 的矩陣資料結構（單一職缺僅具備少數技能），以壓縮格式儲存可大幅節省記憶體並加速運算。"),
        ("機率校準層（CalibratedClassifierCV）", "scikit-learn 提供的交叉驗證機率校準封裝器，外掛於 LinearSVC 之上以輸出正規化的 6 大職務家族適配機率。"),
        ("決策樹（Decision Tree）", "透過單一特徵條件逐層貪婪切分的樹狀模型，在多項技能同時疊加的高維稀疏情境下較易切分過度或忽略全域累加效應。"),
        ("C=0.3", "LinearSVC 的正則化強度超參數；相較預設值 C=1.0，調降至 0.3 可加強懲罰力道、抑制共線技能權重震盪。"),
        ("L2 正則化（L2 Regularization）", "在損失函數中加入權重平方和懲罰項的機制，使模型權重分佈更平滑並有效降低過擬合風險。"),
        ("過擬合（Overfitting）", "模型過度背誦訓練集中的局部雜訊或特例，導致在未見過的測試集上泛化表現下降的現象。"),
    ],
    6: [
        ("防資料洩漏（Data Leakage Prevention）", "在特徵篩選、交叉驗證與調參前即嚴格隔離 20% 封存測試集，確保測試指標真實反映模型泛化能力。"),
        ("Macro F1-Score", "對 6 大職務家族各自計算 F1 分數後取等權平均，能避免樣本數較多的類別掩蓋少數類別的表現。"),
        ("Log Loss（對數損失）", "衡量預測機率分布與真實標籤之間誤差的指標，數值越低代表模型輸出的機率校準越精準。"),
        ("信心門檻敏感度（Threshold Sensitivity, α = 0.40 ± 0.05）", "檢視不同最高預測機率門檻（0.35 / 0.40 / 0.45）下，系統覆蓋率與通過門檻準確率之間的取捨關係。"),
    ],
    8: [
        ("假設驗證（Hypothesis Testing / Empirical Validation）", "透過控制變因的特徵消融實驗、獨立封存測試集指標與控制變數迴歸，客觀檢驗專題初始設定之技術與商業假設是否成立。"),
        ("研究邊界（Scope & Boundary）", "明確界定資料來源（英語系招募快照、美國有效年薪子集 n = 7,635）與模型適用範圍，避免將特定市場結論過度外推。"),
        ("Streamlit Community Cloud", "輕量化 Python 互動式資料應用雲端託管平台，支援與 GitHub 倉庫連動自動部署。"),
    ],
    7: [
        ("解耦（Decoupling）", "將耗時的離線訓練流程與輕量化的線上推論服務徹底分離，線上端僅載入封裝工件即可秒級推論。"),
        ("輕量化（Lightweight Deployment）", "捨棄龐大原始資料與高算力深度學習模型，改採小型靜態工件與無 GPU 架構，降低記憶體佔用並加速冷啟動。"),
        ("金鑰（API Key）", "呼叫雲端生成式 AI 服務（Gemini API）所需的身分驗證憑證，本系統採環境變數優先與側邊欄預設收合以防外洩。"),
        ("雙模式容錯架構（Dual-Mode Fallback）", "優先呼叫雲端 Gemini API 生成個人化建議，並設有多模型自動輪替與逾時上限；若離線或異常則無縫切換至結構化模板。"),
        ("快取指紋（Cache Key）", "依據使用者勾選的證照、技能與模型設定產生唯一識別鍵，同條件重複查詢可直接命中快取、秒級回應。"),
    ],
}

predictor = load_predictor()
catalog = load_catalog()
df_weights = load_weights()
df_cert_weights = load_cert_weights()
df_prevalence = load_family_prevalence()
df_salary = load_salary_stats()

raw_certs_stds = catalog.get("certs_and_stds_priority", predictor.active_45_cols)
cert_only_options = sorted(
    [str(x) for x in raw_certs_stds if str(x).startswith("cert_")],
    key=lambda x: _strip_cert_std_prefix(x).lower(),
)
std_only_options = sorted(
    [str(x) for x in raw_certs_stds if not str(x).startswith("cert_")],
    key=lambda x: _strip_cert_std_prefix(x).lower(),
)
all_certs_stds_sorted = cert_only_options + std_only_options
skills_options = sorted(catalog.get("skills_supporting", []), key=lambda x: str(x).lower())
top_features_by_family = catalog.get("top_features_by_family", {})
dropped_zero = catalog.get("dropped_zero_cols_notice", predictor.dropped_zero_cols)

fam_choices = sorted(df_weights["job_family"].unique().tolist()) if not df_weights.empty else []

if "pred_state" not in st.session_state:
    st.session_state["pred_state"] = None
if "tab3_fam" not in st.session_state and fam_choices:
    st.session_state["tab3_fam"] = fam_choices[0]

with st.sidebar:
    st.header("系統與 LLM 設定")
    llm_mode_choice = st.radio(
        "AI 建議生成模式",
        options=["自動（雲端優先，逾時切離線）", "強制離線模板"],
        index=0,
        help="雲端模式單次上限 20 秒、整體等待上限 45 秒，遇錯自動切換備援模型，全部失敗則退回離線模板。",
    )
    force_offline_mode = llm_mode_choice == "強制離線模板"
    key_status_placeholder = st.empty()

    if "saved_ui_api_key" not in st.session_state:
        st.session_state["saved_ui_api_key"] = ""

    with st.expander("進階 LLM 設定（選填，預設收合）", expanded=False):
        with st.form("llm_api_key_form", border=False):
            input_key_val = st.text_input(
                "Gemini API Key（留空則優先使用環境變數或離線模板）",
                value=st.session_state["saved_ui_api_key"],
                type="password",
                autocomplete="new-password",
            )
            submit_key_btn = st.form_submit_button("套用並測試金鑰", width="stretch")

        if submit_key_btn:
            st.session_state["saved_ui_api_key"] = input_key_val.strip()
            with st.spinner("正在驗證金鑰..."):
                ok, msg = test_api_key(st.session_state["saved_ui_api_key"])
            if ok:
                st.success(msg)
                st.caption("請於「2. 職務適配預測與 AI 建議」頁籤點擊預測按鈕以啟動雲端分析。")
            else:
                st.error(msg)

        gemini_model = st.selectbox(
            "優先使用之 Gemini 模型",
            options=GEMINI_MODEL_OPTIONS,
            index=0,
        )
        st.caption("遇到 503 / 404 / 429 或逾時時，系統會直接切換下一個可用模型備援。")

    ui_api_key = st.session_state["saved_ui_api_key"]
    resolved_api_key, resolved_key_source = resolve_api_key(ui_api_key)
    if force_offline_mode:
        key_status_placeholder.caption("目前模式：強制離線模板（不呼叫雲端 API）")
    elif resolved_api_key:
        key_status_placeholder.caption(f"金鑰狀態：已就緒（{resolved_key_source}）")
    else:
        key_status_placeholder.caption("金鑰狀態：未設定（將自動走離線模板）")

st.markdown(
    """
    <div class="app-hero-header">
        <div class="app-hero-kicker">KDD × MLOps Career Intelligence System</div>
        <div class="app-hero-title">IT 職務家族適配度預測與 AI 職涯建議系統</div>
        <div class="app-hero-sub">結合 134 萬筆招募資料淨化治理、高維線性分類模型可解釋權重與雙模式生成式 AI 職涯解析</div>
        <div class="app-hero-badges">
            <span class="app-hero-pill"><span class="pill-dot pill-dot-sky"></span>核心分類：LinearSVC + Calibrated（n = 72,700）</span>
            <span class="app-hero-pill"><span class="pill-dot pill-dot-emerald"></span>薪資洞察：美國有效年薪子集與 Ridge 迴歸（n = 7,635）</span>
            <span class="app-hero-pill"><span class="pill-dot pill-dot-indigo"></span>特徵維度：44 項認證框架 ＋ 1,551 項實務技能</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab2, tab3, tab4, tab1 = st.tabs([
    ":material/psychology: 1. 職務適配預測與 AI 建議",
    ":material/bar_chart: 2. 職務特徵權重與決策解析",
    ":material/payments: 3. 美國有效年薪子集洞察",
    ":material/account_tree: 4. 系統說明與開發歷程（KDD × MLOps）",
])


def _story_prev(labels: list[str]) -> None:
    new_idx = max(0, st.session_state.get("story_step_idx", 0) - 1)
    st.session_state["story_step_idx"] = new_idx
    if labels:
        st.session_state["story_jump_select"] = labels[new_idx]
    st.session_state["story_scroll_top"] = True
    st.session_state["story_scroll_nonce"] = st.session_state.get("story_scroll_nonce", 0) + 1


def _story_next(total: int, labels: list[str]) -> None:
    new_idx = min(total - 1, st.session_state.get("story_step_idx", 0) + 1)
    st.session_state["story_step_idx"] = new_idx
    if labels:
        st.session_state["story_jump_select"] = labels[new_idx]
    st.session_state["story_scroll_top"] = True
    st.session_state["story_scroll_nonce"] = st.session_state.get("story_scroll_nonce", 0) + 1


def _story_jump_from_select(labels: list[str]) -> None:
    picked = st.session_state.get("story_jump_select")
    if picked in labels:
        st.session_state["story_step_idx"] = labels.index(picked)


with tab1:
    if st.session_state.pop("story_scroll_top", False):
        _nonce = st.session_state.get("story_scroll_nonce", 0)
        components.html(
            f"""<!-- scroll-{_nonce} --><script>
            (function() {{
                const doc = window.parent.document;
                [
                    doc.querySelector('[data-testid="stMain"]'),
                    doc.querySelector('[data-testid="stAppViewContainer"]'),
                    doc.querySelector('section.main'),
                    doc.documentElement,
                    doc.body
                ].forEach(el => {{ if (el) el.scrollTop = 0; }});
                window.parent.scrollTo({{ top: 0, behavior: 'smooth' }});
            }})();
            </script>""",
            height=0,
        )
    st.markdown('<div class="section-title">專題重大決策、操作定義與模型驗證路徑圖（KDD × MLOps）</div>', unsafe_allow_html=True)
    st.caption("依序檢視從專案定位、134 萬筆資料收斂、特徵轉換、模型選型、封存測試集評估到雙模式 LLM 落地的 8 個核心章節。")

    story_steps = load_story_steps(TAB1_SCRIPT_FILE, os.path.getmtime(TAB1_SCRIPT_FILE) if os.path.exists(TAB1_SCRIPT_FILE) else 0.0)

    if not story_steps:
        st.warning(f"尚未找到腳本檔案：`{TAB1_SCRIPT_FILE}`，請確認檔案已儲存於 `archive/` 資料夾內。")
    else:
        total_steps = len(story_steps)
        if "story_step_idx" not in st.session_state:
            st.session_state["story_step_idx"] = 0
        cur_idx = max(0, min(int(st.session_state["story_step_idx"]), total_steps - 1))
        st.session_state["story_step_idx"] = cur_idx

        step_labels = [s["dropdown_label"] for s in story_steps]
        if (
            "story_jump_select" not in st.session_state
            or st.session_state["story_jump_select"] not in step_labels
        ):
            st.session_state["story_jump_select"] = step_labels[cur_idx]

        # 上方僅保留進度條與下拉選單（移除上方上一步／下一步）
        st.progress((cur_idx + 1) / total_steps)
        st.selectbox(
            "快速切換章節",
            options=step_labels,
            label_visibility="collapsed",
            key="story_jump_select",
            on_change=_story_jump_from_select,
            args=(step_labels,),
        )

        current_step = story_steps[cur_idx]

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="chapter-hero-banner">
                    <div class="chapter-hero-kicker">{html.escape(current_step['chap_tag'])} ｜ 專題決策與開發路徑</div>
                    <div class="chapter-hero-heading">{html.escape(current_step['title'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if cur_idx == 0 and os.path.exists(LINKEDIN_IMG):
                li_l, li_c, li_r = st.columns([0.1, 0.8, 0.1])
                with li_c:
                    st.image(LINKEDIN_IMG, width="stretch")
                    st.caption("圖說：LinkedIn 履歷技能／證照與職缺匹配推播示意（本專題起心動念背景）。")
                st.write("")

            if cur_idx == 6:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("封存測試集 Macro F1", "0.7741")
                m2.metric("封存測試集 Accuracy", "0.7801")
                m3.metric("封存測試集 Log Loss", "0.6763")
                m4.metric("封存測試集筆數", "14,540")
                st.write("")

            if cur_idx == 2:
                before_t2, from_t2 = _split_chapter3_before_after_table2(current_step["body"])
                _render_story_body_with_cards(before_t2)

                st.markdown(
                    '<div class="story-section-card accent-blue"><div class="story-sub-heading">參、單筆職缺跨三張關聯表完整結構拼湊範例（主表 14 欄 ＋ 技能表 ＋ 摘要表）</div></div>',
                    unsafe_allow_html=True,
                )
                sample_bundle = load_real_joined_sample_14cols()
                st.caption(f"資料來源：{sample_bundle['source']} ｜ 關聯主鍵：{sample_bundle['job_link']}")
                _render_sample_14cols_table(sample_bundle["rows"])

                if from_t2:
                    from_t2_relabelled = _relabel_story_headings(
                        from_t2, [("3", "肆、"), ("4", "伍、"), ("5", "陸、")]
                    )
                    _render_story_body_with_cards(from_t2_relabelled)
            elif cur_idx == 1:
                st.markdown(
                    '<div class="story-section-card accent-blue"><div class="story-sub-heading">壹、資料來源與選用優勢</div></div>',
                    unsafe_allow_html=True,
                )
                img_l, img_c, img_r = st.columns([0.1, 0.8, 0.1])
                with img_c:
                    if os.path.exists(KAGGLE_SOURCE_IMG):
                        st.image(KAGGLE_SOURCE_IMG, width="stretch")
                        st.caption("圖說：原始招募資料取自 Kaggle 公開資料集《1.3M Linkedin Jobs & Skills (2024)》（作者：asaniczka，資料可用性評分 Usability 10.00，採 ODC Attribution License 開放授權）。")
                    else:
                        st.info("尚未偵測到 `kaggle_dataset_source.png`（或 `.jpg`），請確認圖片已放置於與 `app.py` 相同的資料夾。")

                _ch2_body = re.sub(
                    r"^###\s*1[\.、]\s*[^\n]+\n?",
                    "",
                    current_step["body"].strip(),
                    count=1,
                    flags=re.MULTILINE,
                ).strip()
                _ch2_shifted = _relabel_story_headings(_ch2_body, [("2", "貳、")])
                _render_story_body_with_cards(_ch2_shifted)

                st.markdown(
                    '<div class="story-section-card accent-teal"><div class="story-sub-heading">參、專題開發時程甘特圖（2026/10/26 ～ 2026/12/11｜KDD × MLOps 全流程）</div></div>',
                    unsafe_allow_html=True,
                )
                if os.path.exists(GANTT_IMG):
                    g_l, g_c, g_r = st.columns([0.08, 0.84, 0.08])
                    with g_c:
                        st.image(GANTT_IMG, width="stretch")
                        st.caption("圖說：專題開發時程規劃（2026/10/26–12/11）：先調研國內外招募平台（LinkedIn / 104 / 1111）並聚焦 IT 領域，完成大檔分塊淨化後收斂定義 6 大職務家族與雙軌特徵，接續推進模型驗證、雙模式 LLM 系統整合與雲端部署。")
                else:
                    df_gantt = pd.DataFrame([
                        dict(Task="1. 國內外平台盤點與聚焦 IT", Start="2026-10-26", Finish="2026-11-02", Phase="資料探索與定位"),
                        dict(Task="2. 大檔分塊處理與漏斗淨化", Start="2026-11-02", Finish="2026-11-09", Phase="資料工程"),
                        dict(Task="3. 6大職務家族定義與雙軌特徵", Start="2026-11-09", Finish="2026-11-16", Phase="特徵工程"),
                        dict(Task="4. 分類與薪資迴歸建模驗證", Start="2026-11-16", Finish="2026-11-25", Phase="模型探勘與評估"),
                        dict(Task="5. 工件解耦與前端介面開發", Start="2026-11-25", Finish="2026-12-03", Phase="系統實作"),
                        dict(Task="6. 雙模式 LLM 整合與雲端部署", Start="2026-12-03", Finish="2026-12-09", Phase="MLOps 部署"),
                        dict(Task="7. 結論收斂、簡報與 Demo", Start="2026-12-09", Finish="2026-12-12", Phase="結案展示"),
                    ])
                    fig_gantt = px.timeline(df_gantt, x_start="Start", x_end="Finish", y="Task", color="Phase")
                    fig_gantt.update_yaxes(autorange="reversed", title="")
                    fig_gantt.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=340,
                        margin=dict(l=10, r=10, t=20, b=10),
                        xaxis=dict(title="開發時程 (2026)"),
                    )
                    st.plotly_chart(fig_gantt, width="stretch")
            elif cur_idx == 3:
                st.markdown(
                    '<div class="story-section-card accent-amber"><div class="story-sub-heading">壹、五階段漏斗式資料淨化（1,348,454 筆 → 72,700 筆｜節點與轉換說明）</div></div>',
                    unsafe_allow_html=True,
                )
                st.caption("呈現五階段資料收斂軌跡、剔除數量、佔全母體比例與背後的方法論依據。")
                _render_visual_convergence_funnel()

                ch4_sec2_match = re.search(r"(^###\s*2[\.、].*)", current_step["body"], flags=re.MULTILINE | re.DOTALL)
                if ch4_sec2_match:
                    ch4_rest = _relabel_story_headings(ch4_sec2_match.group(1), [("2", "貳、")])
                    _render_story_body_with_cards(ch4_rest)
                else:
                    _render_story_body_with_cards(current_step["body"])
            else:
                _render_story_body_with_cards(current_step["body"])
                
            # 第 5 章（Step 3、4 / 10 資料轉換）：防資料洩漏切分與雙軌特徵融合視覺化
            if cur_idx == 4:
                st.markdown(
                    '<div class="story-section-card accent-blue"><div class="story-sub-heading">參、防資料洩漏切分與雙軌特徵融合架構圖（G3-A）</div></div>',
                    unsafe_allow_html=True,
                )
                c5_m1, c5_m2, c5_m3 = st.columns(3)
                c5_m1.metric("訓練集樣本 (80%)", "58,160 筆", "嚴格鎖定 fit_transform")
                c5_m2.metric("封存測試集 (20%)", "14,540 筆", "全程隔離、僅單次驗收", delta_color="off")
                c5_m3.metric("G3-A 基準特徵維度", "1,595 維", "44 證照框架 + 1,551 技能")
                st.write("")

                ch5_graphviz = """
                digraph KDD_Transform {
                    rankdir=TB;
                    bgcolor="transparent";
                    splines=true;
                    nodesep=0.45;
                    ranksep=0.55;

                    node [shape=box, style="filled,rounded", fontname="Sans-Serif", fontsize=11, margin="0.20,0.12"];
                    edge [color="#94a3b8", fontcolor="#cbd5e1", fontsize=10, fontname="Sans-Serif", penwidth=1.4];

                    raw [label="72,700 筆 IT 建模母體\\n(依 6 大職務家族 Stratified Split)", fillcolor="#1e293b", color="#38bdf8", fontcolor="#f8fafc"];

                    train [label="訓練集 Train Set (80%)\\n58,160 筆\\n執行詞彙篩選與 IDF 擬合 (fit)", fillcolor="#0f2942", color="#38bdf8", fontcolor="#e0f2fe"];
                    test  [label="封存測試集 Hold-out Test (20%)\\n14,540 筆\\n🔒 全程隔離封存 (杜絕資料洩漏)", fillcolor="#2a1b1b", color="#f87171", fontcolor="#fee2e2"];

                    track_a [label="軌道 A｜客觀認證與管理框架\\nRegex 萃取 45 項 → 剔除零變異 std_ISO_42001\\n保留 44 維二元特徵 (cert_* + std_*)", fillcolor="#14332a", color="#10b981", fontcolor="#d1fae5"];
                    track_b [label="軌道 B｜實務技能池 TF-IDF\\n正規化 + 排除跨領域雜訊 + min_df=100\\n保留 1,551 維高鑑別度技能向量", fillcolor="#14332a", color="#10b981", fontcolor="#d1fae5"];

                    fusion [label="G3-A 雙軌融合特徵矩陣 (scipy.sparse.hstack)\\n訓練輸入 X_train ∈ R^(58,160 × 1,595)", fillcolor="#2e1065", color="#a78bfa", fontcolor="#f3e8ff"];
                    eval   [label="最終模型驗收推論\\n僅套用訓練集字典執行純 transform()", fillcolor="#1e293b", color="#f59e0b", fontcolor="#fef3c7"];

                    raw -> train [label=" 80%"];
                    raw -> test  [label=" 20%"];

                    train -> track_a;
                    train -> track_b;

                    track_a -> fusion;
                    track_b -> fusion;

                    fusion -> eval [label=" 訓練完成模型"];
                    test   -> eval [label=" 單次盲測評估", style=dashed, color="#f87171"];
                }
                """
                st.markdown(
"""
<style>
[data-testid="stGraphVizChart"] svg {
    width: 100% !important;
    max-width: 960px !important;
    height: auto !important;
    display: block !important;
    margin: 0 auto !important;
}
</style>
""",
                    unsafe_allow_html=True,
                )
                st.graphviz_chart(ch5_graphviz, width="stretch")
                st.caption("圖說：80/20 分層切分後，所有詞彙篩選（min_df=100）、零變異剔除與 IDF 權重擬合皆嚴格限制於訓練集內執行，封存測試集僅於最終驗收階段單次套用字典推論。")
            
                with st.expander("學理對照：離散資料如何進入連續空間？正規化 vs. 標準化差在哪？", expanded=False):
                        st.markdown(
                            "- **原始資料型態（離散／類別）：** 44 項證照／管理框架（有或無）與 1,551 項實務技能（文字標籤）在原始狀態皆屬**離散資料**。\n"
                            "- **為何進入「連續實數空間」：** 軌道 A 經二元數值編碼（`0/1`），軌道 B 經 **TF-IDF 向量化** 轉為介於 `0`～`1` 的連續實數權重；雙軌融合後形成高維稀疏實數矩陣 $X_{\\text{train}} \\in \\mathbb{R}^{58,160 \\times 1,595}$（由 72,700 筆建模母體切出 80% 訓練集），因此可適用線性方程式與 `LinearSVC` 分類架構。\n"
                            "- **正規化（Normalization，已採用）：** TF-IDF 預設啟用 **L2 正規化**，將每筆職缺的技能向量長度統一縮放為 `1`，避免字數較長的職缺權重蓋過精簡職缺。\n"
                            "- **標準化（Standardization / Z-score，刻意不採用）：** 若對 1,595 維稀疏矩陣強制減去平均數，會把大量代表「未具備該技能」的 `0` 變成非零小數，不僅破壞特徵語意，也會導致記憶體與運算成本暴增。"
                        )
                
            # 第 6 章（Step 5、6 / 10 資料探勘）：統一色塊標題與圖說
            if cur_idx == 5:
                st.markdown(
                    '<div class="story-section-card accent-blue"><div class="story-sub-heading">肆、機器學習演算法選型定位圖（核心主軸：監督式分類 ／ 次要延伸：監督式迴歸）</div></div>',
                    unsafe_allow_html=True,
                )
                img_pad_l, img_mid, img_pad_r = st.columns([0.14, 0.72, 0.14])
                with img_mid:
                    if os.path.exists(ML_MAP_ANNOTATED_FILE):
                        st.image(ML_MAP_ANNOTATED_FILE, width="stretch")
                        st.caption("圖說：機器學習演算法分類心智圖（參考公開機器學習演算法分類架構，並依本專題選型加上紅／藍標註框；點選圖片右上角放大按鈕可全螢幕檢視細節）。")
                    elif os.path.exists(ML_MAP_RAW_FILE):
                        st.image(ML_MAP_RAW_FILE, width="stretch")
                        st.caption("圖說：機器學習演算法分類心智圖（原始架構圖）。")

                with st.expander("學理對照：演算法選型邏輯與「梯度下降（SGD）」在本系統的位置", expanded=False):
                        st.markdown(
                            "- **為何選 `LinearSVC` 而非決策樹／隨機森林：** 決策樹與隨機森林擅長中低維度表格切分；面對 **1,595 維高維稀疏實數空間**，線性支援向量機（SVM → SVC）尋找最大邊界超平面的泛化表現與速度更穩定，且能直接拆解單一技能權重。\n"
                            "- **加上 `Calibrated` 的目的：** 原始 `LinearSVC` 僅輸出與超平面的距離分數；經機率校準後，可兼具 SVM 的高維邊界優勢與類似邏輯迴歸的 `0%～100%` 適配度判讀。\n"
                            "- **梯度下降（Gradient Descent）用在哪裡：** 本系統在 Step 4／Step 5 基準測試中納入 **`SGDClassifier`（隨機梯度下降 + LogLoss 邏輯迴歸）** 作為百萬級資料擴充對照組（全特徵 Macro F1 達 `0.7513`），最終由綜合表現最佳的 `LinearSVC + Calibrated` 勝出。"
                        )

            if cur_idx == 6:
                st.markdown(
                    '<div class="story-section-card accent-blue"><div class="story-sub-heading">肆、特徵消融實驗與模型評估說明</div></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    """
- **資料母體與切分（防資料洩漏）：** 建模母體 **72,700 筆**依 80/20 分層切分為訓練集 **58,160 筆**與封存測試集 **14,540 筆**；所有特徵選擇、交叉驗證與超參數微調僅使用訓練集，20% 測試集留作最終獨立驗收。
- **特徵消融實驗（5-Fold CV, LogisticRegression C=1.0）：**
  - 僅純證照／框架（44 項可用）：Macro F1 = **0.2758**
  - 僅純技能（1,551 項）：Macro F1 = **0.7369**
  - 證照／框架 + 純技能（全特徵）：Macro F1 = **0.7486**（Step 7 消融組別 `A2` 為 **0.7488**）
- **資料與標籤透明度提醒：** 抽檢發現部分職缺存在跨領域或非典型技能標籤（如 `cash handling`、`cnc programming`、`retail experience` 多數落在 `5_軟體工程與開發`），前端展示已做雜訊過濾；此外，`std_ISO_42001` 在訓練集全為 0 已自動略過。
"""
                )
                if dropped_zero:
                    st.caption(f"訓練集零變異自動略過欄位：{dropped_zero}")

                # --- 伍、封存測試集 6x6 混淆矩陣熱力圖 ---
                st.markdown(
                    '<div class="story-section-card accent-amber"><div class="story-sub-heading">伍、封存測試集（14,540 筆）6×6 混淆矩陣熱力圖</div></div>',
                    unsafe_allow_html=True,
                )
                cm_df = load_confusion_matrix()
                if not cm_df.empty:
                    cm_mode = st.radio(
                        "熱力圖顯示數值",
                        options=["各類召回率百分比 (Row %)", "原始樣本筆數 (Count)"],
                        horizontal=True,
                        key="tab1_cm_mode",
                    )
                    row_sums = cm_df.sum(axis=1).replace(0, 1)
                    cm_pct = cm_df.div(row_sums, axis=0) * 100.0

                    if cm_mode.startswith("各類召回率"):
                        z_vals = cm_pct.values
                        text_vals = [[f"{v:.1f}%" for v in row] for row in cm_pct.values]
                        cb_title = "召回率 (%)"
                    else:
                        z_vals = cm_df.values
                        text_vals = [[f"{int(v):,}" for v in row] for row in cm_df.values]
                        cb_title = "樣本數"

                    hover_mat = []
                    for i, true_lbl in enumerate(cm_df.index):
                        h_row = []
                        for j, pred_lbl in enumerate(cm_df.columns):
                            cnt_ij = int(cm_df.iloc[i, j])
                            pct_ij = float(cm_pct.iloc[i, j])
                            h_row.append(
                                f"真實家族：{true_lbl}<br>"
                                f"預測家族：{pred_lbl}<br>"
                                f"樣本筆數：{cnt_ij:,} 筆<br>"
                                f"佔該真實類別比例：{pct_ij:.1f}%"
                            )
                        hover_mat.append(h_row)

                    fig_cm = go.Figure(
                        data=go.Heatmap(
                            z=z_vals,
                            x=cm_df.columns.tolist(),
                            y=cm_df.index.tolist(),
                            text=text_vals,
                            texttemplate="%{text}",
                            textfont=dict(size=12, family=PLOTLY_DARK_FONT),
                            hovertext=hover_mat,
                            hoverinfo="text",
                            xgap=3,
                            ygap=3,
                            colorscale=[
                                [0.0, "#0F1D36"],
                                [0.35, "#0C4A6E"],
                                [0.70, "#0284C7"],
                                [1.0, "#38BDF8"],
                            ],
                            colorbar=dict(
                                title=dict(text=cb_title, font=dict(color="#CBD5E1", size=12)),
                                tickfont=dict(color="#94A3B8", size=11),
                                outlinewidth=0,
                            ),
                        )
                    )
                    _style_plotly_dark(
                        fig_cm,
                        height=480,
                        margin=dict(l=20, r=20, t=18, b=24),
                        xaxis=dict(title="模型預測家族 (Predicted)", tickangle=-18, showgrid=False),
                        yaxis=dict(title="真實職務家族 (Actual)", autorange="reversed", showgrid=False),
                    )
                    st.plotly_chart(fig_cm, width="stretch", config=PLOTLY_CHART_CONFIG)
                    st.caption("判讀亮點：主對角線呈深亮色代表 6 大職務家族皆具穩定辨識度（軟體工程召回率達 86.6%）；最大跨類混淆為「雲端與基礎架構 → 軟體工程（468 筆）」，反映實務上 DevOps／SRE 與開發技能高度交集。")
                else:
                    st.info("尚未找到 `step7_confusion_matrix.csv`，請先執行 `run_step7_confusion_matrix.py`。")

                # --- 陸、信心門檻敏感度驗證（表格 ＋ 趨勢折線圖） ---
                st.markdown(
                    '<div class="story-section-card accent-teal"><div class="story-sub-heading">陸、封存測試集（14,540 筆）信心門檻敏感度驗證（α = 0.40 ± 0.05）</div></div>',
                    unsafe_allow_html=True,
                )
                st.caption("檢視最高預測機率（P_max）在不同信心門檻下的覆蓋率與準確率權衡；P_max 分位數：P5=0.3916 | P10=0.4449 | Q1=0.5815 | Median=0.7723 | Q3=0.8828。")
                df_th_sensitivity = pd.DataFrame([
                    {
                        "門檻設定": "無硬性截斷 (Argmax 現行預設)",
                        "對應調校方向": "100% 覆蓋輸出完整 6 類機率",
                        "通過筆數": "14,540 / 14,540",
                        "覆蓋率 (Coverage)": "100.00%",
                        "通過門檻準確率": "78.01%",
                        "通過門檻 Macro F1": "0.7741",
                        "落入灰色觀察區比例": "0.00%",
                    },
                    {
                        "門檻設定": "α = 0.35",
                        "對應調校方向": "門檻下修（寬鬆、高覆蓋）",
                        "通過筆數": "14,152 / 14,540",
                        "覆蓋率 (Coverage)": "97.33%",
                        "通過門檻準確率": "79.18%",
                        "通過門檻 Macro F1": "0.7866",
                        "落入灰色觀察區比例": "2.67%",
                    },
                    {
                        "門檻設定": "α = 0.40",
                        "對應調校方向": "基準門檻（平衡點）",
                        "通過筆數": "13,727 / 14,540",
                        "覆蓋率 (Coverage)": "94.41%",
                        "通過門檻準確率": "80.36%",
                        "通過門檻 Macro F1": "0.7989",
                        "落入灰色觀察區比例": "5.59%",
                    },
                    {
                        "門檻設定": "α = 0.45",
                        "對應調校方向": "門檻上調（嚴格、高精準）",
                        "通過筆數": "13,030 / 14,540",
                        "覆蓋率 (Coverage)": "89.61%",
                        "通過門檻準確率": "82.36%",
                        "通過門檻 Macro F1": "0.8186",
                        "落入灰色觀察區比例": "10.39%",
                    },
                    {
                        "門檻設定": "α = 0.50",
                        "對應調校方向": "高信心對照組",
                        "通過筆數": "12,272 / 14,540",
                        "覆蓋率 (Coverage)": "84.40%",
                        "通過門檻準確率": "84.31%",
                        "通過門檻 Macro F1": "0.8386",
                        "落入灰色觀察區比例": "15.60%",
                    },
                ])
                st.dataframe(df_th_sensitivity, width="stretch", hide_index=True)

                # 信心門檻 α 趨勢折線圖
                th_x = ["無截斷 (Argmax)", "α = 0.35", "α = 0.40 (基準)", "α = 0.45", "α = 0.50"]
                th_cov = [100.00, 97.33, 94.41, 89.61, 84.40]
                th_acc = [78.01, 79.18, 80.36, 82.36, 84.31]
                th_f1 = [77.41, 78.66, 79.89, 81.86, 83.86]

                fig_th = go.Figure()
                fig_th.add_vline(
                    x="α = 0.40 (基準)",
                    line_dash="dash",
                    line_color="rgba(56, 189, 248, 0.45)",
                    line_width=1.5,
                )
                fig_th.add_trace(go.Scatter(
                    x=th_x, y=th_cov, mode="lines+markers+text", name="覆蓋率 (Coverage %)",
                    line=dict(color="#38BDF8", width=3),
                    marker=dict(size=8, line=dict(color="#0B1120", width=1.5)),
                    text=[f"{v:.1f}%" for v in th_cov], textposition="top center",
                    textfont=dict(color="#BAE6FD", size=11),
                ))
                fig_th.add_trace(go.Scatter(
                    x=th_x, y=th_acc, mode="lines+markers+text", name="通過門檻準確率 (Accuracy %)",
                    line=dict(color="#34D399", width=3),
                    marker=dict(size=8, line=dict(color="#0B1120", width=1.5)),
                    text=[f"{v:.1f}%" for v in th_acc], textposition="top center",
                    textfont=dict(color="#A7F3D0", size=11),
                ))
                fig_th.add_trace(go.Scatter(
                    x=th_x, y=th_f1, mode="lines+markers", name="通過門檻 Macro F1 (%)",
                    line=dict(color="#FBBF24", width=2.5, dash="dot"),
                    marker=dict(size=7, line=dict(color="#0B1120", width=1.2)),
                ))
                _style_plotly_dark(
                    fig_th,
                    height=380,
                    margin=dict(l=20, r=20, t=42, b=20),
                    yaxis=dict(title="百分比 (%)", range=[72, 106], ticksuffix="%"),
                    xaxis=dict(title="信心門檻設定 (P_max Threshold)", showgrid=False),
                    legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
                )
                st.plotly_chart(fig_th, width="stretch", config=PLOTLY_CHART_CONFIG)
                st.caption("決策說明：實測驗證門檻上調可提高精準度但會拒答 5.59%～10.39% 模糊樣本；為避免求職者盤點少數技能時碰壁，正式系統底層保留 100% 覆蓋輸出 6 類機率分布，並由 AI 建議引導能力補強。")

        # 下方導覽：第 1 章不顯示「上一步」、第 8 章不顯示「下一步」
        b_l, _, b_r = st.columns([1.15, 3.0, 1.15])
        with b_l:
            if cur_idx > 0:
                st.button(
                    "⬅️ 上一步",
                    width="stretch",
                    key="story_prev_bot",
                    on_click=_story_prev,
                    args=(step_labels,),
                )
        with b_r:
            if cur_idx < total_steps - 1:
                st.button(
                    "下一步 ➡️",
                    width="stretch",
                    key="story_next_bot",
                    on_click=_story_next,
                    args=(total_steps, step_labels),
                )

        _render_glossary_expander(
            CHAPTER_GLOSSARY.get(cur_idx, []),
            key_suffix=f"tab1_ch{cur_idx}",
            unique_id=cur_idx + 1,
        )

def _pick_valid_options(candidates: list[str], valid_pool: list[str], strip_prefix: bool = False) -> list[str]:
    """依系統實際清單安全篩選範例項目，避免選項名稱略有差異時報錯。"""
    lookup = {}
    for opt in valid_pool:
        key_str = _strip_cert_std_prefix(opt).lower() if strip_prefix else str(opt).lower()
        lookup[key_str] = opt
    picked = []
    for c in candidates:
        k = _strip_cert_std_prefix(c).lower() if strip_prefix else str(c).lower()
        if k in lookup and lookup[k] not in picked:
            picked.append(lookup[k])
    return picked


def _apply_demo_preset(cert_cands: list[str], std_cands: list[str], skill_cands: list[str]) -> None:
    st.session_state["ms_certs"] = _pick_valid_options(cert_cands, cert_only_options, strip_prefix=True)
    st.session_state["ms_stds"] = _pick_valid_options(std_cands, std_only_options, strip_prefix=True)
    st.session_state["ms_skills"] = _pick_valid_options(skill_cands, skills_options, strip_prefix=False)


with tab2:
    st.session_state.setdefault("ms_certs", [])
    st.session_state.setdefault("ms_stds", [])
    st.session_state.setdefault("ms_skills", [])

    st.markdown('<div class="section-title">1. 條件勾選區（證照／框架 → 技能）</div>', unsafe_allow_html=True)
    with st.expander("⚡ 貼上履歷 / 職缺描述（JD）自動萃取條件（本地毫秒級比對、零 API 成本）", expanded=False):
        _raw_resume_txt = st.text_area(
            "請貼上英文或中英混雜的履歷摘要、LinkedIn 關於我或 JD 技能需求段落：",
            height=110,
            placeholder="例如：Experienced Cloud Engineer with AWS Certified Solutions Architect, CKA, ISO 27001, Python, C++, .NET, Terraform, Kubernetes, Docker, CI/CD pipelines...",
            key="resume_jd_paste_box",
        )
        _ext_col1, _ext_col2 = st.columns([1.3, 2.7], vertical_alignment="center")
        with _ext_col1:
            _do_extract = st.button("自動萃取並填入下方條件", width="stretch", key="btn_extract_from_text")
        with _ext_col2:
            st.caption("支援特殊符號技能（C++、C#、.NET、Node.js、CI/CD）；僅保留詞表內項目並自動覆蓋填入下方多選框。")

        if _do_extract:
            if not _raw_resume_txt.strip():
                st.warning("請先貼上履歷或 JD 文字再點擊萃取。")
            else:
                _ext_res = extract_profile_from_text(
                    raw_text=_raw_resume_txt,
                    cert_options=cert_only_options,
                    std_options=std_only_options,
                    skill_options=skills_options,
                    max_skills=25,
                )
                st.session_state["sel_cert_items"] = _ext_res["certs"]
                st.session_state["sel_std_items"] = _ext_res["stds"]
                st.session_state["sel_skills_items"] = _ext_res["skills"]
                _tot = len(_ext_res["certs"]) + len(_ext_res["stds"]) + len(_ext_res["skills"])
                if _tot > 0:
                    st.success(
                        f"已萃取並填入：專業證照 {len(_ext_res['certs'])} 項、"
                        f"管理標準 {len(_ext_res['stds'])} 項、實務技能 {len(_ext_res['skills'])} 項！"
                        " 請直接點擊下方「開始預測職務適配度與產出建議」。"
                    )
                    st.rerun()
                else:
                    st.info("未比對到符合詞表的證照或技能關鍵字，建議改用英文技術名詞或手動於下方勾選。")


    # 一鍵帶入範例情境（Demo 防呆專用）
    st.caption("⚡ 快速體驗：點擊下方範例一鍵帶入條件，再按「開始預測」即可檢視結果。")
    p_c1, p_c2, p_c3, p_c4 = st.columns(4)
    with p_c1:
        st.button(
            "🎯 IT PM 轉職組",
            width="stretch",
            on_click=_apply_demo_preset,
            args=(
                ["PMP"],
                ["ISO_27001", "ITIL"],
                ["project management", "agile", "stakeholder management", "python", "sql"],
            ),
        )
    with p_c2:
        st.button(
            "☁️ 雲端 / DevOps 混合組",
            width="stretch",
            on_click=_apply_demo_preset,
            args=(
                ["AWS", "CKA_K8s"],
                [],
                ["aws", "kubernetes", "docker", "terraform", "python", "ci/cd pipelines", "linux"],
            ),
        )
    with p_c3:
        st.button(
            "📊 資料科學 / AI 組",
            width="stretch",
            on_click=_apply_demo_preset,
            args=(
                [],
                [],
                ["python", "sql", "machine learning", "data analysis", "pandas", "tableau"],
            ),
        )
    with p_c4:
        st.button(
            "🧹 清空重選",
            width="stretch",
            on_click=_apply_demo_preset,
            args=([], [], []),
        )

    c_step_a, c_step_b = st.columns(2, gap="large")

    with c_step_a:
        st.markdown('<div class="block-title">Step A｜證照／管理框架（客觀認證優先，依字母排序）</div>', unsafe_allow_html=True)
        st.caption("具明確認證或規範邊界，優先呈現。")

        with st.container(border=True):
            st.markdown(
                f'<div class="cert-header-box">專業證照（{len(cert_only_options)} 項可用）</div>',
                unsafe_allow_html=True,
            )
            selected_cert_items = st.multiselect(
                "請選擇專業證照",
                options=cert_only_options,
                format_func=_strip_cert_std_prefix,
                key="ms_certs",
                placeholder="搜尋或點選專業證照，例如 PMP、CISSP...",
                label_visibility="collapsed",
            )

        with st.container(border=True):
            st.markdown(
                f'<div class="std-header-box">管理標準與框架（{len(std_only_options)} 項可用）</div>',
                unsafe_allow_html=True,
            )
            selected_std_items = st.multiselect(
                "請選擇管理標準與框架",
                options=std_only_options,
                format_func=_strip_cert_std_prefix,
                key="ms_stds",
                placeholder="搜尋或點選標準與框架，例如 ISO_27001、ITIL...",
                label_visibility="collapsed",
            )

    with c_step_b:
        st.markdown('<div class="block-title">Step B｜技能（能力條件，依字母排序）</div>', unsafe_allow_html=True)
        st.caption("描述實務能力與工具經驗，作為證照／框架後的補充條件（共 1,551 項）。")

        with st.container(border=True):
            st.markdown(
                f'<div class="skill-header-box">實務技能與工具（{len(skills_options):,} 項可用）</div>',
                unsafe_allow_html=True,
            )
            selected_skills = st.multiselect(
                "請選擇技能",
                options=skills_options,
                key="ms_skills",
                placeholder="搜尋或點選技能關鍵字，例如 python、project management、sql...",
                label_visibility="collapsed",
            )

    selected_certs = selected_cert_items + selected_std_items

    if not selected_certs and not selected_skills:
        if st.session_state.get("pred_state") is not None:
            st.session_state["pred_state"] = None
            if fam_choices:
                st.session_state["tab3_fam"] = fam_choices[0]

    btn_col, hint_col = st.columns([1.2, 2.8], vertical_alignment="center")
    with btn_col:
        run_btn = st.button("開始預測職務適配度與產出建議", type="primary", width="stretch")
    with hint_col:
        st.caption("需勾選至少一項證照／框架或技能，並點擊「開始預測職務適配度與產出建議」後才會更新預測與建議。")

    if run_btn:
        if not selected_certs and not selected_skills:
            st.warning("請先至少勾選一項「專業證照」、「管理標準與框架」或「技能」，再點擊開始預測。")
        else:
            pred_out = predictor.predict(selected_certs, selected_skills)
            best_fam_now = pred_out["top_job_family"]
            st.session_state["pred_state"] = {
                "certs": list(selected_certs),
                "skills": list(selected_skills),
                "result": pred_out,
            }
            if fam_choices and best_fam_now in fam_choices:
                st.session_state["tab3_fam"] = best_fam_now

    active_pred = st.session_state.get("pred_state")
    if not active_pred:
        st.info("尚未執行預測。請在上方勾選條件後，點擊「開始預測職務適配度與產出建議」。")
    else:
        if list(selected_certs) != active_pred["certs"] or list(selected_skills) != active_pred["skills"]:
            st.caption("提示：您已修改上方勾選條件，目前下方顯示的是前次預測結果；若需依最新勾選更新，請再次點擊預測按鈕。")

        result = active_pred["result"]
        used_certs = active_pred["certs"]
        used_skills = active_pred["skills"]
        rankings = result["rankings"]
        best_fam = result["top_job_family"]
        best_prob = rankings[0]["probability"] * 100
        if len(rankings) >= 2:
            _p1_chk = float(rankings[0]["probability"])
            _p2_chk = float(rankings[1]["probability"])
            if (_p1_chk - _p2_chk) < 0.10:
                _f1_chk = rankings[0]["job_family"]
                _f2_chk = rankings[1]["job_family"]
                st.info(
                    f"🔀 **跨領域／混合型職務提示**：您的條件組合在「**{_f1_chk}**（{_p1_chk*100:.1f}%）」與「**{_f2_chk}**（{_p2_chk*100:.1f}%）」的適配機率差距小於 10%。"
                    "這反映您具備跨界整合潛力（例如 DevOps / Platform Engineer 常同時橫跨雲端基礎架構與軟體工程），建議同步對照前兩大職務家族的高權重職能。"
                )

        st.divider()

        st.markdown('<div class="section-title">2. 職務家族適配度預測結果</div>', unsafe_allow_html=True)
        st.caption("適配機率由 72,700 筆 IT 職缺建模母體訓練之分類器推論產出。")

        res_left, res_right = st.columns([1.0, 1.55], gap="large")

        with res_left:
            _render_family_avatar_card(best_fam, best_prob, rankings)

        with res_right:
            df_prob = pd.DataFrame([
                {
                    "職務家族(job_family)": r["job_family"],
                    "適配機率 (%)(probability)": round(r["probability"] * 100, 2),
                }
                for r in rankings
            ])
            st.markdown('<div class="block-title">6 大職務家族適配機率分布 (%)</div>', unsafe_allow_html=True)
            with st.container(border=True):
                for idx_p, (_, p_row) in enumerate(df_prob.iterrows()):
                    f_name = html.escape(str(p_row["職務家族(job_family)"]))
                    p_val = float(p_row["適配機率 (%)(probability)"])
                    meta_cls = "prob-bar-meta is-top" if idx_p == 0 else "prob-bar-meta"
                    fill_cls = "prob-bar-fill is-top" if idx_p == 0 else "prob-bar-fill is-secondary"
                    st.markdown(
                        f"""
                        <div class="prob-bar-row">
                            <div class="{meta_cls}">
                                <span>{f_name}</span>
                                <strong>{p_val:.2f}%</strong>
                            </div>
                            <div class="prob-bar-track">
                                <div class="{fill_cls}" style="width: {min(max(p_val, 0.0), 100.0):.2f}%;"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                st.markdown('<div class="prob-pad-bottom" style="height:0.65rem;"></div>', unsafe_allow_html=True)
            st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)
            _p1 = float(rankings[0]["probability"]) * 100.0 if len(rankings) >= 1 else 0.0
            _p2 = float(rankings[1]["probability"]) * 100.0 if len(rankings) >= 2 else 0.0
            _sec_name = html.escape(str(rankings[1]["job_family"])) if len(rankings) >= 2 else "無"
            _gap = max(_p1 - _p2, 0.0)
            _n_cert = len(used_certs)
            _n_skill = len(used_skills)
            _n_total = _n_cert + _n_skill
            if _gap >= 20.0:
                _conf_badge = "高度集中｜主軸明確"
                _conf_color = "#10B981"
                _conf_desc = "首選職務家族顯著領先次選超過 20 個百分點，特徵訊號高度聚焦。"
            elif _gap >= 8.0:
                _conf_badge = "中度領先｜具雙軌彈性"
                _conf_color = "#38BDF8"
                _conf_desc = "首選具備明確優勢，同時與次選職類保留良好的跨界轉銜空間。"
            else:
                _conf_badge = "雙強接近｜建議並重評估"
                _conf_color = "#F59E0B"
                _conf_desc = "前兩大職務家族機率相近，建議同時對照兩者高權重技能與目標 JD。"
            st.markdown(
                f"""
                <div class="pred-summary-card">
                    <div class="pred-summary-head">
                        <span class="pred-summary-title">預測分布判讀摘要</span>
                        <span class="pred-conf-pill" style="color:{_conf_color};border:1px solid {_conf_color};">{_conf_badge}</span>
                    </div>
                    <div class="pred-summary-grid">
                        <div class="pred-kpi-tile">
                            <div class="pred-kpi-label">領先次選差距（vs. 第 2 名）</div>
                            <div class="pred-kpi-value" style="color:#38BDF8;">+{_gap:.2f}%</div>
                            <div class="pred-kpi-sub">次選：{_sec_name}</div>
                        </div>
                        <div class="pred-kpi-tile">
                            <div class="pred-kpi-label">本次納入推論特徵數</div>
                            <div class="pred-kpi-value" style="color:#F8FAFC;">共 {_n_total} 項</div>
                            <div class="pred-kpi-sub">認證 {_n_cert} 項 ｜ 技能 {_n_skill} 項</div>
                        </div>
                    </div>
                    <div class="pred-summary-desc">{_conf_desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        # ---------- 2.5 個人化局部可解釋性（w_i * x_i）與 Top-3 缺口 What-if 試算 ----------
        with st.expander("🔬 模型局部歸因（wᵢ·xᵢ 特徵推力）與 Top-3 缺口 What-if 試算", expanded=True):
            _exp_data = predictor.explain_prediction(
                selected_certs_stds=used_certs,
                selected_skills=used_skills,
                top_family=best_fam,
                top_k=5,
                what_if_n=3,
            )
            _pos_drv = _exp_data.get("positive_drivers", [])
            _neg_drv = _exp_data.get("negative_drivers", [])
            _wif_list = _exp_data.get("what_if_scenarios", [])

            _col_pos, _col_neg = st.columns(2)
            with _col_pos:
                st.markdown("**推高首選適配度的正向助力（wᵢ·xᵢ > 0）**")
                if _pos_drv:
                    _max_pos = max(abs(d["contribution"]) for d in _pos_drv) or 1.0
                    for _d in _pos_drv:
                        _pct_w = min(100.0, abs(_d["contribution"]) / _max_pos * 100.0)
                        _lbl = html.escape(re.sub(r"^(?:cert_|std_)", "", _d["display_name"]))
                        st.markdown(
                            f"""
                            <div style="margin-bottom:0.42rem;">
                                <div style="display:flex;justify-content:space-between;font-size:0.84rem;color:#E2E8F0;">
                                    <span>{_lbl}</span>
                                    <span style="color:#34D399;font-weight:700;">+{_d['contribution']:.3f}</span>
                                </div>
                                <div style="height:6px;background:rgba(148,163,184,0.18);border-radius:999px;overflow:hidden;margin-top:2px;">
                                    <div style="width:{_pct_w:.1f}%;height:100%;background:#10B981;border-radius:999px;"></div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    st.caption("目前勾選條件中尚無顯著正向推力特徵。")

            with _col_neg:
                st.markdown("**跨領域拉扯／反證特徵（wᵢ·xᵢ < 0）**")
                if _neg_drv:
                    _max_neg = max(abs(d["contribution"]) for d in _neg_drv) or 1.0
                    for _d in _neg_drv:
                        _pct_w = min(100.0, abs(_d["contribution"]) / _max_neg * 100.0)
                        _lbl = html.escape(re.sub(r"^(?:cert_|std_)", "", _d["display_name"]))
                        st.markdown(
                            f"""
                            <div style="margin-bottom:0.42rem;">
                                <div style="display:flex;justify-content:space-between;font-size:0.84rem;color:#E2E8F0;">
                                    <span>{_lbl}</span>
                                    <span style="color:#FB7185;font-weight:700;">{_d['contribution']:.3f}</span>
                                </div>
                                <div style="height:6px;background:rgba(148,163,184,0.18);border-radius:999px;overflow:hidden;margin-top:2px;">
                                    <div style="width:{_pct_w:.1f}%;height:100%;background:#F43F5E;border-radius:999px;"></div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    st.caption("目前勾選條件無顯著負向拉扯特徵，訊號相當純粹。")

            st.markdown("**Top-3 缺口 What-if 模擬（若補齊下列未勾選高權重項目）**")
            if _wif_list:
                _wif_cols = st.columns(len(_wif_list))
                for _idx_w, _w in enumerate(_wif_list):
                    with _wif_cols[_idx_w]:
                        _tag = "認證" if _w["kind"] == "cert" else "技能"
                        _d_pct = _w["delta_pct"]
                        _sign = "+" if _d_pct >= 0 else ""
                        _d_col = "#34D399" if _d_pct >= 0.05 else "#94A3B8"
                        st.markdown(
                            f"""
                            <div style="padding:0.65rem 0.8rem;border-radius:8px;background:rgba(15,23,42,0.55);border:1px solid rgba(148,163,184,0.22);">
                                <div style="font-size:0.74rem;color:#94A3B8;">[{_tag}] 補齊 {_w['display_name']}</div>
                                <div style="font-size:1.05rem;font-weight:800;color:#F8FAFC;margin-top:0.15rem;">
                                    {_w['new_prob_pct']:.1f}%
                                    <span style="font-size:0.85rem;color:{_d_col};margin-left:0.35rem;">({_sign}{_d_pct:.2f} pp)</span>
                                </div>
                                <div style="font-size:0.74rem;color:#CBD5E1;margin-top:0.15rem;">原適配度：{_w['base_prob_pct']:.1f}%</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
            else:
                st.caption("目前輸入已涵蓋主要高權重候選項目。")


        st.markdown('<div class="section-title">3. 適配度解析、補強與行動建議</div>', unsafe_allow_html=True)

        if "advice_cache" not in st.session_state:
            st.session_state["advice_cache"] = {}

        key_fingerprint = hashlib.sha256(resolved_api_key.encode("utf-8")).hexdigest()[:12] if resolved_api_key else ""
        cache_key = (
            tuple(used_certs),
            tuple(used_skills),
            gemini_model,
            force_offline_mode,
            resolved_key_source,
            key_fingerprint,
        )
        cache_hit = cache_key in st.session_state["advice_cache"]

        if cache_hit:
            advice_res = st.session_state["advice_cache"][cache_key]
        else:
            spinner_msg = (
                "正在套用離線結構化模板..."
                if force_offline_mode
                else "正在產出職涯建議（雲端上限 45 秒，遇錯自動切換備援模型）..."
            )
            with st.spinner(spinner_msg):
                advice_res = generate_career_advice(
                    selected_certs_stds=used_certs,
                    selected_skills=used_skills,
                    rankings=rankings,
                    top_features_by_family={
                        k: [
                            it for it in v
                            if str(it.get('name', it.get('feature', ''))).replace('skill:', '').strip().lower() not in _get_noisy_skill_set()
                        ]
                        for k, v in top_features_by_family.items()
                    },
                    salary_summary=_get_family_salary_summary(df_salary, best_fam),
                    ui_api_key=ui_api_key,
                    model_name=gemini_model,
                    force_offline=force_offline_mode,
                    total_timeout_sec=45.0,
                    per_call_timeout_sec=20.0,
                )
            raw_lbl_check = str(advice_res.get("mode_label", ""))
            is_cloud_success = "gemini" in raw_lbl_check.lower() or "雲端" in raw_lbl_check
            if is_cloud_success or force_offline_mode:
                cache_dict = st.session_state["advice_cache"]
                if cache_key not in cache_dict and len(cache_dict) >= 30:
                    oldest_key = next(iter(cache_dict))
                    del cache_dict[oldest_key]
                cache_dict[cache_key] = advice_res

        raw_mode_label = str(advice_res.get("mode_label", ""))
        is_cloud = "gemini" in raw_mode_label.lower() or "雲端" in raw_mode_label
        cache_badge = " ｜ 已命中同條件快取" if cache_hit else ""
        model_used_txt = str(advice_res.get("model_used", "")).strip()
        mode_detail = f"（{model_used_txt}）" if is_cloud and model_used_txt else ""
        st.caption(f"建議生成模式：{_clean_mode_label(raw_mode_label)}{mode_detail}{cache_badge}")

        if not is_cloud and not force_offline_mode:
            fb_reason = str(advice_res.get("fallback_reason", "")).strip()
            fb_details = str(advice_res.get("fallback_details", "")).strip()
            if fb_reason:
                st.caption(f"離線退避說明：{fb_reason}")
            if fb_details:
                with st.expander("檢視完整錯誤紀錄", expanded=False):
                    st.markdown(fb_details)

        formatted_advice_md = _format_advice_content(advice_res.get("content", ""), is_cloud)
        with st.container(border=True):
            st.markdown('<div class="advice-card-body">', unsafe_allow_html=True)
            st.markdown(formatted_advice_md)
            st.markdown("</div>", unsafe_allow_html=True)

        _sal_sum_for_export = _get_family_salary_summary(df_salary, best_fam)
        _mode_lbl_for_export = f"{_clean_mode_label(raw_mode_label)}{mode_detail}"
        _safe_fam_slug = re.sub(r"[^0-9A-Za-z]+", "_", str(best_fam)).strip("_").lower() or "report"
        _avatar_meta = FAMILY_PERSONA_META.get(str(best_fam), {"file": "avatar_4_cloud.png"})
        _avatar_img_path = _resolve_avatar_path(_avatar_meta["file"])

        _pdf_bytes = build_diagnosis_pdf(
            best_fam=best_fam,
            best_prob=best_prob,
            rankings=rankings,
            used_certs=used_certs,
            used_skills=used_skills,
            top_features_by_family=top_features_by_family,
            salary_summary=_sal_sum_for_export,
            advice_content=formatted_advice_md,
            mode_label=_mode_lbl_for_export,
            avatar_path=_avatar_img_path,
        )
        if _pdf_bytes:
            st.download_button(
                label="📄 匯出完整職涯診斷報告（PDF）",
                data=_pdf_bytes,
                file_name=f"it_job_fit_report_{_safe_fam_slug}.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
            )
        else:
            _report_md = _build_diagnosis_markdown(
                best_fam=best_fam,
                best_prob=best_prob,
                rankings=rankings,
                used_certs=used_certs,
                used_skills=used_skills,
                top_features_by_family=top_features_by_family,
                salary_summary=_sal_sum_for_export,
                advice_content=formatted_advice_md,
                mode_label=_mode_lbl_for_export,
            )
            st.download_button(
                label="📝 匯出完整診斷報告（Markdown .md）",
                data=_report_md.encode("utf-8"),
                file_name=f"it_job_fit_report_{_safe_fam_slug}.md",
                mime="text/markdown",
                width="stretch",
            )

    st.write("")
    _render_glossary_expander(
        [
            ("專業證照（cert_*）", "具備第三方機構發證與考核標準的客觀資格認證（如 PMP、CISSP、AWS 認證）。"),
            ("管理標準與框架（std_*）", "組織治理、資訊安全與服務管理之規範架構（如 ISO_27001、ITIL、COBIT）。"),
            ("預測適配機率（Calibrated Probability）", "由 LinearSVC + Calibrated 模型輸出之 6 類職務家族正規化機率分布，總和為 100%，反映目前條件組合與各類職缺特徵的吻合度。"),
            ("離線結構化模板退避（Offline Fallback）", "當未設定 Gemini API Key、網路離線或雲端模型逾時／異常時，系統自動切換為依據模型特徵權重組裝之本地端建議模板。"),
        ],
        key_suffix="tab2_glossary",
        unique_id=20,
    )


with tab3:
    st.markdown(
        """
        <div class="boundary-banner">
            <strong>雙維度特徵解析框架說明（建模母體：72,700 筆）：</strong><br>
- <strong>左欄｜基本進場門檻（真實職缺普及率 Prevalence）：</strong>統計該職務家族職缺中實際最常要求的共通基本功（例如 Data/AI 的 <code>python</code> 與 <code>sql</code>），回答「進場前大家都在要求什麼？」。<br>
- <strong>右欄｜差異化招牌亮點（LinearSVC 正向區辨權重）：</strong>來自單一 G3-A 聯合線性分類器（<code>LinearSVC, C=0.3</code>，1,595 維），反映最能將該家族與其他 5 大家族區隔開來的高辨識度專精特徵。<br>
- <strong>跨視角互補判讀：</strong>跨家族共通高頻技能（如 <code>communication</code>、<code>python</code>）因同時出現於多個職類，線性區辨權重反而較低；實務求職應「先補齊左欄門檻，再以右欄建立差異化亮點」。
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">職務特徵雙維度對照與線性模型決策解析（建模母體：72,700 筆）</div>', unsafe_allow_html=True)
    st.caption("說明：左欄普及率為真實職缺出現比例（%）；右欄權重為線性模型係數，數值越高代表分類辨識度越強（總和不等於 100）。")

    if not df_weights.empty:
        if "tab3_fam" not in st.session_state or st.session_state["tab3_fam"] not in fam_choices:
            st.session_state["tab3_fam"] = fam_choices[0]

        sel_col, stat_col = st.columns([2.2, 1.3], vertical_alignment="bottom")
        with sel_col:
            chosen_fam = st.selectbox(
                "選擇職務家族檢視雙維度特徵(job_family)",
                options=fam_choices,
                key="tab3_fam",
            )

        fam_prev = (
            df_prevalence[df_prevalence["job_family"] == chosen_fam].copy()
            if not df_prevalence.empty
            else pd.DataFrame()
        )
        with stat_col:
            if not fam_prev.empty and "family_total_jobs" in fam_prev.columns:
                fam_total_n = int(fam_prev["family_total_jobs"].iloc[0])
                st.metric("該職務家族建模職缺數", f"{fam_total_n:,} 筆")

        # --- 一、證照／管理框架：雙維度並排對照 ---
        st.markdown(
            '<div class="block-title" style="margin-top:0.6rem;">一、 「證照／管理框架」雙維度對照：基本進場門檻 vs. 差異化招牌亮點</div>',
            unsafe_allow_html=True,
        )
        prev_certs = fam_prev[fam_prev["feature_type"] == "cert_std"].copy() if not fam_prev.empty else pd.DataFrame()
        sub_cert_w = (
            df_cert_weights[df_cert_weights["job_family"] == chosen_fam].copy()
            if not df_cert_weights.empty
            else pd.DataFrame()
        )
        _render_dual_dimension_section(prev_certs, sub_cert_w, is_cert=True)

        st.divider()

        # --- 二、實務技能：雙維度並排對照 ---
        st.markdown(
            '<div class="block-title">二、 「實務技能」雙維度對照：基本進場門檻 vs. 差異化招牌亮點</div>',
            unsafe_allow_html=True,
        )
        prev_skills = fam_prev[fam_prev["feature_type"] == "skill"].copy() if not fam_prev.empty else pd.DataFrame()
        sub_w = df_weights[df_weights["job_family"] == chosen_fam].copy()
        st.caption("註：差異化招牌亮點與決策方程式已同步套用與推論端一致之跨領域非資訊雜訊過濾規則（排除零售／機台／土木等非 IT 詞彙），並依原權重由高至低重新排序。")
        _render_dual_dimension_section(prev_skills, sub_w, is_cert=False)

        st.divider()

        # --- 三、線性模型決策方程式結構拆解 ---
        st.markdown('<div class="block-title">三、 線性模型決策方程式結構拆解（代表性正向高權重特徵展開）</div>', unsafe_allow_html=True)
        _render_whiteboard_equation_card(sub_w, chosen_fam)

    st.write("")
    with st.expander("學理對照：如何將畫面權重對回監督式學習線性方程式？", expanded=False):
        st.markdown(
            "本頁籤呈現的線性模型決策依據，直接對應監督式學習的核心線性方程式：\n\n"
            "$$f(x) = w_1 x_1 + w_2 x_2 + \\dots + w_{1595} x_{1595} + b$$\n\n"
            "- **$x_i$（輸入特徵）：** 職缺或求職者的 44 項證照狀態與 1,551 項 TF-IDF 技能權重。\n"
            "- **$w_i$（特徵權重）：** 上方圖表中每一項證照或技能對應的數值——正向權重代表推升該職務家族適配度，負向權重代表抑制該類別傾向。\n"
            "- **$b$（截距／偏置項）：** 各職務家族超平面的基準門檻，最後再經機率校準輸出 6 大家族的適配機率。"
        )
    st.write("")
    _render_glossary_expander(
        [
            ("真實職缺普及率（Prevalence / 基本進場門檻）", "在該職務家族全體建模職缺中，明確要求該技能或證照的職缺佔比（%）；數值越高代表越屬於跨職缺共通的必備基本功。"),
            ("正向特徵權重（Weight / 差異化招牌亮點）", "線性分類模型中對應各特徵的係數值；正值越大代表該特徵越能將職缺與其他 5 個職務家族區分開來，係數並非百分比，總和不等於 100。"),
            ("為何高普及率技能的區辨權重反而可能偏低？", "像 communication、python 等共通能力同時在多個 IT 家族高頻出現，LinearSVC 判斷它們不足以單獨區分所屬家族，因此會將最高正權重賦予更具專屬性的技能；透過左右雙欄對照即可補齊單一線性權重模型的盲點。"),
            ("線性決策方程式（Y = f(x) = Σ WᵢXᵢ ± b）", "將求職者具備的各項證照／技能（Xᵢ）乘上對應權重（Wᵢ）並加上截距項（b），彙總為該職務家族的決策分數，再經機率校準轉為適配機率。"),
        ],
        key_suffix="tab3_glossary",
        unique_id=21,
    )
with tab4:
    st.markdown(
        """
        <div class="boundary-banner">
            <strong>樣本母體與分析邊界說明：</strong><br>
- <strong>美國有效年薪子集洞察：</strong>資料來源為美國有效年薪子集（<strong>7,635 筆</strong>，<code>salary_usd_est</code>），獨立於 72,700 筆分類建模母體之外呈現，僅供美國市場薪資結構背景對照，不等同全體建模母體或台灣市場薪資。
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- 一、細部年薪分層查詢與 TOP 10 排行榜 ---
    st.markdown('<div class="section-title">一、 細部年薪分層查詢與 TOP 10 排行榜（子集樣本：7,635 筆，USD）</div>', unsafe_allow_html=True)
    st.caption("支援六大群組分層、單一證照／框架與單一技能查詢；單一項目以樣本數 n >= 10 作為參考基準，最低／最高年薪易受極端值影響。")

    df_6g_sal, cert_sal_map, skill_sal_map = build_comprehensive_salary_insights(
        ENRICHED_FILE,
        SPLIT_MAP_FILE,
        tuple(all_certs_stds_sorted),
        tuple(skills_options),
    )

    sal_view_mode = st.radio(
        "選擇查詢維度",
        options=[
            "1. 六大群組分層（依職務家族，共 6 種視角）",
            "2. 單一證照／框架查詢（依證照與框架，共 44 種項目）",
            "3. 單一技能查詢（依乾淨技能池，共 1,551 種技能）",
        ],
        horizontal=True,
        key="tab2_sal_view_mode",
    )

    if sal_view_mode.startswith("1."):
        group_options = [
            "整體美國有效年薪子集",
            "含證照/框架",
            "不含證照/框架",
            "含技能",
            "不含技能",
            "不含證照/框架、技能",
        ]
        chosen_group = st.selectbox(
            "選擇分層視角(group)",
            options=group_options,
            index=0,
            key="tab2_6group_select",
        )
        if not df_6g_sal.empty:
            sub_g = df_6g_sal[df_6g_sal["分層群組(group)"] == chosen_group].copy()
            _render_6group_salary_table(sub_g)
            if int(sub_g["樣本數(count)"].sum()) == 0:
                st.caption("註：美國有效年薪子集（7,635 筆）中 100% 職缺皆帶有技能標籤，故此分層樣本數為 0。")
        elif not df_salary.empty:
            sub_s = df_salary.rename(
                columns={
                    "job_family": "職務家族(job_family)",
                    "group": "分層群組(group)",
                    "count": "樣本數(count)",
                    "p25_usd": "第一分位數年薪(Q1_usd)",
                    "median_usd": "中位數年薪(median_usd)",
                    "p75_usd": "第三分位數年薪(Q3_usd)",
                }
            )
            sub_s["最低年薪(min_usd)"] = None
            sub_s["最高年薪(max_usd)"] = None
            _render_6group_salary_table(sub_s)
        else:
            st.warning("尚未找到年薪統計資料。")

    elif sal_view_mode.startswith("2."):
        if cert_sal_map:
            chosen_cert_sal = st.selectbox(
                "輸入關鍵字或點選單一證照／框架（44 項可用，依字母排序）",
                options=all_certs_stds_sorted,
                format_func=_strip_cert_std_prefix,
                key="tab2_single_cert_select",
            )
            c_info = cert_sal_map.get(chosen_cert_sal, {})
            _render_single_item_salary_split(c_info)
            st.caption("註：統計範圍限於美國有效年薪子集（7,635 筆）；最低／最高年薪易受單筆極端值拉扯，建議搭配 Q1～Q3 中段區間解讀。")
            st.divider()
            _render_top10_ranking_section(
                sal_map=cert_sal_map,
                domain_label="證照／框架",
                key_prefix="tab2_cert",
                label_formatter=_strip_cert_std_prefix,
            )
        else:
            st.warning("尚未找到 step8_us_salary_subset.csv.gz，暫無法查詢單一證照／框架年薪子集統計。")

    else:
        if skill_sal_map:
            chosen_sk_sal = st.selectbox(
                "輸入關鍵字或點選單一技能（1,551 項可用，依英文字母排序）",
                options=skills_options,
                key="tab2_single_skill_select",
            )
            s_info = skill_sal_map.get(chosen_sk_sal, {})
            _render_single_item_salary_split(s_info)
            st.caption("註：統計範圍限於美國有效年薪子集（7,635 筆）；最低／最高年薪易受單筆極端值拉扯，建議搭配 Q1～Q3 中段區間解讀。")
            st.divider()
            _render_top10_ranking_section(
                sal_map=skill_sal_map,
                domain_label="技能",
                key_prefix="tab2_skill",
                label_formatter=str,
            )
        else:
            st.warning("尚未找到 step8_us_salary_subset.csv.gz，暫無法查詢單一技能年薪子集統計。")

    st.divider()

    # --- 二、Plotly 互動式年薪分佈盒鬚圖（僅呈現整體分佈） ---
    st.markdown('<div class="section-title">二、 6 大職務家族美國年薪分佈對比</div>', unsafe_allow_html=True)
    df_box = load_us_salary_raw_for_boxplot(ENRICHED_FILE, SPLIT_MAP_FILE)
    if not df_box.empty:
        fam_order = sorted(df_box["job_family"].unique().tolist())
        fig_box = px.box(
            df_box,
            x="job_family",
            y="salary_usd_est",
            color="job_family",
            category_orders={"job_family": fam_order},
            color_discrete_sequence=PLOTLY_DARK_PALETTE,
            points="outliers",
            labels={"job_family": "職務家族", "salary_usd_est": "年薪 (USD)"},
        )
        fig_box.update_traces(
            hovertemplate=None,
            hoverinfo="y",
            line=dict(width=1.8),
            marker=dict(size=4.5, opacity=0.58),
        )
        _style_plotly_dark(
            fig_box,
            height=440,
            margin=dict(l=20, r=20, t=20, b=24),
            showlegend=False,
            yaxis=dict(tickprefix="$", tickformat=",.0f", title="年薪 (USD)"),
            xaxis=dict(title="", showgrid=False),
        )
        st.plotly_chart(fig_box, width="stretch", config=PLOTLY_CHART_CONFIG)
    else:
        st.info("尚未載入美國有效年薪原始子集，暫無法繪製盒鬚圖。")

    st.divider()

    # --- 三、 Ridge 迴歸：證照與技能「控制後正向年薪溢價」分析（最多前 10 名）
    st.markdown('<div class="section-title">三、 Ridge 迴歸：證照與技能「控制後正向年薪溢價」分析（最多前 10 名）</div>', unsafe_allow_html=True)
    st.warning(
        "⚠️ **統計判讀免責聲明（相關非因果）**：本區 RidgeCV 模型（$R^2 \\approx 0.50$，**5-Fold CV MAE 約 $24,000 USD**）所估計之「年薪溢價」僅反映美國 2024 年招募市場之**統計相關性，並非因果關係**。"
        "實務上同職務家族內出現「有證照者中位數反而較低」等現象，常受**職級（Seniority）與地區結構混淆**影響，請搭配 MAE 誤差範圍謹慎解讀，切勿直接外推至台灣薪資市場。"
    )
    df_ridge, ridge_metrics = load_ridge_salary_artifacts()
    if not df_ridge.empty and ridge_metrics:
        rm1, rm2, rm3, rm4 = st.columns(4)
        rm1.metric("5-Fold CV R²", f"{ridge_metrics.get('cv_r2', 0):.4f}")
        rm2.metric("5-Fold CV MAE", f"${ridge_metrics.get('cv_mae_usd', 0):,.0f}")
        rm3.metric("最佳正則化 α", f"{ridge_metrics.get('best_alpha', 0):.0f}")
        rm4.metric("基準截距年薪", f"${ridge_metrics.get('intercept_usd', 0):,.0f}")

        st.caption(
            f"說明：於美國有效年薪子集（n = {ridge_metrics.get('n_samples', 0):,}）上控制 6 大職務家族後，以 RidgeCV 估計 "
            f"{ridge_metrics.get('n_certs_used', 0)} 項證照／框架與 {ridge_metrics.get('n_skills_used', 0)} 項實務技能對年薪的邊際影響；下方聚焦呈現具備正向邊際溢價之特徵（最多顯示前 10 名；證照／管理框架共 8 項呈正向溢價）。"
        )

        ridge_filter = st.radio(
            "選擇檢視特徵類別",
            options=["證照／管理框架", "實務技能"],
            horizontal=True,
            key="tab4_ridge_filter",
        )
        target_type = "證照/管理框架" if ridge_filter == "證照／管理框架" else "實務技能"
        df_r_sub = (
            df_ridge[(df_ridge["feature_type"] == target_type) & (df_ridge["coef_usd"] > 0)]
            .head(10)
            .sort_values("coef_usd", ascending=True)
        )

        if not df_r_sub.empty:
            hover_txt = [
                f"{r['feature_label']} ({r['feature_type']})<br>控制後正向年薪溢價：+${r['coef_usd']:,.0f}<br>有效樣本數：n = {int(r['sample_count'])}"
                for _, r in df_r_sub.iterrows()
            ]
            fig_ridge = go.Figure(
                go.Bar(
                    x=df_r_sub["coef_usd"],
                    y=df_r_sub["feature_label"],
                    orientation="h",
                    marker=dict(
                        color=df_r_sub["coef_usd"],
                        colorscale=[
                            [0.0, "#047857"],
                            [0.55, "#10B981"],
                            [1.0, "#34D399"],
                        ],
                        line=dict(color="rgba(110, 231, 183, 0.35)", width=1),
                    ),
                    text=[f"+${v:,.0f}" for v in df_r_sub["coef_usd"]],
                    textposition="outside", cliponaxis=False,
                    textfont=dict(color="#A7F3D0", size=12, family=PLOTLY_DARK_FONT),
                    hovertext=hover_txt,
                    hoverinfo="text",
                )
            )
            _style_plotly_dark(
                fig_ridge,
                height=max(350, len(df_r_sub) * 36 + 80),
                margin=dict(l=20, r=86, t=18, b=24),
                xaxis=dict(
                    title="控制職務家族後之估計正向年薪溢價 (USD)",
                    tickprefix="$",
                    tickformat="+,.0f",
                    rangemode="tozero",
                ),
                yaxis=dict(title="", showgrid=False),
            )
            fig_ridge.update_xaxes(range=[0, max(max(tr.x) for tr in fig_ridge.data if getattr(tr, 'x', None) is not None) * 1.24], automargin=True)
            fig_ridge.update_layout(margin=dict(r=70))
            st.plotly_chart(fig_ridge, width="stretch", config=PLOTLY_CHART_CONFIG)
            with st.expander("學理對照：年薪預測路線、正則化 vs. 正規化，以及底層求解法", expanded=False):
                st.markdown(
                    "- **為何走「迴歸預測」路線：** 美國有效年薪（$n = 7,635$）屬於標準**連續數值（Continuous Data）**，因此由監督式學習的「數量分析 → 連續 Data → 預測」路線切入。\n"
                    "- **畫面指標對應公式 $Y = w_1 x_1 + \\dots + w_n x_n + b$：** 上方的「基準截距年薪」即為公式中的截距 **$b$**；各張正向溢價長條即控制 6 大職務家族後的邊際權重 **$w_i$**（每具備該項證照或技能平均帶來的美元增幅）。\n"
                    "- **「正則化（Regularization）」≠「正規化（Normalization）」：**\n"
                    "  - **正規化（特徵縮放）：** 用於前處理（如 TF-IDF 的 L2 縮放），統一特徵向量尺度。\n"
                    "  - **正則化（模型懲罰）：** Ridge 迴歸在損失函數加入 **L2 正則化項** $\\alpha \\sum w_i^2$，透過上方顯示的最佳懲罰係數 $\\alpha$ 抑制上千項技能共線造成的係數震盪。\n"
                    "- **與「正規方程式／梯度下降」的關係：** 這兩者屬於求解線性迴歸權重 $w$ 的底層數學方法；本系統採用的 `RidgeCV` 會依輸入矩陣型態自動選擇最佳求解器（高維稀疏矩陣採共軛梯度等迭代法，稠密矩陣採矩陣分解閉式解）。"
                )
        else:
            st.info("此類別目前無正向溢價特徵。")
    else:
        st.info("尚未找到 Ridge 迴歸薪資溢價工件，請先執行 `python run_step8_ridge_salary.py`。")

    st.write("")
    _render_glossary_expander(
        [
            ("美國有效年薪子集（n = 7,635）", "自 72,700 筆建模母體中篩選出具備明確美元年薪標示且排除極端異常值的美國職缺子集，專供薪資結構與技能溢價分析使用。"),
            ("Ridge 迴歸（L2 正則化線性迴歸）", "透過在損失函數加入權重平方和懲罰項，抑制多項技能高度共線造成係數震盪的線性迴歸模型；本頁籤在控制 6 大職務家族後，用以估計各項證照與技能對美國年薪的邊際增減（USD）。"),
            ("四分位數年薪（Q1 / Median / Q3）", "將有效年薪由低至高排序後切分為四等份：Q1 為第 25 百分位、Median 為第 50 百分位（中位數）、Q3 為第 75 百分位；相較平均數更能抵抗極端高薪或低薪干擾。"),
            ("樣本基準門檻（n ≥ 10）", "單一證照或技能在年薪子集中的統計樣本數若少於 10 筆，易受個別極端職缺拉扯，故排行榜預設以 n ≥ 10 作為穩健參考門檻。"),
        ],
        key_suffix="tab4_glossary",
        unique_id=22,
    )

    st.divider()
    st.caption(
        "📌 **資料來源與參考依據：** 原始招募資料取自 Kaggle 公開資料集 *LinkedIn Job Postings (2023–2024)*（134.8 萬筆歷史快照收斂至 72,700 筆 IT 建模母體）；"
        "6 大職務家族分類參照美國標準職業分類（SOC）、美國勞工統計局（BLS）與 O*NET 職能體系；"
        "系統依循 KDD × MLOps 架構，基於 Scikit-Learn、Streamlit 與 Google Gemini API 建置。"
        "（註：本系統僅供學術專題展示，薪資統計限於美國有效年薪子集 n = 7,635，預測與 AI 建議僅供職涯規劃參考。）"
    )