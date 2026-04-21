import gzip
import json
import os
import pickle
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(page_title="RTL Bug Detector", page_icon="🔬", layout="wide")

st.markdown(
    """
<style>
:root {
    --bg: #0a0e13;
    --panel: #111821;
    --panel-2: #151f2b;
    --border: #263343;
    --text: #edf3fa;
    --muted: #a7b3c2;
    --blue: #59c3ff;
    --button: #2f6fa8;
    --button-hover: #3d84c3;
    --green: #4fd18b;
    --amber: #f4bd50;
    --red: #ff5f5f;
}

.stApp {
    background: var(--bg);
    color: var(--text);
}

[data-testid="stAppViewContainer"] {
    background:
        linear-gradient(180deg, rgba(18, 26, 36, 0.92) 0%, rgba(10, 14, 19, 1) 320px),
        var(--bg);
}

[data-testid="stHeader"] {
    background: rgba(10, 14, 19, 0.82);
    border-bottom: 1px solid rgba(38, 51, 67, 0.75);
}

[data-testid="stSidebar"] {
    background: #0f151d;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] .stCaption {
    color: var(--muted);
}

.block-container {
    max-width: 1220px;
    padding-top: 2.4rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: var(--text);
    letter-spacing: 0;
}

h1 {
    font-size: 2.45rem;
    font-weight: 760;
}

h3 {
    margin-top: 1.4rem;
    color: #f7fbff;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
.stCaption,
label {
    color: var(--muted);
}

hr {
    border-color: var(--border);
}

.card {
    background: var(--panel);
    border-radius: 8px;
    padding: 1.1rem 1.3rem;
    border: 1px solid var(--border);
    border-left: 5px solid var(--blue);
    margin-bottom: 1rem;
}

.card-high {
    border-left-color: var(--red);
    background: rgba(255, 95, 95, 0.10);
}

.card-low {
    border-left-color: var(--green);
    background: rgba(79, 209, 139, 0.10);
}

.muted {
    color: var(--muted);
    font-size: 0.92rem;
}

[data-testid="stMetric"],
[data-testid="stExpander"],
[data-testid="stDataFrame"],
[data-testid="stFileUploader"] section,
.stTextArea textarea,
.stTextInput input {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
}

[data-testid="stMetric"] {
    padding: 0.95rem 1rem;
}

[data-testid="stMetricLabel"] {
    color: var(--muted);
}

[data-testid="stMetricValue"] {
    color: var(--text);
}

.stTextArea textarea,
.stTextInput input {
    color: var(--text);
    caret-color: var(--blue);
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border-color: var(--blue);
    box-shadow: 0 0 0 1px rgba(89, 195, 255, 0.35);
}

.stRadio [role="radiogroup"] {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.35rem;
}

.stButton button,
.stFormSubmitButton button,
[data-testid="stDownloadButton"] button {
    background: linear-gradient(180deg, var(--button) 0%, #275f92 100%);
    color: #f3f8ff;
    border: 1px solid rgba(146, 194, 238, 0.28);
    border-radius: 8px;
    font-weight: 650;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.28);
    transition: background 0.18s ease, border-color 0.18s ease, transform 0.12s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover,
[data-testid="stDownloadButton"] button:hover {
    background: linear-gradient(180deg, var(--button-hover) 0%, #3275af 100%);
    color: #f8fbff;
    border-color: rgba(179, 214, 245, 0.4);
    transform: translateY(-1px);
}

.stButton button:focus-visible,
.stFormSubmitButton button:focus-visible,
[data-testid="stDownloadButton"] button:focus-visible {
    outline: none;
    box-shadow: 0 0 0 2px rgba(89, 195, 255, 0.22), 0 1px 2px rgba(0, 0, 0, 0.28);
}

.stButton button:disabled,
.stFormSubmitButton button:disabled {
    background: #263343;
    color: #6f7b89;
}

[data-testid="stDownloadButton"] button {
    background: #182331;
    color: var(--text);
    border: 1px solid var(--border);
}

[data-testid="stDownloadButton"] button:hover {
    background: #203044;
    color: var(--text);
    border-color: var(--button);
}

.stAlert {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
}

.js-plotly-plot {
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
}

code, pre {
    background: #0d131a !important;
    color: #e8eef5 !important;
}
</style>
""",
    unsafe_allow_html=True,
)

MODEL_DIR = os.environ.get("MODEL_DIR", "ml_pipeline_outputs")
ARTIFACT_PATH = os.path.join(MODEL_DIR, "task0_code_only_bug_presence_artifact.pkl")
DATASET_FILES = ["version1.json.gz", "version2.json.gz"]

BUG_CATEGORIES = [
    "missing_default",
    "missing_else",
    "reset_issue",
    "width_mismatch",
    "wrong_assignment",
    "wrong_condition",
    "other",
]

CHART_BG = "#111821"
CHART_PANEL = "#0e141b"
CHART_GRID = "rgba(220, 231, 244, 0.14)"
CHART_TEXT = "#edf3fa"
CHART_MUTED = "#a7b3c2"
ACCENT_BLUE = "#59c3ff"
ACCENT_GREEN = "#4fd18b"
ACCENT_AMBER = "#f4bd50"
ACCENT_RED = "#ff5f5f"


def strip_verilog_comments(code):
    code = "" if code is None else str(code)
    code = re.sub(r"/\*.*?\*/", " ", code, flags=re.DOTALL)
    code = re.sub(r"//.*", " ", code)
    return code


def normalize_verilog_code(code):
    code = strip_verilog_comments(code)
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    code = re.sub(r"\s+", " ", code).strip().lower()
    return code


def count_case_without_default(code):
    code_nc = strip_verilog_comments(code)
    blocks = re.findall(
        r"\bcase(?:x|z)?\s*\([^)]*\)(.*?)(?=\bendcase\b)",
        code_nc,
        flags=re.DOTALL,
    )
    return sum(1 for block in blocks if not re.search(r"\bdefault\b", block))


def extract_code_metrics(code):
    code = "" if code is None else str(code)
    code_nc = strip_verilog_comments(code)
    lines = code.split("\n")
    non_empty = [line for line in lines if line.strip()]
    sloc = sum(1 for line in lines if line.strip() and not line.strip().startswith("//"))

    num_case = len(re.findall(r"\bcase(?:x|z)?\b", code_nc))
    num_if = len(re.findall(r"\bif\s*\(", code_nc))
    num_else = len(re.findall(r"\belse\b", code_nc))
    num_modules = len(re.findall(r"\bmodule\b", code_nc))
    num_always = len(re.findall(r"\balways(?:_ff|_comb|_latch)?\b", code_nc))
    num_regs = len(re.findall(r"\breg\b|\blogic\b", code_nc))
    num_wires = len(re.findall(r"\bwire\b", code_nc))
    blocking_assign = len(re.findall(r"(?<![<>=!])=(?!=)", code_nc))
    nonblocking_assign = len(re.findall(r"<=", code_nc))
    continuous_assign = len(re.findall(r"\bassign\b", code_nc))
    case_without_default = count_case_without_default(code_nc)
    identifier_tokens = set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", code_nc))
    keywords = {
        "module",
        "endmodule",
        "input",
        "output",
        "inout",
        "wire",
        "reg",
        "logic",
        "always",
        "always_ff",
        "always_comb",
        "always_latch",
        "begin",
        "end",
        "if",
        "else",
        "case",
        "casex",
        "casez",
        "endcase",
        "default",
        "assign",
        "parameter",
        "localparam",
        "posedge",
        "negedge",
        "or",
        "and",
        "not",
        "xor",
        "integer",
        "genvar",
        "generate",
        "endgenerate",
        "for",
        "while",
        "function",
        "endfunction",
        "task",
        "endtask",
        "initial",
        "forever",
    }

    metrics = {
        "loc": len(lines),
        "sloc": sloc,
        "blank_lines": len(lines) - len(non_empty),
        "num_modules": num_modules,
        "num_always": num_always,
        "num_always_ff": len(re.findall(r"\balways_ff\b", code_nc)),
        "num_always_comb": len(re.findall(r"\balways_comb\b", code_nc)),
        "num_assign": continuous_assign,
        "num_blocking_assign": blocking_assign,
        "num_nonblocking_assign": nonblocking_assign,
        "num_regs_logic": num_regs,
        "num_wires": num_wires,
        "num_inputs": len(re.findall(r"\binput\b", code_nc)),
        "num_outputs": len(re.findall(r"\boutput\b", code_nc)),
        "num_params": len(re.findall(r"\bparameter\b|\blocalparam\b", code_nc)),
        "num_case": num_case,
        "num_default": len(re.findall(r"\bdefault\b", code_nc)),
        "case_without_default_count": case_without_default,
        "num_if": num_if,
        "num_else": num_else,
        "num_for_loops": len(re.findall(r"\bfor\s*\(", code_nc)),
        "num_begin": len(re.findall(r"\bbegin\b", code_nc)),
        "num_end": len(re.findall(r"\bend\b", code_nc)),
        "num_instantiations": len(re.findall(r"\b\w+\s+#?\s*\(\s*\.", code_nc)),
        "comment_lines": sum(1 for line in lines if "//" in line or "/*" in line),
        "avg_line_len": float(np.mean([len(line) for line in non_empty])) if non_empty else 0.0,
        "max_line_len": max((len(line) for line in lines), default=0),
        "num_defines": len(re.findall(r"`\w+", code_nc)),
        "num_at_star": len(re.findall(r"@\s*\(\s*\*\s*\)", code_nc)),
        "num_posedge": len(re.findall(r"\bposedge\b", code_nc)),
        "num_negedge": len(re.findall(r"\bnegedge\b", code_nc)),
        "reset_token_count": len(
            re.findall(r"\b(?:rst|reset|reset_n|rst_n|aresetn)\b", code_nc, flags=re.IGNORECASE)
        ),
        "clock_token_count": len(
            re.findall(r"\b(?:clk|clock|posedge|negedge)\b", code_nc, flags=re.IGNORECASE)
        ),
        "width_decl_count": len(re.findall(r"\[\s*\d+\s*:\s*\d+\s*\]", code_nc)),
        "numeric_literal_count": len(re.findall(r"\b\d+'[bhd][0-9a-fA-F_xzXZ]+\b|\b\d+\b", code_nc)),
        "comparison_op_count": len(re.findall(r"==|!=|<=|>=|<|>", code_nc)),
        "unique_identifiers": len(identifier_tokens - keywords),
    }
    metrics["if_else_ratio"] = num_if / max(num_else, 1)
    metrics["comment_ratio"] = metrics["comment_lines"] / max(metrics["loc"], 1)
    metrics["always_per_module"] = num_always / max(num_modules, 1)
    metrics["signals_per_sloc"] = (num_regs + num_wires) / max(sloc, 1)
    metrics["assignments_per_sloc"] = (continuous_assign + blocking_assign + nonblocking_assign) / max(sloc, 1)
    metrics["case_without_default_ratio"] = case_without_default / max(num_case, 1)
    metrics["edge_trigger_ratio"] = (metrics["num_posedge"] + metrics["num_negedge"]) / max(num_always, 1)
    # New discriminative features (must match training pipeline)
    metrics["if_else_gap"] = max(0, num_if - num_else)
    metrics["blocking_in_sequential"] = int(blocking_assign > 0 and (metrics["num_posedge"] + metrics["num_negedge"]) > 0)
    metrics["has_reset"] = int(metrics["reset_token_count"] > 0)
    metrics["nonblocking_ratio"] = nonblocking_assign / max(blocking_assign + nonblocking_assign, 1)
    metrics["reset_coverage"] = metrics["reset_token_count"] / max(metrics["num_posedge"] + metrics["num_negedge"], 1)
    return metrics


def extract_bug_pattern_features(code):
    """Semantically targeted RTL bug-pattern features (used by ML model and heuristic scoring)."""
    code_nc = strip_verilog_comments("" if code is None else str(code))

    case_blocks = re.findall(r"\bcase(?:x|z)?\s*\([^)]*\)(.*?)(?=\bendcase\b)", code_nc, re.DOTALL)
    n_case = len(case_blocks)
    n_case_no_def = sum(1 for b in case_blocks if not re.search(r"\bdefault\b", b))

    clocked = re.findall(
        r"\balways\s*@\s*\(\s*(?:posedge|negedge)\b[^)]*\)(.*?)(?=\balways\b|\bmodule\b|\bendmodule\b|$)",
        code_nc, re.DOTALL)
    blocking_in_clocked = sum(len(re.findall(r"(?<![\<\>=!])=(?!=)", b)) for b in clocked)

    always_blocks = re.findall(
        r"\balways(?:_ff|_comb|_latch)?\b(.*?)(?=\balways\b|\bendmodule\b|$)", code_nc, re.DOTALL)
    if_no_else = sum(max(0, len(re.findall(r"\bif\s*\(", b)) - len(re.findall(r"\belse\b", b)))
                     for b in always_blocks)

    comb_blocks = re.findall(r"\balways\s*@\s*\(\s*\*\s*\)(.*?)(?=\balways\b|\bendmodule\b|$)", code_nc, re.DOTALL)
    comb_blocks += re.findall(r"\balways_comb\b(.*?)(?=\balways\b|\bendmodule\b|$)", code_nc, re.DOTALL)
    latch_risk = sum(1 for b in comb_blocks
                     if (len(re.findall(r"\bif\s*\(", b)) > len(re.findall(r"\belse\b", b)))
                     or (len(re.findall(r"\bcase\b", b)) > len(re.findall(r"\bdefault\b", b))))

    has_clocked = bool(re.search(r"\balways\s*@\s*\(\s*posedge\b", code_nc))
    has_reset = bool(re.search(r"\b(?:rst|reset|reset_n|rst_n|aresetn)\b", code_nc, re.IGNORECASE))
    nba_in_comb = sum(len(re.findall(r"<=", b)) for b in comb_blocks)

    assigned_per_block = [set(re.findall(r"(\b\w+)\s*(?:<=|(?<![<>=!])=(?!=))", b)) for b in always_blocks]
    multi_driven: set = set()
    for i in range(len(assigned_per_block)):
        for j in range(i + 1, len(assigned_per_block)):
            multi_driven |= (assigned_per_block[i] & assigned_per_block[j])

    max_nesting, cur = 0, 0
    for tok in re.findall(r"\bbegin\b|\bend\b", code_nc):
        if tok == "begin":
            cur += 1
            max_nesting = max(max_nesting, cur)
        else:
            cur = max(0, cur - 1)

    widths = {int(hi) - int(lo) + 1 for hi, lo in re.findall(r"\[(\d+):(\d+)\]", code_nc)}

    bug_signals = (
        (1 if n_case_no_def > 0 else 0) + (1 if blocking_in_clocked > 0 else 0) +
        (1 if if_no_else > 0 else 0) + (1 if latch_risk > 0 else 0) +
        (1 if has_clocked and not has_reset else 0) + (1 if nba_in_comb > 0 else 0) +
        (1 if multi_driven else 0)
    )
    return {
        "bp_case_no_default": 1 if n_case_no_def > 0 else 0,
        "bp_case_no_default_ratio": n_case_no_def / max(n_case, 1),
        "bp_blocking_in_clocked": 1 if blocking_in_clocked > 0 else 0,
        "bp_blocking_in_clocked_count": blocking_in_clocked,
        "bp_if_without_else": 1 if if_no_else > 0 else 0,
        "bp_if_without_else_count": if_no_else,
        "bp_latch_risk": 1 if latch_risk > 0 else 0,
        "bp_clocked_no_reset": 1 if (has_clocked and not has_reset) else 0,
        "bp_nonblocking_in_comb": 1 if nba_in_comb > 0 else 0,
        "bp_multi_driven": 1 if multi_driven else 0,
        "bp_multi_driven_count": len(multi_driven),
        "bp_max_nesting_depth": max_nesting,
        "bp_mixed_widths": 1 if len(widths) > 2 else 0,
        "bp_total_bug_signals": bug_signals,
    }


@st.cache_resource
def load_artifact():
    if not os.path.exists(ARTIFACT_PATH):
        return None
    with open(ARTIFACT_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner="Building RAG index from dataset...")
def load_rag_index():
    """Load local dataset gzip files and build a TF-IDF RAG index."""
    all_records = []
    for fname in DATASET_FILES:
        if not os.path.exists(fname):
            return None, None  # dataset not available locally
        with gzip.open(fname, "rt", encoding="utf-8") as f:
            data = json.load(f)
        all_records.extend(data if isinstance(data, list) else [data])
    if not all_records:
        return None, None

    rag_docs = []
    rag_meta = []
    for row in all_records:
        doc = str(row.get("commit_message", ""))
        if row.get("pull_title"):
            doc += " " + str(row["pull_title"])
        if row.get("Issue title"):
            doc += " " + str(row["Issue title"])
        if row.get("filename"):
            doc += " " + str(row["filename"])
        doc += " " + str(row.get("before", ""))[:500]
        rag_docs.append(doc)
        rag_meta.append({
            "filename": str(row.get("filename", "unknown")),
            "commit_message": str(row.get("commit_message", ""))[:200],
            "before": str(row.get("before", "")),
            "after": str(row.get("after", "")),
        })

    tfidf = TfidfVectorizer(max_features=10000, stop_words="english",
                             ngram_range=(1, 2), min_df=2, max_df=0.95)
    matrix = tfidf.fit_transform(rag_docs)
    return (tfidf, matrix, rag_meta)


def retrieve_similar_bugs(query_code, top_k=3):
    """Return top-K similar historical bug-fix examples via TF-IDF cosine similarity."""
    index_data = load_rag_index()
    if index_data is None or index_data[0] is None:
        return []
    tfidf, matrix, rag_meta = index_data
    query_vec = tfidf.transform([query_code])
    sims = cosine_similarity(query_vec, matrix).flatten()
    top_idx = sims.argsort()[-top_k:][::-1]
    return [{
        "filename": rag_meta[i]["filename"],
        "commit_message": rag_meta[i]["commit_message"],
        "before_snippet": rag_meta[i]["before"][:350],
        "after_snippet": rag_meta[i]["after"][:350],
        "similarity": float(sims[i]),
    } for i in top_idx]


def parse_llm_response(raw):
    """Parse the structured LLM response (same format as reference notebook)."""
    result = {"bugs_found": 0, "bugs": [], "full_fixed_code": "", "summary": "", "raw": raw}
    m = re.search(r"BUGS_FOUND:\s*(\d+)", raw)
    if m:
        result["bugs_found"] = int(m.group(1))
    blocks = re.findall(r"BUG\s*\d+:\s*\n(.*?)(?=BUG\s*\d+:|FULL_FIXED_CODE|$)", raw, re.DOTALL)
    for block in blocks:
        bug = {}
        for field, pat in [("line", "LINE"), ("type", "TYPE"), ("description", "DESCRIPTION"),
                           ("severity", "SEVERITY"), ("fix", "FIX"), ("explanation", "EXPLANATION")]:
            hit = re.search(rf"{pat}:\s*(.+)", block)
            if hit:
                bug[field] = hit.group(1).strip()
        if bug:
            result["bugs"].append(bug)
    if result["bugs"]:
        result["bugs_found"] = max(result["bugs_found"], len(result["bugs"]))
    m2 = re.search(r"FULL_FIXED_CODE:.*?```(?:verilog)?\n(.*?)```", raw, re.DOTALL)
    if m2:
        result["full_fixed_code"] = m2.group(1).strip()
    m3 = re.search(r"SUMMARY:\s*(.+)", raw)
    if m3:
        result["summary"] = m3.group(1).strip()
    return result


def positive_probabilities(model, X):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        pos_idx = classes.index(1) if 1 in classes else -1
        return proba[:, pos_idx]
    scores = np.asarray(model.decision_function(X), dtype=float)
    return 1.0 / (1.0 + np.exp(-scores))


def heuristic_bug_category_scores(features, probability):
    scores = {category: 0.05 for category in BUG_CATEGORIES}
    scores["other"] = 0.15 + probability * 0.35

    if features.get("bp_case_no_default", 0) or features.get("case_without_default_count", 0) > 0:
        scores["missing_default"] += 0.70
    if_gap = features.get("bp_if_without_else_count", 0) or max(0, features.get("num_if", 0) - features.get("num_else", 0))
    if if_gap > 0 or features.get("bp_latch_risk", 0):
        scores["missing_else"] += min(0.65, 0.18 * if_gap + 0.20 * features.get("bp_latch_risk", 0))
    if features.get("bp_clocked_no_reset", 0) or (features.get("edge_trigger_ratio", 0) > 0 and features.get("reset_token_count", 0) == 0):
        scores["reset_issue"] += 0.45
    if features.get("bp_mixed_widths", 0) or (features.get("width_decl_count", 0) > 0 and features.get("numeric_literal_count", 0) > features.get("width_decl_count", 0)):
        scores["width_mismatch"] += 0.20
    if features.get("bp_blocking_in_clocked", 0) or features.get("bp_nonblocking_in_comb", 0):
        scores["wrong_assignment"] += 0.40
    elif features.get("num_posedge", 0) + features.get("num_negedge", 0) > 0 and features.get("num_blocking_assign", 0) > 0:
        scores["wrong_assignment"] += 0.25
    if features.get("comparison_op_count", 0) > 0 and features.get("num_if", 0) > 0:
        scores["wrong_condition"] += 0.18

    total = sum(scores.values())
    return {key: value / total for key, value in scores.items()}


def estimate_fix_size(features, category):
    base_by_category = {
        "missing_default": 2, "missing_else": 3, "reset_issue": 4,
        "width_mismatch": 2, "wrong_assignment": 2, "wrong_condition": 2, "other": 5,
    }
    complexity = min(8, int(features.get("sloc", 0) / 80) + features.get("num_case", 0) + features.get("num_always", 0))
    bp_bonus = min(3, features.get("bp_total_bug_signals", 0))
    return float(base_by_category.get(category, 4) + complexity + bp_bonus)


def predict_bug_risk(verilog_code):
    artifact = load_artifact()
    if artifact is None:
        raise FileNotFoundError(ARTIFACT_PATH)

    features = extract_code_metrics(verilog_code)
    features.update(extract_bug_pattern_features(verilog_code))

    feature_columns = artifact.get("feature_columns", [])
    text_feature = artifact.get("text_feature")
    if not text_feature:
        for candidate in ("code_focus", "code_norm", "code"):
            if candidate in feature_columns:
                text_feature = candidate
                break
    if not text_feature:
        text_feature = "code_focus"

    row = {text_feature: normalize_verilog_code(verilog_code)}
    for feature in artifact["numeric_features"]:
        row[feature] = features.get(feature, 0)

    X = pd.DataFrame([row])
    probability = float(positive_probabilities(artifact["pipeline"], X)[0])
    threshold = float(artifact["threshold"])
    bug_present = probability >= threshold
    category_scores = heuristic_bug_category_scores(features, probability)
    bug_type = max(category_scores, key=category_scores.get)

    return {
        "bug_present": bool(bug_present),
        "bug_presence_probability": round(probability, 4),
        "risk_probability": round(probability, 4),
        "risk_level": "High" if bug_present else "Low",
        "threshold": threshold,
        "bug_type_prediction": bug_type,
        "bug_type_probabilities": {k: round(float(v), 4) for k, v in category_scores.items()},
        "fix_size_estimate": round(estimate_fix_size(features, bug_type), 1),
        "features": features,
        "model_version": artifact.get("model_version", "unknown"),
        "model_name": artifact.get("model_name", "unknown"),
        "model_scope_note": (
            "The trained local artifact predicts bug presence only. Bug type and fix size are "
            "rule-based guidance restored for the website UI."
        ),
    }


def rule_based_llm_guidance(code, ml_result):
    features = ml_result["features"]
    bug_type = ml_result.get("bug_type_prediction", "other")
    hints = {
        "missing_default": "A case statement appears to be missing a default branch. Add a safe default assignment for every output written in the case.",
        "missing_else": "At least one conditional path may leave an output unassigned. Add explicit else handling or assign defaults before the if chain.",
        "reset_issue": "Sequential logic appears edge-triggered but reset coverage is weak or absent. Check reset behavior for every state-holding signal.",
        "width_mismatch": "The code mixes explicit widths and numeric literals. Verify assignment widths, sign extension, truncation, and unsized constants.",
        "wrong_assignment": "Sequential logic contains blocking assignments. Review whether non-blocking assignments should be used for clocked state updates.",
        "wrong_condition": "Conditional logic is active in this snippet. Review comparison operands, boundary conditions, and priority ordering.",
        "other": "The model sees a structural bug pattern, but the strongest local heuristic is not specific. Review assignments, case coverage, and reset paths.",
    }
    flagged = [
        f"case statements without default: {features['case_without_default_count']}",
        f"if/else count: {features['num_if']}/{features['num_else']}",
        f"blocking/non-blocking assignments: {features['num_blocking_assign']}/{features['num_nonblocking_assign']}",
        f"reset tokens: {features['reset_token_count']}",
    ]
    return {
        "source": "Rule-based fallback",
        "explanation": hints.get(bug_type, hints["other"]),
        "suggested_fix": "Review these signals first: " + "; ".join(flagged) + ".",
        "is_placeholder": True,
    }


def run_llm_analysis(code, similar_bugs, ml_result):
    """Full RAG + LLM pipeline matching the reference notebook format."""
    _placeholder_keys = {"", "your_groq_api_key_here"}
    _raw_key = (
        st.secrets.get("GROQ_API_KEY", None)
        or os.environ.get("GROQ_API_KEY", "")
    ).strip()
    api_key = "" if _raw_key.lower() in _placeholder_keys else _raw_key
    model_name = (
        st.secrets.get("GROQ_MODEL", None)
        or os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
    ).strip()
    if not api_key:
        fb = rule_based_llm_guidance(code, ml_result)
        fb["bugs"] = []
        fb["bugs_found"] = 0
        fb["full_fixed_code"] = ""
        fb["summary"] = fb["explanation"]
        return fb

    try:
        from groq import Groq
    except ImportError:
        fb = rule_based_llm_guidance(code, ml_result)
        fb["explanation"] = "Groq is not importable. " + fb["explanation"]
        fb["bugs"] = []
        fb["bugs_found"] = 0
        fb["full_fixed_code"] = ""
        fb["summary"] = fb["explanation"]
        return fb

    # Build RAG context block (same as reference notebook build_prompt)
    ex_text = ""
    for i, ex in enumerate(similar_bugs, 1):
        ex_text += (
            f"\nExample {i} ({ex['filename']}):"
            f"\n  Bug: {ex['commit_message'][:150]}"
            f"\n  Before: {ex['before_snippet'][:150]}"
            f"\n  After:  {ex['after_snippet'][:150]}\n"
        )

    prompt = f"""Analyze this Verilog code for bugs. Here are similar bugs from real projects:
{ex_text}
ML pre-screening:
- Bug present: {ml_result['bug_present']} (probability {ml_result['bug_presence_probability']:.1%})
- Likely category: {ml_result['bug_type_prediction']}

Code to analyze:
```verilog
{code[:12000]}
```

Respond in this EXACT format:

BUGS_FOUND: <number>

BUG 1:
LINE: <line number>
TYPE: <missing_default|missing_else|latch_inferred|reset_issue|wrong_condition|width_mismatch|wrong_assignment|timing_issue|other>
DESCRIPTION: <one sentence>
SEVERITY: <Critical|Major|Minor>
FIX: <corrected code line or brief description>
EXPLANATION: <one sentence>

FULL_FIXED_CODE:
```verilog
<complete corrected module>
```

SUMMARY: <one sentence>"""

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are an expert hardware verification engineer specializing in Verilog and SystemVerilog RTL debugging. Be precise and concise."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=2000,
        )
        raw = response.choices[0].message.content.strip()
        parsed = parse_llm_response(raw)
        parsed["source"] = f"Groq LLM ({model_name})"
        parsed["is_placeholder"] = False
        # Keep flat fields for backward compat with rule-based fallback display
        parsed["explanation"] = parsed.get("summary") or (parsed["bugs"][0].get("description", "") if parsed["bugs"] else "")
        parsed["suggested_fix"] = parsed["bugs"][0].get("fix", "") if parsed["bugs"] else ""
        parsed["suspicious_lines"] = [f"Line {b.get('line','?')}: {b.get('type','?')}" for b in parsed["bugs"]]
        return parsed
    except Exception as exc:
        fb = rule_based_llm_guidance(code, ml_result)
        fb["explanation"] = f"LLM call failed: {exc}. " + fb["explanation"]
        fb["bugs"] = []
        fb["bugs_found"] = 0
        fb["full_fixed_code"] = ""
        fb["summary"] = fb["explanation"]
        return fb


artifact = load_artifact()
if artifact is None:
    st.error(f"Model artifact not found: {ARTIFACT_PATH}. Run the notebook training pipeline first.")
    st.stop()

with st.sidebar:
    st.markdown("### 🔬 RTL Bug Detector")
    st.markdown("---")

    # ── Model info ──────────────────────────────────────
    st.markdown("**Model**")
    st.caption(artifact.get("model_version", "unknown"))
    st.caption(artifact.get("model_name", "unknown"))
    st.metric("Decision threshold", f"{artifact.get('threshold', 0.5):.3f}")
    selected_metrics = artifact.get("selected_test_metrics", {})
    if selected_metrics:
        col_a, col_b = st.columns(2)
        col_a.metric("Macro-F1", f"{selected_metrics.get('macro_f1', 0):.3f}")
        col_b.metric("PR-AUC", f"{selected_metrics.get('pr_auc', 0):.3f}")

    # ── Best hyperparameters (v5 artifact) ───────────────
    best_hp = artifact.get("best_hyperparameters")
    if best_hp:
        st.markdown("---")
        st.markdown("**Best hyperparameters**")
        if isinstance(best_hp, dict):
            for k, v in best_hp.items():
                st.caption(f"`{k}` = {v}")
        elif isinstance(best_hp, list):
            for item in best_hp:
                if isinstance(item, dict):
                    for k, v in item.items():
                        st.caption(f"`{k}` = {v}")
                else:
                    st.caption(str(item))
        else:
            st.caption(str(best_hp))
        rep = artifact.get("training_representation", "")
        if rep:
            st.caption(f"🗂 {rep}")

    # ── Experiment log (v5 artifact) ─────────────────────
    exp_log = artifact.get("experiment_log", [])
    if exp_log:
        st.markdown("---")
        with st.expander(f"Experiment log ({len(exp_log)} runs)", expanded=False):
            import pandas as _pd
            log_df = _pd.DataFrame(exp_log)[["iteration", "model", "validation_metric", "result_vs_previous_best"]]
            log_df.columns = ["#", "Model", "Val macro-F1", "Δ vs best"]
            st.dataframe(log_df, hide_index=True, width="stretch")

    st.markdown("---")
    st.markdown("**Bug categories**")
    for category in BUG_CATEGORIES:
        st.markdown(f"- `{category}`")
    st.markdown("---")
    st.caption(
        "Add `GROQ_API_KEY` in `.streamlit/secrets.toml` locally, or under "
        "**App settings → Secrets** on Streamlit Cloud."
    )
    st.caption("Optional: set `GROQ_MODEL` the same way (or use the `GROQ_MODEL` env var).")

st.title("ML-Assisted Hardware Bug Detection")
st.caption(
    "Paste or upload Verilog / SystemVerilog RTL to get a bug-risk score, "
    "static code metrics, category guidance, and optional LLM repair hints."
)

st.markdown("### Input: RTL Code")
method = st.radio("Input method", ["Upload file (.v/.sv)", "Paste code"], horizontal=True)
code = ""
with st.form("rtl_analysis_form", clear_on_submit=False):
    uploaded = None
    if method == "Upload file (.v/.sv)":
        uploaded = st.file_uploader("Upload Verilog/SystemVerilog file", type=["v", "sv", "txt"])
        if uploaded is not None:
            code = uploaded.read().decode("utf-8", errors="replace")
            st.success(f"Loaded {uploaded.name} with {len(code.splitlines())} lines")
            with st.expander("Preview"):
                st.code(code[:4000], language="verilog")
    else:
        code = st.text_area(
            "Paste Verilog/SystemVerilog code",
            height=280,
            placeholder="module buggy(...); always @(*) begin ... endmodule",
        )

    enable_llm = st.checkbox("Also run LLM bug localization and repair guidance", value=True)
    analyze = st.form_submit_button("Analyze", type="primary")

if analyze and len(code.strip()) < 5:
    st.warning("Paste RTL code or upload a Verilog/SystemVerilog file before running analysis.")

if analyze and len(code.strip()) >= 5:
    with st.spinner("Running local ML artifact..."):
        result = predict_bug_risk(code)

    st.divider()
    st.markdown("### ML Results")
    c1, c2 = st.columns([1, 1])

    with c1:
        probability_pct = result["risk_probability"] * 100
        threshold_pct = result["threshold"] * 100
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=probability_pct,
                number={"suffix": "%", "font": {"size": 40, "color": CHART_TEXT}},
                delta={
                    "reference": threshold_pct,
                    "suffix": "% vs threshold",
                    "font": {"color": CHART_MUTED},
                },
                title={"text": "Bug Risk Score", "font": {"size": 18, "color": CHART_TEXT}},
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickwidth": 1,
                        "tickcolor": CHART_MUTED,
                        "tickfont": {"color": CHART_MUTED},
                    },
                    "bgcolor": CHART_PANEL,
                    "borderwidth": 1,
                    "bordercolor": "rgba(220, 231, 244, 0.18)",
                    "bar": {"color": ACCENT_RED if result["risk_level"] == "High" else ACCENT_GREEN},
                    "steps": [
                        {"range": [0, 40], "color": "rgba(79, 209, 139, 0.22)"},
                        {"range": [40, 70], "color": "rgba(244, 189, 80, 0.25)"},
                        {"range": [70, 100], "color": "rgba(255, 95, 95, 0.24)"},
                    ],
                    "threshold": {
                        "line": {"color": "#f8fafc", "width": 4},
                        "thickness": 0.75,
                        "value": threshold_pct,
                    },
                },
            )
        )
        fig_gauge.update_layout(
            height=285,
            margin=dict(t=42, b=8, l=20, r=20),
            paper_bgcolor=CHART_BG,
            plot_bgcolor=CHART_BG,
            font=dict(color=CHART_TEXT),
        )
        st.plotly_chart(fig_gauge, width="stretch")

    with c2:
        verdict = "⚠️ Bug pattern detected" if result["bug_present"] else "✅ No strong bug pattern"
        st.metric("Verdict", verdict)
        st.caption(f"Probability {result['bug_presence_probability']:.1%} vs threshold {result['threshold']:.1%}")
        st.markdown("---")
        st.metric("Most Likely Category", result["bug_type_prediction"].replace("_", " ").title())
        st.caption("Derived from static code structure analysis.")
        st.markdown("---")
        st.metric("Estimated Fix Size", f"{result['fix_size_estimate']:.0f} lines")
        st.caption("Complexity-adjusted estimate based on module size and control flow.")

    st.markdown("#### Category Guidance Scores")
    sorted_scores = sorted(result["bug_type_probabilities"].items(), key=lambda item: item[1], reverse=True)
    fig = go.Figure(
        go.Bar(
            x=[value for _, value in sorted_scores],
            y=[key for key, _ in sorted_scores],
            orientation="h",
            marker_color=[
                ACCENT_RED if key == result["bug_type_prediction"] else ACCENT_BLUE for key, _ in sorted_scores
            ],
            text=[f"{value:.1%}" for _, value in sorted_scores],
            textposition="outside",
            textfont={"color": CHART_TEXT},
            marker_line_color="rgba(255, 255, 255, 0.20)",
            marker_line_width=1,
        )
    )
    fig.update_layout(
        height=290,
        xaxis=dict(
            range=[0, max(1.0, max(value for _, value in sorted_scores) * 1.15)],
            tickformat=".0%",
            gridcolor=CHART_GRID,
            zeroline=False,
            tickfont={"color": CHART_MUTED},
        ),
        yaxis=dict(
            autorange="reversed",
            gridcolor="rgba(0,0,0,0)",
            tickfont={"color": CHART_TEXT},
        ),
        margin=dict(l=10, r=80, t=16, b=24),
        plot_bgcolor=CHART_BG,
        paper_bgcolor=CHART_BG,
        font=dict(color=CHART_TEXT),
    )
    st.plotly_chart(fig, width="stretch")

    with st.expander("All Extracted Code Metrics"):
        feature_df = pd.DataFrame(
            [{"Feature": key, "Value": round(value, 3) if isinstance(value, float) else value}
             for key, value in result["features"].items()]
        )
        left_metrics, right_metrics = st.columns(2)
        half = int(np.ceil(len(feature_df) / 2))
        with left_metrics:
            st.dataframe(feature_df.iloc[:half].reset_index(drop=True), hide_index=True, width="stretch")
        with right_metrics:
            st.dataframe(feature_df.iloc[half:].reset_index(drop=True), hide_index=True, width="stretch")

    # ── RAG: Similar Past Bugs ────────────────────────────────────────────
    st.divider()
    st.markdown("### 📚 Similar Past Bugs (RAG)")
    with st.spinner("Retrieving similar historical bugs..."):
        similar_bugs = retrieve_similar_bugs(code, top_k=3)

    if similar_bugs:
        for i, ex in enumerate(similar_bugs, 1):
            with st.expander(
                f"#{i} · `{ex['filename']}` — sim {ex['similarity']:.3f} · {ex['commit_message'][:70]}",
                expanded=(i == 1),
            ):
                rag_col1, rag_col2 = st.columns(2)
                with rag_col1:
                    st.caption("**Before (buggy)**")
                    st.code(ex["before_snippet"], language="verilog")
                with rag_col2:
                    st.caption("**After (fixed)**")
                    st.code(ex["after_snippet"], language="verilog")
                st.caption(f"Commit: {ex['commit_message']}")
    else:
        st.info(
            "Dataset files (`version1.json.gz`, `version2.json.gz`) not found next to `app.py`. "
            "Place them in the same folder to enable RAG retrieval."
        )

    # ── LLM Bug Localization and Repair ──────────────────────────────────
    st.divider()
    st.markdown("### 🤖 LLM Bug Localization and Repair")
    if enable_llm:
        with st.spinner("Running LLM analysis..."):
            llm = run_llm_analysis(code, similar_bugs, result)

        if llm.get("is_placeholder"):
            st.warning("Live LLM not connected — showing rule-based guidance.")
        else:
            st.success(f"✓ {llm['source']} · {llm.get('bugs_found', 0)} bug(s) found")

        # ── Per-bug structured detail cards ──────────────────────────────
        bugs = llm.get("bugs", [])
        if bugs:
            st.markdown(f"#### Bugs found: {len(bugs)}")
            severity_color = {"Critical": "🔴", "Major": "🟠", "Minor": "🟡"}
            for i, bug in enumerate(bugs, 1):
                sev = bug.get("severity", "")
                icon = severity_color.get(sev, "⚪")
                with st.expander(f"{icon} Bug #{i} · {bug.get('type', 'unknown')} · Line {bug.get('line', '?')} · {sev}", expanded=True):
                    b1, b2 = st.columns([1, 1])
                    with b1:
                        st.markdown(f"**Description:** {bug.get('description', '')}")
                        st.markdown(f"**Explanation:** {bug.get('explanation', '')}")
                    with b2:
                        st.markdown("**Suggested fix:**")
                        st.code(bug.get("fix", ""), language="verilog")
        elif not llm.get("is_placeholder"):
            st.success("No specific bugs identified by the LLM.")
        else:
            # Rule-based fallback: show flat guidance
            st.info(f"**Explanation:** {llm.get('explanation', '')}")
            st.success(f"**Suggested fix:** {llm.get('suggested_fix', '')}")

        # ── LLM Summary ───────────────────────────────────────────────────
        if llm.get("summary"):
            st.markdown(f"**Summary:** {llm['summary']}")

        # ── Full Fixed Code ───────────────────────────────────────────────
        fixed_code = llm.get("full_fixed_code", "")
        if fixed_code:
            st.markdown("#### ✅ Full Fixed Code")
            st.code(fixed_code, language="verilog")
            st.download_button(
                "⬇ Download fixed .v file",
                data=fixed_code,
                file_name="fixed_module.v",
                mime="text/plain",
            )

        with st.expander("How to enable the live LLM feature"):
            st.markdown(
                "**Streamlit Cloud:** App settings → Secrets — use the same TOML as "
                "`.streamlit/secrets.toml.example`."
            )
            st.code(
                """# Local dev: create .streamlit/secrets.toml (never commit it), or:
export GROQ_API_KEY="your_key_here"
export GROQ_MODEL="llama-3.3-70b-versatile"
streamlit run app.py""",
                language="bash",
            )
    else:
        st.caption("LLM guidance was disabled for this run.")

    # ── Download full report ──────────────────────────────────────────────
    st.divider()
    report = {
        "risk_level": result["risk_level"],
        "bug_presence_probability": result["bug_presence_probability"],
        "threshold": result["threshold"],
        "guidance_category": result["bug_type_prediction"],
        "estimated_fix_size_lines": result["fix_size_estimate"],
        "category_guidance_scores": result["bug_type_probabilities"],
        "model_version": result["model_version"],
        "model_name": result["model_name"],
        "model_scope_note": result["model_scope_note"],
        "code_metrics": result["features"],
        "similar_bugs_retrieved": len(similar_bugs) if "similar_bugs" in dir() else 0,
    }
    st.download_button(
        "⬇ Download Full Report JSON",
        data=json.dumps(report, indent=2),
        file_name="rtl_bug_analysis.json",
        mime="application/json",
    )
