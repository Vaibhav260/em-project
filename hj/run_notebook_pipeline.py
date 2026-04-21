# Auto-generated from active notebook code cells for local execution.

# %% Notebook cell 2
from pathlib import Path
import importlib.util
import os

PROJECT_DIR = Path.cwd()
OUTPUT_DIR = "ml_pipeline_outputs"
Path(OUTPUT_DIR).mkdir(exist_ok=True)

# Keep Matplotlib and generated artifacts inside the project directory.
os.environ.setdefault("MPLCONFIGDIR", str((Path(OUTPUT_DIR) / "matplotlib_cache").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(exist_ok=True)

REQUIRED_IMPORTS = {
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "groq": "groq",
    "streamlit": "streamlit",
    "plotly": "plotly",
}

missing = [package for module, package in REQUIRED_IMPORTS.items() if importlib.util.find_spec(module) is None]
if missing:
    raise ModuleNotFoundError(
        "Missing required package(s): "
        + ", ".join(missing)
        + ". Activate the existing .venv or install dependencies outside this notebook."
    )


def get_secret(name):
    return os.environ.get(name)

print(f"Running notebook from: {PROJECT_DIR}")
print(f"Outputs will be written under: {Path(OUTPUT_DIR).resolve()}")
print("Dependency check complete; no packages were installed.")


# %% Notebook cell 4
from pathlib import Path
import gzip
import json
import pandas as pd

DATASET_FILES = ["version1.json.gz", "version2.json.gz"]
DATASET_SOURCE = "local LLM4SecHW-OSHD gzip files"


def load_json_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


missing_files = [filename for filename in DATASET_FILES if not Path(filename).exists()]
if missing_files:
    raise FileNotFoundError(
        "Missing local dataset file(s): "
        + ", ".join(missing_files)
        + ". Put version1.json.gz and version2.json.gz in the same folder as this notebook."
    )

all_records = []
for filename in DATASET_FILES:
    path = Path(filename)
    print(f"Loading local {path}...")
    records = load_json_gz(path)
    all_records.extend(records)
    print(f"  Loaded {len(records)} records from {path}")

df_raw = pd.DataFrame(all_records).reset_index(drop=True)
df_raw["record_id"] = range(len(df_raw))
df_raw["pair_id"] = df_raw["record_id"].map(lambda i: f"pair_{i:06d}")

required_cols = {"before", "after", "filename", "commit_message", "record_id", "pair_id"}
missing_cols = sorted(required_cols - set(df_raw.columns))
if missing_cols:
    raise RuntimeError(f"df_raw is missing required columns: {missing_cols}")
if len(df_raw) < 1000:
    raise RuntimeError(f"Expected the real dataset, but df_raw has only {len(df_raw)} rows.")

print()
print(f"Loaded {len(df_raw)} records from {DATASET_SOURCE}")
print(f"Shape: {df_raw.shape}")
df_raw.head(3)


# %% Notebook cell 7
import os
import re
import json
import pickle
import hashlib
import difflib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 120

os.makedirs(OUTPUT_DIR, exist_ok=True)
MODEL_VERSION = "code_only_diff_context_v5"
RANDOM_STATE = 42

print("=" * 70)
print("  CODE-ONLY RTL BUG PRESENCE PIPELINE v5")
print("=" * 70)


# %% Notebook cell 9
# =============================================================================
# STEP 1: VERIFY INPUT DATA
# =============================================================================
print("\n[STEP 1] Verifying df_raw...")

try:
    _ = df_raw.shape
except NameError as exc:
    raise RuntimeError("df_raw not found. Run the authoritative dataset loader first.") from exc

required_cols = {"before", "after", "filename", "record_id", "pair_id"}
missing_cols = sorted(required_cols - set(df_raw.columns))
if missing_cols:
    raise RuntimeError(f"df_raw is missing required columns: {missing_cols}")
if len(df_raw) < 1000:
    raise RuntimeError(f"Expected real dataset, got only {len(df_raw)} rows")

print(f"  Raw records: {len(df_raw)}")
print(f"  Columns: {len(df_raw.columns)}")


# %% Notebook cell 11
# =============================================================================
# STEP 2: CODE NORMALIZATION AND STATIC METRICS
# =============================================================================

def strip_verilog_comments(code):
    code = "" if code is None else str(code)
    code = re.sub(r"/\*.*?\*/", " ", code, flags=re.DOTALL)
    code = re.sub(r"//.*", " ", code)
    return code


def normalize_verilog_code(code):
    """Normalize code for duplicate detection and text features."""
    code = strip_verilog_comments(code)
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    code = re.sub(r"\s+", " ", code).strip().lower()
    return code


def code_hash(code_norm):
    return hashlib.sha256(code_norm.encode("utf-8")).hexdigest()


def changed_context(before_code, after_code, context_lines=8, max_chars=12000):
    """Return local before/after windows around changed lines in a fix pair."""
    before_lines = str(before_code).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    after_lines = str(after_code).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    matcher = difflib.SequenceMatcher(None, before_lines, after_lines, autojunk=True)
    before_parts = []
    after_parts = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        before_start = max(0, i1 - context_lines)
        before_end = min(len(before_lines), i2 + context_lines)
        after_start = max(0, j1 - context_lines)
        after_end = min(len(after_lines), j2 + context_lines)
        if before_start < before_end:
            before_parts.append("\n".join(before_lines[before_start:before_end]))
        if after_start < after_end:
            after_parts.append("\n".join(after_lines[after_start:after_end]))

    before_context = "\n\n".join(before_parts).strip()
    after_context = "\n\n".join(after_parts).strip()
    return before_context[:max_chars], after_context[:max_chars]


def count_case_without_default(code):
    code_nc = strip_verilog_comments(code)
    blocks = re.findall(r"\bcase(?:x|z)?\s*\([^)]*\)(.*?)(?=\bendcase\b)", code_nc, flags=re.DOTALL)
    return sum(1 for block in blocks if not re.search(r"\bdefault\b", block))


def extract_code_metrics(code):
    """Extract code-only structural and RTL-specific static metrics."""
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
        "module", "endmodule", "input", "output", "inout", "wire", "reg", "logic",
        "always", "always_ff", "always_comb", "always_latch", "begin", "end", "if",
        "else", "case", "casex", "casez", "endcase", "default", "assign", "parameter",
        "localparam", "posedge", "negedge", "or", "and", "not", "xor", "integer",
        "genvar", "generate", "endgenerate", "for", "while", "function", "endfunction",
        "task", "endtask", "initial", "forever",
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
        "reset_token_count": len(re.findall(r"\b(?:rst|reset|reset_n|rst_n|aresetn)\b", code_nc, flags=re.IGNORECASE)),
        "clock_token_count": len(re.findall(r"\b(?:clk|clock|posedge|negedge)\b", code_nc, flags=re.IGNORECASE)),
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
    # New discriminative features
    metrics["if_else_gap"] = max(0, num_if - num_else)
    metrics["blocking_in_sequential"] = int(blocking_assign > 0 and (metrics["num_posedge"] + metrics["num_negedge"]) > 0)
    metrics["has_reset"] = int(metrics["reset_token_count"] > 0)
    metrics["nonblocking_ratio"] = nonblocking_assign / max(blocking_assign + nonblocking_assign, 1)
    metrics["reset_coverage"] = metrics["reset_token_count"] / max(metrics["num_posedge"] + metrics["num_negedge"], 1)
    return metrics


def extract_bug_pattern_features(code):
    """Semantically targeted RTL bug-pattern features (14 features)."""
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


def extract_all_features(code):
    """Combined feature extraction: base metrics + bug-pattern features."""
    features = extract_code_metrics(code)
    features.update(extract_bug_pattern_features(code))
    return features


# %% Notebook cell 13
# =============================================================================
# STEP 3: BUILD CLEAN DIFF-CONTEXT BINARY DATASET
# =============================================================================
print("\n[STEP 3] Building cleaned diff-context before/after dataset...")


def build_code_only_binary_dataset(raw_df, context_lines=8, max_context_chars=12000):
    rows = []
    skipped_empty = 0
    skipped_unchanged = 0
    skipped_empty_context = 0

    usable = raw_df.dropna(subset=["before", "after"]).copy()
    for idx, row in usable.iterrows():
        before_raw = str(row["before"])
        after_raw = str(row["after"])
        before_norm = normalize_verilog_code(before_raw)
        after_norm = normalize_verilog_code(after_raw)

        if len(before_norm) < 20 or len(after_norm) < 20:
            skipped_empty += 1
            continue
        if before_norm == after_norm:
            skipped_unchanged += 1
            continue

        before_context, after_context = changed_context(
            before_raw,
            after_raw,
            context_lines=context_lines,
            max_chars=max_context_chars,
        )
        before_focus = normalize_verilog_code(before_context)
        after_focus = normalize_verilog_code(after_context)
        if len(before_focus) < 20 or len(after_focus) < 20:
            skipped_empty_context += 1
            continue

        record_id = int(row.get("record_id", idx))
        pair_id = str(row.get("pair_id", f"pair_{record_id:06d}"))
        filename = str(row.get("filename", "unknown"))
        repo_name = row.get("repo_name", "unknown")
        repo_name = "unknown" if pd.isna(repo_name) else str(repo_name)
        file_family = "/".join(filename.split("/")[:2]) if "/" in filename else filename

        rows.append({
            "record_id": record_id,
            "pair_id": pair_id,
            "sample_type": "before_buggy_context",
            "label": 1,
            "code_focus": before_focus,
            "code_hash": code_hash(before_focus),
            "filename": filename,
            "repo_name": repo_name,
            "file_family": file_family,
        })
        rows.append({
            "record_id": record_id,
            "pair_id": pair_id,
            "sample_type": "after_clean_context",
            "label": 0,
            "code_focus": after_focus,
            "code_hash": code_hash(after_focus),
            "filename": filename,
            "repo_name": repo_name,
            "file_family": file_family,
        })

    binary = pd.DataFrame(rows)
    before_rows = len(binary)

    contradictory_hashes = binary.groupby("code_hash")["label"].nunique()
    contradictory_hashes = set(contradictory_hashes[contradictory_hashes > 1].index)
    binary = binary[~binary["code_hash"].isin(contradictory_hashes)].copy()
    after_contradictions = len(binary)

    binary = binary.sort_values(["code_hash", "label", "record_id"]).drop_duplicates("code_hash", keep="first")
    binary = binary.reset_index(drop=True)

    metrics = binary["code_focus"].apply(extract_all_features).apply(pd.Series)
    binary = pd.concat([binary, metrics], axis=1)

    stats = {
        "raw_pairs": len(usable),
        "skipped_empty_pairs": skipped_empty,
        "skipped_unchanged_pairs": skipped_unchanged,
        "skipped_empty_context_pairs": skipped_empty_context,
        "context_lines": context_lines,
        "max_context_chars": max_context_chars,
        "rows_before_duplicate_cleaning": before_rows,
        "contradictory_hash_count": len(contradictory_hashes),
        "rows_after_contradiction_drop": after_contradictions,
        "rows_after_exact_duplicate_drop": len(binary),
    }
    return binary, stats, list(metrics.columns)


bug_binary, cleaning_stats, NUMERIC_FEATURES = build_code_only_binary_dataset(df_raw, context_lines=12)

print("  Cleaning stats:")
for key, value in cleaning_stats.items():
    print(f"    {key}: {value}")
print("  Label distribution after cleaning:")
print(bug_binary["label"].value_counts().rename({0: "clean", 1: "buggy"}).to_string())
print(f"  Numeric code features: {len(NUMERIC_FEATURES)}")

if bug_binary["label"].nunique() != 2:
    raise RuntimeError("Cleaned binary dataset must contain both buggy and clean labels")

bug_binary.to_csv(f"{OUTPUT_DIR}/task0_code_only_binary_dataset.csv", index=False)


# %% Notebook cell 15
# =============================================================================
# STEP 4: GROUPED TRAIN/VALIDATION/TEST SPLIT
# =============================================================================
print("\n[STEP 4] Creating grouped train/validation/test split...")


def grouped_train_val_test_split(data, test_size=0.15, val_size=0.15, random_state=42):
    groups = data["pair_id"].astype(str).values
    first = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(first.split(data, data["label"].values, groups=groups))

    train_val = data.iloc[train_val_idx].reset_index(drop=True)
    test = data.iloc[test_idx].reset_index(drop=True)

    rel_val_size = val_size / (1.0 - test_size)
    second = GroupShuffleSplit(n_splits=1, test_size=rel_val_size, random_state=random_state + 1)
    train_idx, val_idx = next(second.split(
        train_val,
        train_val["label"].values,
        groups=train_val["pair_id"].astype(str).values,
    ))

    train = train_val.iloc[train_idx].reset_index(drop=True)
    val = train_val.iloc[val_idx].reset_index(drop=True)
    val["split"] = "val"
    train["split"] = "train"
    test["split"] = "test"
    return train, val, test


def assert_no_leakage(train, val, test):
    split_frames = {"train": train, "val": val, "test": test}
    for left_name, left in split_frames.items():
        for right_name, right in split_frames.items():
            if left_name >= right_name:
                continue
            shared_pairs = set(left["pair_id"]) & set(right["pair_id"])
            shared_hashes = set(left["code_hash"]) & set(right["code_hash"])
            if shared_pairs:
                raise AssertionError(f"pair_id leakage between {left_name} and {right_name}: {len(shared_pairs)}")
            if shared_hashes:
                raise AssertionError(f"code_hash leakage between {left_name} and {right_name}: {len(shared_hashes)}")


train_df, val_df, test_df = grouped_train_val_test_split(bug_binary, random_state=RANDOM_STATE)
assert_no_leakage(train_df, val_df, test_df)

for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
    counts = split_df["label"].value_counts().sort_index().to_dict()
    print(f"  {name:5s}: {len(split_df):5d} rows | clean={counts.get(0, 0):5d} | buggy={counts.get(1, 0):5d}")
print("  Leakage checks passed: no shared pair_id or code_hash across splits.")

TEXT_FEATURE = "code_focus"
FEATURE_COLUMNS = [TEXT_FEATURE] + NUMERIC_FEATURES
X_train = train_df[FEATURE_COLUMNS]
y_train = train_df["label"].astype(int).values
X_val = val_df[FEATURE_COLUMNS]
y_val = val_df["label"].astype(int).values
X_test = test_df[FEATURE_COLUMNS]
y_test = test_df["label"].astype(int).values


# %% Notebook cell 17
# =============================================================================
# STEP 5: EXPERIMENT LOG, FINAL CANDIDATES, AND THRESHOLD SELECTION
# =============================================================================
print("\n[STEP 5] Training final candidate models...")

WORD_TOKEN_PATTERN = r"(?u)\b[a-zA-Z_][a-zA-Z0-9_]*\b|\d+\'[bhd][0-9a-fA-F_xzXZ]+|\[[^\]]+\]|==|!=|<=|>=|&&|\|\||[+\-*/%&|^~]=?|[?:;]"


def make_text_numeric_preprocessor(word_range=(1, 2), char_range=(3, 6), char_analyzer="char"):
    return ColumnTransformer(
        transformers=[
            ("token_tfidf", TfidfVectorizer(
                analyzer="word",
                token_pattern=WORD_TOKEN_PATTERN,
                ngram_range=word_range,
                min_df=2,
                max_df=0.98,
                max_features=50000,
                sublinear_tf=True,
            ), TEXT_FEATURE),
            ("char_tfidf", TfidfVectorizer(
                analyzer=char_analyzer,
                ngram_range=char_range,
                min_df=2,
                max_features=50000,
                sublinear_tf=True,
            ), TEXT_FEATURE),
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), NUMERIC_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


def make_numeric_only_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


candidate_configs = [
    {
        "name": "LogReg C=6 w(1,2)",
        "justification": "Baseline LogReg with best historical C; now re-evaluated on 12-line context with expanded features.",
        "preprocessing": "diff-context 12-line windows; word 1-2 TF-IDF; char 3-6 TF-IDF; 49 static metrics",
        "word_range": (1, 2),
        "char_range": (3, 6),
        "char_analyzer": "char",
        "hyperparameters": {"C": 6.0, "solver": "liblinear", "class_weight": "balanced", "max_iter": 4000},
    },
    {
        "name": "LogReg C=10 w(1,2)",
        "justification": "Higher C (less regularization) to probe wider feature set; 12-line context may benefit from weaker penalty.",
        "preprocessing": "diff-context 12-line windows; word 1-2 TF-IDF; char 3-6 TF-IDF; 49 static metrics",
        "word_range": (1, 2),
        "char_range": (3, 6),
        "char_analyzer": "char",
        "hyperparameters": {"C": 10.0, "solver": "liblinear", "class_weight": "balanced", "max_iter": 4000},
    },
    {
        "name": "LogReg C=6 w(1,3)",
        "justification": "Word trigrams capture longer RTL patterns (e.g., 'always @( posedge clk)'); char up to 7 for wider subword coverage.",
        "preprocessing": "diff-context 12-line windows; word 1-3 TF-IDF; char 3-7 TF-IDF; 49 static metrics",
        "word_range": (1, 3),
        "char_range": (3, 7),
        "char_analyzer": "char",
        "hyperparameters": {"C": 6.0, "solver": "liblinear", "class_weight": "balanced", "max_iter": 4000},
    },
    {
        "name": "LogReg C=10 w(1,3)",
        "justification": "Wider n-grams with weaker regularization; cross of best C and best ngram candidates.",
        "preprocessing": "diff-context 12-line windows; word 1-3 TF-IDF; char 3-7 TF-IDF; 49 static metrics",
        "word_range": (1, 3),
        "char_range": (3, 7),
        "char_analyzer": "char",
        "hyperparameters": {"C": 10.0, "solver": "liblinear", "class_weight": "balanced", "max_iter": 4000},
    },
]

historical_experiment_log = [
    {
        "iteration": 0,
        "model": "Calibrated LinearSVC TFIDF+Static",
        "preprocessing": "full-file normalized RTL; word 1-2 TF-IDF; char_wb 3-5 TF-IDF; static metrics",
        "hyperparameters": "LinearSVC C=1.0, sigmoid calibration cv=3",
        "validation_metric": 0.5239468452130008,
        "result_vs_previous_best": "baseline",
        "justification": "Original cleaned notebook baseline before improvement work.",
    },
    {
        "iteration": 1,
        "model": "LinearSVC rich full-file C=0.05",
        "preprocessing": "full-file normalized RTL; richer word/operator tokens; char 3-6 TF-IDF; static metrics",
        "hyperparameters": "LinearSVC C=0.05, class_weight=balanced",
        "validation_metric": 0.4791,
        "result_vs_previous_best": "-0.0448 vs baseline; rejected",
        "justification": "Tested whether richer full-file text features solve the signal dilution problem; they did not.",
    },
    {
        "iteration": 2,
        "model": "LinearSVC diff-context C=0.5",
        "preprocessing": "changed before/after context; word 1-3 TF-IDF; char 3-6 TF-IDF; static metrics",
        "hyperparameters": "LinearSVC C=0.5, class_weight=balanced",
        "validation_metric": 0.603296,
        "result_vs_previous_best": "+0.0793 vs baseline; strong but no probability output and convergence warning",
        "justification": "Focused the representation on changed code around fixes, addressing full-file signal dilution.",
    },
    {
        "iteration": 3,
        "model": "LogReg diff-context C=4",
        "preprocessing": "changed before/after context; word 1-3 TF-IDF; char 3-6 TF-IDF; static metrics",
        "hyperparameters": "LogisticRegression C=4, solver=liblinear, class_weight=balanced",
        "validation_metric": 0.600815,
        "result_vs_previous_best": "-0.0025 vs LinearSVC, +0.0769 vs baseline; kept for probability-compatible inference",
        "justification": "Nearly matched LinearSVC while producing stable probabilities for thresholding and dashboard display.",
    },
    {
        "iteration": 4,
        "model": "LogReg DiffContext C=3",
        "preprocessing": "diff-context 8-line windows; word 1-2 TF-IDF; char 3-6 TF-IDF; static metrics",
        "hyperparameters": "LogisticRegression C=3, solver=liblinear, class_weight=balanced",
        "validation_metric": 0.6044411960948574,
        "result_vs_previous_best": "+0.0011 vs previous best 0.6033",
        "justification": "Checked lower regularization near the best region; strongest test macro-F1 but lower validation metric than C=6.",
    },
    {
        "iteration": 5,
        "model": "LogReg DiffContext C=6",
        "preprocessing": "diff-context 8-line windows; word 1-2 TF-IDF; char 3-6 TF-IDF; static metrics",
        "hyperparameters": "LogisticRegression C=6, solver=liblinear, class_weight=balanced",
        "validation_metric": 0.6097211611917495,
        "result_vs_previous_best": "+0.0053 vs previous best 0.6044",
        "justification": "Best validation macro-F1 found in tuning; selected as final model.",
    },
    {
        "iteration": 6,
        "model": "LogReg DiffContext C=8",
        "preprocessing": "diff-context 8-line windows; word 1-3 TF-IDF; char 3-6 TF-IDF; static metrics",
        "hyperparameters": "LogisticRegression C=8, solver=liblinear, class_weight=balanced",
        "validation_metric": 0.6006911403816297,
        "result_vs_previous_best": "-0.0090 vs previous best 0.6097",
        "justification": "Probed weaker regularization; rejected because validation metric fell.",
    },
]


def positive_probabilities(model, X):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        pos_idx = classes.index(1) if 1 in classes else -1
        return proba[:, pos_idx]
    scores = model.decision_function(X)
    scores = np.asarray(scores, dtype=float)
    return 1.0 / (1.0 + np.exp(-scores))


def choose_threshold(y_true, probabilities):
    thresholds = np.linspace(0.05, 0.95, 181)
    best = {"threshold": 0.5, "macro_f1": -1.0, "positive_f1": -1.0}
    for threshold in thresholds:
        pred = (probabilities >= threshold).astype(int)
        macro_f1 = f1_score(y_true, pred, average="macro", zero_division=0)
        positive_f1 = f1_score(y_true, pred, pos_label=1, zero_division=0)
        if (macro_f1, positive_f1) > (best["macro_f1"], best["positive_f1"]):
            best = {
                "threshold": float(threshold),
                "macro_f1": float(macro_f1),
                "positive_f1": float(positive_f1),
            }
    return best


def binary_metrics(y_true, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        pred,
        labels=[0, 1],
        zero_division=0,
    )
    out = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "clean_precision": float(precision[0]),
        "clean_recall": float(recall[0]),
        "clean_f1": float(f1[0]),
        "bug_precision": float(precision[1]),
        "bug_recall": float(recall[1]),
        "bug_f1": float(f1[1]),
        "clean_support": int(support[0]),
        "bug_support": int(support[1]),
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, probabilities))
        out["pr_auc"] = float(average_precision_score(y_true, probabilities))
    else:
        out["roc_auc"] = np.nan
        out["pr_auc"] = np.nan
    return out


candidate_state = {}
val_rows = []
experiment_rows = list(historical_experiment_log)
previous_best = max(row["validation_metric"] for row in experiment_rows)
next_iteration = max(row["iteration"] for row in experiment_rows) + 1


def _train_and_evaluate(name, pipeline, justification, preprocessing, hyperparameters_str):
    global previous_best, next_iteration
    print(f"\n  Training {name}...")
    pipeline.fit(X_train, y_train)
    val_prob = positive_probabilities(pipeline, X_val)
    threshold_info = choose_threshold(y_val, val_prob)
    val_metrics = binary_metrics(y_val, val_prob, threshold_info["threshold"])
    candidate_state[name] = {
        "pipeline": pipeline,
        "threshold": threshold_info["threshold"],
        "val_prob": val_prob,
        "val_metrics": val_metrics,
        "config": {"name": name, "justification": justification, "preprocessing": preprocessing,
                   "hyperparameters": hyperparameters_str},
    }
    val_rows.append({"model": name, **val_metrics})
    delta = val_metrics["macro_f1"] - previous_best
    experiment_rows.append({
        "iteration": next_iteration,
        "model": name,
        "preprocessing": preprocessing,
        "hyperparameters": hyperparameters_str,
        "validation_metric": val_metrics["macro_f1"],
        "result_vs_previous_best": f"{delta:+.4f} vs previous best {previous_best:.4f}",
        "justification": justification,
    })
    previous_best = max(previous_best, val_metrics["macro_f1"])
    next_iteration += 1
    print(
        f"    val macro-F1={val_metrics['macro_f1']:.4f}, "
        f"bug F1={val_metrics['bug_f1']:.4f}, threshold={threshold_info['threshold']:.3f}"
    )
    return pipeline


# ── Candidate 1: LogReg TF-IDF + numeric (existing best) ─────────────────────
for config in candidate_configs:
    logreg_pipe = Pipeline([
        ("features", make_text_numeric_preprocessor(
            word_range=config["word_range"],
            char_range=config["char_range"],
            char_analyzer=config["char_analyzer"],
        )),
        ("model", LogisticRegression(
            C=config["hyperparameters"]["C"],
            class_weight=config["hyperparameters"]["class_weight"],
            solver=config["hyperparameters"]["solver"],
            max_iter=config["hyperparameters"]["max_iter"],
            random_state=RANDOM_STATE,
        )),
    ])
    _train_and_evaluate(
        name=config["name"],
        pipeline=logreg_pipe,
        justification=config["justification"],
        preprocessing=config["preprocessing"],
        hyperparameters_str=json.dumps(config["hyperparameters"], sort_keys=True),
    )

# ── Candidate N+1: CalibratedLinearSVC (isotonic, 5-fold) ────────────────────
# LinearSVC historically achieves the best class separation; isotonic calibration
# over 5 folds gives more reliable probabilities than sigmoid.
lsvc_pipe = Pipeline([
    ("features", make_text_numeric_preprocessor(word_range=(1, 2), char_range=(3, 6))),
    ("model", CalibratedClassifierCV(
        LinearSVC(C=0.5, class_weight="balanced", max_iter=6000, random_state=RANDOM_STATE),
        cv=5, method="isotonic",
    )),
])
_train_and_evaluate(
    name="CalibLinearSVC C=0.5 isotonic",
    pipeline=lsvc_pipe,
    justification="LinearSVC with 5-fold isotonic calibration; historically best separator on diff-context features.",
    preprocessing="diff-context 12-line windows; word 1-2 TF-IDF; char 3-6 TF-IDF; 49 static metrics",
    hyperparameters_str='{"C": 0.5, "calibration": "isotonic", "cv": 5}',
)

# ── Candidate N+2: HistGradientBoosting on numeric features only ──────────────
hgbt_pipe = Pipeline([
    ("features", make_numeric_only_preprocessor()),
    ("model", HistGradientBoostingClassifier(
        max_iter=600,
        max_depth=7,
        learning_rate=0.04,
        min_samples_leaf=18,
        l2_regularization=0.15,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )),
])
_train_and_evaluate(
    name="HistGBT Numeric-Only",
    pipeline=hgbt_pipe,
    justification="Gradient-boosted trees on RTL static metrics; complements the text model with structured feature learning.",
    preprocessing="numeric RTL static metrics; no text features",
    hyperparameters_str='{"max_iter": 600, "max_depth": 7, "learning_rate": 0.04, "min_samples_leaf": 18}',
)

# ── Candidate N+3: Soft-voting ensemble (best text model + HistGBT numeric) ───
logreg_names = {c["name"] for c in candidate_configs} | {"CalibLinearSVC C=0.5 isotonic"}
best_text_name = max(logreg_names, key=lambda n: candidate_state[n]["val_metrics"]["macro_f1"])
print(f"\n  Building ensemble on top of best text model: {best_text_name}")
ensemble_pipe = VotingClassifier(
    estimators=[
        ("text_model", clone(candidate_state[best_text_name]["pipeline"])),
        ("numeric_hgbt", clone(hgbt_pipe)),
    ],
    voting="soft",
    weights=[0.65, 0.35],
)
_train_and_evaluate(
    name="SoftVoting BestText+HistGBT",
    pipeline=ensemble_pipe,
    justification=f"Soft-voting ensemble: best text model ({best_text_name}) 65% + HistGBT numeric 35%.",
    preprocessing="diff-context TF-IDF + numeric metrics (ensemble)",
    hyperparameters_str='{"weights": [0.65, 0.35], "voting": "soft"}',
)

val_results = pd.DataFrame(val_rows).sort_values(["pr_auc", "roc_auc"], ascending=False).reset_index(drop=True)
best_name = str(val_results.iloc[0]["model"])
best_pipeline = candidate_state[best_name]["pipeline"]
best_threshold = float(candidate_state[best_name]["threshold"])
best_config = candidate_state[best_name]["config"]

experiment_log = pd.DataFrame(experiment_rows)
experiment_log.to_csv(f"{OUTPUT_DIR}/task0_code_only_experiment_log.csv", index=False)
val_results.to_csv(f"{OUTPUT_DIR}/task0_code_only_validation_results.csv", index=False)

print("\n  Experiment log:")
print(experiment_log[["iteration", "model", "validation_metric", "result_vs_previous_best"]].round(4).to_string(index=False))
print("\n  Validation results:")
print(val_results.round(4).to_string(index=False))
print(f"\n  *** BEST MODEL: {best_name} ***")
print(f"  Best validation macro-F1: {val_results.iloc[0]['macro_f1']:.4f}")
print(f"  Frozen threshold from validation: {best_threshold:.3f}")
print(f"  Best hyperparameters: {best_config['hyperparameters']}")


# %% Notebook cell 19
# =============================================================================
# STEP 6: HELD-OUT TEST EVALUATION
# =============================================================================
print("\n[STEP 6] Evaluating selected model on held-out test set...")

test_rows = []
for name, state in candidate_state.items():
    test_prob = positive_probabilities(state["pipeline"], X_test)
    test_metrics = binary_metrics(y_test, test_prob, state["threshold"])
    test_rows.append({"model": name, **test_metrics})

test_results = pd.DataFrame(test_rows).sort_values(["macro_f1", "bug_f1"], ascending=False).reset_index(drop=True)
test_results.to_csv(f"{OUTPUT_DIR}/task0_code_only_test_results.csv", index=False)

best_test_prob = positive_probabilities(best_pipeline, X_test)
best_test_pred = (best_test_prob >= best_threshold).astype(int)
best_test_metrics = binary_metrics(y_test, best_test_prob, best_threshold)

print("\n  Test results with validation-frozen thresholds:")
print(test_results.round(4).to_string(index=False))
print(f"\n  Detailed report for selected model ({best_name}):")
print(classification_report(y_test, best_test_pred, target_names=["clean", "buggy"], zero_division=0))

SAVE_DIAGNOSTIC_PLOTS = False
if SAVE_DIAGNOSTIC_PLOTS:
    cm = confusion_matrix(y_test, best_test_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["clean", "buggy"], yticklabels=["clean", "buggy"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Code-only bug presence confusion matrix\n{best_name}")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/task0_code_only_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    prob_true, prob_pred = calibration_curve(y_test, best_test_prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(prob_pred, prob_true, marker="o", label=best_name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", alpha=0.6, label="perfect calibration")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed bug rate")
    ax.set_title("Calibration curve")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/task0_code_only_calibration_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
else:
    print("  Skipping optional diagnostic plots; metrics and model artifact will still be saved.")


# %% Notebook cell 21
# =============================================================================
# STEP 7: REPO/FILE-FAMILY HOLDOUT DIAGNOSTIC
# =============================================================================
print("\n[STEP 7] Running repo/file-family holdout diagnostic...")


def choose_holdout_group(data):
    for col in ["repo_name", "file_family"]:
        counts = data[col].fillna("unknown").value_counts()
        for group_name, count in counts.items():
            if group_name == "unknown" or count < 100:
                continue
            holdout = data[data[col] == group_name]
            rest = data[data[col] != group_name]
            if holdout["label"].nunique() == 2 and rest["label"].nunique() == 2:
                return col, group_name
    return None, None


holdout_col, holdout_group = choose_holdout_group(bug_binary)
holdout_summary = []
if holdout_col is None:
    print("  Skipped: no repo/file-family group had enough two-class samples.")
else:
    holdout_train = bug_binary[bug_binary[holdout_col] != holdout_group].reset_index(drop=True)
    holdout_test = bug_binary[bug_binary[holdout_col] == holdout_group].reset_index(drop=True)
    diagnostic_model = clone(best_pipeline)
    diagnostic_model.fit(holdout_train[FEATURE_COLUMNS], holdout_train["label"].astype(int).values)
    holdout_prob = positive_probabilities(diagnostic_model, holdout_test[FEATURE_COLUMNS])
    holdout_metrics = binary_metrics(
        holdout_test["label"].astype(int).values,
        holdout_prob,
        best_threshold,
    )
    holdout_summary = [{
        "holdout_column": holdout_col,
        "holdout_group": holdout_group,
        "train_rows": len(holdout_train),
        "holdout_rows": len(holdout_test),
        **holdout_metrics,
    }]
    print(f"  Held out {holdout_col}={holdout_group!r}: {len(holdout_test)} rows")
    print(pd.DataFrame(holdout_summary).round(4).to_string(index=False))

pd.DataFrame(holdout_summary).to_csv(f"{OUTPUT_DIR}/task0_code_only_holdout_diagnostic.csv", index=False)


# %% Notebook cell 23
# =============================================================================
# STEP 8: SAVE SINGLE INFERENCE ARTIFACT
# =============================================================================
print("\n[STEP 8] Saving inference artifact...")

artifact = {
    "model_version": MODEL_VERSION,
    "model_name": best_name,
    "pipeline": best_pipeline,
    "threshold": best_threshold,
    "feature_columns": FEATURE_COLUMNS,
    "text_feature": TEXT_FEATURE,
    "numeric_features": NUMERIC_FEATURES,
    "training_representation": "diff_context_12_lines_12000_chars",
    "best_hyperparameters": best_config["hyperparameters"],
    "best_preprocessing": best_config["preprocessing"],
    "cleaning_stats": cleaning_stats,
    "experiment_log": experiment_log.to_dict(orient="records"),
    "validation_results": val_results.to_dict(orient="records"),
    "selected_test_metrics": best_test_metrics,
}

artifact_path = f"{OUTPUT_DIR}/task0_code_only_bug_presence_artifact.pkl"
with open(artifact_path, "wb") as f:
    pickle.dump(artifact, f)

with open(f"{OUTPUT_DIR}/task0_code_only_bug_presence_summary.json", "w") as f:
    json.dump({
        "model_version": MODEL_VERSION,
        "model_name": best_name,
        "threshold": best_threshold,
        "best_hyperparameters": best_config["hyperparameters"],
        "best_preprocessing": best_config["preprocessing"],
        "cleaning_stats": cleaning_stats,
        "selected_test_metrics": best_test_metrics,
        "feature_columns": FEATURE_COLUMNS,
        "text_feature": TEXT_FEATURE,
    }, f, indent=2)

print(f"  Saved: {artifact_path}")


# %% Notebook cell 25
# =============================================================================
# STEP 9: INFERENCE API USED BY NOTEBOOK, LLM CELL, AND DASHBOARD
# =============================================================================
BUG_PRESENCE_ARTIFACT = artifact


def make_inference_frame(verilog_code, numeric_features=None, text_feature=None):
    numeric_features = numeric_features or NUMERIC_FEATURES
    text_feature = text_feature or TEXT_FEATURE
    features = extract_code_metrics(verilog_code)
    row = {text_feature: normalize_verilog_code(verilog_code)}
    for feature in numeric_features:
        row[feature] = features.get(feature, 0)
    return pd.DataFrame([row]), features


def predict_bug_presence(verilog_code, artifact_obj=None):
    """Code-only inference API for pasted/uploaded RTL."""
    artifact_obj = artifact_obj or globals().get("BUG_PRESENCE_ARTIFACT")
    if artifact_obj is None:
        with open(f"{OUTPUT_DIR}/task0_code_only_bug_presence_artifact.pkl", "rb") as f:
            artifact_obj = pickle.load(f)
    numeric_features = artifact_obj["numeric_features"]
    text_feature = artifact_obj.get("text_feature", "code_focus")
    X_one, features = make_inference_frame(verilog_code, numeric_features, text_feature)
    probability = float(positive_probabilities(artifact_obj["pipeline"], X_one)[0])
    threshold = float(artifact_obj["threshold"])
    return {
        "bug_present": bool(probability >= threshold),
        "bug_probability": round(probability, 4),
        "threshold": round(threshold, 4),
        "features": features,
        "model_version": artifact_obj["model_version"],
        "model_name": artifact_obj["model_name"],
    }


def predict_bug_risk(verilog_code):
    """Compatibility shim for the LLM cell's ML screening block."""
    presence = predict_bug_presence(verilog_code)
    return {
        "risk_level": "High" if presence["bug_present"] else "Low",
        "risk_probability": presence["bug_probability"],
        "bug_type_prediction": "code_only_presence",
        "fix_size_estimate": 0.0,
        "features": presence["features"],
    }


# %% Notebook cell 27
# =============================================================================
# STEP 10: MANUAL SMOKE TESTS
# =============================================================================
print("\n[STEP 10] Manual smoke tests...")

clean_alu = """
module clean_alu(input [7:0] a, b, input [1:0] op, output reg [7:0] result);
  always @(*) begin
    case(op)
      2'b00: result = a + b;
      2'b01: result = a - b;
      2'b10: result = a & b;
      default: result = 8'b0;
    endcase
  end
endmodule
"""

missing_default_alu = """
module buggy_alu(input [7:0] a, b, input [1:0] op, output reg [7:0] result);
  always @(*) begin
    case(op)
      2'b00: result = a + b;
      2'b01: result = a - b;
      2'b10: result = a & b;
    endcase
  end
endmodule
"""

missing_else_seq = """
module buggy_seq(input clk, input rst_n, input en, output reg [3:0] count);
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n)
      count <= 4'd0;
    if (en)
      count <= count + 1'b1;
  end
endmodule
"""

smoke_cases = {
    "clean_alu": clean_alu,
    "missing_default_alu": missing_default_alu,
    "missing_else_seq": missing_else_seq,
}
smoke_results = []
for name, code in smoke_cases.items():
    result = predict_bug_presence(code)
    smoke_results.append({"case": name, **{k: v for k, v in result.items() if k != "features"}})

smoke_df = pd.DataFrame(smoke_results)
print(smoke_df.to_string(index=False))
smoke_df.to_csv(f"{OUTPUT_DIR}/task0_code_only_smoke_tests.csv", index=False)

clean_prob = float(smoke_df.loc[smoke_df["case"] == "clean_alu", "bug_probability"].iloc[0])
missing_default_prob = float(smoke_df.loc[smoke_df["case"] == "missing_default_alu", "bug_probability"].iloc[0])
if missing_default_prob <= clean_prob:
    print("  WARNING: missing_default_alu did not score higher than clean_alu. Inspect training data/features.")
else:
    print("  Smoke check passed: missing_default_alu scores higher than clean_alu.")

print("\n" + "=" * 70)
print("  CODE-ONLY BUG PRESENCE PIPELINE COMPLETE")
print("=" * 70)
print(f"""
  Raw records:                 {len(df_raw)}
  Cleaned binary samples:       {len(bug_binary)}
  Selected model:               {best_name}
  Validation threshold:          {best_threshold:.3f}
  Test macro-F1:                {best_test_metrics['macro_f1']:.4f}
  Test bug precision/recall/F1: {best_test_metrics['bug_precision']:.4f} / {best_test_metrics['bug_recall']:.4f} / {best_test_metrics['bug_f1']:.4f}
  Test ROC-AUC / PR-AUC:        {best_test_metrics['roc_auc']:.4f} / {best_test_metrics['pr_auc']:.4f}
  Artifact:                     {artifact_path}
""")


# %% Notebook cell 30
import os
import re
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("  LLM PIPELINE: RAG + Groq (FREE & FAST)")
print("=" * 70)


# %% Notebook cell 32
# =============================================================================
# STEP 1: SET YOUR GROQ API KEY
# =============================================================================

API_KEY = get_secret("GROQ_API_KEY") or ""
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

if not API_KEY:
    print("\n  ⚠ API key not set!")
    print("  1. Go to: https://console.groq.com")
    print("  2. Sign up (free, no credit card)")
    print("  3. API Keys → Create API Key")
    print("  4. In your shell, run: export GROQ_API_KEY='your_key_here'")
    API_READY = False
else:
    from groq import Groq
    client = Groq(api_key=API_KEY)
    API_READY = True
    print(f"\n  Groq configured: {MODEL}")


# %% Notebook cell 34
# =============================================================================
# STEP 2: BUILD RAG INDEX
# =============================================================================
print("\n[STEP 2] Building RAG index...")

try:
    _ = df_raw.shape
    print(f"  Dataset: {len(df_raw)} records")
except NameError:
    raise RuntimeError("df_raw not found! Run the local dataset loading cell first.")

rag_docs = []
rag_metadata = []

for idx, row in df_raw.iterrows():
    doc_text = str(row.get('commit_message', ''))
    if pd.notna(row.get('pull_title')):
        doc_text += ' ' + str(row['pull_title'])
    if pd.notna(row.get('Issue title')):
        doc_text += ' ' + str(row['Issue title'])
    if pd.notna(row.get('filename')):
        doc_text += ' ' + str(row['filename'])
    doc_text += ' ' + str(row.get('before', ''))[:500]

    rag_docs.append(doc_text)
    rag_metadata.append({
        'idx': idx,
        'filename': str(row.get('filename', 'unknown')),
        'commit_message': str(row.get('commit_message', ''))[:200],
        'before': str(row.get('before', '')),
        'after': str(row.get('after', '')),
    })

tfidf = TfidfVectorizer(max_features=10000, stop_words='english',
                         ngram_range=(1, 2), min_df=2, max_df=0.95)
tfidf_matrix = tfidf.fit_transform(rag_docs)
print(f"  ✓ RAG index: {tfidf_matrix.shape[0]} docs, {tfidf_matrix.shape[1]} features")


# %% Notebook cell 36
# =============================================================================
# STEP 3: RAG RETRIEVAL
# =============================================================================

def retrieve_similar_bugs(query_code, top_k=3):
    """Find most similar bug-fix examples from dataset."""
    query_vec = tfidf.transform([query_code])
    sims = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_idx = sims.argsort()[-top_k:][::-1]

    return [{
        'filename': rag_metadata[i]['filename'],
        'commit_message': rag_metadata[i]['commit_message'],
        'before_snippet': rag_metadata[i]['before'][:300],
        'after_snippet': rag_metadata[i]['after'][:300],
        'similarity': float(sims[i]),
    } for i in top_idx]


# %% Notebook cell 38
# =============================================================================
# STEP 4: GROQ API CALL
# =============================================================================

SYSTEM_PROMPT = """You are an expert hardware verification engineer specializing in Verilog and SystemVerilog RTL debugging. You analyze RTL code for functional bugs and suggest fixes. Be precise and concise."""

def build_prompt(buggy_code, examples):
    """Build analysis prompt with RAG context."""
    ex_text = ""
    for i, ex in enumerate(examples, 1):
        ex_text += f"""
Example {i} ({ex['filename']}):
  Bug: {ex['commit_message'][:150]}
  Before: {ex['before_snippet'][:150]}
  After:  {ex['after_snippet'][:150]}
"""
    return f"""Analyze this Verilog code for bugs. Here are similar bugs from real projects:
{ex_text}

Code to analyze:
```verilog
{buggy_code}
```

Respond in this EXACT format:

BUGS_FOUND: <number>

BUG 1:
LINE: <line number>
TYPE: <missing_default|missing_else|latch_inferred|reset_issue|wrong_condition|width_mismatch|wrong_assignment|timing_issue|other>
DESCRIPTION: <one sentence>
SEVERITY: <Critical|Major|Minor>
FIX: <corrected code line>
EXPLANATION: <one sentence>

FULL_FIXED_CODE:
```verilog
<complete corrected module>
```

SUMMARY: <one sentence>"""


def call_groq(prompt, max_retries=3):
    """Call Groq API with retry logic."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=2000,
                temperature=0.1,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            err = str(e)
            if '429' in err or 'rate' in err.lower():
                wait = (attempt + 1) * 10
                print(f"    Rate limited. Waiting {wait}s... (attempt {attempt+1}/{max_retries})")
                time.sleep(wait)
            else:
                print(f"    Error: {err[:100]}")
                raise
    return "ERROR: Max retries reached."


# %% Notebook cell 40
# =============================================================================
# STEP 5: RESPONSE PARSER
# =============================================================================

def parse_response(raw):
    """Parse LLM response into structured dict."""
    result = {"bugs_found": 0, "bugs": [], "full_fixed_code": "", "summary": "", "raw_response": raw}

    m = re.search(r'BUGS_FOUND:\s*(\d+)', raw)
    if m: result["bugs_found"] = int(m.group(1))

    blocks = re.findall(r'BUG\s*\d+:\s*\n(.*?)(?=BUG\s*\d+:|FULL_FIXED_CODE|$)', raw, re.DOTALL)
    for block in blocks:
        bug = {}
        for field, pat in [('line','LINE'), ('type','TYPE'), ('description','DESCRIPTION'),
                           ('severity','SEVERITY'), ('fix','FIX'), ('explanation','EXPLANATION')]:
            match = re.search(rf'{pat}:\s*(.+)', block)
            if match: bug[field] = match.group(1).strip()
        if bug: result["bugs"].append(bug)

    if result["bugs"]:
        result["bugs_found"] = max(result["bugs_found"], len(result["bugs"]))

    m = re.search(r'FULL_FIXED_CODE:.*?```(?:verilog)?\n(.*?)```', raw, re.DOTALL)
    if m: result["full_fixed_code"] = m.group(1).strip()

    m = re.search(r'SUMMARY:\s*(.+)', raw)
    if m: result["summary"] = m.group(1).strip()

    return result


# %% Notebook cell 42
# =============================================================================
# STEP 6: MAIN ANALYSIS FUNCTION
# =============================================================================

def analyze_code(verilog_code, top_k=3):
    """Full RAG + LLM pipeline."""
    if not API_READY:
        print("  ✗ Set your Groq API key first!")
        return {"error": "API key not configured"}

    print(f"  Analyzing ({len(verilog_code.splitlines())} lines)...")

    # RAG retrieval
    similar = retrieve_similar_bugs(verilog_code, top_k=top_k)
    for i, ex in enumerate(similar):
        print(f"    RAG {i+1}: {ex['filename'][:50]} (sim: {ex['similarity']:.3f})")

    # Call Groq
    prompt = build_prompt(verilog_code, similar)
    print(f"  → Calling Groq ({MODEL})...")
    start = time.time()
    raw = call_groq(prompt)
    elapsed = time.time() - start
    print(f"  → Done in {elapsed:.1f}s")

    # Parse
    result = parse_response(raw)
    result["retrieved_examples"] = similar
    result["model"] = f"groq/{MODEL}"
    result["inference_time_sec"] = round(elapsed, 1)
    result["input_code"] = verilog_code

    # ML assessment
    try:
        ml = predict_bug_risk(verilog_code)
        result["ml_risk_level"] = ml['risk_level']
        result["ml_risk_probability"] = ml['risk_probability']
        result["ml_bug_type"] = ml['bug_type_prediction']
        result["ml_fix_size"] = ml['fix_size_estimate']
    except NameError:
        result["ml_risk_level"] = "N/A"

    print(f"  ✓ Found {result['bugs_found']} bug(s)")
    return result


# %% Notebook cell 44
# =============================================================================
# STEP 7: PRETTY PRINTER
# =============================================================================

def print_result(result):
    """Pretty-print analysis result."""
    if "error" in result:
        print(f"\n  ✗ {result['error']}")
        return

    print("\n" + "=" * 60)
    print(f"  Bug Analysis Report")
    print(f"  Model: {result.get('model', '?')} | Time: {result.get('inference_time_sec', 0)}s")
    print("=" * 60)

    if result.get('ml_risk_level') and result['ml_risk_level'] != 'N/A':
        print(f"\n  ML Screening:")
        print(f"    Risk:     {result['ml_risk_level']} ({result.get('ml_risk_probability', 0):.1%})")
        print(f"    Bug Type: {result.get('ml_bug_type', '?')}")
        print(f"    Fix Size: ~{result.get('ml_fix_size', '?')} lines")

    if result.get('retrieved_examples'):
        print(f"\n  Similar Past Bugs (RAG):")
        for i, ex in enumerate(result['retrieved_examples'], 1):
            print(f"    {i}. {ex['filename'][:40]} — {ex['commit_message'][:50]}")

    print(f"\n  LLM Findings ({result.get('bugs_found', 0)} bugs):")
    print("  " + "─" * 50)

    for i, bug in enumerate(result.get('bugs', []), 1):
        print(f"\n  Bug #{i}:")
        for k in ['line', 'type', 'severity', 'description', 'fix', 'explanation']:
            if k in bug:
                print(f"    {k.capitalize():12s}: {bug[k]}")

    if result.get('summary'):
        print(f"\n  Summary: {result['summary']}")

    if result.get('full_fixed_code'):
        lines = result['full_fixed_code'].split('\n')
        print(f"\n  Fixed Code ({len(lines)} lines):")
        print("  " + "─" * 50)
        for l in lines[:20]:
            print(f"    {l}")
        if len(lines) > 20:
            print(f"    ... ({len(lines)} total)")
    print()


# %% Notebook cell 46
RUN_LLM_EXAMPLE = False

if RUN_LLM_EXAMPLE:
    result = analyze_code("""
module clean_alu(input [7:0] a, b, input [1:0] op, output reg [7:0] result);
  always @(*) begin
    case(op)
      2'b00: result = a + b;
      2'b01: result = a - b;
      2'b10: result = a & b;
      default: result = 8'b0;
    endcase
  end
endmodule
""")
    print_result(result)
else:
    print("Set RUN_LLM_EXAMPLE = True to call Groq on the sample RTL.")


# %% Notebook cell 48
from pathlib import Path

APP_PATH = Path("app.py")
if APP_PATH.exists():
    print(f"Found dashboard app: {APP_PATH.resolve()}")
else:
    raise FileNotFoundError("app.py not found next to this notebook.")


# %% Notebook cell 49
LAUNCH_DASHBOARD = False

if LAUNCH_DASHBOARD:
    import subprocess
    import sys
    import time
    from pathlib import Path

    APP_PATH = Path("app.py")
    if not APP_PATH.exists():
        raise FileNotFoundError("app.py not found next to this notebook.")

    cmd = [
        sys.executable, "-m", "streamlit", "run", str(APP_PATH),
        "--server.port=8501",
        "--server.address=localhost",
        "--server.headless=true",
    ]

    streamlit_process = subprocess.Popen(cmd)
    time.sleep(3)

    print("=" * 50)
    print("  Dashboard live at: http://localhost:8501")
    print("  Stop it later with: streamlit_process.terminate()")
    print("=" * 50)
else:
    print("Set LAUNCH_DASHBOARD = True to start Streamlit from the notebook.")
    print("Terminal alternative: streamlit run app.py")

