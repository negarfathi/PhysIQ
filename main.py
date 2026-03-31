'''
HOW TO INSTALL:
git clone https://github.com/unl-nimbus-lab/phys.git
cd phys
docker build -t phys_local .
docker run --rm phys_local --help

HOW TO EXECUTE:
cd phys
docker run --rm -v $(pwd):/mnt phys_local /mnt/sample.cpp --print_variable_type
'''



#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fully-automatic pipeline for classifying Phys unit mismatches:
- Run Phys or read existing logs
- Parse to structured rows
- Auto weak-label (no manual labels)
- Featureize (units/op/names/context)
- Train ML classifier (sklearn)
- Evaluate vs Phys baseline (all=Error)
- Save CSV/Excel reports + model + vectorizer

Usage examples:
  # Run Phys on a folder of sources, parse, train, evaluate:
  python phys_auto_pipeline.py \
      --phys-binary ./build/phys \
      --analyze-dir ../data \
      --out-dir ./out

  # Skip running Phys; parse existing raw log(s):
  python phys_auto_pipeline.py \
      --phys-logs ./logs/phys_run1.log ./logs/phys_run2.log \
      --out-dir ./out

  # If you already have a CSV of parsed rows:
  python phys_auto_pipeline.py \
      --parsed-csv ./out/phys_raw_parsed.csv \
      --out-dir ./out
"""
import argparse
import csv
import json
import logging
import os
import pathlib
import re
import sys
import time
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib


# -----------------------------
# Logging
# -----------------------------
def setup_logging(out_dir: pathlib.Path, verbose: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding="utf-8")]
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers
    )
    logging.info("Logging to %s", log_path)


# -----------------------------
# Phys execution
# -----------------------------
def run_phys(phys_binary: pathlib.Path, analyze_dir: pathlib.Path) -> str:
    """
    Runs Phys on a directory. Returns captured stdout string.
    """
    cmd = [str(phys_binary), "--analyze", str(analyze_dir)]
    logging.info("Running Phys: %s", " ".join(cmd))
    t0 = time.time()
    try:
        import subprocess
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    except FileNotFoundError:
        logging.error("Phys binary not found at: %s", phys_binary)
        raise
    dt = time.time() - t0
    logging.info("Phys finished in %.2fs, rc=%s, stdout=%d chars, stderr=%d chars",
                 dt, proc.returncode, len(proc.stdout), len(proc.stderr))
    if proc.stderr:
        logging.debug("Phys stderr (first 2k):\n%s", proc.stderr[:2000])
    return proc.stdout


# -----------------------------
# Parsing Phys logs
# -----------------------------
LINE_PAT = re.compile(
    r"""(?:
            ^File:\s*(?P<file>.+?)\s*$ |
            ^Line\s*(?P<line>\d+):\s*Unit\s*mismatch\s*-\s*
            (?P<var1>[A-Za-z0-9_\.]+)\s*\((?P<unit1>[^)]+)\)\s*
            (?P<opword>assigned\s*to|compared\s*to|added\s*with|subtracted\s*with|multiplied\s*with|divided\s*by)\s*
            (?P<var2>[A-Za-z0-9_\.]+)\s*\((?P<unit2>[^)]+)\)
        )""",
    re.VERBOSE
)

# Heuristic to capture operator, if Phys doesn't print explicit operator inline:
OP_SYNONYMS = {
    "assigned to": "assign",
    "compared to": "compare",
    "added with": "+",
    "subtracted with": "-",
    "multiplied with": "*",
    "divided by": "/"
}


def parse_phys_text_to_rows(texts: List[str]) -> List[Dict[str, Any]]:
    """
    Parse one or more Phys stdout logs into structured rows.
    A row has: file, line, var1, unit1, var2, unit2, op, expr_text
    """
    rows: List[Dict[str, Any]] = []
    current_file = None
    for t in texts:
        for raw in t.splitlines():
            m = LINE_PAT.search(raw)
            if not m:
                continue
            gd = m.groupdict()
            if gd.get("file"):
                current_file = gd["file"].strip()
                continue
            line = gd.get("line")
            var1 = gd.get("var1")
            unit1 = gd.get("unit1")
            var2 = gd.get("var2")
            unit2 = gd.get("unit2")
            opword = gd.get("opword", "").strip().lower()
            op = OP_SYNONYMS.get(opword, "unknown")
            rows.append({
                "file": current_file,
                "line": int(line) if line and line.isdigit() else None,
                "var1": var1,
                "unit1": unit1,
                "var2": var2,
                "unit2": unit2,
                "op": op,
                "expr_text": raw.strip()
            })
    return rows


# -----------------------------
# Weak labeling (fully automatic)
# -----------------------------
def weak_label(row: pd.Series) -> str:
    """
    Fully automatic weak supervision for label:
      - "Ignore" for paradigmatic idioms (differential drive, control approximation, small-angle)
      - "Warning" for unforced mismatches (constant reuse, message abuse/misuse)
      - "Error" otherwise
    This is heuristic, noisy-by-design; the classifier will learn to refine.
    """
    u1 = (row.get("unit1") or "").strip()
    u2 = (row.get("unit2") or "").strip()
    op = (row.get("op") or "").strip()
    v1 = (row.get("var1") or "").lower()
    v2 = (row.get("var2") or "").lower()
    expr = (row.get("expr_text") or "").lower()

    # Normalize unit tokens a bit
    def norm(u: str) -> str:
        return u.replace(" ", "").replace("per", "/").lower()

    nu1, nu2 = norm(u1), norm(u2)

    # --- Paradigmatic (Ignore)
    # Differential drive: combining m/s and rad/s under + or -.
    if op in {"+", "-"} and {nu1, nu2} == {"m/s", "rad/s"}:
        return "Ignore"

    # Control: assigning angle (rad) into angular velocity (rad/s), common in P controllers
    if op == "assign" and ((nu1 == "rad" and nu2 == "rad/s") or (nu2 == "rad" and nu1 == "rad/s")):
        # look for controller hints
        if any(k in expr for k in ["kp", "ki", "kd", "bound", "saturat", "control", "ctrl"]):
            return "Ignore"
        # or variable names suggesting angle error to rate
        if any(k in (v1 + v2) for k in ["angle_err", "theta", "yaw", "phi", "dth", "ang"]):
            return "Ignore"

    # Small-angle: hint when expr mentions small-angle, sin≈theta, etc.
    if "small-angle" in expr or "≈" in expr or "sin(theta)" in expr or "sin" in expr and "theta" in expr:
        return "Ignore"

    # --- Unforced (Warning)
    # Constant reuse: same constant across different unit contexts
    if any(k in (v1 + v2 + expr) for k in ["max_velocity", "maxvel", "vel_max", "limit_vel", "v_limit", "omega_limit"]):
        if nu1 != nu2:
            return "Warning"

    # Message abuse/misuse: pose.position.z or quaternion fields used as angles
    if ("pose.position.z" in (v1 + v2 + expr) or "quaternion" in expr or "quat" in expr) and ("rad" in (nu1 + nu2)):
        return "Warning"

    # Also frequent misuse among Pose/Point/Twist semantic swaps (weak signals)
    if any(tok in (v1 + v2 + expr) for tok in ["twist.angular.z", "twist.linear.x", "pose.position", "pose.orientation"]) and nu1 != nu2:
        return "Warning"

    # --- Everything else: likely an actual bug
    return "Error"


# -----------------------------
# Feature engineering
# -----------------------------
def build_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Adds derived columns and returns (X_df, y_series)
    y_series = weak labels (no manual gold)
    """
    # Primary label from weak supervision
    y = df.apply(weak_label, axis=1)

    # Derived/normalized columns
    def norm_unit(u: Any) -> str:
        if not isinstance(u, str): return "unknown"
        return u.replace(" ", "").replace("per", "/").lower()

    X = df.copy()
    X["unit1_norm"] = df["unit1"].map(norm_unit)
    X["unit2_norm"] = df["unit2"].map(norm_unit)
    X["unit_pair"] = X["unit1_norm"] + "__" + X["unit2_norm"]

    # Variable tokens (names + context text)
    X["var_text"] = (
        X["var1"].astype(str) + " " +
        X["var2"].astype(str) + " " +
        X["expr_text"].astype(str)
    ).str.lower()

    # rudimentary context flags
    X["has_kp"] = X["var_text"].str.contains(r"\bkp\b|control|ctrl|bound|saturat", regex=True)
    X["has_posez"] = X["var_text"].str.contains("pose.position.z")
    X["has_quat"] = X["var_text"].str.contains("quat|quaternion")
    X["has_twist"] = X["var_text"].str.contains("twist.linear|twist.angular")
    X["same_units"] = (X["unit1_norm"] == X["unit2_norm"])

    return X, y


def make_model_pipeline() -> Pipeline:
    """
    Build a sklearn Pipeline with column transforms + classifier.
    """
    cat_cols = ["op", "unit1_norm", "unit2_norm", "unit_pair", "same_units", "has_kp", "has_posez", "has_quat", "has_twist"]
    text_col = "var_text"

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("txt", CountVectorizer(max_features=2000, ngram_range=(1, 2)), text_col)
        ],
        remainder="drop"
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced_subsample"
    )

    pipe = Pipeline([
        ("prep", pre),
        ("clf", clf)
    ])
    return pipe


# -----------------------------
# Evaluation helpers
# -----------------------------
def evaluate_and_report(y_true: pd.Series, y_pred: np.ndarray, tag: str, out_dir: pathlib.Path):
    acc = accuracy_score(y_true, y_pred)
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    logging.info("[%s] acc=%.3f macroP=%.3f macroR=%.3f macroF1=%.3f", tag, acc, pr, rc, f1)
    logging.info("\n[%s] classification_report:\n%s", tag, classification_report(y_true, y_pred, digits=3, zero_division=0))

    # Confusion matrix
    labels = sorted(pd.unique(pd.concat([pd.Series(y_true), pd.Series(y_pred)])))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
    cm_path = out_dir / f"confusion_{tag}.csv"
    cm_df.to_csv(cm_path)
    logging.info("[%s] confusion matrix saved: %s", tag, cm_path)


# -----------------------------
# I/O helpers
# -----------------------------
def save_tables(df_raw: pd.DataFrame, df_pred: pd.DataFrame, out_dir: pathlib.Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = out_dir / "phys_raw_parsed.csv"
    df_raw.to_csv(raw_csv, index=False)
    logging.info("Saved parsed raw rows: %s", raw_csv)

    labeled_csv = out_dir / "phys_labeled_predictions.csv"
    df_pred.to_csv(labeled_csv, index=False)
    logging.info("Saved labeled predictions: %s", labeled_csv)

    try:
        xlsx_path = out_dir / "phys_labeled_predictions.xlsx"
        df_pred.to_excel(xlsx_path, index=False)
        logging.info("Saved Excel report: %s", xlsx_path)
    except Exception as e:
        logging.warning("Excel save skipped (%s). Install openpyxl if needed.", e)


def load_parsed_or_build(phys_binary: Optional[pathlib.Path],
                         analyze_dir: Optional[pathlib.Path],
                         log_paths: List[pathlib.Path],
                         parsed_csv: Optional[pathlib.Path],
                         out_dir: pathlib.Path) -> pd.DataFrame:
    """
    Returns a parsed DataFrame of Phys rows.
    Precedence:
        1) parsed_csv if provided
        2) parse provided phys logs
        3) run Phys if binary+dir provided
    """
    if parsed_csv:
        logging.info("Reading pre-parsed CSV: %s", parsed_csv)
        return pd.read_csv(parsed_csv)

    texts = []
    if log_paths:
        for lp in log_paths:
            logging.info("Reading Phys log: %s", lp)
            texts.append(pathlib.Path(lp).read_text(encoding="utf-8", errors="ignore"))

    if not texts and phys_binary and analyze_dir:
        stdout = run_phys(phys_binary, analyze_dir)
        # Save raw stdout too
        (out_dir / "phys_stdout.log").write_text(stdout, encoding="utf-8")
        texts = [stdout]

    if not texts:
        raise ValueError("No Phys logs or parsed CSV available. Provide --phys-binary+--analyze-dir, or --phys-logs, or --parsed-csv.")

    rows = parse_phys_text_to_rows(texts)
    if not rows:
        logging.warning("No rows parsed from Phys outputs. Check patterns and logs.")
    df = pd.DataFrame(rows)
    return df


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Fully-automatic Phys mismatch classifier pipeline")
    ap.add_argument("--phys-binary", type=pathlib.Path, help="Path to Phys binary (e.g., ./build/phys)")
    ap.add_argument("--analyze-dir", type=pathlib.Path, help="Directory to analyze with Phys")
    ap.add_argument("--phys-logs", type=pathlib.Path, nargs="*", default=[], help="One or more Phys stdout log files to parse")
    ap.add_argument("--parsed-csv", type=pathlib.Path, help="Pre-parsed CSV of rows (skip running/parsing)")

    ap.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output directory for reports/models")
    ap.add_argument("--test-size", type=float, default=0.25, help="Test split size (default 0.25)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--verbose", action="store_true", help="Verbose logging")

    args = ap.parse_args()
    setup_logging(args.out_dir, args.verbose)

    # Load or build parsed rows
    df_raw = load_parsed_or_build(
        phys_binary=args.phys_binary,
        analyze_dir=args.analyze_dir,
        log_paths=args.phys_logs,
        parsed_csv=args.parsed_csv,
        out_dir=args.out_dir
    )

    # Minimal columns sanity
    required = {"file", "line", "var1", "unit1", "var2", "unit2", "op", "expr_text"}
    missing = required - set(df_raw.columns)
    if missing:
        logging.warning("Missing expected columns %s; attempting to fill defaults.", missing)
        for c in missing:
            df_raw[c] = "" if c != "line" else -1

    # Build dataset + weak labels
    X_df, y_weak = build_dataset(df_raw)
    df_raw["weak_label"] = y_weak  # keep for export

    # Baseline: Phys treats all as "Error"
    y_baseline = pd.Series(["Error"] * len(y_weak), index=y_weak.index, name="baseline_label")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_weak, test_size=args.test_size, random_state=args.seed, stratify=y_weak
    )

    # Pipeline
    pipe = make_model_pipeline()

    # Fit
    logging.info("Training classifier on %d samples (test=%d)", len(y_train), len(y_test))
    pipe.fit(X_train, y_train)

    # Predict & Evaluate against weak labels (automatic gold)
    y_pred_test = pipe.predict(X_test)
    evaluate_and_report(y_true=y_test, y_pred=y_pred_test, tag="ML_test_vs_weak", out_dir=args.out_dir)

    # Evaluate baseline vs weak labels on same test set
    y_base_test = pd.Series(["Error"] * len(y_test), index=y_test.index)
    evaluate_and_report(y_true=y_test, y_pred=y_base_test, tag="Baseline_Phys_vs_weak", out_dir=args.out_dir)

    # Apply to all rows for final report
    y_pred_all = pipe.predict(X_df)
    df_pred = df_raw.copy()
    df_pred["pred_label"] = y_pred_all
    df_pred["baseline_label"] = y_baseline
    save_tables(df_raw=df_raw, df_pred=df_pred, out_dir=args.out_dir)

    # Save model
    model_path = args.out_dir / "model_rf.joblib"
    joblib.dump(pipe, model_path)
    logging.info("Saved model: %s", model_path)

    # Summaries
    logging.info("Label distribution (weak):\n%s", y_weak.value_counts())
    logging.info("Prediction distribution:\n%s", pd.Series(y_pred_all).value_counts())


if __name__ == "__main__":
    main()
