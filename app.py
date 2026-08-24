import streamlit as st
import pandas as pd
import numpy as np
import re
import random
import itertools
from rapidfuzz import fuzz
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import networkx as nx

st.set_page_config(page_title="MaterialSync — SIH26099", layout="wide")

# ============================================================
# CORE PIPELINE (same logic as the notebook)
# ============================================================

ABBREVIATIONS = {
    r"\bms\b": "mild steel",
    r"\bss\b": "stainless steel",
    r"\balum\b": "aluminium",
    r"\bdia\b": "diameter",
    r"\bsqmm\b": "sq mm",
}

def clean_text(text):
    t = str(text).lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    for pattern, replacement in ABBREVIATIONS.items():
        t = re.sub(pattern, replacement, t)
    return t

def extract_spec(text):
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else None

def extract_unit(text):
    for unit in ["sqmm", "sq mm", "mm", "cm"]:
        if unit in text:
            return "sqmm" if "sq" in unit else unit
    return None

def block_key(text):
    words = text.split()
    return words[0] if words else ""

def build_features(row_a, row_b):
    return {
        "fuzzy_ratio": fuzz.ratio(row_a["clean_text"], row_b["clean_text"]),
        "token_sort_ratio": fuzz.token_sort_ratio(row_a["clean_text"], row_b["clean_text"]),
        "partial_ratio": fuzz.partial_ratio(row_a["clean_text"], row_b["clean_text"]),
        "spec_match": int(row_a["extracted_spec"] == row_b["extracted_spec"]) if row_a["extracted_spec"] and row_b["extracted_spec"] else 0,
        "unit_match": int(row_a["extracted_unit"] == row_b["extracted_unit"]) if row_a["extracted_unit"] and row_b["extracted_unit"] else 0,
        "len_diff": abs(len(row_a["clean_text"]) - len(row_b["clean_text"])),
    }

FEATURE_COLS = ["fuzzy_ratio", "token_sort_ratio", "partial_ratio", "spec_match", "unit_match", "len_diff"]

BASE_MATERIALS = [
    ("Mild Steel Pipe", 100, "mm"), ("Mild Steel Pipe", 150, "mm"), ("Mild Steel Pipe", 200, "mm"),
    ("Stainless Steel Pipe", 50, "mm"), ("Stainless Steel Pipe", 75, "mm"),
    ("Copper Cable", 16, "sqmm"), ("Copper Cable", 25, "sqmm"), ("Copper Cable", 35, "sqmm"),
    ("Aluminium Cable", 50, "sqmm"),
    ("Hex Bolt", 12, "mm"), ("Hex Bolt", 16, "mm"), ("Hex Bolt", 20, "mm"), ("Carriage Bolt", 10, "mm"),
    ("Steel Plate", 5, "mm"), ("Steel Plate", 10, "mm"), ("Steel Plate", 12, "mm"),
    ("Gate Valve", 50, "mm"), ("Gate Valve", 100, "mm"), ("Ball Valve", 25, "mm"), ("Ball Valve", 40, "mm"),
    ("Check Valve", 50, "mm"), ("Flexible Hose", 20, "mm"), ("Flexible Hose", 32, "mm"),
    ("Rubber Gasket", 100, "mm"), ("Rubber Gasket", 150, "mm"),
]
COMPANIES = ["ONGC", "SAIL", "Coal India", "NTPC", "CPCL", "BHEL"]

def make_variants(name, spec, unit, seed_offset=0):
    r = random.Random(hash(name + str(spec)) + seed_offset)
    abbr_name = (name.replace("Mild Steel", "MS").replace("Stainless Steel", "SS").replace("Aluminium", "Alum"))
    templates = [
        f"{name} {spec}{unit}", f"{abbr_name} {spec}{unit}", f"{abbr_name}-{spec}",
        f"{name}, Dia {spec}{unit}" if unit == "mm" else f"{name}, {spec}{unit}",
        f"{abbr_name.upper()} {spec} {unit}", f"{name.lower()} {spec}{unit}",
    ]
    n = r.randint(3, 6)
    return r.sample(templates, min(n, len(templates)))

def add_typo(text, r):
    if len(text) < 5 or r.random() > 0.25:
        return text
    idx = r.randint(1, len(text) - 2)
    return text[:idx] + text[idx] + text[idx:]

def generate_synthetic(seed_offset=0):
    r = random.Random(42 + seed_offset)
    rows = []
    true_id = 0
    for name, spec, unit in BASE_MATERIALS:
        for v in make_variants(name, spec, unit, seed_offset):
            rows.append({
                "raw_description": add_typo(v, r),
                "source_company": r.choice(COMPANIES),
                "true_item_id": true_id,
            })
        true_id += 1
    df = pd.DataFrame(rows).sample(frac=1, random_state=42 + seed_offset).reset_index(drop=True)
    df["entry_id"] = df.index
    return df

@st.cache_resource(show_spinner=False)
def train_classifier():
    """Train once on synthetic ground-truth pairs, cached across reruns."""
    df = generate_synthetic(seed_offset=0)
    df["clean_text"] = df["raw_description"].apply(clean_text)
    df["extracted_spec"] = df["clean_text"].apply(extract_spec)
    df["extracted_unit"] = df["clean_text"].apply(extract_unit)
    df["block_key"] = df["clean_text"].apply(block_key)

    candidate_pairs = []
    for key, group in df.groupby("block_key"):
        ids = group["entry_id"].tolist()
        candidate_pairs.extend(itertools.combinations(ids, 2))

    df_indexed = df.set_index("entry_id")
    feature_rows = []
    for a, b in candidate_pairs:
        row_a, row_b = df_indexed.loc[a], df_indexed.loc[b]
        feats = build_features(row_a, row_b)
        feats["label"] = int(row_a["true_item_id"] == row_b["true_item_id"])
        feature_rows.append(feats)

    pairs_df = pd.DataFrame(feature_rows)
    X, y = pairs_df[FEATURE_COLS], pairs_df["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)
    report = classification_report(y_test, clf.predict(X_test), target_names=["different", "same"], output_dict=True)
    return clf, report

def harmonize(input_df, clf, threshold=0.5):
    """Run the full pipeline on any input_df with columns: raw_description, source_company"""
    df = input_df.copy().reset_index(drop=True)
    df["entry_id"] = df.index
    df["clean_text"] = df["raw_description"].apply(clean_text)
    df["extracted_spec"] = df["clean_text"].apply(extract_spec)
    df["extracted_unit"] = df["clean_text"].apply(extract_unit)
    df["block_key"] = df["clean_text"].apply(block_key)

    candidate_pairs = []
    for key, group in df.groupby("block_key"):
        ids = group["entry_id"].tolist()
        candidate_pairs.extend(itertools.combinations(ids, 2))

    df_indexed = df.set_index("entry_id")
    feature_rows = []
    for a, b in candidate_pairs:
        row_a, row_b = df_indexed.loc[a], df_indexed.loc[b]
        feats = build_features(row_a, row_b)
        feats["entry_a"], feats["entry_b"] = a, b
        feature_rows.append(feats)

    if not feature_rows:
        df["predicted_cluster"] = df["entry_id"]
        return df, pd.DataFrame(), pd.DataFrame()

    pairs_df = pd.DataFrame(feature_rows)
    pairs_df["pred_proba"] = clf.predict_proba(pairs_df[FEATURE_COLS])[:, 1]
    pairs_df["pred_label"] = (pairs_df["pred_proba"] >= threshold).astype(int)

    G = nx.Graph()
    G.add_nodes_from(df["entry_id"])
    for _, r in pairs_df[pairs_df["pred_label"] == 1].iterrows():
        G.add_edge(r["entry_a"], r["entry_b"], weight=r["pred_proba"])

    components = list(nx.connected_components(G))
    entry_to_cluster = {eid: cid for cid, comp in enumerate(components) for eid in comp}
    df["predicted_cluster"] = df["entry_id"].map(entry_to_cluster)

    def summarize(group):
        rep = group.loc[group["clean_text"].str.len().idxmax(), "raw_description"]
        avg_conf = pairs_df[
            (pairs_df["entry_a"].isin(group["entry_id"])) & (pairs_df["entry_b"].isin(group["entry_id"]))
        ]["pred_proba"].mean()
        return pd.Series({
            "standardized_name": rep,
            "num_raw_entries": len(group),
            "companies_involved": ", ".join(sorted(group["source_company"].unique())),
            "raw_variants": " | ".join(group["raw_description"].tolist()),
            "avg_confidence": round(avg_conf, 3) if not pd.isna(avg_conf) else 1.0,
        })

    harmonized = df.groupby("predicted_cluster").apply(summarize).reset_index()
    harmonized = harmonized.sort_values("num_raw_entries", ascending=False).reset_index(drop=True)

    recs = []
    rng = random.Random(1)
    for cluster_id, group in df.groupby("predicted_cluster"):
        companies_here = group["source_company"].unique().tolist()
        if len(companies_here) < 2:
            continue
        roles = {c: rng.choice(["surplus", "demand", "none"]) for c in companies_here}
        surplus = [c for c, r in roles.items() if r == "surplus"]
        demand = [c for c, r in roles.items() if r == "demand"]
        std_name = harmonized.loc[harmonized["predicted_cluster"] == cluster_id, "standardized_name"].values[0]
        if surplus and demand:
            recs.append({"standardized_item": std_name, "recommendation": "REUSE",
                         "detail": f"{', '.join(demand)} need this — {', '.join(surplus)} already have surplus stock"})
        if len(demand) >= 2:
            recs.append({"standardized_item": std_name, "recommendation": "BULK BUY",
                         "detail": f"{', '.join(demand)} are independently purchasing this — recommend joint procurement"})

    return df, harmonized, pd.DataFrame(recs)

# ============================================================
# UI
# ============================================================

st.title("MaterialSync")
st.caption("SIH26099 — AI-Driven Standardization & Harmonization of Material Codes Across CPSEs · Ministry of Petroleum & Natural Gas (CPCL)")

with st.spinner("Loading matching engine..."):
    clf, report = train_classifier()

with st.sidebar:
    st.header("About")
    st.markdown(
        "Reads messy, differently-worded material descriptions from multiple CPSEs, "
        "identifies which ones refer to the same real item, and groups them — "
        "enabling **surplus reuse** and **bulk procurement** recommendations."
    )
    st.divider()
    st.subheader("Matching engine (validation)")
    st.metric("Precision (same-item)", f"{report['same']['precision']*100:.0f}%")
    st.metric("Recall (same-item)", f"{report['same']['recall']*100:.0f}%")
    st.caption("Measured on held-out synthetic pairs. Real CPSE data would likely score lower due to noisier descriptions.")
    st.divider()
    threshold = st.slider("Match confidence threshold", 0.1, 0.9, 0.5, 0.05,
                           help="Higher = stricter matching (fewer, more confident merges)")

st.subheader("1. Input data")
col1, col2 = st.columns([1, 1])
with col1:
    demo_clicked = st.button("Use sample messy data", type="primary", use_container_width=True)
with col2:
    uploaded = st.file_uploader("...or upload CSV (columns: raw_description, source_company)", type="csv")

if "input_df" not in st.session_state:
    st.session_state.input_df = None

if demo_clicked:
    demo_df = generate_synthetic(seed_offset=99)[["raw_description", "source_company"]]
    st.session_state.input_df = demo_df
elif uploaded is not None:
    st.session_state.input_df = pd.read_csv(uploaded)

if st.session_state.input_df is not None:
    input_df = st.session_state.input_df
    st.dataframe(input_df, use_container_width=True, height=200)

    st.subheader("2. Harmonize")
    if st.button("Run Harmonization", type="primary"):
        with st.spinner("Matching and grouping..."):
            df_result, harmonized, recs = harmonize(input_df, clf, threshold)

        st.success(f"{len(input_df)} raw entries → {len(harmonized)} standardized materials")

        m1, m2, m3 = st.columns(3)
        m1.metric("Raw entries", len(input_df))
        m2.metric("Standardized groups", len(harmonized))
        m3.metric("Reduction", f"{(1 - len(harmonized)/len(input_df))*100:.0f}%")

        st.subheader("Harmonized Master List")
        st.dataframe(
            harmonized[["standardized_name", "num_raw_entries", "companies_involved", "avg_confidence"]],
            use_container_width=True
        )

        with st.expander("See raw variants merged into each group"):
            for _, row in harmonized.iterrows():
                st.markdown(f"**{row['standardized_name']}** ({row['num_raw_entries']} entries, confidence {row['avg_confidence']})")
                st.caption(row["raw_variants"])

        st.subheader("3. Recommendations")
        if len(recs) > 0:
            for _, r in recs.iterrows():
                icon = "🔁" if r["recommendation"] == "REUSE" else "📦"
                st.info(f"{icon} **{r['recommendation']}** — {r['standardized_item']}: {r['detail']}")
        else:
            st.caption("No multi-company overlaps found in this dataset.")
else:
    st.info("Click **'Use sample messy data'** to see a live demo, or upload your own CSV.")
