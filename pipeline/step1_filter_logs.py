"""
Step 1: Filter Loghub datasets for SRE fine-tuning
====================================================
Reads structured CSVs from each dataset folder,
applies dataset-specific filtering logic, and outputs
a single clean combined CSV ready for Q&A generation.

Folder structure expected:
    loghub/
        HDFS/HDFS_2k.log_structured.csv
        Hadoop/Hadoop_2k.log_structured.csv
        Linux/Linux_2k.log_structured.csv
        BGL/BGL_2k.log_structured.csv
        Apache/Apache_2k.log_structured.csv

Usage:
    python step1_filter_logs.py --loghub_dir ./loghub --output_dir ./data/filtered
"""

import os
import argparse
import pandas as pd

# ── Keyword list for content-based filtering ──────────────────────────────────
SRE_KEYWORDS = [
    "error", "fail", "fatal", "denied", "refused",
    "timeout", "unable", "cannot", "invalid", "critical",
    "exception", "crash", "abort", "panic", "unreachable",
    "lost", "corrupt", "mismatch", "overflow", "killed"
]

KEYWORD_PATTERN = "|".join(SRE_KEYWORDS)


# ── Per-dataset configs ───────────────────────────────────────────────────────
DATASETS = {
    "HDFS": {
        "file": "HDFS_2k.log_structured.csv",
        "strategy": "level",                        # filter by Level column
        "levels": ["ERROR", "WARNING", "WARN"],
        "system": "HDFS",
        "description": "Hadoop Distributed File System"
    },
    "Hadoop": {
        "file": "Hadoop_2k.log_structured.csv",
        "strategy": "level",
        "levels": ["ERROR", "WARNING", "WARN", "FATAL"],
        "system": "Hadoop",
        "description": "Hadoop MapReduce"
    },
    "Linux": {
        "file": "Linux_2k.log_structured.csv",
        "strategy": "keyword",                      # Level col is syslog facility, useless
        "levels": [],
        "system": "Linux",
        "description": "Linux system logs (/var/log/messages)"
    },
    "BGL": {
        "file": "BGL_2k.log_structured.csv",
        "strategy": "level",
        "levels": ["ERROR", "WARNING", "WARN", "FATAL", "SEVERE"],
        "system": "BGL",
        "description": "BlueGene/L supercomputer"
    },
    "Apache": {
        "file": "Apache_2k.log_structured.csv",
        "strategy": "level",                        # Apache: ERROR only as confirmed
        "levels": ["ERROR"],
        "system": "Apache",
        "description": "Apache HTTP Server"
    },
}


# ── Helpers ───────────────────────────────────────────────────────────────────
def load_csv(path: str, dataset_name: str) -> pd.DataFrame | None:
    """Load a structured CSV and return a DataFrame or None on failure."""
    if not os.path.exists(path):
        print(f"  [SKIP] File not found: {path}")
        return None
    try:
        df = pd.read_csv(path)
        print(f"  [OK]   Loaded {len(df):,} lines from {dataset_name}")
        return df
    except Exception as e:
        print(f"  [ERR]  Failed to read {path}: {e}")
        return None


def filter_by_level(df: pd.DataFrame, levels: list[str]) -> pd.DataFrame:
    """Keep rows whose Level value is in the allowed list (case-insensitive)."""
    return df[df["Level"].str.upper().isin([l.upper() for l in levels])]


def filter_by_keyword(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows whose Content contains at least one SRE keyword."""
    return df[df["Content"].str.lower().str.contains(KEYWORD_PATTERN, regex=True, na=False)]


def apply_strategy(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    strategy = config["strategy"]
    if strategy == "level":
        return filter_by_level(df, config["levels"])
    elif strategy == "keyword":
        return filter_by_keyword(df)
    elif strategy == "both":
        by_level = filter_by_level(df, config["levels"])
        by_keyword = filter_by_keyword(df)
        return pd.concat([by_level, by_keyword]).drop_duplicates()
    return df


def normalize_columns(df: pd.DataFrame, system: str, description: str) -> pd.DataFrame:
    """
    Standardise to a common schema regardless of source dataset quirks.
    Output columns:
        system, description, level, component, content, event_template
    """
    col_map = {
        # common variants across datasets
        "Level":         "level",
        "level":         "level",
        "Component":     "component",
        "component":     "component",
        "Content":       "content",
        "content":       "content",
        "EventTemplate": "event_template",
        "EventId":       "event_id",
        # BGL-specific: Type gives extra context (RAS, KERNEL, APP etc.)
        "Type":          "log_type",
        # Hadoop-specific: Process column
        "Process":       "component",   # map Process → component for Hadoop
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    # fill missing standard columns
    for col in ["level", "component", "content", "event_template", "log_type"]:
        if col not in df.columns:
            df[col] = ""

    df["system"] = system
    df["description"] = description

    return df[["system", "description", "level", "log_type", "component", "content", "event_template"]]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop empty content rows, strip whitespace, deduplicate."""
    df = df.dropna(subset=["content"])
    df = df[df["content"].str.strip() != ""]
    df["content"] = df["content"].str.strip()
    df = df.drop_duplicates(subset=["content"])
    return df


# ── Main ──────────────────────────────────────────────────────────────────────
def main(loghub_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    all_frames = []

    print("\n📂 Processing Loghub datasets...\n")

    for dataset_name, config in DATASETS.items():
        print(f"▶ {dataset_name} ({config['description']})")
        csv_path = os.path.join(loghub_dir, dataset_name, config["file"])

        df = load_csv(csv_path, dataset_name)
        if df is None:
            continue

        filtered = apply_strategy(df, config)
        print(f"  [FILTER] {len(filtered):,} / {len(df):,} lines kept "
              f"(strategy: {config['strategy']})")

        normalized = normalize_columns(filtered, config["system"], config["description"])
        cleaned = clean(normalized)
        print(f"  [CLEAN]  {len(cleaned):,} unique lines after dedup\n")

        # save per-dataset filtered file
        per_file = os.path.join(output_dir, f"{dataset_name}_filtered.csv")
        cleaned.to_csv(per_file, index=False)

        all_frames.append(cleaned)

    if not all_frames:
        print("❌ No data collected. Check your --loghub_dir path.")
        return

    # ── Combined output ───────────────────────────────────────────────────────
    combined = pd.concat(all_frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["content"])

    combined_path = os.path.join(output_dir, "combined_filtered.csv")
    combined.to_csv(combined_path, index=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("=" * 55)
    print(f"✅ DONE — {len(combined):,} total unique log lines\n")
    print("Breakdown by system:")
    print(combined["system"].value_counts().to_string())
    print(f"\nBreakdown by level:")
    print(combined["level"].value_counts().to_string())
    print(f"\n📄 Combined file → {combined_path}")
    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter Loghub datasets for SRE fine-tuning")
    parser.add_argument("--loghub_dir", type=str, default="./loghub",
                        help="Path to the root loghub folder (contains HDFS/, Hadoop/, etc.)")
    parser.add_argument("--output_dir", type=str, default="./data/filtered",
                        help="Where to write filtered CSVs")
    args = parser.parse_args()
    main(args.loghub_dir, args.output_dir)
