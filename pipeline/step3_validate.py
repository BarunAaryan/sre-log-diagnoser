"""
Step 3: Validate training data quality
=======================================
Checks the generated JSONL for:
- Schema completeness
- Empty / too-short outputs
- Category and severity distribution
- Sample previews

Usage:
    python step3_validate.py --input ./data/training/sre_training.jsonl
"""

import json
import argparse
import pandas as pd
from collections import Counter

REQUIRED_OUTPUT_KEYS = ["root_cause", "severity", "impact", "suggested_action", "category"]
VALID_SEVERITIES = {"Critical", "High", "Medium", "Low"}
VALID_CATEGORIES = {"network", "storage", "memory", "cpu", "auth", "application", "config", "dependency"}


def validate(input_path: str):
    samples = []
    with open(input_path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                samples.append((i, obj))
            except json.JSONDecodeError:
                print(f"  [ERR] Line {i} is not valid JSON — skipping")

    print(f"\n📊 Loaded {len(samples):,} samples from {input_path}\n")

    issues = []
    severities = []
    categories = []
    systems = []

    for i, s in samples:
        output_str = s.get("output", "")
        try:
            output = json.loads(output_str)
        except:
            issues.append(f"Line {i}: output is not valid JSON")
            continue

        # check required keys
        for key in REQUIRED_OUTPUT_KEYS:
            if key not in output or not output[key]:
                issues.append(f"Line {i}: missing or empty '{key}'")

        # check severity
        sev = output.get("severity", "")
        if sev not in VALID_SEVERITIES:
            issues.append(f"Line {i}: invalid severity '{sev}'")
        else:
            severities.append(sev)

        # check category
        cat = output.get("category", "").lower()
        if cat not in VALID_CATEGORIES:
            issues.append(f"Line {i}: invalid category '{cat}'")
        else:
            categories.append(cat)

        # check root_cause length (too short = low quality)
        rc = output.get("root_cause", "")
        if len(rc) < 20:
            issues.append(f"Line {i}: root_cause too short ({len(rc)} chars)")

        systems.append(s.get("_system", "unknown"))

    # ── Report ────────────────────────────────────────────────────────────────
    print("=" * 55)
    print(f"✅ Valid samples : {len(samples) - len(issues):,}")
    print(f"❌ Issues found  : {len(issues)}")

    if issues:
        print("\nFirst 10 issues:")
        for iss in issues[:10]:
            print(f"  • {iss}")

    print(f"\n📈 Severity distribution:")
    for sev, count in Counter(severities).most_common():
        bar = "█" * (count // max(1, len(severities) // 30))
        print(f"  {sev:<10} {count:>4}  {bar}")

    print(f"\n📂 Category distribution:")
    for cat, count in Counter(categories).most_common():
        bar = "█" * (count // max(1, len(categories) // 30))
        print(f"  {cat:<15} {count:>4}  {bar}")

    print(f"\n🖥️  System distribution:")
    for sys, count in Counter(systems).most_common():
        print(f"  {sys:<12} {count:>4}")

    # ── Preview 2 samples ─────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("🔍 Sample previews (first 2):\n")
    for _, s in samples[:2]:
        print(f"INSTRUCTION: {s['instruction']}")
        print(f"INPUT:\n{s['input']}")
        print(f"OUTPUT:\n{s['output']}")
        print("-" * 40)

    print("=" * 55)
    print(f"\n{'✅ Data looks good! Proceed to fine-tuning.' if len(issues) < len(samples) * 0.05 else '⚠️  More than 5% issues — consider regenerating bad samples.'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="./data/training/sre_training.jsonl")
    args = parser.parse_args()
    validate(args.input)
