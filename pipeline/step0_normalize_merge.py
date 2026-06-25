"""
Step 0: Normalize & Merge all data sources into unified training JSONL
=======================================================================
Handles two input formats:

FORMAT A (GitHub / step2_generate_qa.py output):
  - output field is a JSON string (str)
  - has _system, _level, _category meta fields

FORMAT B (Gemini synthetic data):
  - output field is a JSON object (dict)
  - has system, component, level, log_type, content, event_template at top level
  - input/instruction may or may not be present

Both are normalized into the unified training format:
  {
    "instruction": "...",
    "input": "...",
    "output": "<json string>",   ← always a string
    "_system": "...",
    "_level": "...",
    "_category": "..."
  }

Usage:
    python step0_normalize_merge.py \
        --github_files ./data/raw/github_data.jsonl \
        --gemini_files ./data/raw/gemini_batch1.json ./data/raw/gemini_batch2.json \
        --output ./data/training/sre_training.jsonl

    # Multiple github files also supported:
    --github_files ./data/raw/github1.jsonl ./data/raw/github2.jsonl
"""

import os
import json
import argparse
from pathlib import Path

REQUIRED_OUTPUT_KEYS = {"root_cause", "severity", "impact", "suggested_action", "category"}
VALID_SEVERITIES     = {"Critical", "High", "Medium", "Low"}
VALID_CATEGORIES     = {"network", "storage", "memory", "cpu", "auth",
                        "application", "config", "dependency"}


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> list[dict]:
    """Load a .jsonl file — one JSON object per line."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  [WARN] {path} line {i}: JSON error — {e}")
    return records


def load_json(path: str) -> list[dict]:
    """Load a .json file — either a JSON array or newline-delimited objects."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()

    # try as a JSON array first
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
    except json.JSONDecodeError:
        pass

    # fallback: try line-by-line (some LLMs output one object per line)
    records = []
    for i, line in enumerate(raw.splitlines(), 1):
        line = line.strip().rstrip(",")
        if not line or line in ("{", "}", "[", "]"):
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return records


def load_file(path: str) -> list[dict]:
    ext = Path(path).suffix.lower()
    if ext == ".jsonl":
        return load_jsonl(path)
    return load_json(path)       # .json or anything else


# ── Normalizers ───────────────────────────────────────────────────────────────

def normalize_output(output_field) -> tuple[dict | None, str]:
    """
    Ensure output is a dict regardless of whether it came in as str or dict.
    Returns (parsed_dict, error_message).
    """
    if isinstance(output_field, dict):
        return output_field, ""

    if isinstance(output_field, str):
        clean = output_field.strip()
        # strip markdown fences
        if clean.startswith("```"):
            parts = clean.split("```")
            clean = parts[1] if len(parts) > 1 else clean
            if clean.startswith("json"):
                clean = clean[4:]
            clean = clean.strip()
        try:
            return json.loads(clean), ""
        except json.JSONDecodeError as e:
            return None, str(e)

    return None, f"Unexpected output type: {type(output_field)}"


def normalize_format_a(record: dict) -> dict | None:
    """
    GitHub / step2 format:
      instruction, input, output (str), _system, _level, _category
    """
    output_dict, err = normalize_output(record.get("output", ""))
    if output_dict is None:
        return None

    return {
        "instruction": record.get("instruction", ""),
        "input":       record.get("input", ""),
        "output":      json.dumps(output_dict, indent=2),
        "_system":     record.get("_system", record.get("system", "")),
        "_level":      record.get("_level",  record.get("level", "")),
        "_category":   record.get("_category", output_dict.get("category", "")),
        "_source":     "github",
    }


def normalize_format_b(record: dict) -> dict | None:
    """
    Gemini synthetic format:
      system, component, level, log_type, content, event_template,
      instruction (optional), input (optional), output (dict)
    """
    system    = record.get("system", "")
    component = record.get("component", "")
    level     = record.get("level", "")
    log_type  = record.get("log_type", "")
    content   = record.get("content", "")

    output_dict, err = normalize_output(record.get("output", ""))
    if output_dict is None:
        return None

    # build instruction + input if not already present
    instruction = record.get("instruction") or (
        f"You are an SRE expert. Analyze the following {system} log line and diagnose the issue."
    )
    input_text = record.get("input") or (
        f"System: {system}\n"
        f"Component: {component}\n"
        f"Level: {level}\n"
        + (f"Type: {log_type}\n" if log_type else "")
        + f"Log: {content}"
    )

    return {
        "instruction": instruction,
        "input":       input_text,
        "output":      json.dumps(output_dict, indent=2),
        "_system":     system,
        "_level":      level,
        "_category":   output_dict.get("category", ""),
        "_source":     "gemini",
    }


def detect_and_normalize(record: dict) -> dict | None:
    """Auto-detect format and normalize."""
    # Format B has top-level 'system' and 'content' keys
    if "content" in record and "system" in record:
        return normalize_format_b(record)
    # Format A has '_system' or 'instruction' with no 'content'
    return normalize_format_a(record)


# ── Validation ────────────────────────────────────────────────────────────────

def validate_record(record: dict) -> list[str]:
    """Return list of issues. Empty list = valid."""
    issues = []

    if not record.get("instruction", "").strip():
        issues.append("empty instruction")
    if not record.get("input", "").strip():
        issues.append("empty input")

    try:
        output = json.loads(record.get("output", "{}"))
    except json.JSONDecodeError:
        issues.append("output is not valid JSON string")
        return issues

    for key in REQUIRED_OUTPUT_KEYS:
        if not output.get(key, "").strip():
            issues.append(f"missing/empty '{key}' in output")

    if output.get("severity") not in VALID_SEVERITIES:
        issues.append(f"invalid severity: {output.get('severity')}")

    if output.get("category", "").lower() not in VALID_CATEGORIES:
        issues.append(f"invalid category: {output.get('category')}")

    if len(output.get("root_cause", "")) < 20:
        issues.append("root_cause too short (< 20 chars)")

    return issues


# ── Main ──────────────────────────────────────────────────────────────────────

def main(github_files: list[str], gemini_files: list[str], output_path: str):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    all_records = []

    # load github files
    for path in github_files:
        if not os.path.exists(path):
            print(f"[SKIP] Not found: {path}")
            continue
        raw = load_file(path)
        print(f"[GitHub] {path} → {len(raw)} records loaded")
        all_records.extend(raw)

    # load gemini files
    for path in gemini_files:
        if not os.path.exists(path):
            print(f"[SKIP] Not found: {path}")
            continue
        raw = load_file(path)
        print(f"[Gemini] {path} → {len(raw)} records loaded")
        all_records.extend(raw)

    print(f"\n📦 Total raw records: {len(all_records)}")

    # normalize
    normalized, norm_failed = [], 0
    for r in all_records:
        result = detect_and_normalize(r)
        if result is None:
            norm_failed += 1
        else:
            normalized.append(result)

    print(f"✅ Normalized: {len(normalized)}  |  ❌ Normalize failed: {norm_failed}")

    # deduplicate on input field (last 120 chars as fingerprint)
    seen, deduped = set(), []
    for r in normalized:
        key = r["input"].strip()[-120:]
        if key not in seen:
            seen.add(key)
            deduped.append(r)

    print(f"🔁 After dedup: {len(deduped)}  (removed {len(normalized) - len(deduped)} duplicates)")

    # validate
    valid, invalid = [], []
    for r in deduped:
        issues = validate_record(r)
        if issues:
            invalid.append((r, issues))
        else:
            valid.append(r)

    print(f"✅ Valid: {len(valid)}  |  ⚠️  Invalid: {len(invalid)}")

    if invalid:
        print("\nFirst 5 invalid records:")
        for r, issues in invalid[:5]:
            print(f"  • [{r.get('_system','?')}] {r['input'][:60]}...")
            for iss in issues:
                print(f"      - {iss}")

    # write output
    with open(output_path, "w", encoding="utf-8") as f:
        for r in valid:
            # remove internal meta before writing
            out = {k: v for k, v in r.items() if not k.startswith("_source")}
            f.write(json.dumps(out) + "\n")

    # summary
    from collections import Counter
    systems    = Counter(r["_system"]   for r in valid)
    categories = Counter(r["_category"] for r in valid)
    sources    = Counter(r.get("_source", "unknown") for r in valid)

    print("\n" + "=" * 55)
    print(f"📄 Output → {output_path}")
    print(f"📊 Final training samples: {len(valid)}\n")

    print("By source:")
    for src, cnt in sources.most_common():
        print(f"  {src:<10} {cnt:>4}")

    print("\nBy system:")
    for sys, cnt in systems.most_common():
        print(f"  {sys:<12} {cnt:>4}")

    print("\nBy category:")
    for cat, cnt in categories.most_common():
        print(f"  {cat:<15} {cnt:>4}")
    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--github_files", nargs="+", default=[],
                        help="Path(s) to GitHub-format JSONL files")
    parser.add_argument("--gemini_files", nargs="+", default=[],
                        help="Path(s) to Gemini-format JSON files")
    parser.add_argument("--output", type=str,
                        default="./data/training/sre_training.jsonl",
                        help="Output JSONL path")
    args = parser.parse_args()
    main(args.github_files, args.gemini_files, args.output)
