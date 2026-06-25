"""
Step 2: Generate SRE Q&A training pairs using OpenAI API
=========================================================
Reads combined_filtered.csv from Step 1, sends each log line
to GPT-4o-mini and saves output as JSONL ready for fine-tuning.

Usage:
    pip install pandas tqdm openai
    export OPENAI_API_KEY=your_key_here
    python step2_generate_qa.py \
        --input ./data/filtered/combined_filtered.csv \
        --output ./data/training/sre_training.jsonl \
        --samples 2500

Cost estimate:
    ~$0.50-1.00 for 2500 samples using gpt-4o-mini
    ~$5-8 for 2500 samples using gpt-4o (higher quality)
"""

import os
import json
import time
import argparse
import pandas as pd
from tqdm import tqdm
from openai import OpenAI

# ── OpenAI client ─────────────────────────────────────────────────────────────
# Set OPENAI_API_KEY as an environment variable — never hardcode it
# export OPENAI_API_KEY=your_key_here  (Linux/Mac)
# set OPENAI_API_KEY=your_key_here     (Windows)
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

MODEL = "gpt-4o-mini"   # swap to "gpt-4o" for higher quality at higher cost


# ── Prompt ────────────────────────────────────────────────────────────────────
SYSTEM_CONTEXT = """You are an expert Site Reliability Engineer (SRE) and DevOps specialist.
Given a system log line, analyze it and return a structured JSON diagnosis.
Always respond with ONLY valid JSON — no preamble, no markdown, no extra text outside JSON."""

def safe_text(value, default: str = "") -> str:
    """Return a stripped string for CSV fields that may be NaN."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    return str(value).strip()


def build_prompt(row: dict) -> str:
    log_type_line = ""
    log_type = safe_text(row.get("log_type", ""))
    if log_type:
        log_type_line = f"Type: {log_type}\n"

    return f"""{SYSTEM_CONTEXT}

Analyze this system log line and return a JSON diagnosis.

System: {safe_text(row.get('system'), 'Unknown')}
Component: {safe_text(row.get('component'), 'Unknown')}
Level: {safe_text(row.get('level'), 'Unknown')}
{log_type_line}Log: {safe_text(row.get('content'))}

Return ONLY this JSON structure:
{{
  "root_cause": "Concise technical explanation of what caused this log event",
  "severity": "Critical | High | Medium | Low",
  "impact": "What system behavior or service is affected",
  "suggested_action": "Specific remediation steps an SRE should take",
  "category": "One of: network | storage | memory | cpu | auth | application | config | dependency"
}}"""


# ── OpenAI call ───────────────────────────────────────────────────────────────
def call_llm(prompt: str, retries: int = 3) -> dict | None:
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model       = MODEL,
                messages    = [{"role": "user", "content": prompt}],
                temperature = 0.3,
                max_tokens  = 600,
            )
            raw = response.choices[0].message.content.strip()

            # strip markdown fences if model adds them despite instructions
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip()

            return json.loads(raw)

        except json.JSONDecodeError:
            print(f"  [WARN] JSON parse failed on attempt {attempt + 1}, retrying...")
            time.sleep(2)
        except Exception as e:
            print(f"  [ERR]  API call failed: {e}, retrying in 5s...")
            time.sleep(5)

    return None


# ── Format for fine-tuning ────────────────────────────────────────────────────
def format_training_sample(row: dict, diagnosis: dict) -> dict:
    """
    Instruction-following format.
    Compatible with Unsloth / HuggingFace SFTTrainer / LLaMA-Factory.
    """
    system    = safe_text(row.get("system"))
    component = safe_text(row.get("component"))
    level     = safe_text(row.get("level"))
    content   = safe_text(row.get("content"))

    instruction = (
        f"You are an SRE expert. Analyze the following {system} "
        f"log line and diagnose the issue."
    )
    input_text = (
        f"System: {system}\n"
        f"Component: {component}\n"
        f"Level: {level}\n"
        f"Log: {content}"
    )
    output_text = json.dumps(diagnosis, indent=2)

    return {
        "instruction": instruction,
        "input":       input_text,
        "output":      output_text,
        "_system":     system,
        "_level":      level,
        "_category":   diagnosis.get("category", ""),
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main(input_path: str, output_path: str, n_samples: int):
    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY not set. Run: export OPENAI_API_KEY=your_key_here"
        )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    print(f"\n🤖 Model : {MODEL}")
    print(f"📂 Loading: {input_path}")
    df = pd.read_csv(input_path, keep_default_na=False).fillna("")
    print(f"   {len(df):,} total rows available")

    # ── Stratified sampling: balanced across systems ──────────────────────────
    per_system = n_samples // df["system"].nunique()
    sampled_frames = []
    for _, system_df in df.groupby("system"):
        sampled_frames.append(
            system_df.sample(min(len(system_df), per_system), random_state=42)
        )

    sampled = pd.concat(sampled_frames)
    if len(sampled) < n_samples:
        remaining = df.drop(index=sampled.index)
        topup = remaining.sample(
            min(n_samples - len(sampled), len(remaining)), random_state=42
        )
        sampled = pd.concat([sampled, topup])

    sampled = sampled.head(n_samples).reset_index(drop=True)
    print(f"\n🎯 Sampling {len(sampled):,} rows (stratified by system):")
    print(sampled["system"].value_counts().to_string())

    # ── Resume: skip already processed lines ──────────────────────────────────
    existing = set()
    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    existing.add(obj.get("input", "")[-100:])
                except Exception:
                    pass
        print(f"\n⏩ Resuming — {len(existing)} samples already done")

    # ── Generate ──────────────────────────────────────────────────────────────
    success, failed = 0, 0

    with open(output_path, "a") as out_file:
        for _, row in tqdm(sampled.iterrows(), total=len(sampled), desc="Generating Q&A"):
            row_dict  = row.to_dict()
            input_key = safe_text(row_dict.get("content"))[-100:]

            if input_key in existing:
                continue

            prompt    = build_prompt(row_dict)
            diagnosis = call_llm(prompt)

            if diagnosis is None:
                failed += 1
                continue

            sample = format_training_sample(row_dict, diagnosis)
            out_file.write(json.dumps(sample) + "\n")
            out_file.flush()
            success += 1

            # rate limit: ~3 req/sec within free tier limits
            time.sleep(0.35)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print(f"✅ Done — {success:,} samples generated, {failed} failed")
    print(f"📄 Output → {output_path}")

    samples = []
    with open(output_path) as f:
        for line in f:
            try:
                samples.append(json.loads(line))
            except Exception:
                pass

    categories = pd.Series([s.get("_category", "unknown") for s in samples])
    print(f"\nCategory distribution:")
    print(categories.value_counts().to_string())
    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",   type=str, default="./data/filtered/combined_filtered.csv")
    parser.add_argument("--output",  type=str, default="./data/training/sre_training.jsonl")
    parser.add_argument("--samples", type=int, default=2500)
    args = parser.parse_args()
    main(args.input, args.output, args.samples)
