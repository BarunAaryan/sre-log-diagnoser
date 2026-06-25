import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory
import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

import kagglehub
import subprocess, sys
import os
import json

# ── Install (same as training notebook) ───────────────────────────────
def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)

def pip_uninstall(*args):
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", *args], check=False)

pip_uninstall("unsloth", "unsloth_zoo", "trl", "peft", "accelerate", "transformers", "bitsandbytes")
pip("transformers>=4.56.0", "trl>=0.18.2", "accelerate>=0.34.1", "peft>=0.18.0")
pip("bitsandbytes")
pip("--no-deps", "unsloth", "unsloth_zoo", "cut_cross_entropy", "triton")
pip("datasets>=3.4.1", "huggingface_hub", "sentencepiece", "protobuf", "gdown", "pandas", "tabulate")
print("✅ Packages installed")

# ── Download test_logs.json from Google Drive ─────────────────────────

# Upload test_logs.json to Drive and paste its file ID here
TEST_FILE_ID = "1U6oUF1IpxM-CAYaMa9ShDc7yLmFcqYbP"
TEST_FILE_ID = "<your_google_drive_file_id_here>"
TEST_PATH    = "/kaggle/working/test_logs.json"

if not os.path.exists(TEST_PATH):
    subprocess.run([
        sys.executable, "-m", "gdown",
        f"https://drive.google.com/uc?id={TEST_FILE_ID}",
        "-O", TEST_PATH
    ], check=True)


with open(TEST_PATH) as f:
    test_logs = json.load(f)

print(f"✅ Loaded {len(test_logs)} test logs")

from collections import Counter
print("System distribution:", dict(Counter(t["system"] for t in test_logs)))
print("Level distribution :", dict(Counter(t["level"]  for t in test_logs)))

# ── Prompt template (same as training) ────────────────────────────────
PROMPT_TEMPLATE = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

def build_prompt(log: dict, output: str = "") -> str:
    instruction = f"You are an SRE expert. Analyze the following {log['system']} log line and diagnose the issue."
    input_text  = (
        f"System: {log['system']}\n"
        f"Component: {log.get('component', '')}\n"
        f"Level: {log['level']}\n"
        f"Log: {log['content']}"
    )
    return PROMPT_TEMPLATE.format(
        instruction=instruction,
        input=input_text,
        output=output
    )

# ── Scoring functions ─────────────────────────────────────────────────
import json, re

VALID_SEVERITIES = {"Critical", "High", "Medium", "Low"}
VALID_CATEGORIES = {"network", "storage", "memory", "cpu", "auth",
                    "application", "config", "dependency"}
REQUIRED_KEYS    = {"root_cause", "severity", "impact", "suggested_action", "category"}

# specificity markers — generic answers won't have these
SPECIFICITY_MARKERS = [
    r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",   # IP address
    r"\b(prod|dn|nn|nm|cn|jn|rm|am|jt)\d+",        # node names
    r"/[\w/.-]{5,}",                                 # file paths
    r"\b\d+[GMK]B\b",                               # memory sizes
    r"blk_\d+",                                     # HDFS block IDs
    r"ssh|df -h|journalctl|dmesg|systemctl",        # real commands
    r"\b\d+ms\b|\b\d+s\b",                          # timing values
]

def parse_output(raw: str) -> dict | None:
    """Parse model output — handles JSON with or without markdown fences."""
    raw = raw.strip()
    # extract content after ### Response: if present
    if "### Response:" in raw:
        raw = raw.split("### Response:")[-1].strip()
    # strip markdown fences
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    # find first { ... } block
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None


def score_output(output: dict | None, ground_truth: dict) -> dict:
    """Score a single model output against ground truth."""
    if output is None:
        return {
            "json_valid":        False,
            "fields_complete":   False,
            "severity_correct":  False,
            "category_correct":  False,
            "is_specific":       False,
            "total_score":       0,
        }

    # JSON validity
    json_valid = True

    # all required fields present and non-empty
    fields_complete = all(
        output.get(k, "").strip() for k in REQUIRED_KEYS
    )

    # severity match (case-insensitive)
    severity_correct = (
        output.get("severity", "").strip().title() ==
        ground_truth.get("severity", "").strip().title()
    )

    # category match (case-insensitive)
    category_correct = (
        output.get("category", "").strip().lower() ==
        ground_truth.get("category", "").strip().lower()
    )

    # specificity: root_cause contains at least 1 specific marker
    root_cause = output.get("root_cause", "") + " " + output.get("suggested_action", "")
    is_specific = any(
        re.search(pattern, root_cause, re.IGNORECASE)
        for pattern in SPECIFICITY_MARKERS
    )

    # total score out of 5
    total_score = sum([
        json_valid,
        fields_complete,
        severity_correct,
        category_correct,
        is_specific,
    ])

    return {
        "json_valid":       json_valid,
        "fields_complete":  fields_complete,
        "severity_correct": severity_correct,
        "category_correct": category_correct,
        "is_specific":      is_specific,
        "total_score":      total_score,
    }

# ── Inference helper ──────────────────────────────────────────────────
import torch

def run_inference(model, tokenizer, log: dict, max_new_tokens: int = 400) -> str:
    """Run inference on a single log entry and return raw model output."""
    prompt = build_prompt(log)
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens = max_new_tokens,
            temperature    = 0.1,
            do_sample      = True,
            pad_token_id   = tokenizer.eos_token_id,
        )

    decoded  = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    response = decoded.split("### Response:")[-1].strip()
    return response


def evaluate_model(model, tokenizer, test_logs: list, label: str) -> list:
    """Run evaluation on all test logs and return scored results."""
    from tqdm import tqdm
    results = []

    for log in tqdm(test_logs, desc=f"Evaluating {label}"):
        raw_output = run_inference(model, tokenizer, log)
        parsed     = parse_output(raw_output)
        scores     = score_output(parsed, log["ground_truth"])
        results.append({
            "system":      log["system"],
            "level":       log["level"],
            "log":         log["content"][:80] + "...",
            "gt_severity": log["ground_truth"]["severity"],
            "gt_category": log["ground_truth"]["category"],
            "pred_severity": parsed.get("severity", "N/A") if parsed else "PARSE_FAIL",
            "pred_category": parsed.get("category", "N/A") if parsed else "PARSE_FAIL",
            "raw_output":  raw_output,
            **scores,
        })

    return results

# ── Load BASE model and evaluate ──────────────────────────────────────
import gc, torch
from unsloth import FastLanguageModel

gc.collect()
torch.cuda.empty_cache()

print("Loading BASE model (Qwen2.5-Coder-7B)...")
base_model, base_tokenizer = FastLanguageModel.from_pretrained(
    model_name     = "unsloth/Qwen2.5-Coder-7B-bnb-4bit",
    max_seq_length = 2048,
    dtype          = None,
    load_in_4bit   = True,
)
FastLanguageModel.for_inference(base_model)
print(f"✅ Base model loaded | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

base_results = evaluate_model(base_model, base_tokenizer, test_logs, "BASE")
print(f"✅ Base model evaluation done — {len(base_results)} samples scored")

# free base model memory before loading fine-tuned
del base_model, base_tokenizer
gc.collect()
torch.cuda.empty_cache()
print("✅ Base model unloaded from VRAM")

# ── Load FINE-TUNED model and evaluate ────────────────────────────────
# Option A: load from HuggingFace Hub (recommended — permanent)
HF_REPO = "<yourusername>/sre-qwen2.5-coder-7b-sre"

# Option B: load from Kaggle working dir (only if same session)
# ADAPTER_DIR = "/kaggle/working/sre-qwen-adapter"

print(f"Loading FINE-TUNED model from {HF_REPO}...")
ft_model, ft_tokenizer = FastLanguageModel.from_pretrained(
    model_name     = HF_REPO,
    max_seq_length = 2048,
    dtype          = None,
    load_in_4bit   = True,
)
FastLanguageModel.for_inference(ft_model)
print(f"✅ Fine-tuned model loaded | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

ft_results = evaluate_model(ft_model, ft_tokenizer, test_logs, "FINE-TUNED")
print(f"✅ Fine-tuned model evaluation done — {len(ft_results)} samples scored")

# ── Compare results ───────────────────────────────────────────────────
import pandas as pd

def summarize(results: list, label: str) -> dict:
    n = len(results)
    return {
        "Model":             label,
        "JSON Valid %":      f"{100 * sum(r['json_valid']       for r in results) / n:.1f}%",
        "Fields Complete %": f"{100 * sum(r['fields_complete']  for r in results) / n:.1f}%",
        "Severity Acc %":    f"{100 * sum(r['severity_correct'] for r in results) / n:.1f}%",
        "Category Acc %":    f"{100 * sum(r['category_correct'] for r in results) / n:.1f}%",
        "Specificity %":     f"{100 * sum(r['is_specific']      for r in results) / n:.1f}%",
        "Avg Score /5":      f"{sum(r['total_score'] for r in results) / n:.2f}",
    }

base_summary = summarize(base_results, "Base Qwen2.5-Coder-7B")
ft_summary   = summarize(ft_results,   "Fine-tuned (SRE)")

summary_df = pd.DataFrame([base_summary, ft_summary])
print("\n" + "="*65)
print("📊 EVALUATION RESULTS")
print("="*65)
print(summary_df.to_string(index=False))

# ── raw values (floats, not strings) ─────────────────────────────────────────
n_base = len(base_results)
n_ft   = len(ft_results)

base_avg      = sum(r['total_score']      for r in base_results) / n_base
ft_avg        = sum(r['total_score']      for r in ft_results)   / n_ft

base_json     = sum(r['json_valid']       for r in base_results) / n_base
ft_json       = sum(r['json_valid']       for r in ft_results)   / n_ft

base_sev_acc  = sum(r['severity_correct'] for r in base_results) / n_base
ft_sev_acc    = sum(r['severity_correct'] for r in ft_results)   / n_ft

base_cat_acc  = sum(r['category_correct'] for r in base_results) / n_base
ft_cat_acc    = sum(r['category_correct'] for r in ft_results)   / n_ft

base_specific = sum(r['is_specific']      for r in base_results) / n_base
ft_specific   = sum(r['is_specific']      for r in ft_results)   / n_ft

# ── safe improvement: avoid division by zero when base is 0 ──────────────────
def safe_improvement(ft_val, base_val) -> str:
    if base_val == 0:
        return "∞ (base scored 0)"
    return f"{((ft_val - base_val) / base_val) * 100:+.1f}%"

print("\n" + "="*65)
print("🏆 KEY METRICS FOR YOUR RESUME BULLET:")
print(f"   JSON validity  — Base: {100*base_json:.1f}%   → FT: {100*ft_json:.1f}%   | Gain: {safe_improvement(ft_json, base_json)}")
print(f"   Severity Acc   — Base: {100*base_sev_acc:.1f}%   → FT: {100*ft_sev_acc:.1f}%   | Gain: {safe_improvement(ft_sev_acc, base_sev_acc)}")
print(f"   Category Acc   — Base: {100*base_cat_acc:.1f}%   → FT: {100*ft_cat_acc:.1f}%   | Gain: {safe_improvement(ft_cat_acc, base_cat_acc)}")
print(f"   Specificity    — Base: {100*base_specific:.1f}%   → FT: {100*ft_specific:.1f}%   | Gain: {safe_improvement(ft_specific, base_specific)}")
print(f"   Avg Score /5   — Base: {base_avg:.2f}        → FT: {ft_avg:.2f}")
print("="*65)
print("\n📝 SUGGESTED RESUME BULLET:")
print(f"   Fine-tuned Qwen2.5-Coder-7B on 2,250 enterprise SRE log")
print(f"   samples using QLoRA — achieving {100*ft_json:.0f}% structured JSON")
print(f"   validity and {100*ft_sev_acc:.1f}% severity accuracy on unseen logs,")
print(f"   vs 0% valid output from the base model.")
print("="*65)

# ── Per-system breakdown ──────────────────────────────────────────────
print("\n📊 PER-SYSTEM BREAKDOWN (Fine-tuned model):\n")
systems = sorted(set(r["system"] for r in ft_results))
rows = []
for sys in systems:
    sys_base = [r for r in base_results if r["system"] == sys]
    sys_ft   = [r for r in ft_results   if r["system"] == sys]
    n = len(sys_ft)
    rows.append({
        "System": sys,
        "N": n,
        "Base Sev%":  f"{100*sum(r['severity_correct'] for r in sys_base)/n:.0f}%",
        "FT Sev%":    f"{100*sum(r['severity_correct'] for r in sys_ft)/n:.0f}%",
        "Base Cat%":  f"{100*sum(r['category_correct'] for r in sys_base)/n:.0f}%",
        "FT Cat%":    f"{100*sum(r['category_correct'] for r in sys_ft)/n:.0f}%",
    })

print(pd.DataFrame(rows).to_string(index=False))

# ── Show failure cases ───────────────────────────────────────────────
print("\n🔍 FINE-TUNED MODEL — Cases where severity was wrong:\n")
wrong_sev = [r for r in ft_results if not r["severity_correct"]]
for r in wrong_sev[:5]:
    print(f"  System: {r['system']} | GT: {r['gt_severity']} | Pred: {r['pred_severity']}")
    print(f"  Log: {r['log']}")
    print()

import json

out = {
    "base_results": base_results,
    "ft_results":   ft_results,
    "summary": {
        "base":       base_summary,
        "fine_tuned": ft_summary,
        "improvement": {
            "json_validity": safe_improvement(ft_json,     base_json),
            "severity_acc":  safe_improvement(ft_sev_acc,  base_sev_acc),
            "category_acc":  safe_improvement(ft_cat_acc,  base_cat_acc),
            "specificity":   safe_improvement(ft_specific, base_specific),
            "avg_score_base": f"{base_avg:.2f}",
            "avg_score_ft":   f"{ft_avg:.2f}",
        }
    }
}

with open("/kaggle/working/eval_results.json", "w") as f:
    json.dump(out, f, indent=2)

print("✅ Full results saved → /kaggle/working/eval_results.json")
print("\n🎉 Evaluation complete!")

import shutil

# into a file named 'output_bundle.zip'
shutil.make_archive('output_bundle', 'zip', '/kaggle/working/')

from IPython.display import FileLink
FileLink('output_bundle.zip')
