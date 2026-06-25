# 🔧 SRE Log Diagnoser — Fine-tuned Qwen2.5-Coder-7B

A domain-specific AI model fine-tuned to diagnose enterprise system log failures across HDFS, Hadoop, Linux, Apache, and BGL environments. Given a raw log line, the model returns a structured JSON diagnosis with root cause, severity, business impact, and step-by-step remediation actions.

**🚀 Live Demo:** [huggingface.co/spaces/barun10/sre-log-diagnoser](https://huggingface.co/spaces/barun10/sre-log-diagnoser)  
**🤗 Model:** [HuggingFace Hub — Fine-tuned adapter](https://huggingface.co/barun10/sre-qwen2.5-coder-7b-sre)

---

## 📊 Benchmark Results

Evaluated on **51 unseen enterprise log samples** across all 5 systems:

| Metric | Base Qwen2.5-Coder-7B | Fine-tuned SRE Model |
|---|:---:|:---:|
| Valid Structured JSON | 0.0% | **98.0%** |
| Fields Complete | 0.0% | **98.0%** |
| Severity Classification | 0.0% | **72.5%** |
| Category Classification | 0.0% | **68.6%** |
| Specificity Score | 0.0% | **62.7%** |
| Avg Score /5 | 0.00 | **4.00** |

> The base model produced **zero valid structured outputs** on SRE log diagnosis tasks. Fine-tuning created a net-new capability — not just marginal improvement.

### Per-System Breakdown (Fine-tuned model)

| System | N | Base Sev% | FT Sev% | Base Cat% | FT Cat% |
|---|:---:|:---:|:---:|:---:|:---:|
| HDFS | 10 | 0% | **90%** | 0% | 60% |
| Hadoop | 10 | 0% | **80%** | 0% | **80%** |
| BGL | 9 | 0% | **78%** | 0% | **89%** |
| Linux | 11 | 0% | 55% | 0% | 64% |
| Apache | 11 | 0% | 64% | 0% | 55% |

---

## 🏗️ Project Architecture

```
Raw Loghub Datasets          Synthetic Data (GPT/Gemini/DeepSeek)
       │                                    │
       ▼                                    ▼
step1_filter_logs.py              18 generation runs
       │                          (900 enterprise scenarios)
       ▼                                    │
combined_filtered.csv ──────────────────────┘
       │
       ▼
step2_generate_qa.py  ──► OpenAI API ──► Q&A pairs
       │
       ▼
step0_normalize_merge.py  ──► sre_training_final.jsonl (2,250 samples)
       │
       ▼
step3_validate.py  ──► ✅ 2,250 valid, 0 issues
       │
       ▼
train_qlora_kaggle.py  ──► QLoRA fine-tuning on Kaggle T4
       │                   (1.73 hrs, 3 epochs, train loss 0.89→0.55)
       ▼
sre-qwen2.5-coder-7b-sre  ──► HuggingFace Hub
       │
       ▼
evaluate.py  ──► 98% JSON validity, 72.5% severity accuracy
       │
       ▼
app.py (Gradio)  ──► huggingface.co/spaces/barun10/sre-log-diagnoser
```

---

## 📁 Repository Structure

```
sre-log-diagnoser/
├── README.md
├── .gitignore
├── .env.example                          # env variable template
│
├── data/
│   └── sample_training_data.jsonl        # 50-row sample (full: 2,250)
│
├── pipeline/
│   ├── step0_normalize_merge.py          # merge & normalize all data sources
│   ├── step1_filter_logs.py              # filter Loghub structured CSVs
│   ├── step2_generate_qa.py              # generate Q&A pairs via OpenAI API
│   └── step3_validate.py                 # validate training data quality
│
├── training/
│   └── train_qlora_kaggle.py             # QLoRA fine-tuning on Kaggle T4
│
├── evaluation/
│   └── evaluate.py                       # benchmark fine-tuned vs base model
│
└── demo/
    ├── app.py                            # Gradio demo (HuggingFace Spaces)
    └── requirements.txt
```

---

## 🛠️ How to Reproduce

### Prerequisites

```bash
git clone https://github.com/your-username/sre-log-diagnoser
cd sre-log-diagnoser
pip install pandas tqdm openai datasets
```

### Step 1 — Download Loghub datasets

Download the `*_2k.log_structured.csv` file from each of these folders at [github.com/logpai/loghub](https://github.com/logpai/loghub):

| Folder | File |
|---|---|
| HDFS | HDFS_2k.log_structured.csv |
| Hadoop | Hadoop_2k.log_structured.csv |
| Linux | Linux_2k.log_structured.csv |
| BGL | BGL_2k.log_structured.csv |
| Apache | Apache_2k.log_structured.csv |

Place them in a `loghub/` folder at the root.

### Step 2 — Filter logs

```bash
python pipeline/step1_filter_logs.py \
    --loghub_dir ./loghub \
    --output_dir ./data/filtered
```

Applies dataset-specific filtering:
- **HDFS, Hadoop, BGL** — filter by ERROR/WARN/FATAL level
- **Linux** — keyword filter on content (syslog has no standard severity level)
- **Apache** — ERROR level only

### Step 3 — Generate Q&A training pairs

```bash
export OPENAI_API_KEY=your_key_here
python pipeline/step2_generate_qa.py \
    --input ./data/filtered/combined_filtered.csv \
    --output ./data/training/sre_training.jsonl \
    --samples 2500
```

> **Cost:** ~$0.50–1.00 for 2,500 samples using `gpt-4o-mini`  
> **Tip:** Supplement with free LLMs (Gemini, DeepSeek) using the synthetic data prompts in `data/synthetic_prompts.md`

### Step 4 — Merge & normalize all sources

```bash
python pipeline/step0_normalize_merge.py \
    --github_files ./data/training/sre_training.jsonl \
    --gemini_files ./data/raw/gemini_batch1.json ./data/raw/gemini_batch2.json \
    --output ./data/training/sre_training_final.jsonl
```

### Step 5 — Validate

```bash
python pipeline/step3_validate.py \
    --input ./data/training/sre_training_final.jsonl
```

Expected output:
```
✅ Valid samples : 2,250
❌ Issues found  : 0
```

### Step 6 — Fine-tune on Kaggle

1. Upload `sre_training_final.jsonl` to Google Drive
2. Open `training/train_qlora_kaggle.py` in a new Kaggle notebook
3. Set GPU: **T4 x2** under Settings → Accelerator
4. Update `FILE_ID` with your Google Drive file ID
5. Run all cells (~1.73 hours)

Training config:
- **Base model:** `unsloth/Qwen2.5-Coder-7B-bnb-4bit`
- **Method:** QLoRA (r=16, alpha=32, dropout=0.05)
- **Epochs:** 3
- **Effective batch size:** 16 (batch 2 × gradient accumulation 8)
- **Optimizer:** AdamW 8-bit
- **Train loss:** 0.89 → 0.55

### Step 7 — Evaluate

```bash
# Run evaluation/evaluate.py on Kaggle with GPU
# Loads base model + fine-tuned adapter, scores 51 test logs
```

### Step 8 — Run demo locally

```bash
cd demo
pip install -r requirements.txt
export GROQ_API_KEY=your_groq_key   # free at console.groq.com
python app.py
```

---

## 🧠 Model Output Format

Given any system log line, the fine-tuned model returns:

```json
{
  "root_cause": "DataNode on prod-dn-07 lost heartbeat due to full /data partition (100% used), causing block report failures to NameNode",
  "severity": "Critical",
  "impact": "Write operations to HDFS will fail for all MapReduce jobs until disk space is freed on prod-dn-07",
  "suggested_action": "1. SSH to prod-dn-07 2. Run df -h to confirm disk usage 3. Clear old logs under /data/hadoop/logs 4. Restart DataNode service 5. Verify block report in NameNode UI",
  "category": "storage"
}
```

---

## 📦 Dataset

Training data composed of:

| Source | Samples | Description |
|---|:---:|---|
| Loghub (real logs) | ~600 | Filtered from HDFS, Hadoop, Linux, Apache, BGL structured CSVs |
| Synthetic (OpenAI) | ~300 | GPT-4o-mini generated enterprise scenarios |
| Synthetic (Gemini) | ~800 | Gemini generated across 18 themed failure runs |
| Synthetic (DeepSeek) | ~550 | DeepSeek generated across 18 themed failure runs |
| **Total** | **2,250** | After dedup and validation |

Failure themes covered: disk full, OOM kills, network partitions, auth failures, certificate expiry, Kerberos issues, YARN scheduler failures, cascade failures, post-deployment misconfigs, and more.

---

## 🔧 Tech Stack

| Component | Technology |
|---|---|
| Base Model | Qwen2.5-Coder-7B |
| Fine-tuning Method | QLoRA via Unsloth |
| Training Platform | Kaggle (T4 GPU, free) |
| Data Generation | OpenAI GPT-4o-mini, Gemini, DeepSeek |
| Real Log Data | Loghub (logpai/loghub) |
| Demo Framework | Gradio |
| Demo Hosting | HuggingFace Spaces (CPU, free) |
| Demo Backend | Groq API (Llama-3.1-8B) |
| Model Hosting | HuggingFace Hub |

---

## ⚙️ Environment Variables

Create a `.env` file (see `.env.example`):

```bash
# Required for Step 2 (data generation)
OPENAI_API_KEY=your_openai_key

# Required for demo (app.py)
GROQ_API_KEY=your_groq_key
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE)
