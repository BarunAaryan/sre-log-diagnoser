# ==============================================================================
# SRE Log Diagnoser — QLoRA Fine-tuning on Kaggle (2×T4)
# Model : Qwen2.5-Coder-7B
# Method: QLoRA via Unsloth
# Data  : sre_training_final.jsonl from Google Drive
# ==============================================================================

# ── CELL 1: Check GPU ─────────────────────────────────────────────────────────
import subprocess, sys
result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print(result.stdout)

def pip_install(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)

def pip_uninstall(*args):
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", *args], check=False)

# 1) Remove conflicting stack
pip_uninstall("unsloth", "unsloth_zoo", "trl", "transformers", "peft", "accelerate", "bitsandbytes")

# 2) Install ONLY unsloth bundle (let resolver pick compatible versions)
pip_install("unsloth[colab-new]")

# 3) Optional extras
pip_install("datasets", "huggingface_hub", "gdown", "wandb")

print("Installed packages")

# ── Verify versions ───────────────────────────────────────────────────
import unsloth
import torch
import transformers, trl, peft, accelerate, bitsandbytes

print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("unsloth:", unsloth.__version__)
print("transformers:", transformers.__version__)
print("trl:", trl.__version__)
print("peft:", peft.__version__)
print("accelerate:", accelerate.__version__)

# ── Download data from Google Drive ───────────────────────────────────
import os, subprocess, sys

FILE_ID  = "<your_google_drive_file_id_here>"
OUT_PATH = "/kaggle/working/sre_training_final.jsonl"

if not os.path.exists(OUT_PATH):
    subprocess.run([
        sys.executable, "-m", "gdown",
        f"https://drive.google.com/uc?id={FILE_ID}",
        "-O", OUT_PATH
    ], check=True)
    print(f"Downloaded → {OUT_PATH}")
else:
    print(f"Already exists → {OUT_PATH}")

print(f"   File size: {os.path.getsize(OUT_PATH)/1024:.1f} KB")

# ── Load data ─────────────────────────────────────────────────────────
import json

def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

records = load_jsonl(OUT_PATH)
print(f" Loaded {len(records)} training samples")
print(f"   Sample keys: {list(records[0].keys())}")

# ── Prompt template ───────────────────────────────────────────────────
PROMPT_TEMPLATE = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

def format_sample(sample, eos_token=""):
    return PROMPT_TEMPLATE.format(
        instruction = sample.get("instruction", ""),
        input       = sample.get("input", ""),
        output      = sample.get("output", ""),
    ) + eos_token

# preview
print("\n📋 Sample prompt preview:\n")
print(format_sample(records[0])[:600])
print("...")

# ── Load model ────────────────────────────────────────────────────────
import gc, torch
from unsloth import FastLanguageModel

# free memory before loading
gc.collect()
torch.cuda.empty_cache()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

MAX_SEQ_LENGTH = 2048
DTYPE          = None    # auto: float16 on T4
LOAD_IN_4BIT   = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = "unsloth/Qwen2.5-Coder-7B-bnb-4bit",
    max_seq_length = MAX_SEQ_LENGTH,
    dtype          = DTYPE,
    load_in_4bit   = LOAD_IN_4BIT,
)

EOS_TOKEN = tokenizer.eos_token
print(f"  Model loaded")
print(f"   EOS token : {EOS_TOKEN!r}")
print(f"   VRAM used : {torch.cuda.memory_allocated()/1e9:.2f} GB")

# ── Apply LoRA ────────────────────────────────────────────────────────
model = FastLanguageModel.get_peft_model(
    model,
    r                          = 16,
    target_modules             = ["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"],
    lora_alpha                 = 32,
    lora_dropout               = 0.05,
    bias                       = "none",
    use_gradient_checkpointing = "unsloth",
    random_state               = 42,
    use_rslora                 = False,
    loftq_config               = None,
)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"✅ LoRA applied")
print(f"   Trainable : {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

# ── Build dataset ─────────────────────────────────────────────────────
from datasets import Dataset

def tokenize(sample):
    return {"text": format_sample(sample, eos_token=EOS_TOKEN)}

raw_dataset = Dataset.from_list(records)
dataset     = raw_dataset.map(tokenize, remove_columns=raw_dataset.column_names)
split       = dataset.train_test_split(test_size=0.05, seed=42)
train_data  = split["train"]
eval_data   = split["test"]

print(f"✅ Dataset ready")
print(f"   Train : {len(train_data)}")
print(f"   Eval  : {len(eval_data)}")

# ── Trainer ──────────────────────────────────────────────────────────
from trl import SFTTrainer, SFTConfig
from unsloth import is_bfloat16_supported

OUTPUT_DIR = "/kaggle/working/sre-qwen-qlora"

trainer = SFTTrainer(
    model              = model,
    tokenizer          = tokenizer,
    train_dataset      = train_data,
    eval_dataset       = eval_data,
    dataset_text_field = "text",
    max_seq_length     = MAX_SEQ_LENGTH,
    args = SFTConfig(
        output_dir                  = OUTPUT_DIR,
        num_train_epochs            = 3,
        per_device_train_batch_size = 2,
        per_device_eval_batch_size  = 2,
        gradient_accumulation_steps = 8,       # effective batch = 16
        warmup_steps                = 50,
        learning_rate               = 2e-4,
        fp16                        = not is_bfloat16_supported(),
        bf16                        = is_bfloat16_supported(),
        logging_steps               = 25,
        eval_strategy               = "steps",
        eval_steps                  = 100,
        save_strategy               = "steps",
        save_steps                  = 100,
        save_total_limit            = 3,
        load_best_model_at_end      = True,
        metric_for_best_model       = "eval_loss",
        optim                       = "adamw_8bit",
        weight_decay                = 0.01,
        lr_scheduler_type           = "cosine",
        seed                        = 42,
        report_to                   = "none",
        packing                     = False,
        dataset_text_field          = "text",
    ),
)

steps_per_epoch = len(train_data) // (2 * 8)
print(f"✅ Trainer ready")
print(f"   Steps/epoch : {steps_per_epoch}")
print(f"   Total steps : {steps_per_epoch * 3}")
print(f"   Checkpoints → {OUTPUT_DIR}")

# ── Train ────────────────────────────────────────────────────────────
from datasets import Dataset

# Ensure EOS token is set after tokenizer is loaded
# Example:
# EOS_TOKEN = tokenizer.eos_token
if EOS_TOKEN is None:
    EOS_TOKEN = ""   # fallback so code runs; better to set tokenizer.eos_token later

def tokenize(sample):
    text = format_sample(sample) + EOS_TOKEN
    return {"text": text}

raw_dataset = Dataset.from_list(records)
dataset = raw_dataset.map(tokenize, remove_columns=raw_dataset.column_names)

# train/eval split: 95% train, 5% eval
split = dataset.train_test_split(test_size=0.05, seed=42)
train_data = split["train"]
eval_data = split["test"]

print("✅ Dataset ready")
print(f"   Train : {len(train_data)} samples")
print(f"   Eval  : {len(eval_data)} samples")
print("Sample text:\n", train_data[0]["text"][:500])


print("\n🚀 Starting training...\n")

gpu_stats    = torch.cuda.get_device_properties(0)
max_memory   = round(gpu_stats.total_memory / 1024**3, 2)
start_memory = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
print(f"GPU : {gpu_stats.name} | Total VRAM: {max_memory} GB | Reserved: {start_memory} GB\n")

trainer_stats = trainer.train()

used_memory = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
runtime_hrs = trainer_stats.metrics["train_runtime"] / 3600

print(f"\n✅ Training complete!")
print(f"   Time      : {runtime_hrs:.2f} hrs")
print(f"   VRAM used : {used_memory} GB / {max_memory} GB")
print(f"   Train loss: {trainer_stats.metrics['train_loss']:.4f}")

# ── Save adapter ─────────────────────────────────────────────────────
ADAPTER_DIR = "/kaggle/working/sre-qwen-adapter"
model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
print(f"✅ Adapter saved → {ADAPTER_DIR}")
print(f"   Files: {os.listdir(ADAPTER_DIR)}")

# ── Quick inference test ─────────────────────────────────────────────
FastLanguageModel.for_inference(model)

TEST_SAMPLE = {
    "instruction": "You are an SRE expert. Analyze the following HDFS log line and diagnose the issue.",
    "input": (
        "System: HDFS\n"
        "Component: NameNode\n"
        "Level: ERROR\n"
        "Log: 2026-06-10 03:22:11,847 ERROR org.apache.hadoop.hdfs.server.namenode.FSNamesystem: "
        "No space left on device. Block pool BP-178234521 cannot allocate block on prod-dn-07.corp.internal"
    ),
    "output": ""
}

prompt = format_sample(TEST_SAMPLE)
inputs = tokenizer([prompt], return_tensors="pt").to("cuda")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens = 400,
        temperature    = 0.1,
        do_sample      = True,
        pad_token_id   = tokenizer.eos_token_id,
    )

decoded  = tokenizer.decode(outputs[0], skip_special_tokens=True)
response = decoded.split("### Response:")[-1].strip()

print("\n🧪 Inference test:")
print(f"Log: {TEST_SAMPLE['input'].splitlines()[-1]}")
print(f"\nModel output:\n{response}")

# Push adapter to HuggingFace Hub — do this IMMEDIATELY after saving
from huggingface_hub import login, HfApi

# Get free token at huggingface.co/settings/tokens
login(token="<your_huggingface_token_here>")

model.push_to_hub("<yourusername>/sre-qwen2.5-coder-7b-sre")
tokenizer.push_to_hub("<yourusername>/sre-qwen2.5-coder-7b-sre")
print("✅ Saved to HuggingFace Hub permanently")


