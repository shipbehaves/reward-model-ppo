# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch", "transformers==5.12.1", "trl==1.6.0", "peft==0.19.1",
#   "datasets", "accelerate", "huggingface_hub", "hf_transfer",
# ]
# ///
"""
train_rm.py - train a reward model on UltraFeedback (Bradley-Terry), report held-out accuracy, merge + push.

A scalar-head transformer trained so chosen outscores rejected. After training, the LoRA adapter is
merged into a standalone reward model (so PPO/RLOO can load it directly), and held-out RM accuracy
is measured (fraction of held-out pairs where reward(chosen) > reward(rejected)).

Run (GPU):  hf jobs uv run src/train_rm.py --flavor a100-large --secrets HF_TOKEN \
              --env BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct --env OUTPUT_REPO=yavuz-ai/qwen2.5-1.5b-rm-ultrafeedback
Smoke:      MODEL/0.5B + small N + MAX_STEPS, see __main__.
"""
import os
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardConfig, RewardTrainer

BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
DATASET = os.environ.get("DATASET", "trl-lib/ultrafeedback_binarized")
N_TRAIN = int(os.environ.get("N_TRAIN", "10000"))
N_EVAL = int(os.environ.get("N_EVAL", "1000"))
OUTPUT_REPO = os.environ.get("OUTPUT_REPO", "")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "-1"))
BATCH = int(os.environ.get("BATCH", "8"))
SEED = int(os.environ.get("SEED", "42"))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def score(model, tok, messages):
    enc = tok.apply_chat_template(messages, return_tensors="pt", return_dict=True).to(model.device)
    return model(**enc).logits[0, 0].item()


def eval_rm_accuracy(model, tok, rows):
    model.eval()
    wins = sum(int(score(model, tok, r["chosen"]) > score(model, tok, r["rejected"])) for r in rows)
    return wins / max(len(rows), 1)


def main():
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=1, dtype=torch.bfloat16 if DEVICE == "cuda" else None)
    model.config.pad_token_id = tok.pad_token_id
    model.to(DEVICE)

    train_ds = load_dataset(DATASET, split=f"train[:{N_TRAIN}]").select_columns(["chosen", "rejected"])
    eval_rows = load_dataset(DATASET, split=f"train[{N_TRAIN}:{N_TRAIN + N_EVAL}]").select_columns(["chosen", "rejected"])
    print(f"base={BASE} train={len(train_ds)} eval={len(eval_rows)} device={DEVICE}")

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="SEQ_CLS", target_modules="all-linear")
    args = RewardConfig(
        output_dir="out/rm", num_train_epochs=1, max_steps=MAX_STEPS,
        per_device_train_batch_size=BATCH, gradient_accumulation_steps=2,
        learning_rate=1e-4, warmup_ratio=0.05, lr_scheduler_type="cosine",
        logging_steps=20, save_strategy="no", report_to="none",
        bf16=(DEVICE == "cuda"), gradient_checkpointing=(DEVICE == "cuda"), max_length=1024, seed=SEED,
    )
    trainer = RewardTrainer(model=model, args=args, train_dataset=train_ds, processing_class=tok, peft_config=lora)
    trainer.train()

    merged = trainer.model.merge_and_unload()
    acc = eval_rm_accuracy(merged, tok, eval_rows)
    print(f"held-out RM accuracy: {acc:.4f} (n={len(eval_rows)})")

    if OUTPUT_REPO:
        merged.save_pretrained("out/rm_merged")
        tok.save_pretrained("out/rm_merged")
        merged.push_to_hub(OUTPUT_REPO)
        tok.push_to_hub(OUTPUT_REPO)
        print(f"pushed RM -> https://huggingface.co/{OUTPUT_REPO}")
    print("RM TRAIN OK")


if __name__ == "__main__":
    main()
