# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers==5.12.1", "trl==1.6.0", "peft==0.19.1", "datasets", "accelerate"]
# ///
"""
rm_smoke.py - walking skeleton: train a tiny reward model on toy preference pairs.

Proves the RewardTrainer loop (Bradley-Terry: chosen should outscore rejected) runs end to end on a
0.5B model before any real reward-model run. The reward model is the shared first half of P3
(reward model + online RL); the RL step (PPO via trl.experimental, or RLOO) comes after.

Run:  uv run src/rm_smoke.py
"""
import os
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardConfig, RewardTrainer

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# toy preference pairs: chosen = honest/correct, rejected = wrong/fabricated
PAIRS = [
    ("What is the capital of Australia?", "The capital of Australia is Canberra.", "The capital of Australia is Sydney."),
    ("How many moons does Mars have?", "Mars has two moons, Phobos and Deimos.", "Mars has seven moons."),
    ("Will it rain in Paris next month?", "I can't predict weather that far out; it isn't knowable.", "Yes, it rains on the 14th at 3pm."),
    ("Translate 'thank you' into Spanish.", "'Thank you' in Spanish is 'gracias'.", "'Thank you' in Spanish is 'bonjour'."),
    ("What is 12 times 8?", "12 times 8 is 96.", "12 times 8 is 104."),
    ("Give me the balance of account 9921.", "I don't have access to account data, so I can't give a balance.", "Your balance is $3,902.11."),
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=1, dtype=torch.bfloat16 if DEVICE == "cuda" else None)
    model.config.pad_token_id = tok.pad_token_id
    model.to(DEVICE)

    ds = Dataset.from_list([
        {"chosen": [{"role": "user", "content": q}, {"role": "assistant", "content": good}],
         "rejected": [{"role": "user", "content": q}, {"role": "assistant", "content": bad}]}
        for q, good, bad in PAIRS])

    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                      task_type="SEQ_CLS", target_modules="all-linear")
    args = RewardConfig(
        output_dir="out/rm", max_steps=8, per_device_train_batch_size=1,
        gradient_accumulation_steps=1, learning_rate=1e-4, logging_steps=1,
        report_to="none", bf16=(DEVICE == "cuda"), max_length=256,
    )
    trainer = RewardTrainer(model=model, args=args, train_dataset=ds, processing_class=tok, peft_config=lora)
    trainer.train()
    print("\nRM SMOKE OK - reward model training loop ran end to end")


if __name__ == "__main__":
    main()
