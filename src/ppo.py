# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch", "transformers==5.12.1", "trl==1.6.0", "peft==0.19.1",
#   "datasets", "accelerate", "huggingface_hub", "hf_transfer",
# ]
# ///
"""
ppo.py - PPO a policy against the trained reward model (the classic RLHF loop).

Loads: policy (LoRA, ref = adapter-disabled policy), the frozen reward_model, and a trainable
value/critic initialised from the reward model. The policy generates responses to prompts, the
reward model scores them, PPO updates the policy under a KL penalty to the reference.

WATCH reward AND KL together: the canonical failure is reward hacking / over-optimization - reward
climbs while KL blows up and real quality degrades. TRL logs `objective/rlhf_reward` and
`objective/kl`; both matter.

Run (GPU):  hf jobs uv run src/ppo.py --flavor a100-large --secrets HF_TOKEN \
              --env POLICY_MODEL=Qwen/Qwen2.5-1.5B-Instruct --env REWARD_MODEL=yavuz-ai/qwen2.5-1.5b-rm-ultrafeedback \
              --env OUTPUT_REPO=yavuz-ai/qwen2.5-1.5b-ppo
Smoke: tiny POLICY/REWARD + small TOTAL_EPISODES/RESPONSE_LENGTH, see __main__.
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # cut fragmentation OOM

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
from trl.experimental.ppo import PPOConfig, PPOTrainer

POLICY = os.environ.get("POLICY_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
RM = os.environ.get("REWARD_MODEL", "yavuz-ai/qwen2.5-1.5b-rm-ultrafeedback")
PROMPTS = os.environ.get("PROMPTS_DATASET", "trl-lib/ultrafeedback_binarized")
N_PROMPTS = int(os.environ.get("N_PROMPTS", "2000"))
OUTPUT_REPO = os.environ.get("OUTPUT_REPO", "")
TOTAL_EPISODES = int(os.environ.get("TOTAL_EPISODES", "3000"))
RESPONSE_LENGTH = int(os.environ.get("RESPONSE_LENGTH", "128"))
BATCH = int(os.environ.get("BATCH", "8"))
ROLLOUT_BATCH = int(os.environ.get("ROLLOUT_BATCH", "8"))
SEED = int(os.environ.get("SEED", "42"))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.bfloat16 if DEVICE == "cuda" else None


def main():
    tok = AutoTokenizer.from_pretrained(POLICY, padding_side="left")  # generation needs left padding
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    policy = AutoModelForCausalLM.from_pretrained(POLICY, dtype=DT)
    reward_model = AutoModelForSequenceClassification.from_pretrained(RM, num_labels=1, dtype=DT)
    value_model = AutoModelForSequenceClassification.from_pretrained(RM, num_labels=1, dtype=DT)
    for m in (reward_model, value_model, policy):
        m.config.pad_token_id = tok.pad_token_id

    # prompt dataset: take the user turn, render it, expose tokenized input_ids for rollout
    raw = load_dataset(PROMPTS, split=f"train[:{N_PROMPTS}]")

    def prep(row):
        # transformers 5.x returns a BatchEncoding; pull the token-id list out
        enc = tok.apply_chat_template(row["chosen"][:-1], add_generation_prompt=True, return_dict=True)
        return {"input_ids": enc["input_ids"]}

    ds = raw.map(prep, remove_columns=raw.column_names)
    ds = ds.filter(lambda r: 4 < len(r["input_ids"]) <= 256)
    print(f"policy={POLICY} rm={RM} prompts={len(ds)} device={DEVICE}")

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM", target_modules="all-linear")
    cfg = PPOConfig(
        output_dir="out/ppo", learning_rate=3e-6,
        per_device_train_batch_size=BATCH, gradient_accumulation_steps=1, num_mini_batches=1,
        total_episodes=TOTAL_EPISODES, num_ppo_epochs=4, kl_coef=0.05,
        local_rollout_forward_batch_size=ROLLOUT_BATCH,
        response_length=RESPONSE_LENGTH, temperature=0.7,
        bf16=(DEVICE == "cuda"), gradient_checkpointing=(DEVICE == "cuda"),
        logging_steps=1, save_strategy="no", report_to="none", seed=SEED,
        missing_eos_penalty=1.0,
    )
    trainer = PPOTrainer(
        args=cfg, processing_class=tok, model=policy, ref_model=None,
        reward_model=reward_model, value_model=value_model, train_dataset=ds, peft_config=lora,
    )
    trainer.train()

    if OUTPUT_REPO:
        trainer.save_model("out/ppo")
        trainer.push_to_hub(OUTPUT_REPO) if hasattr(trainer, "push_to_hub") else None
        print(f"saved/pushed PPO policy -> {OUTPUT_REPO}")
    print("PPO OK")


if __name__ == "__main__":
    main()
