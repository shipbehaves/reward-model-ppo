# reward-model-ppo

The classic RLHF loop: train an explicit reward model on preference pairs, then optimize a policy
against it with online RL. DPO collapses these two steps into one; this does them the original way,
so the reward model and the RL loop are visible and debuggable.

## Method

1. **Reward model:** a transformer with a scalar head, trained on (chosen outscores rejected) pairs
   (Bradley-Terry loss).
2. **Online RL:** the policy generates responses, the reward model scores them, and the policy is
   updated to raise reward under a KL penalty to a frozen reference. PPO is the canonical algorithm;
   RLOO (REINFORCE leave-one-out) is the simpler, more stable variant TRL maintains at top level.

## Plan (small steps)

1. **smoke** (free, single 8 GB GPU, e.g. RTX 4070): RewardTrainer + the RL loop run end to end on a
   0.5B model.
2. **reward model**: train on a public preference set (UltraFeedback), report held-out accuracy.
3. **RL**: optimize a small policy against the reward model, watching reward and KL together.
4. **eval + failure analysis**: the canonical failure of this loop is reward hacking / over-
   optimization (reward climbs while real quality stalls and KL blows up). Characterize it, do not
   just report the reward number.

## Reproducibility

`uv` + `uv.lock` pin every dependency. Seeds fixed. Artifacts pushed to the Hub. Each step is a
single documented command.

## Status

Scaffolded. Running the reward-model smoke.
