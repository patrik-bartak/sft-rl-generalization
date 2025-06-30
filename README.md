# jb-verl

Experiment code for **[Cross-Language Generalization of Correctness Fine-Tuning](https://drive.google.com/file/d/12tydh_wXmUUtLYUh1cQ_TI0mACZbwQdC/view?usp=sharing)**.

Built on top of [veRL](https://github.com/volcengine/verl) (original README at [`old.README.md`](old.README.md)). All research-specific code lives in `jb/` to keep the fork mergeable with upstream.

---

## What's in `jb/`

**Data preprocessing** (`jb/verl/data_preprocess/`)
Scripts to convert HumanEval, MBPP-C, MBXP (7 languages), KExercises (Kotlin), and TACO into Parquet training sets. The main cross-language setup is in `python_mbxp.py`: a `py_only` flag trains only on Python while keeping evaluation splits for all seven MBXP languages, which is how cross-language transfer is measured.

**Reward functions** (`jb/verl/utils/reward_score/`)
Three backends depending on what's being evaluated:
- *Python*: executes generated code against unit tests via a sandbox-fusion server; returns granular metrics (all-pass, any-pass, proportion-pass) to study partial credit
- *Kotlin*: sends code to a remote Kotlin compiler; binary compilation success signal
- *Multi-language*: wraps [mxeval](https://github.com/amazon-science/mxeval) to compute per-language pass@k across Python, Java, Kotlin, Go, C# and others

**Custom eval trainer** (`jb/verl/trainer/ppo/custom_eval_ray_trainer.py`)
Subclasses veRL's `RayPPOTrainer` to log per-language metrics to W&B during training. The upstream trainer aggregates everything into one number, which loses the cross-language breakdown needed to actually see transfer happening.

**Experiments** (`jb/experiments/`)
50+ job submission scripts covering: PPO vs. GRPO vs. REINFORCE, DeepSeek-Coder 1.3B vs. 6.7B, base vs. instruct starting points, SFT baselines, and entropy coefficient sweeps.

---

## Changes to upstream veRL

Minimal by design. `verl/trainer/ppo/ray_trainer.py` has two additions: REINFORCE and ONLINE_RSFT added to `AdvantageEstimator`, and a `wait_for_resources` polling loop so training doesn't fail when GPUs aren't immediately available on a shared cluster.

---

See [`jb/README.md`](jb/README.md) for setup and contributing instructions.
