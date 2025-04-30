#!/bin/bash
# Experiment to replicate the results using the Kotlin compiler and humaneval dataset of the original JB RL repo
# with KL penalty in the reward function
source jb/experiments/vars.sh

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=$JB_RUNTIME_ENV_PATH \
    -- \
    python3 $JB_DATA_PREPROCESS_DIR/kexercises_with_kotlin_humaneval.py

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=$JB_RUNTIME_ENV_PATH \
    -- \
    python3 -m verl.trainer.main_ppo \
    --config-name="ppo_trainer_jb" \
    --config-path="../../jb/verl/trainer/config" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    data.train_files=/home/user/data/kexercises_with_kotlin_humaneval/train.parquet \
    data.val_files=/home/user/data/kexercises_with_kotlin_humaneval/test.parquet \
    data.train_batch_size=128 \
    data.max_prompt_length=1024 \
    data.max_response_length=1024 \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=True \
    algorithm.kl_penalty=low_var_kl \
    algorithm.kl_ctrl.type=adaptive \
    algorithm.kl_ctrl.kl_coef=10 \
    algorithm.kl_ctrl.horizon=1000 \
    algorithm.kl_ctrl.target_kl=0.1 \
    reward_model.reward_manager=batch \
    custom_reward_function.path=$JB_REWARD_FN_DIR/kotlin/kotlin_compiler_batched_with_humeneval.py \
    custom_reward_function.name=compute_score_from_kotlin_compiler_humaneval \
    actor_rollout_ref.model.path=deepseek-ai/deepseek-coder-1.3b-instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    trainer.logger=['wandb'] \
    trainer.project_name=rl_verl \
    trainer.experiment_name=compiler_kexer_humaneval_compiler_and_backticks \
    trainer.val_before_train=True \
    trainer.use_custom_eval=True \
    trainer.default_hdfs_dir=null \
    trainer.save_freq=0 \
    trainer.test_freq=10 \
    trainer.total_epochs=15 2>&1 | tee verl_demo.log
