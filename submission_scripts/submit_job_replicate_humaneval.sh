#!/bin/bash

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=verl/trainer/runtime_env_jb.yaml \
    -- \
    python3 examples/data_preprocess/kexercises_with_humaneval.py --local_dir /home/user/data/kexercises_with_humaneval

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=verl/trainer/runtime_env_jb.yaml \
    -- \
    python3 -m verl.trainer.main_ppo \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    data.train_files=/home/user/data/kexercises_with_humaneval/train.parquet \
    data.val_files=/home/user/data/kexercises_with_humaneval/test.parquet \
    data.train_batch_size=128 \
    data.max_prompt_length=512 \
    data.max_response_length=512 \
    algorithm.adv_estimator=grpo \
    reward_model.reward_manager=batch \
    custom_reward_function.path=verl/utils/reward_score/kotlin_compiler_batched.py \
    custom_reward_function.name=compute_score_from_kotlin_compiler \
    actor_rollout_ref.model.path=deepseek-ai/deepseek-coder-1.3b-instruct \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.logger=['wandb'] \
    trainer.project_name=rl_verl \
    trainer.experiment_name=compiler_kexer_humaneval_compiler_and_backticks \
    trainer.val_before_train=False \
    trainer.default_hdfs_dir=null \
    trainer.save_freq=0 \
    trainer.test_freq=10 \
    trainer.total_epochs=15 2>&1 | tee verl_demo.log
