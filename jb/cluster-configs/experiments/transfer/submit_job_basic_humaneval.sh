#!/bin/bash

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=verl_jb/trainer/runtime_env_jb.yaml \
    -- \
    python3 examples/data_preprocess/gsm8k.py --local_dir /home/user/data/gsm8k

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=verl_jb/trainer/runtime_env_jb.yaml \
    -- \
    python3 verl_jb/data_preprocess/kexercises_with_kotlin_humaneval.py --local_dir /home/user/data/kexercises_with_kotlin_humaneval

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=verl_jb/trainer/runtime_env_jb.yaml \
    -- \
    python3 -m verl.trainer.main_ppo \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    data.train_files=/home/user/data/gsm8k/train.parquet \
    data.val_files=/home/user/data/kexercises_with_kotlin_humaneval/test.parquet \
    data.train_batch_size=256 \
    data.max_prompt_length=512 \
    data.max_response_length=256 \
    reward_model.reward_manager=naive \
    reward_model.reward_val_manager=batch \
    custom_val_reward_function.path=verl_jb/utils/reward_score/kotlin/kotlin_compiler_batched_with_humeneval.py \
    custom_val_reward_function.name=compute_score_from_kotlin_compiler_humaneval \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    critic.optim.lr=1e-5 \
    critic.model.path=Qwen/Qwen2.5-0.5B-Instruct \
    critic.ppo_micro_batch_size_per_gpu=4 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.use_custom_eval=True \
    trainer.logger=['wandb'] \
    trainer.project_name=rl_verl \
    trainer.experiment_name=gsm8k_humaneval \
    trainer.default_hdfs_dir=null \
    trainer.save_freq=0 \
    trainer.test_freq=10 \
    trainer.total_epochs=15 2>&1 | tee verl_demo.log
