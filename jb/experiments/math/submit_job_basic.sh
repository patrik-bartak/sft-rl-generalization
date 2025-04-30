#!/bin/bash
# Experiment to run an example training run of math reasoning that was in the original verl project
source jb/experiments/vars.sh

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=$JB_RUNTIME_ENV_PATH \
    -- \
    python3 examples/data_preprocess/gsm8k.py --local_dir /home/user/data/gsm8k

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=$JB_RUNTIME_ENV_PATH \
    -- \
    python3 -m verl.trainer.main_ppo \
    --config-name="ppo_trainer_jb" \
    --config-path="../../jb/verl/trainer/config" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    data.train_files=/home/user/data/gsm8k/train.parquet \
    data.val_files=/home/user/data/gsm8k/test.parquet \
    data.train_batch_size=256 \
    data.max_prompt_length=512 \
    data.max_response_length=256 \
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
    trainer.logger=['console'] \
    trainer.project_name=rl_verl \
    trainer.experiment_name=gsm8k \
    trainer.val_before_train=False \
    trainer.default_hdfs_dir=null \
    trainer.save_freq=0 \
    trainer.test_freq=10 \
    trainer.total_epochs=15 2>&1 | tee verl_demo.log
