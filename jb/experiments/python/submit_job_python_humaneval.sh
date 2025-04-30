#!/bin/bash
# Experiment to train using a unit test reward on the humaneval dataset and test on the humaneval test set

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=verl_jb/trainer/runtime_env_jb.yaml \
    -- \
    python3 verl_jb/data_preprocess/python_humaneval_split.py --local_dir /home/user/data/python_humaneval_split

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=verl_jb/trainer/runtime_env_jb.yaml \
    -- \
    python3 -m verl.trainer.main_ppo \
    --config-name="ppo_trainer_jb" \
    --config-path="../../jb/verl/trainer/config" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    data.train_files=/home/user/data/python_humaneval_split/train.parquet \
    data.val_files=/home/user/data/python_humaneval_split/test.parquet \
    data.train_batch_size=128 \
    data.max_prompt_length=1024 \
    data.max_response_length=4024 \
    "data.custom_chat_template='{{ bos_token }}{{ messages }}'" \
    algorithm.adv_estimator=grpo \
    reward_model.reward_manager=naive \
    custom_reward_function.path=verl/utils/reward_score/python/python_test_reward.py \
    custom_reward_function.name=compute_score_from_python_tests \
    actor_rollout_ref.model.path=deepseek-ai/deepseek-coder-1.3b-instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.logger=['wandb'] \
    trainer.project_name=rl_verl \
    trainer.experiment_name=compiler_python_humaneval_split_holdout \
    trainer.val_before_train=True \
    trainer.use_custom_eval=True \
    trainer.default_hdfs_dir=null \
    trainer.save_freq=0 \
    trainer.test_freq=10 \
    trainer.total_epochs=50 2>&1 | tee verl_demo.log
