#!/bin/bash
# Experiment to train using a unit test reward on the mbpp-c dataset and test on both humaneval and the mbpp-c test set
# with entropy in the reward function and sampling for validation instead of greedy generation

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=jb/verl/trainer/runtime_env_jb.yaml \
    -- \
    python3 jb/verl/data_preprocess/python_mbpp-c_with_humaneval.py --local_dir /home/user/data/python_mbpp-c_with_humaneval

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=jb/verl/trainer/runtime_env_jb.yaml \
    -- \
    python3 -m verl.trainer.main_ppo \
    --config-name="ppo_trainer_jb" \
    --config-path="../../jb/verl/trainer/config" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    data.train_files=/home/user/data/python_mbpp-c_with_humaneval/train.parquet \
    data.val_files=/home/user/data/python_mbpp-c_with_humaneval/test.parquet \
    data.train_batch_size=64 \
    data.max_prompt_length=512 \
    data.max_response_length=512 \
    "data.custom_chat_template='{{ bos_token }}{{ messages }}'" \
    algorithm.adv_estimator=grpo \
    reward_model.reward_manager=prime \
    custom_reward_function.path=jb/verl/utils/reward_score/python/python_test_reward.py \
    custom_reward_function.name=compute_score_from_python_tests \
    actor_rollout_ref.model.path=deepseek-ai/deepseek-coder-1.3b-base \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.entropy_coeff=0.04 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=128 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.logger=['wandb'] \
    trainer.project_name=rl_verl \
    trainer.experiment_name=compiler_python_mbpp-c_with_humaneval_entropy \
    trainer.val_before_train=True \
    trainer.use_custom_eval=True \
    trainer.default_hdfs_dir=null \
    trainer.save_freq=0 \
    trainer.test_freq=70 \
    trainer.total_epochs=70 2>&1 | tee verl_demo.log
