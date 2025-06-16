#!/bin/bash
# Experiment to train using a unit test reward on the mbpp-c dataset and test on both humaneval and the mbpp-c test set

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=jb/verl/trainer/runtime_env_jb.yaml \
    -- \
    python3 jb/verl/data_preprocess/python_mbxp.py --local_dir /home/user/data/python_mbxp --py_only

# !!!
# Add --instruct_prompt to the command above to use the instruct prompt

ray job submit --address="http://127.0.0.1:8266" \
    --runtime-env=jb/verl/trainer/runtime_env_jb.yaml \
    -- \
    python3 -m verl.trainer.main_ppo \
    --config-name="ppo_trainer_jb" \
    --config-path="../../jb/verl/trainer/config" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    data.train_files=/home/user/data/python_mbxp/train.parquet \
    data.val_files=/home/user/data/python_mbxp/test.parquet \
    data.train_batch_size=64 \
    data.max_prompt_length=2200 \
    data.max_response_length=2000 \
    "data.custom_chat_template='{{ bos_token }}{{ messages }}'" \
    +data.complete_final_message=False \
    actor_rollout_ref.rollout.max_num_batched_tokens=4200 \
    algorithm.adv_estimator=grpo \
    reward_model.reward_manager=prime_with_multi_eval \
    custom_reward_function.path=jb/verl/utils/reward_score/python/python_test_reward.py \
    custom_reward_function.name=compute_score_from_python_tests \
    actor_rollout_ref.model.path=deepseek-ai/deepseek-coder-1.3b-base \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=16 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.log_val_generations=10000 \
    trainer.logger=['wandb'] \
    trainer.project_name=rl_verl \
    trainer.experiment_name=python_mbxp_base-no-template_grpo_1.3b_1e-6_sampled_16 \
    trainer.val_before_train=True \
    trainer.use_custom_eval=True \
    trainer.default_hdfs_dir=null \
    trainer.save_freq=4000 \
    trainer.test_freq=4000 \
    trainer.total_epochs=32 2>&1 | tee verl_demo.log
