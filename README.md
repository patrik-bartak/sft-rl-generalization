# ml-4-se-lab/jb-verl

## Getting Started

Copy `verl/trainer/runtime_env.yaml` into `jb/verl/trainer/runtime_env_jb.yaml` and add env vars such as wandb key, aws key, hf token. 

Run `poetry install` to install requirements. 
- optional requirements can be installed using `--extras` such as `poetry install --extras="vllm test mxeval codebleu"`

Deploy cluster using `kubectl apply -f <yaml>` and one of the `jb/cluster-configs`
- make sure to change the deployment and service names to something unique
- free up resources with `kubectl delete -f <yaml>`

Submit a job using `jb/experiments/math/submit_job_basic.sh`

Stop all jobs using `jb/experiments/ray_stop_all.sh`

## Available experiments

### Datasets

From veRL
- GSM8k
- GEO3k
- Hellaswag

Added
- Kexercises
- MBPP
- Humaneval

### Rewards

From veRL
- Reasoning with ground truth (math, multiple choice)

Added
- IDEGym
- Kotlin compiler
- Python syntax + test
- CodeBLEU similarity
- Format reward

For code generation, it is possible to do 1) direct completion or 2) chat completion. Direct completion only generates code from a signature and chat completion formats the prompt in a chat structure, allowing some reasoning, and outputting the code in a specific format. 

## Contributing

The `jb` dir should be used as much as possible for all changes, unless it is necessary to change verl code. In that case it should be changed minimally. It's probably best to mirror the directory structure of verl in the jb folder to enable keeping up with verl and contributing to verl as easy as possible. 

### Data preprocessing

See the example [here](jb/experiments/math/submit_job_basic.sh). 

New preprocessing should be added to `jb/verl/data_preprocess`.

### Adding rewards

New should be added to `jb/verl/utils/reward_score`

### Experiments

New experiments should be added to `jb/experiments`.

## Resources

- Based on [veRL](https://github.com/volcengine/verl)
- [Original README](README-verl.md)
