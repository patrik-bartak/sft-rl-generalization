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

## Project structure

We aim to keep the project structure as consistent with verl as possible to minimize conflicts. Where possible, all changes should be contained in the `jb` folder. 

Most important parts of the project are explained below. 

```
jb-verl/
    ├── docker/                    - [V] Dockerfiles
    ├── examples/                  - [V] Example code and usage demonstrations, as well as data preprocessing
    ├── jb/                        - [J] JetBrains specific implementations
    │   ├── cluster-configs/           - Kubernetes configuration files for deploying the model training infrastructure
    │   ├── docker/                    - Dockerfiles for containerized environments
    │   ├── experiments/               - Experiment configurations and bash scripts
    │   ├── tests/                     - Tests for JB implementations
    │   └── verl/                      - JetBrains extensions to the veRL framework, mirroring veRL's structure
    │       ├── data_preprocess/          - Data preprocessing scripts for various datasets
    │       │   ├── python_humaneval.py       - HumanEval dataset preprocessing
    │       │   ├── python_mbpp-c_with_humaneval.py - MBPP-C dataset with HumanEval preprocessing
    │       │   ├── kexercises.py             - Kotlin exercises preprocessing
    │       │   └── ...                       - Other preprocessing scripts
    │       ├── trainer/                  - Training code and config
    │       │   ├── ppo/                      - Custom PPO trainer implementations
    │       │   ├── config/                   - Custom hydra config files
    │       │   └── runtime_env_jb.yaml       - Runtime environment config for the Ray cluster
    │       └── utils/                    - Utility functions (for now just reward scoring functions)
    │           └── reward_score/             - Reward scoring functions for different purposes
    │               ├── idegym/                   - IDEGym reward mechanisms
    │               ├── kotlin/                   - Kotlin-specific rewards
    │               ├── python/                   - Python-specific rewards 
    │               └── ...                       - Other reward implementations
    ├── tests/                     - [V] Unit tests, end to end tests
    ├── verl/                      - [V] Core veRL framework code
    ├── .gitignore                 - [V] Git ignore specifications
    ├── .readthedocs.yaml          - [V] ReadTheDocs configuration
    ├── .style.yapf                - [V] YAPF formatting configuration
    ├── LICENSE                    - [V] Project license information
    ├── Notice.txt                 - [V] Additional legal notices
    ├── README-verl.md             - [V] Original veRL documentation
    ├── README.md                  - [J] Main project documentation
    ├── poetry.lock                - [V] Poetry lock file for dependencies
    ├── pyproject-verl.toml        - [V] Original veRL pyproject configuration
    ├── pyproject.toml             - [J] Project configuration and dependency management
    ├── requirements.txt           - [V] Python package requirements
    ├── requirements_sglang.txt    - [V] SG Language specific requirements
    ├── setup.py                   - [V] Package installation script
    └── verl_demo.log              - [V] Demo log output
```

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
