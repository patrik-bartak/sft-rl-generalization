# ml-4-se-lab/jb-verl

```
RUN python3 -m pip install virtualenv && \
    python3 -m virtualenv ./.venv && \
    ./.venv/bin/pip install -e ./
```

TODO: 
1. add .env with wandb key

## Getting Started

Copy `verl/trainer/runtime_env.yaml` into `verl_jb/trainer/runtime_env_jb.yaml` and add env vars such as wandb key, aws key, hf token. 

Run `poetry install` to install requirements. 
- optional requirements can be installed using `--extras` such as `poetry install --extras="vllm test mxeval codebleu"`

(Optional) Deploy cluster using `cluster-configs`
- make sure to change the deployment and service names to something unique

Submit a job using `submission_scripts/submit_job_basic.sh`

## Prerequisites

What things you need to install the software and how to install them.

```
Examples
```

## Deployment

Add additional notes about how to deploy this on a production system.

## Resources

Add links to external resources for this project, such as CI server, bug tracker, etc.
