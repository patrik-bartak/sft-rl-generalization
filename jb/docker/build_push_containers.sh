
# Base
docker build -t registry.jetbrains.team/p/ml-4-se-lab/rlft/verl-base:0.0.0 . && \
docker tag registry.jetbrains.team/p/ml-4-se-lab/rlft/verl-base:0.0.0 registry.jetbrains.team/p/ml-4-se-lab/rlft/verl-base:latest && \
docker push registry.jetbrains.team/p/ml-4-se-lab/rlft/verl-base:0.0.0 && \
docker push registry.jetbrains.team/p/ml-4-se-lab/rlft/verl-base:latest

# Multilingual
docker build -t registry.jetbrains.team/p/ml-4-se-lab/rlft/verl-multilingual:0.0.0 -f multilingual.Dockerfile . && \
docker tag registry.jetbrains.team/p/ml-4-se-lab/rlft/verl-multilingual:0.0.0 registry.jetbrains.team/p/ml-4-se-lab/rlft/verl-multilingual:latest && \
docker push registry.jetbrains.team/p/ml-4-se-lab/rlft/verl-multilingual:0.0.0 && \
docker push registry.jetbrains.team/p/ml-4-se-lab/rlft/verl-multilingual:latest
