
# Base
docker build -t REDACTED_DOCKER_REGISTRY/verl-base:0.0.0 . && \
docker tag REDACTED_DOCKER_REGISTRY/verl-base:0.0.0 REDACTED_DOCKER_REGISTRY/verl-base:latest && \
docker push REDACTED_DOCKER_REGISTRY/verl-base:0.0.0 && \
docker push REDACTED_DOCKER_REGISTRY/verl-base:latest

# Multilingual
docker build -t REDACTED_DOCKER_REGISTRY/verl-multilingual:0.0.0 -f multilingual.Dockerfile . && \
docker tag REDACTED_DOCKER_REGISTRY/verl-multilingual:0.0.0 REDACTED_DOCKER_REGISTRY/verl-multilingual:latest && \
docker push REDACTED_DOCKER_REGISTRY/verl-multilingual:0.0.0 && \
docker push REDACTED_DOCKER_REGISTRY/verl-multilingual:latest
