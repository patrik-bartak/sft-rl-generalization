# Submit the job
kubectl apply -f cluster-configs/jobs/job.yaml

# Wait for the pod associated with the job to be ready (adjust the timeout as needed)
kubectl wait --for=condition=ready pod -l job-name=verl-training-job --timeout=60s

# Retrieve the name of the pod for the job
POD_NAME=$(kubectl get pods -l job-name=verl-training-job -o jsonpath='{.items[0].metadata.name}')

# Tail the logs from that pod
kubectl logs -f "$POD_NAME"

# TODO:
# - port forward into the pod
# - submit the job
# - tail the logs
