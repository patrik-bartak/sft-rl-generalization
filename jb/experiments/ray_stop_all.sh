#!/bin/bash
# Script to stop all running Ray jobs on the cluster, assuming the cluster is forwarded to localhost at port 8266

# Address of the Ray cluster
RAY_ADDRESS="http://127.0.0.1:8266"

echo "Fetching list of running Ray jobs..."

# Get list of running job_ids using Python
RUNNING_JOBS=$(python3 - <<EOF
import ray
from ray.dashboard.modules.job.sdk import JobSubmissionClient

client = JobSubmissionClient("$RAY_ADDRESS")
jobs = client.list_jobs()
running_ids = [job.job_id for job in jobs if job.status.name == "RUNNING" and job.job_id]
print(" ".join(running_ids))
EOF
)

# Check if any running jobs were found
if [ -z "$RUNNING_JOBS" ]; then
  echo "No running jobs found."
  exit 0
fi

# Stop each running job
for JOB_ID in $RUNNING_JOBS; do
  echo "Stopping job: $JOB_ID"
  ray job stop --address="$RAY_ADDRESS" "$JOB_ID"
done

echo "All running jobs have been stopped."
