#!/bin/bash
# Script to stop a Ray job by job ID, assuming the cluster is forwarded to localhost at port 8266

# Address of the Ray cluster
RAY_ADDRESS="http://127.0.0.1:8266"

if [ $# -ne 1 ]; then
  echo "Usage: $0 <job_id>"
  exit 1
fi

JOB_ID="$1"

echo "Stopping Ray job: $JOB_ID"
ray job stop --address="$RAY_ADDRESS" "$JOB_ID"

if [ $? -eq 0 ]; then
  echo "Job $JOB_ID has been stopped."
else
  echo "Failed to stop job $JOB_ID."
  exit 1
fi 
