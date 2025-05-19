#!/usr/bin/env python3

import os
from pprint import pprint
# Set CUDA device before any other imports that might use CUDA
os.environ["CUDA_VISIBLE_DEVICES"] = "5"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"


def main():
    from jb.verl.utils.reward_score.python.python_test_reward import compute_score_from_python_tests
    from jb.verl.data_preprocess.python_mbxp import main as get_mbxp_datasets
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    import json
    from pathlib import Path


    model_path = "deepseek-ai/deepseek-coder-1.3b-instruct"

    n_responses = 1024
    goal_responses = 32
    output_dir = "./jb/data/mbxp_rejection_samples"
    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    llm = LLM(model=model_path)
    sampling_params = SamplingParams(
        n=n_responses,
        max_tokens=4000,
        temperature=1.0,
    )

    train_dataset, _ = get_mbxp_datasets()

    python_train_dataset = train_dataset.filter(lambda x: x["extra_info"]["language"] == "python")

    print("Number of python train samples: ", len(python_train_dataset))

    for i, sample in enumerate(python_train_dataset):
        sample_id = sample.get("id", f"sample_{i}")
        output_file = Path(output_dir) / f"{sample_id}.json"
        
        # Skip if already processed
        if output_file.exists():
            print(f"Skipping sample {sample_id} - already processed")
            continue
            
        print(f"Processing sample {sample_id} ({i+1}/{len(python_train_dataset)})")
        pprint(sample["prompt"])
        
        passing_responses = []
        attempt_count = 0
        max_attempts = 10  # Limit the number of attempts to avoid infinite loops
        response_attempts_count = 0
        
        while len(passing_responses) < goal_responses and attempt_count < max_attempts:
            attempt_count += 1
            print(f"  Attempt {attempt_count}: have {len(passing_responses)}/{goal_responses} passing responses")
            
            # Format the prompt using the tokenizer's chat template
            prompt = tokenizer.apply_chat_template(sample["prompt"], tokenize=False)
            
            # Generate responses using vllm
            generations = llm.generate(prompt, sampling_params)
            responses = [output.text for output in generations[0].outputs]
            
            # Evaluate the responses
            # Here we should implement actual reward calculation logic
            # For now, we'll assume all responses with a length > 50 chars pass
            # Replace this with actual reward calculation logic
            for response in responses:
                # Placeholder reward function - replace with actual implementation
                score_dict = compute_score_from_python_tests(None, response, None, sample["extra_info"], server_url="http://localhost:8080")
                reward = score_dict["score"]
                response_attempts_count += 1
                
                if reward >= 1.0:
                    passing_responses.append(response)
                    if len(passing_responses) >= goal_responses:
                        break
        
        passing_responses = passing_responses[:goal_responses]
        
        # If we couldn't get n_responses passing responses after max_attempts, skip this sample
        if len(passing_responses) < goal_responses:
            print(f"Skipping sample {sample_id} - could not get {goal_responses} passing responses after {max_attempts} attempts")
            sample_output = {
                "id": sample_id,
                "prompt": sample["prompt"],
                "hit_response_target": False,
                "passing_responses": passing_responses,
                "response_attempts": response_attempts_count,
                "canonical_solution": sample["extra_info"]["canonical_solution"],
            }
        else:
            # Update the sample with passing responses
            sample_output = {
                "id": sample_id,
                "prompt": sample["prompt"],
                "hit_response_target": True,
                "passing_responses": passing_responses,
                "response_attempts": response_attempts_count,
                "canonical_solution": sample["extra_info"]["canonical_solution"],
            }
        
        # Save to file
        with open(output_file, 'w') as f:
            json.dump(sample_output, f, indent=2)
        
        print(f"  Saved {len(passing_responses)} responses to {output_file}")

    print("Rejection sampling complete!")


if __name__ == "__main__":
    main()

# ps aux | grep mbxp_rejection_sampling.py
# Running PID: 2039836
