from jb.verl.data_preprocess.python_mbxp import main as get_mbxp_datasets
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

model_path = "deepseek-ai/deepseek-coder-1.3b-instruct"

n_responses = 32

tokenizer = AutoTokenizer.from_pretrained(model_path)
llm = LLM(model=model_path)
sampling_params = SamplingParams(
    n=n_responses,
    max_tokens=6000,
    temperature=1.0,
)

train_dataset, _ = get_mbxp_datasets()

for sample in train_dataset:
    passing_responses = []
    while len(passing_responses) < n_responses:
        prompt = tokenizer.apply_chat_template(sample["prompt"], tokenize=False)

        # responses = llm.generate(prompt, sampling_params)
        # responses = [response.text for response in responses]
        responses = [f"resp_{i}" for i in range(n_responses)]

        # Get the rewards
        rewards = [0.0 for _ in range(n_responses)]

        # Reject the responses with non 1 reward
        for i, response in enumerate(responses):
            if rewards[i] >= 1.0:
                passing_responses.append(response)
    
    passing_responses = passing_responses[:n_responses]
    assert len(passing_responses) == n_responses

    sample["passing_responses"] = passing_responses



# Get the prompt using the tokenizer apply_chat_template

# Use vllm to generate 32 responses

# Get rewards for these responses

# Reject the responses with non 1 reward

# Repeat until we have 32 responses with 1 reward for each prompt

