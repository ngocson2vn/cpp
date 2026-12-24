# Steps
## Step 1: Make llama model
```bash
pip install vllm huggingface_hub
hf auth login          # paste your token when prompted
hf auth whoami         # confirms which account is active

hf download meta-llama/Llama-3.1-8B-Instruct --exclude "original/*"
# The --exclude skips the original/ folder, which holds a second copy of the weights in Meta’s own format that you don’t need.

# The model's weights will be downloaded to `~/.cache/huggingface/hub/`
ls -l ~/.cache/huggingface/hub/

# Copy llama model code and weights to models/
./make_model.sh
```

## Step 2: Load llama model
```bash
./build_worker_and_load.sh
```
