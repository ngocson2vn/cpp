cd ~/
mkdir -p models/llama_3_1_8b/weights
cp ~/.pyenv/versions/3.11.2/lib/python3.11/site-packages/vllm/model_executor/models/llama.py models/llama_3_1_8b/
cp -L ~/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/* models/llama_3_1_8b/weights/

# $ tree models/
# models/
# └── llama_3_1_8b
#     ├── llama.py
#     └── weights
#         ├── config.json
#         ├── generation_config.json
#         ├── LICENSE
#         ├── model-00001-of-00004.safetensors
#         ├── model-00002-of-00004.safetensors
#         ├── model-00003-of-00004.safetensors
#         ├── model-00004-of-00004.safetensors
#         ├── model.safetensors.index.json
#         ├── README.md
#         ├── special_tokens_map.json
#         ├── tokenizer_config.json
#         ├── tokenizer.json
#         └── USE_POLICY.md