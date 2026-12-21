import os, time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import snapshot_download

MODELS = [
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "NousResearch/Llama-2-7b-chat-hf",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "unsloth/Meta-Llama-3.1-8B-Instruct",
]

for m in MODELS:
    t0 = time.time()
    print(f"\n>>> Downloading {m} ...", flush=True)
    path = snapshot_download(
        repo_id=m,
        ignore_patterns=["*.bin", "original/*", "*.pth", "*.msgpack", "*.h5", "*.ot"],
        max_workers=8,
    )
    print(f"<<< Done {m} in {time.time()-t0:.1f}s -> {path}", flush=True)
