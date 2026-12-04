"""Build step: download ONE copy of the embedding model into the image, so containers start offline.

    python download_model.py <hf_id> <target_dir> [trust_remote_code]

Only the files sentence-transformers needs are fetched (no ONNX export, images or extra heads), and the
model is then loaded from <target_dir> by path, so no Hugging Face lookup happens at runtime.
"""
import sys

from huggingface_hub import HfApi, snapshot_download
from sentence_transformers import SentenceTransformer

hf_id, target = sys.argv[1], sys.argv[2]
trust_remote_code = len(sys.argv) > 3 and sys.argv[3].lower() in {"1", "true", "yes"}

files = HfApi().list_repo_files(hf_id)
ignore = ["onnx/*", "openvino/*", "imgs/*", "*.jpg", "*.png", "*.onnx", "*.onnx_data", "*.h5", "*.msgpack",
          "*.ot", "colbert_linear.pt", "sparse_linear.pt", "flax_model*", "tf_model*", "rust_model*"]
if any(f.endswith(".safetensors") for f in files):
    ignore.append("*.bin")              # keep a single weights format
snapshot_download(hf_id, local_dir=target, ignore_patterns=ignore)

model = SentenceTransformer(target, device="cpu", trust_remote_code=trust_remote_code)
dim = model.encode(["warm up"], normalize_embeddings=True).shape[1]
print(f"Baked {hf_id} into {target} ({dim}-dim vectors)")
