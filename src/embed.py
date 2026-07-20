"""
Shared embedding utilities (GPU sentence encoder) + catalog index construction.

Design notes
------------
* Encoder: Qwen3-Embedding-0.6B. ToolDreamer (2510.19791) used Qwen3-8B for exactly this job
  (embedding hypothetical tool descriptions against a real tool catalog); the 0.6B sibling is the
  same family/training recipe and fits comfortably alongside everything else on one A6000.
* TWO VIEWS per tool. CRAFT (2309.17428) found that ablating the *function-name* retrieval view
  costs more than any other view (>6.6 SAcc), so we index name and description separately rather
  than concatenating them into one vector where a long description would drown the name.
* Embeddings are L2-normalised so a dot product is cosine similarity.

Run: python src/embed.py     (builds and caches the catalog index)
"""
import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
CACHE = os.path.join(ROOT, ".cache")
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"

os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".cache/hf"))
# This container has no C compiler, so torch 2.13's native-JIT path cannot build its Triton kernel
# for the RoPE `bmm_outer_product` op. Disable that dispatch and use eager attention; numerics are
# unchanged (it is a kernel-selection switch, not an algorithmic one), only speed differs.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

_model = None


def get_model():
    """Lazily load the encoder onto GPU (fp16). Cached across calls within a process."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        mk = {"attn_implementation": "eager"}
        if dev == "cuda":
            mk["torch_dtype"] = torch.float16
        _model = SentenceTransformer(MODEL_NAME, device=dev, model_kwargs=mk)
        # Tool names and descriptions are short; 256 tokens covers the 1000-char inputs we build.
        # Capping it matters because eager attention is O(L^2) in memory and these GPUs are shared.
        _model.max_seq_length = 256
        print(f"[embed] loaded {MODEL_NAME} on {dev}")
    return _model


def encode(texts, batch_size=64, desc=None):
    """Encode a list of strings -> (n, d) float32 L2-normalised array."""
    m = get_model()
    v = m.encode(list(texts), batch_size=batch_size, convert_to_numpy=True,
                 normalize_embeddings=True, show_progress_bar=False)
    return v.astype(np.float32)


def name_view(name: str) -> str:
    """Normalise a tool identifier into readable words.

    Both sides of the match are noisy: RapidAPI names are snake/camel-cased slugs, and 97.1% of
    real MCP descriptions carry at least one documentation smell (2602.14878). Normalising both
    sides identically is what makes the name view comparable at all.
    """
    import re
    s = re.sub(r"[._\-/]+", " ", str(name))
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)          # splitCamelCase
    s = re.sub(r"\((.*?)\)", " ", s)                        # drop call arguments
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def load_catalog():
    return [json.loads(l) for l in open(os.path.join(OUT, "catalog.jsonl"))]


def build_catalog_index(force=False):
    """Embed the real-tool catalog under both views; cache to .npy."""
    os.makedirs(CACHE, exist_ok=True)
    fn_name = os.path.join(CACHE, "cat_name.npy")
    fn_desc = os.path.join(CACHE, "cat_desc.npy")
    cat = load_catalog()
    if not force and os.path.exists(fn_name) and os.path.exists(fn_desc):
        en, ed = np.load(fn_name), np.load(fn_desc)
        if len(en) == len(cat):
            return cat, en, ed
    print(f"[embed] encoding {len(cat)} catalog tools (name view)...")
    en = encode([name_view(c["name"]) for c in cat])
    print(f"[embed] encoding {len(cat)} catalog tools (description view)...")
    ed = encode([f"{name_view(c['name'])}: {c['description']}"[:1000] for c in cat])
    np.save(fn_name, en)
    np.save(fn_desc, ed)
    return cat, en, ed


if __name__ == "__main__":
    cat, en, ed = build_catalog_index()
    print(f"[embed] catalog index ready: {en.shape} name, {ed.shape} desc")
