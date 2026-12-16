"""Check that re-encoding original chunks reproduces the Oct 2025 stored vectors,
and which prompt (query vs passage) they were encoded with."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_original import load_jina, load_indexes
import torch

model = load_jina()
text_index, image_index, qmeta, imeta = load_indexes()
ids = [1, 7, 13, 28]
stored = np.stack([text_index.reconstruct(i) for i in ids])
print("stored norms:", np.round(np.linalg.norm(stored, axis=1), 4))
with torch.no_grad():
    as_query = np.stack([e.float().cpu().numpy() for e in model.encode_text([qmeta["texts"][i] for i in ids], task="retrieval")])
    as_passage = np.stack([e.float().cpu().numpy() for e in model.encode_text([qmeta["texts"][i] for i in ids], task="retrieval", prompt_name="passage")])
cos = lambda a, b: (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
print("cos(stored, re-encoded as QUERY)  :", np.round(cos(stored, as_query), 4))
print("cos(stored, re-encoded as PASSAGE):", np.round(cos(stored, as_passage), 4))
