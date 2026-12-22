"""The sliced cosine similarity of reproduction/shims.py must agree with torch's own to float rounding (1e-6)
on the shapes UniVAD uses.
usage (repository root): python tests/test_sliced_cosine.py [cuda]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reproduction"))
import shims, torch
dev = "cuda" if "cuda" in sys.argv else "cpu"
torch.manual_seed(0); ok = True
for n, m, c in ((1024, 1024, 128), (333, 700, 256), (64, 50, 1536), (65, 1, 1024)):
    a, b = torch.randn(n, 1, c, device=dev), torch.randn(1, m, c, device=dev)
    d = (shims.sliced_cosine_similarity(a, b, dim=2) - torch.nn.functional.cosine_similarity(a, b, dim=2)).abs().max().item()
    ok &= d < 1e-6; print(f"{n}x{m}x{c} on {dev}: largest difference {d}")
print("PASSED" if ok else "FAILED"); sys.exit(not ok)
