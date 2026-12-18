"""SHA-256 of the decoded pixels of every LEVIR-CD-256 patch (A, B, label), then one total over the sorted list.
Usage: levir_manifest.py <levir256_dir>. Run on Sonic and on the local machine; the totals must match."""
import hashlib, os, sys
import numpy as np
from PIL import Image
d = sys.argv[1]; rows = []
for sub in ("A", "B", "label"):
    for f in sorted(os.listdir(os.path.join(d, sub))):
        a = np.asarray(Image.open(os.path.join(d, sub, f)))
        rows.append(f"{sub}/{f},{a.shape},{hashlib.sha256(a.tobytes()).hexdigest()}")
print(len(rows), "files, total", hashlib.sha256("\n".join(rows).encode()).hexdigest(), flush=True)
