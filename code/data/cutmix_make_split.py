"""Write the official code's train_split.pkl from this project's labelled list: the first n indices (into the sorted
full train/A list, as LEVIRDataset sorts it) are the labelled tiles. Usage: make_split.py <full_train_dir> <labelled_A_dir> <out.pkl>"""
import pickle, sys
from pathlib import Path
import numpy as np
full = sorted(str(p) for p in Path(sys.argv[1], "A").glob("*.png"))
lab = {p.name for p in Path(sys.argv[2]).glob("*.png")}
names = [Path(p).name for p in full]
li = [i for i, n in enumerate(names) if n in lab]
ui = [i for i, n in enumerate(names) if n not in lab]
assert len(li) == len(lab), (len(li), len(lab))
ids = np.array(li + ui)
pickle.dump(ids, open(sys.argv[3], "wb"))
print(f"split: {len(full)} train tiles, {len(li)} labelled first; int(0.05 * N) = {int(0.05 * len(full))}")
