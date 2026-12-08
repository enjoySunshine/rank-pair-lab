import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor

def show(tag, vals, k):
    t = Tensor(vals)
    for kind in ("ord", "pos"):
        v, i = t.topk(k, dim=0, largest=True, sorted_=True)
        vs = " ".join(f"{float(x):.6f}" for x in v.tolist())
        ix = " ".join(str(int(x)) for x in i.tolist())
        print(tag, kind, "v", vs, "i", ix, "dtype", v.dtype, "k", k)

if __name__ == "__main__":
    show("tie", [0.2, 0.9, 0.2, 0.7, 0.9], 3)
    show("plain", [0.1, 0.4, 0.3, 0.8, 0.5], 3)
    show("one", [0.3, 0.1, 0.2], 1)
