from pathlib import Path

import numpy as np

from fw.lda import LDA
from fw.metrics import accuracy, confusion, macro_f1
from fw.prep import Scaler
from fw.qda import QDA

root = Path(__file__).resolve().parent
raw = np.loadtxt(root / "data" / "Skin_NonSkin.txt", dtype=np.uint8)
x, y = raw[:, :3], raw[:, 3]
# Keep all occurrences of a BGR triplet on one side of the split.
colors, group = np.unique(x, axis=0, return_inverse=True)
group = group.reshape(-1)
order = np.random.default_rng(1).permutation(len(colors))
test = np.isin(group, order[:len(colors) // 5])
xtr, xte, ytr, yte = x[~test], x[test], y[~test], y[test]
sc = Scaler()
xtr, xte = sc.fit_transform(xtr), sc.transform(xte)

names = {"LDA": LDA(), "QDA": QDA()}
out = root / "out"
out.mkdir(exist_ok=True)
lines = [f"Skin Segmentation | {len(y)} pixels | 3 features (B,G,R)",
         f"{len(colors)} distinct colors | train {len(ytr)} | test {len(yte)}",
         "classes: 1 = skin, 2 = non-skin"]

for name, model in names.items():
    pred = model.fit(xtr, ytr).predict(xte)
    classes, mat = confusion(yte, pred)
    lines.append(f"{name}  accuracy {accuracy(yte, pred):.3f}  macro-F1 {macro_f1(yte, pred):.3f}")
    lines.append("classes " + " ".join(str(c) for c in classes))
    lines.append(np.array2string(mat))

text = "\n".join(lines)
print(text)
(out / "classification.txt").write_text(text, encoding="utf-8")

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

if plt is not None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, (name, model) in zip(axes, names.items()):
        pred = model.predict(xte)
        classes, mat = confusion(yte, pred)
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("pred")
        ax.set_ylabel("true")
        ax.set_title(name)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out / "classification.png", dpi=120)
