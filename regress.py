import csv
from pathlib import Path

import numpy as np

from fw.huber import Huber
from fw.krr import KernelRidge
from fw.metrics import mae, mse, r2
from fw.prep import Scaler, split

root = Path(__file__).resolve().parent
with (root / "data" / "mariokart.csv").open(encoding="utf-8", newline="") as f:
    auctions = list(csv.DictReader(f))
# OpenIntro identifies these as bundles (a console or ten games), not single games.
bundles = {"110439174663", "130335427560"}
games = [a for a in auctions if a["id"] not in bundles]
x = np.array([[float(a["duration"]), float(a["start_pr"]), float(a["ship_pr"]),
               np.log1p(float(a["seller_rate"])), float(a["wheels"]),
               a["cond"] == "new", a["stock_photo"] == "yes"] for a in games])
y = np.array([float(a["total_pr"]) for a in games])
xtr, xte, ytr, yte = split(x, y, test=0.2, seed=1)
sc = Scaler()
xtr, xte = sc.fit_transform(xtr), sc.transform(xte)

names = {"KernelRidge": KernelRidge(lam=0.1), "Huber": Huber()}
out = root / "out"
out.mkdir(exist_ok=True)
lines = [f"Mario Kart auctions | {len(auctions)} lots | {len(y)} single-game auctions",
         f"{x.shape[1]} listing features | target: total price (USD) | train {len(ytr)} | test {len(yte)}"]
preds = {}

for name, model in names.items():
    center = ytr.mean()
    pred = center + model.fit(xtr, ytr - center).predict(xte)
    preds[name] = pred
    lines.append(f"{name}  MSE {mse(yte, pred):.3f}  MAE {mae(yte, pred):.3f}  R2 {r2(yte, pred):.3f}")

text = "\n".join(lines)
print(text)
(out / "regression.txt").write_text(text, encoding="utf-8")

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

if plt is not None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    lo = min(yte.min(), min(p.min() for p in preds.values()))
    hi = max(yte.max(), max(p.max() for p in preds.values()))
    for ax, (name, pred) in zip(axes, preds.items()):
        ax.scatter(yte, pred, s=12)
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
        ax.set_xlabel("actual price (USD)")
        ax.set_ylabel("predicted price (USD)")
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(out / "regression.png", dpi=120)
