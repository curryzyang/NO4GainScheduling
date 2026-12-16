"""Plot analytic coefficient examples from the saved training records."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from physics import from_record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="data/mixed_40000")
    p.add_argument("--samples",type=int,default=8)
    args = p.parse_args()
    root = Path(args.data)
    records = json.loads((root/"records.json").read_text())
    if not 1<=args.samples<=len(records):
        p.error("Invalid number of plotted records")
    with np.load(root/"splits.npz") as split:
        ids = split["train"][:args.samples]
    fig,axes = plt.subplots(1,4,figsize=(16,3.2),constrained_layout=True)
    for i in ids:
        profile = from_record(records[int(i)],501)
        for ax,values in zip(axes,[profile.lam,profile.mu,profile.plus,profile.minus]):
            ax.plot(profile.x,values,lw=1.1)
    for ax,name in zip(axes,[r"$\lambda(x)$",r"$\mu(x)$",r"$\bar\sigma^+(x)$",r"$\bar\sigma^-(x)$"]):
        ax.set(xlabel="x",ylabel=name)
    for ext in ["png","pdf"]:
        fig.savefig(root/f"training_functions.{ext}",dpi=200)
    plt.close(fig)


if __name__=="__main__":
    main()
