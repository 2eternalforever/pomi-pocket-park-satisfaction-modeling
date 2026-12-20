"""Export selected figures as PNG and PDF."""

import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import plt
import flow, data

p = argparse.ArgumentParser()
p.add_argument("--root", required=True)
p.add_argument("--out", required=True)
p.add_argument("--only", nargs="*", type=int)
a = p.parse_args()
out = Path(a.out)
[(out / s).mkdir(parents=True, exist_ok=True) for s in ("png", "pdf")]
D = data.load(Path(a.root))
for n in a.only or range(1, 8):
    f = flow.fig1(D) if n == 1 else flow.fig2(D) if n == 2 else getattr(data, f"fig{n}")(D)
    f.savefig(out / "png" / f"Figure_{n}.png", dpi=600)
    f.savefig(out / "pdf" / f"Figure_{n}.pdf")
    plt.close(f)
    print("Figure", n)
