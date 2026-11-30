"""Pobiera CRACK500 z Kaggle (kagglehub) i tworzy plik CSV zbioru testowego.

    uv run python scripts/get_crack500.py                # oficjalny podział test (72 obrazy)
    uv run python scripts/get_crack500.py --split val --limit 20

Dane trafiają do pamięci podręcznej kagglehub (~/.cache/kagglehub); CSV zawiera ścieżki
względne od katalogu data/splits/.
"""

import argparse
import os
from pathlib import Path

import kagglehub
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = Path(kagglehub.dataset_download("sj26717/crack500")) / "CRACK500"
    out = Path(args.out) if args.out else ROOT / "data" / "splits" / f"crack500_{args.split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for line in (base / "splits" / f"{args.split}.lst").read_text().splitlines():
        if not line.strip():
            continue
        img, mask = line.split()
        rel = lambda p: Path(os.path.relpath(base / p, out.parent)).as_posix()  # noqa: E731
        rows.append({"image": rel(img), "mask": rel(mask)})
    if args.limit:
        rows = rows[: args.limit]
    pd.DataFrame(rows).assign(mm_per_px="", manual_length="", manual_width="").to_csv(out, index=False)
    print(f"Zapisano {len(rows)} obrazów do {out}")


if __name__ == "__main__":
    main()
