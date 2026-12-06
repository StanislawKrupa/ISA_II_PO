"""Pobiera CRACK500 z Kaggle (kagglehub) i tworzy plik CSV zbioru testowego.

    uv run python scripts/get_crack500.py                # oficjalny podział test (72 obrazy)
    uv run python scripts/get_crack500.py --split val --limit 20

Dane trafiają do pamięci podręcznej kagglehub (~/.cache/kagglehub); CSV zawiera ścieżki
względne od katalogu data/splits/.

Część masek CRACK500 jest obrócona względem zdjęć (180° lub 90°). Skrypt wykrywa to
automatycznie (crackseg.datacheck) i zapisuje korektę w kolumnie ``mask_transform``;
raport trafia do results/datacheck/. Wyłączenie: --no-orientation-check.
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
    ap.add_argument("--no-orientation-check", action="store_true")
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
    df = pd.DataFrame(rows).assign(mm_per_px="", manual_length="", manual_width="", mask_transform="")
    df.to_csv(out, index=False)

    if not args.no_orientation_check:
        from crackseg.datacheck import check_mask_orientation
        from crackseg.io import load_split

        rep = check_mask_orientation(load_split(out))
        df["mask_transform"] = rep["suggested"].values
        df.to_csv(out, index=False)
        rep_dir = ROOT / "results" / "datacheck"
        rep_dir.mkdir(parents=True, exist_ok=True)
        rep.to_csv(rep_dir / f"crack500_{args.split}_orientation.csv", index=False)
        fixed = rep[rep.suggested != ""]
        print(f"Kontrola orientacji masek: poprawiono {len(fixed)}/{len(rep)} "
              f"({fixed.suggested.value_counts().to_dict()}), do ręcznego sprawdzenia: {int(rep.needs_review.sum())}")
        if rep.needs_review.any():
            print(rep[rep.needs_review].to_string(index=False))
    print(f"Zapisano {len(rows)} obrazów do {out}")


if __name__ == "__main__":
    main()
