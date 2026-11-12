from pathlib import Path
import sys, argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from cadastria.runners.preprocessing_runner import run_preprocessing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", help="Path of the plan to process (PDF or image).")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs"))
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    out = run_preprocessing(args.pdf, args.out, dpi=args.dpi)
    print("Artifacts:", out["artifacts"])


if __name__ == "__main__":
    main()