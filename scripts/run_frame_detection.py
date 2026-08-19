from pathlib import Path
import sys, argparse, json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from cadastria.runners.frame_runner import run_frame_detection


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", nargs="?",
                    default=str(PROJECT_ROOT / "data/examples/plan.pdf"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs"))
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    out = run_frame_detection(args.pdf, args.out, dpi=args.dpi)
    print(json.dumps(out["result"], indent=4))


if __name__ == "__main__":
    main()