from pathlib import Path
import sys, argparse, json, os

from dotenv import load_dotenv
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from cadastria.pipeline import process_pdf


def main():
    ap = argparse.ArgumentParser(description="Run the full CadastrIA pipeline on one PDF.")
    ap.add_argument("pdf", nargs="?",
                    default=str(PROJECT_ROOT / "data/examples/plan.pdf"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs"))
    ap.add_argument("--gradio-url", default=os.getenv("GRADIO_URL"))
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--epsg", type=int, default=26191)
    args = ap.parse_args()

    if not args.gradio_url:
        raise SystemExit("Set GRADIO_URL in .env or pass --gradio-url")

    result = process_pdf(
        args.pdf, args.out,
        gradio_url=args.gradio_url, dpi=args.dpi, epsg=args.epsg,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()