from pathlib import Path
import sys, argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from cadastria.webapp.server import run


def main():
    ap = argparse.ArgumentParser(description="Start the local CadastrIA web platform.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open", action="store_true",
                    help="Open the page in the default browser once the server is up.")
    ap.add_argument("--no-reader", action="store_true",
                    help="Do not load PaddleOCR: numbers are typed by hand.")
    args = ap.parse_args()

    return run(PROJECT_ROOT, host=args.host, port=args.port,
               use_reader=not args.no_reader, open_browser=args.open)


if __name__ == "__main__":
    sys.exit(main())
