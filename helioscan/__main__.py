"""`python -m helioscan`: run the app on this computer only."""

import argparse
import threading
import webbrowser

import uvicorn

from .api import MODEL_DIR, create_app
from .inference import MODEL_FILE, ModelUnavailable


def main() -> None:
    parser = argparse.ArgumentParser(prog="helioscan", description="Local solar panel inspection app.")
    parser.add_argument(
        "--demo",
        action=argparse.BooleanOptionalAction,
        help="use illustrative sample data (default: only when no trained model is present)",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the app in a browser")
    args = parser.parse_args()

    has_model = (MODEL_DIR / MODEL_FILE).is_file()
    demo = not has_model if args.demo is None else args.demo
    print()
    if demo:
        reason = "" if has_model else f"No trained model at models/{MODEL_FILE}. "
        print(f"  {reason}Starting in demo mode with illustrative sample data.")
        if not has_model:
            print("  To check your own photos, run train.bat (Windows) or sh train.sh (Mac, Linux) once.")
    elif not has_model:
        print(f"  No trained model at models/{MODEL_FILE}. Photos cannot be analysed yet.")
    app = create_app(demo=demo)
    if has_model:
        print("  Loading the model. The first time can take a minute.", flush=True)
        try:
            app.state.models.get()
        except ModelUnavailable as exc:
            print(f"  {exc}", flush=True)
    print(f"  Open http://127.0.0.1:{args.port} in your browser. Press Ctrl+C to stop.\n", flush=True)
    if not args.no_browser:
        threading.Timer(2, webbrowser.open, [f"http://127.0.0.1:{args.port}"]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
