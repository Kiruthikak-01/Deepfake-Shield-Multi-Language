import argparse
import subprocess
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser(description="AI Voice Deepfake Shield runner")
    parser.add_argument(
        "service",
        choices=["api", "frontend", "all"],
        help="Service to launch: 'api', 'frontend', or 'all'",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Host address")
    parser.add_argument("--port", type=int, default=8000, help="Port for API (default: 8000)")
    parser.add_argument("--ui-port", type=int, default=8501, help="Port for Streamlit (default: 8501)")
    
    args = parser.parse_args()
    
    if args.service == "api":
        import uvicorn
        uvicorn.run("api.app:app", host=args.host, port=args.port, reload=True)
    elif args.service == "frontend":
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "frontend/app.py",
            "--server.port", str(args.ui_port),
            "--server.address", args.host
        ])
    elif args.service == "all":
        print("To run both services together, please use: docker-compose up --build")


if __name__ == "__main__":
    main()
