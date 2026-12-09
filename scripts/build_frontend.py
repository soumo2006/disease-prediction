import json
import os
import shutil
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "static"
OUTPUT_DIR = ROOT / "dist"


def main() -> None:
    api_base = os.environ.get("MEDISENSE_API_BASE_URL", "").strip().rstrip("/")
    parsed = urlparse(api_base)
    if parsed.scheme != "https" or not parsed.netloc or parsed.path or parsed.query or parsed.fragment:
        raise SystemExit(
            "Set MEDISENSE_API_BASE_URL to the HTTPS origin of the deployed Render API."
        )

    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    shutil.copytree(SOURCE_DIR, OUTPUT_DIR)
    config = f"window.MEDISENSE_API_BASE = {json.dumps(api_base)};\n"
    (OUTPUT_DIR / "medisense-config.js").write_text(config, encoding="utf-8")
    print(f"Built Vercel frontend for {parsed.netloc}")


if __name__ == "__main__":
    main()
