import json
import re
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

DATA_URL = "https://raw.githubusercontent.com/TheAtticusProject/cuad/main/data.zip"
DOCUMENTS_DIR = Path("corpora/ugly/cuad/documents")


def fetch(url: str = DATA_URL) -> dict:
    print(f"downloading {url} ...")
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read()
    print(f"  {len(payload):,} bytes")
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        with archive.open("CUADv1.json") as handle:
            return json.load(handle)


def extract(data: dict, out_dir: Path = DOCUMENTS_DIR) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: dict[str, int] = {}
    written = 0
    for entry in data["data"]:
        safe = re.sub(r"[^A-Za-z0-9_\-.]", "_", entry["title"])[:150]
        if safe in seen:
            seen[safe] += 1
            safe = f"{safe}__{seen[safe]}"
        else:
            seen[safe] = 0
        (out_dir / f"{safe}.txt").write_text(
            entry["paragraphs"][0]["context"], encoding="utf-8"
        )
        written += 1
    return written


def main() -> None:
    data = fetch()
    count = extract(data)
    print(f"wrote {count} contracts to {DOCUMENTS_DIR}/")
    print("CUAD is CC BY 4.0 (The Atticus Project) — see LICENSE for attribution.")


if __name__ == "__main__":
    main()
