import sys

import requests

from settings import KIBA_URL, RAW_DIR

FILES = [
    "Y",
    "ligands_can.txt",
    "proteins.txt",
    "folds/train_fold_setting1.txt",
    "folds/test_fold_setting1.txt",
]


def download_all(force=False):
    for name in FILES:
        url = KIBA_URL + "/" + name
        path = RAW_DIR / name
        path.parent.mkdir(parents=True, exist_ok=True)

        if path.exists() and not force:
            print("Already downloaded:", path)
            continue

        print("Downloading:", url)
        response = requests.get(url, timeout=60)
        if response.status_code != 200:
            raise RuntimeError(f"Download failed for {url} (status {response.status_code})")

        content_type = response.headers.get("Content-Type", "").lower()
        if "text/html" in content_type:
            raise RuntimeError("Server sent an HTML page instead of the data: " + url)

        path.write_bytes(response.content)
        print("Saved:", path)

    print("All KIBA files are ready in", RAW_DIR)


if __name__ == "__main__":
    download_all(force="--force" in sys.argv)
