"""Download NASA C-MAPSS (Saxena and Goebel, 2008) into data/raw/.

python -m engine_rul.download
"""

import hashlib
import zipfile

import requests

from engine_rul import RAW

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    zip_path = RAW / "CMAPSSData.zip"
    if not zip_path.exists():
        r = requests.get(URL, headers={"User-Agent": "engine-rul/0.1"}, timeout=120)
        r.raise_for_status()
        if len(r.content) < 1_000_000:
            raise RuntimeError(f"Download too small ({len(r.content)} bytes): not the dataset")
        zip_path.write_bytes(r.content)
    print("sha256", hashlib.sha256(zip_path.read_bytes()).hexdigest())
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith(".txt") and "_FD00" in n]
        for n in names:
            (RAW / n.rsplit("/", 1)[-1]).write_bytes(z.read(n))
    print(f"{len(names)} files in {RAW}")


if __name__ == "__main__":
    main()
