from pathlib import Path

import requests

URL = "https://www.data.gouv.fr/fr/datasets/r/350182c9-148a-46e0-8389-76c2ec1374a3"
OUTPUT_PATH = Path("data/raw/StockUniteLegale_utf8.parquet")


def download_file(url: str = URL, output_path: Path = OUTPUT_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Téléchargement depuis {url} ...")

    with requests.get(url, stream=True, allow_redirects=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(output_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):  # 1 Mo
                if chunk:
                    f.write(chunk)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Téléchargement terminé : {output_path} ({size_mb:.1f} Mo)")
    return output_path


if __name__ == "__main__":
    download_file()