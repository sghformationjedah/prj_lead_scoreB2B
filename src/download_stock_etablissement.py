from pathlib import Path

import requests

URL_ETAB = "https://www.data.gouv.fr/fr/datasets/r/a29c1297-1f92-4e2a-8f6b-8c902ce96c5f"
OUTPUT_ETAB = Path("data/raw/StockEtablissement_utf8.parquet")


def download_etab(url: str = URL_ETAB, output_path: Path = OUTPUT_ETAB) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Téléchargement de StockEtablissement depuis {url} ...")

    with requests.get(url, stream=True, allow_redirects=True, timeout=300) as resp:
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        if "text/html" in content_type:
            raise ValueError(f"Réponse HTML inattendue ({content_type}), vérifie l'URL.")
        with open(output_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):  # 1 Mo
                if chunk:
                    f.write(chunk)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Téléchargement terminé : {output_path} ({size_mb:.1f} Mo)")
    return output_path


if __name__ == "__main__":
    download_etab()