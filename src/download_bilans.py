from pathlib import Path

import requests

URL_BILANS = "https://www.data.gouv.fr/fr/datasets/r/c4ac8f98-2c97-4417-9070-0cbb9de03875"
OUTPUT_BILANS = Path("data/raw/donnees_financieres_entreprises.parquet")


def download_bilans(url: str = URL_BILANS, output_path: Path = OUTPUT_BILANS) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Téléchargement des données financières détaillées depuis {url} ...")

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
    download_bilans()