import json
from pathlib import Path

import pandas as pd
import requests

BODACC_URL = (
    "https://bodacc-datadila.opendatasoft.com/api/explore/v2.1/"
    "catalog/datasets/annonces-commerciales/exports/parquet"
)

PARAMS = {
    "select": (
        "dateparution,registre,commercant,ville,cp,departement_nom_officiel,"
        "familleavis_lib,typeavis_lib,tribunal,jugement,depot"
    ),
    "where": "familleavis = 'collective' AND dateparution >= '2016-01-01'",
    "order_by": "dateparution desc",
    "limit": -1,
}

OUTPUT_PATH = Path("data/raw/bodacc_collectives_10ans.parquet")


def parse_json_col(val):
    """Parse une chaîne JSON (ou un dict déjà décodé) de façon sécurisée."""
    if pd.isna(val):
        return {}
    if isinstance(val, dict):
        return val
    try:
        return json.loads(val)
    except (json.JSONDecodeError, TypeError):
        return {}


def download_bodacc(output_path: Path = OUTPUT_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = output_path.with_suffix(".tmp.parquet")

    print("1/2 Téléchargement des procédures collectives BODACC (2016-2026)...")
    with requests.get(
        BODACC_URL, params=PARAMS, stream=True, allow_redirects=True, timeout=180
    ) as resp:
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        if "text/html" in content_type:
            raise ValueError(
                f"Réponse HTML inattendue ({content_type}), vérifie l'URL BODACC."
            )
        with open(raw_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):  # 1 Mo
                if chunk:
                    f.write(chunk)

    print("2/2 Extraction des champs JSON de la colonne 'jugement'...")
    df = pd.read_parquet(raw_path)

    jugement_df = pd.json_normalize(df["jugement"].apply(parse_json_col))
    jugement_df = jugement_df.add_prefix("jugement_")

    # Fusion et suppression de l'ancienne colonne JSON brute si souhaité
    df = pd.concat(
        [df.drop(columns=["jugement"]).reset_index(drop=True), jugement_df.reset_index(drop=True)],
        axis=1,
    )

    df.to_parquet(output_path, index=False)
    raw_path.unlink(missing_ok=True)  # Supprime le fichier temporaire

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Terminé : {output_path} ({len(df):,} lignes, {size_mb:.1f} Mo)")
    print(f"Colonnes créées : {jugement_df.columns.tolist()}")
    return output_path


if __name__ == "__main__":
    download_bodacc()