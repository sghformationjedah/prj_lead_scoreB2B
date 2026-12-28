import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import ray

SIRENE_PATH = "data/raw/StockUniteLegale_utf8.parquet"
ETAB_PATH = "data/raw/StockEtablissement_utf8.parquet"
BODACC_PATH = "data/raw/bodacc_collectives_10ans.parquet"
OUTPUT_PATH = "data/raw/btp43_dataset_ray.parquet"

SIRENE_COLS = [
    "siren",
    "dateCreationUniteLegale",
    "etatAdministratifUniteLegale",
    "activitePrincipaleUniteLegale",
    "categorieJuridiqueUniteLegale",
    "trancheEffectifsUniteLegale",
    "categorieEntreprise",
]

ETAB_COLS = [
    "siren",
    "etablissementSiege",
    "codePostalEtablissement",
    "codeCommuneEtablissement",
    "codePostal2Etablissement",
    "codeCommune2Etablissement",
]

BODACC_COLS = [
    "dateparution",
    "registre",
    "typeavis_lib",
    "jugement_nature",
]

# Actes purement administratifs, sanctions personnelles ou libellés génériques sans issue explicite
REGEX_ACTES_ADMIN = (
    r"depot|liste des creances|ordonnance|delai pour deposer|"
    r"designation des organes|interdiction de gerer|faillite personnelle|"
    r"cessation des paiements|reprise des poursuites|arret de la cour d'appel|"
    r"autre jugement prononcant|autre jugement de cloture"
)

# Jugements indiquant une sortie de procédure / absence de risque actuel
REGEX_SORTIE_RISQUE = (
    r"mettant fin|extinction du passif|retractation|cloture de la procedure de sauvegarde"
)

# Jugements de liquidation / fermeture définitive (figent l'âge de l'entreprise)
REGEX_LIQUIDATION_FERMETURE = (
    r"liquidation judiciaire|liquidation des biens|insuffisance d'actif"
)


def fix_encoding(val: str) -> str:
    """Corrige les problèmes d'encodage UTF-8/Latin-1 (Ã© -> é) en conservant les accents propres."""
    if pd.isna(val):
        return ""
    s = str(val).strip()
    s = s.replace("’", "'").replace("\xa0", " ")
    try:
        s = s.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return re.sub(r"\s+", " ", s).strip()


def normalize_text(val: str) -> str:
    """Répare l'encodage, retire les accents et passe en minuscule pour le matching regex."""
    s = fix_encoding(val)
    s = "".join(
        c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)
    )
    return s.lower().strip()


def extract_unique_sirens(registre_val: str) -> list[str]:
    """Supprime les espaces, extrait tous les SIREN (9 chiffres) et dédoublonne."""
    if not isinstance(registre_val, str):
        return []
    cleaned = registre_val.replace(" ", "")
    return list(dict.fromkeys(re.findall(r"\d{9}", cleaned)))


def explode_bodacc_batch(batch: pd.DataFrame) -> pd.DataFrame:
    """Transforme un batch BODACC : filtre Avis initial, normalise et explose 1 ligne par SIREN."""
    batch = batch.copy()

    # 1. Filtrage strict sur Avis initial
    typeavis_norm = batch["typeavis_lib"].apply(normalize_text)
    batch = batch[typeavis_norm == "avis initial"]
    if batch.empty:
        return pd.DataFrame(
            columns=["siren", "dateparution", "jugement_nature", "nature_norm", "est_acte_proc"]
        )

    # 2. Réparation d'encodage (pour l'audit) + normalisation sans accents (pour les règles)
    batch["jugement_nature"] = batch["jugement_nature"].apply(fix_encoding)
    batch["nature_norm"] = batch["jugement_nature"].apply(normalize_text)

    # 3. Marqueur : est-ce un vrai jugement de procédure (hors actes admin / rétractations / sorties) ?
    est_admin = batch["nature_norm"].str.contains(REGEX_ACTES_ADMIN, regex=True, na=False)
    est_sortie = batch["nature_norm"].str.contains(REGEX_SORTIE_RISQUE, regex=True, na=False)
    batch["est_acte_proc"] = (~(est_admin | est_sortie)).astype(int)

    # 4. Explosion par SIREN
    batch["siren_list"] = batch["registre"].apply(extract_unique_sirens)
    batch = batch.explode("siren_list").rename(columns={"siren_list": "siren"})
    batch = batch.dropna(subset=["siren"])
    batch["dateparution"] = pd.to_datetime(batch["dateparution"], errors="coerce")

    return batch[["siren", "dateparution", "jugement_nature", "nature_norm", "est_acte_proc"]]


def extract_departement_from_cp(cp_series: pd.Series) -> pd.Series:
    """Extrait le département depuis un code postal français (5 chiffres)."""
    cp = cp_series.astype(str).str.strip()
    dept = cp.str[:2].where(~cp.str.startswith(("97", "98")), cp.str[:3])
    return dept.where(cp.str.match(r"^\d{5}$"), None)


def extract_departement_from_commune(commune_series: pd.Series) -> pd.Series:
    """Extrait le département depuis un code INSEE commune (gère 2A, 2B et DOM 97x/98x)."""
    c = commune_series.astype(str).str.strip().str.upper()
    dept = c.str[:2].where(~c.str.startswith(("97", "98")), c.str[:3])
    return dept.where(c.str.match(r"^(?:\d{2}|2[AB])\d{3}$"), None)


def main():
    ray.init(ignore_reinit_error=True)

    print("1. Lecture et filtrage distribué de SIRENE (NAF 43)...")
    ds_sirene = ray.data.read_parquet(SIRENE_PATH).select_columns(SIRENE_COLS)
    ds_sirene_43 = ds_sirene.filter(
        lambda row: isinstance(row.get("activitePrincipaleUniteLegale"), str)
        and row["activitePrincipaleUniteLegale"].startswith("43")
    )
    df_sirene_43 = ds_sirene_43.to_pandas()
    print(f"   -> Entreprises SIRENE division 43 : {len(df_sirene_43):,}")

    print("2. Lecture distribuée des établissements (siège + cascade CP/Commune)...")
    ds_etab = ray.data.read_parquet(ETAB_PATH).select_columns(ETAB_COLS)
    df_etab = ds_etab.to_pandas()

    d1 = extract_departement_from_cp(df_etab["codePostalEtablissement"])
    d2 = extract_departement_from_commune(df_etab["codeCommuneEtablissement"])
    d3 = extract_departement_from_cp(df_etab["codePostal2Etablissement"])
    d4 = extract_departement_from_commune(df_etab["codeCommune2Etablissement"])

    df_etab["departement"] = d1.fillna(d2).fillna(d3).fillna(d4)
    df_etab = df_etab.dropna(subset=["departement"])

    df_etab = (
        df_etab.sort_values("etablissementSiege", ascending=False)[["siren", "departement"]]
        .drop_duplicates(subset=["siren"], keep="first")
    )
    print(f"   -> SIREN uniques avec département récupéré : {len(df_etab):,}")

    print("3. Lecture, filtrage (Avis initial) et explosion distribuée de BODACC...")
    ds_bodacc = ray.data.read_parquet(BODACC_PATH).select_columns(BODACC_COLS)
    ds_bodacc_exploded = ds_bodacc.map_batches(explode_bodacc_batch, batch_format="pandas")
    df_bodacc_clean = ds_bodacc_exploded.to_pandas()
    print(f"   -> Lignes BODACC (Avis initial) après explosion : {len(df_bodacc_clean):,}")

    print("4. Agrégation chronologique BODACC par SIREN...")
    df_sorted = df_bodacc_clean.sort_values(["siren", "dateparution"])

    # Historique complet (dates + nombre de procédures)
    hist_agg = (
        df_sorted.groupby("siren", as_index=False)
        .agg(
            date_premiere_procedure=("dateparution", "min"),
            date_derniere_procedure=("dateparution", "max"),
            nb_procedures_ouvertes=("est_acte_proc", "sum"),
        )
    )

    # Dernier jugement de fond (hors actes administratifs / génériques) pour le risque de non-paiement
    df_fond = df_sorted[
        ~df_sorted["nature_norm"].str.contains(REGEX_ACTES_ADMIN, regex=True, na=False)
    ].copy()

    dernier_jug = (
        df_fond.groupby("siren", as_index=False)
        .agg(
            derniere_nature_jugement=("jugement_nature", "last"),
            derniere_nature_norm=("nature_norm", "last"),
        )
    )
    dernier_jug["defaillance"] = (
        ~dernier_jug["derniere_nature_norm"].str.contains(REGEX_SORTIE_RISQUE, regex=True, na=False)
    ).astype(int)
    dernier_jug["est_liquidation_fermeture"] = (
        dernier_jug["derniere_nature_norm"].str.contains(REGEX_LIQUIDATION_FERMETURE, regex=True, na=False)
    ).astype(int)

    df_bodacc_agg = hist_agg.merge(
        dernier_jug[["siren", "derniere_nature_jugement", "defaillance", "est_liquidation_fermeture"]],
        on="siren",
        how="left",
    )
    df_bodacc_agg["defaillance"] = df_bodacc_agg["defaillance"].fillna(0).astype(int)
    df_bodacc_agg["est_liquidation_fermeture"] = (
        df_bodacc_agg["est_liquidation_fermeture"].fillna(0).astype(int)
    )
    print(f"   -> SIREN uniques dans BODACC : {len(df_bodacc_agg):,}")

    print("5. Jointure finale et calcul de age_entreprise_ans...")
    df_final = (
        df_sirene_43
        .merge(df_etab, on="siren", how="left")
        .merge(df_bodacc_agg, on="siren", how="left")
    )
    df_final["defaillance"] = df_final["defaillance"].fillna(0).astype(int)
    df_final["est_liquidation_fermeture"] = (
        df_final["est_liquidation_fermeture"].fillna(0).astype(int)
    )
    df_final["nb_procedures_ouvertes"] = df_final["nb_procedures_ouvertes"].fillna(0).astype(int)

    # Calcul de age_entreprise_ans :
    # - date_derniere_procedure UNIQUEMENT si liquidation / fermeture définitive
    # - date du jour dans tous les autres cas (redressement, sauvegarde, plan, saine, etc.)
    date_creation = pd.to_datetime(df_final["dateCreationUniteLegale"], errors="coerce")
    date_derniere = pd.to_datetime(df_final["date_derniere_procedure"], errors="coerce")
    date_jour = pd.Timestamp.now().normalize()

    date_ref = np.where(
        (df_final["est_liquidation_fermeture"] == 1) & date_derniere.notna(),
        date_derniere,
        date_jour,
    )
    date_ref = pd.to_datetime(date_ref, errors="coerce")
    df_final["age_entreprise_ans"] = ((date_ref - date_creation).dt.days / 365.25).clip(lower=0)

    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(OUTPUT_PATH, index=False)

    print(f"\nTerminé ! Fichier sauvegardé : {OUTPUT_PATH}")
    print(f"   - Total entreprises (lignes)     : {len(df_final):,}")
    print(f"   - SIREN uniques                  : {df_final['siren'].nunique():,}")
    print(f"   - Départements manquants         : {df_final['departement'].isna().sum():,} ({df_final['departement'].isna().mean()*100:.2f} %)")
    print(f"   - Entreprises à risque (1)       : {df_final['defaillance'].sum():,} ({df_final['defaillance'].mean()*100:.2f} %)")
    print(f"   - Liquidations / fermetures      : {df_final['est_liquidation_fermeture'].sum():,} ({df_final['est_liquidation_fermeture'].mean()*100:.2f} %)")
    print(f"   - Avec historique BODACC (>0)    : {(df_final['nb_procedures_ouvertes'] > 0).sum():,}")

    ray.shutdown()


if __name__ == "__main__":
    main()