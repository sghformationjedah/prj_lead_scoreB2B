from pathlib import Path

import numpy as np
import pandas as pd
import ray

BTP43_PATH = "data/raw/btp43_dataset_ray.parquet"
BILANS_PATH = "data/raw/donnees_financieres_entreprises.parquet"
OUTPUT_FINAL_PATH = "data/raw/btp43_dataset_final.parquet"

# Codes CERFA principaux (liasse normale 2050-2059)
CERFA_MAP = {
    "chiffre_affaires": "FL",
    "resultat_net": "DI",
    "total_actif": "CJ",
    "capitaux_propres": "DL",
    "tresorerie": "CF",
    "dettes_totales": "EC",
    "emprunts_dettes_fin": "DU",
}


def parse_liasse_batch(batch: pd.DataFrame) -> pd.DataFrame:
    """Extrait les postes CERFA clés depuis la colonne liasse (liste de paires)."""
    rows = []
    for liasse in batch["liasse"]:
        d = {}
        if liasse is not None:
            try:
                d = dict(liasse)
            except (TypeError, ValueError):
                d = {}
        row_vals = {}
        for col_name, cerfa_code in CERFA_MAP.items():
            val = d.get(cerfa_code, np.nan)
            row_vals[col_name] = float(val) if pd.notna(val) else np.nan
        rows.append(row_vals)

    df_parsed = pd.DataFrame(rows, index=batch.index)
    out = pd.concat(
        [
            batch[["siren", "date_cloture_exercice", "type_bilan", "confidentiality"]],
            df_parsed,
        ],
        axis=1,
    )
    out["date_cloture_exercice"] = pd.to_datetime(out["date_cloture_exercice"], errors="coerce")
    return out


def compute_financial_features(df_b: pd.DataFrame) -> pd.DataFrame:
    """Agrège l'historique des bilans par SIREN en 1 seule ligne (dernier bilan + dynamique)."""
    df_b = df_b.sort_values(["siren", "date_cloture_exercice"]).copy()

    # Variation annuelle du CA (bornée pour éviter que les valeurs extrêmes ne faussent la moyenne)
    ca_prev = df_b.groupby("siren")["chiffre_affaires"].shift(1)
    df_b["delta_ca_pct"] = (
        (df_b["chiffre_affaires"] - ca_prev) / ca_prev.abs().replace(0, np.nan)
    ).clip(-1.0, 3.0)

    df_b["is_perte"] = (df_b["resultat_net"] < 0).astype(float)

    # Agrégation de la dynamique historique
    df_dyn = (
        df_b.groupby("siren", as_index=False)
        .agg(
            nb_bilans_hist=("date_cloture_exercice", "count"),
            nb_exercices_perte=("is_perte", "sum"),
            delta_ca_pct_last=("delta_ca_pct", "last"),
            delta_ca_pct_mean=("delta_ca_pct", "mean"),
            delta_ca_pct_std=("delta_ca_pct", "std"),
        )
    )

    # Dernier bilan disponible par SIREN
    df_last = (
        df_b.drop_duplicates(subset=["siren"], keep="last")
        .drop(columns=["delta_ca_pct", "is_perte"])
    )

    # Ratios financiers sur le dernier bilan
    ca_safe = df_last["chiffre_affaires"].replace(0, np.nan)
    actif_safe = df_last["total_actif"].replace(0, np.nan)
    cp_safe = df_last["capitaux_propres"].replace(0, np.nan)

    df_last["marge_nette"] = (df_last["resultat_net"] / ca_safe).clip(-5.0, 5.0)
    df_last["ratio_autonomie_financiere"] = (df_last["capitaux_propres"] / actif_safe).clip(-5.0, 5.0)
    df_last["ratio_endettement"] = (df_last["dettes_totales"] / cp_safe.abs()).clip(0.0, 50.0)
    df_last["tresorerie_jours_ca"] = ((df_last["tresorerie"] / ca_safe) * 365.0).clip(-365.0, 1000.0)

    return df_last.merge(df_dyn, on="siren", how="left")


def main():
    ray.init(ignore_reinit_error=True)

    print("1. Chargement de btp43_dataset_ray.parquet...")
    df_btp = pd.read_parquet(BTP43_PATH)
    sirens_btp = set(df_btp["siren"].astype(str).unique())
    print(f"   -> Entreprises BTP 43 : {len(df_btp):,} ({len(sirens_btp):,} SIREN uniques)")

    # Dates de coupure pour éviter tout data leakage sur les défaillantes
    df_cutoff = df_btp[["siren", "date_premiere_procedure"]].copy()
    df_cutoff["date_premiere_procedure"] = pd.to_datetime(
        df_cutoff["date_premiere_procedure"], errors="coerce"
    )

    print("2. Lecture distribuée et filtrage des bilans INPI (uniquement BTP 43)...")
    ds_bilans = ray.data.read_parquet(BILANS_PATH).select_columns(
        ["siren", "date_cloture_exercice", "type_bilan", "confidentiality", "liasse"]
    )
    ds_bilans_btp = ds_bilans.filter(lambda row: str(row.get("siren")) in sirens_btp)
    ds_parsed = ds_bilans_btp.map_batches(parse_liasse_batch, batch_format="pandas")
    df_bilans_btp = ds_parsed.to_pandas()
    print(f"   -> Lignes de bilans trouvées pour BTP 43 : {len(df_bilans_btp):,}")

    print("3. Filtrage anti-data leakage (date_cloture_exercice < date_premiere_procedure)...")
    df_bilans_btp = df_bilans_btp.merge(df_cutoff, on="siren", how="left")
    mask_valid = df_bilans_btp["date_premiere_procedure"].isna() | (
        df_bilans_btp["date_cloture_exercice"] < df_bilans_btp["date_premiere_procedure"]
    )
    df_bilans_btp = df_bilans_btp[mask_valid].drop(columns=["date_premiere_procedure"])
    print(f"   -> Lignes de bilans valides (avant procédure) : {len(df_bilans_btp):,}")

    print("4. Calcul des ratios et des tendances historiques par SIREN...")
    df_bilans_agg = compute_financial_features(df_bilans_btp)
    print(f"   -> SIREN BTP 43 avec au moins 1 bilan valide : {len(df_bilans_agg):,}")

    print("5. Jointure externe (LEFT JOIN) avec btp43_dataset_ray.parquet...")
    df_final = df_btp.merge(df_bilans_agg, on="siren", how="left")
    df_final["has_bilan_depose"] = df_final["date_cloture_exercice"].notna().astype(int)

    # Nettoyage des colonnes catégorielles validées précédemment
    df_final["trancheEffectifsUniteLegale"] = (
        df_final["trancheEffectifsUniteLegale"].fillna("NN").astype(str).str.strip()
    )
    df_final["categorieEntreprise"] = (
        df_final["categorieEntreprise"].fillna("INCONNU").astype(str).str.strip()
    )
    df_final["has_effectif_renseigne"] = (
        df_final["trancheEffectifsUniteLegale"] != "NN"
    ).astype(int)

    Path(OUTPUT_FINAL_PATH).parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(OUTPUT_FINAL_PATH, index=False)

    print(f"\nTerminé ! Fichier sauvegardé : {OUTPUT_FINAL_PATH}")
    print(f"   - Total entreprises (lignes) : {len(df_final):,}")
    print(f"   - SIREN uniques              : {df_final['siren'].nunique():,}")
    print(
        f"   - Avec bilan déposé          : {df_final['has_bilan_depose'].sum():,} "
        f"({df_final['has_bilan_depose'].mean()*100:.2f} %)"
    )
    print(
        f"   - Entreprises défaillantes   : {df_final['defaillance'].sum():,} "
        f"({df_final['defaillance'].mean()*100:.2f} %)"
    )

    ray.shutdown()


if __name__ == "__main__":
    main()