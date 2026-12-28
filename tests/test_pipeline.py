import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from merge_bilans_btp43 import compute_financial_features, parse_liasse_batch
from pipeline_ray_btp43 import (
    explode_bodacc_batch,
    extract_departement_from_commune,
    extract_departement_from_cp,
    extract_unique_sirens,
    fix_encoding,
    normalize_text,
)


def test_fix_encoding_and_normalize_text():
    raw = "ClÃ´ture  pour\xa0insuffisance d’actif"
    assert fix_encoding(raw) == "Clôture pour insuffisance d'actif"
    assert normalize_text(raw) == "cloture pour insuffisance d'actif"
    assert fix_encoding(None) == ""


def test_extract_unique_sirens():
    assert extract_unique_sirens("123 456 789, 123456789 et 987654321") == [
        "123456789",
        "987654321",
    ]
    assert extract_unique_sirens(None) == []


def test_extract_departements():
    cps = pd.Series(["75001", "97100", "98800", "ABCDE"])
    res_cp = extract_departement_from_cp(cps)
    assert res_cp.iloc[:3].tolist() == ["75", "971", "988"]
    assert pd.isna(res_cp.iloc[3])

    communes = pd.Series(["2A004", "2B033", "97411", "12"])
    res_com = extract_departement_from_commune(communes)
    assert res_com.iloc[:3].tolist() == ["2A", "2B", "974"]
    assert pd.isna(res_com.iloc[3])

def test_explode_bodacc_batch_filters_avis_initial_and_admin():
    batch = pd.DataFrame({
        "dateparution": ["2024-01-10", "2024-02-10", "2024-03-10"],
        "registre": ["123 456 789, 987654321", "111222333", "444555666"],
        "typeavis_lib": ["Avis initial", "Avis rectificatif", "Avis initial"],
        "jugement_nature": [
            "Ouverture d'une procédure de redressement judiciaire",
            "Liquidation judiciaire",
            "Dépôt de l'état des créances",
        ],
    })
    out = explode_bodacc_batch(batch)
    # L'avis rectificatif est exclu ; la 1re ligne produit 2 SIREN ; l'acte admin est marqué 0
    assert len(out) == 3
    assert out[out["siren"] == "123456789"]["est_acte_proc"].iloc[0] == 1
    assert out[out["siren"] == "444555666"]["est_acte_proc"].iloc[0] == 0


def test_parse_liasse_batch_extracts_cerfa():
    batch = pd.DataFrame({
        "siren": ["123456789"],
        "date_cloture_exercice": ["2024-12-31"],
        "type_bilan": ["C"],
        "confidentiality": ["0"],
        "liasse": [[("FL", "100000"), ("DI", "10000"), ("CJ", "50000")]],
    })
    out = parse_liasse_batch(batch)
    assert out["chiffre_affaires"].iloc[0] == 100000.0
    assert out["resultat_net"].iloc[0] == 10000.0
    assert out["total_actif"].iloc[0] == 50000.0
    assert np.isnan(out["tresorerie"].iloc[0])


def test_compute_financial_features_uniqueness_and_bounds():
    df_b = pd.DataFrame({
        "siren": ["123456789", "123456789"],
        "date_cloture_exercice": pd.to_datetime(["2023-12-31", "2024-12-31"]),
        "type_bilan": ["C", "C"],
        "confidentiality": ["0", "0"],
        "chiffre_affaires": [100.0, 10000.0],  # forte hausse -> doit être bornée à 3.0
        "resultat_net": [-10.0, 500.0],
        "total_actif": [200.0, 5000.0],
        "capitaux_propres": [50.0, 2000.0],
        "tresorerie": [10.0, 1000.0],
        "dettes_totales": [150.0, 3000.0],
        "emprunts_dettes_fin": [50.0, 1000.0],
    })
    out = compute_financial_features(df_b)
    assert len(out) == 1
    assert out["nb_bilans_hist"].iloc[0] == 2
    assert out["nb_exercices_perte"].iloc[0] == 1.0
    assert pytest.approx(out["delta_ca_pct_last"].iloc[0]) == 3.0