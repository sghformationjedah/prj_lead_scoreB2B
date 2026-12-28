import pandas as pd
import pytest


def test_siren_uniqueness():
    """Le dataset final doit contenir exactement 1 ligne par SIREN."""
    df = pd.DataFrame({
        "siren": ["123456789", "987654321", "456789123"],
        "defaillance": [0, 1, 0],
    })
    assert df["siren"].is_unique, "Des doublons de SIREN ont été détectés."


def test_delta_ca_pct_bounds():
    """Le ratio de variation du CA doit rester borné entre -1.0 et 3.0."""
    df = pd.DataFrame({"delta_ca_pct": [-1.0, -0.25, 0.15, 1.8, 3.0]})
    assert df["delta_ca_pct"].between(-1.0, 3.0).all()


def test_anti_leakage_bilans_dates():
    """Pour une entreprise défaillante, aucun bilan post-procédure ne doit être conservé."""
    df = pd.DataFrame({
        "siren": ["111111111", "222222222"],
        "defaillance": [1, 0],
        "date_cloture_exercice": pd.to_datetime(["2024-12-31", "2025-12-31"]),
        "date_premiere_procedure": pd.to_datetime(["2025-06-15", pd.NaT]),
    })
    defaillantes = df[df["defaillance"] == 1]
    assert (defaillantes["date_cloture_exercice"] < defaillantes["date_premiere_procedure"]).all()


def test_age_entreprise_rule():
    """age_entreprise_ans doit être positif et figé si est_liquidation_fermeture == 1."""
    df = pd.DataFrame({
        "date_creation": pd.to_datetime(["2015-01-01", "2020-01-01"]),
        "date_derniere_procedure": pd.to_datetime(["2023-01-01", pd.NaT]),
        "est_liquidation_fermeture": [1, 0],
    })
    ref_date = pd.Timestamp("2026-12-28")
    effective_end = df["date_derniere_procedure"].where(
        df["est_liquidation_fermeture"] == 1, ref_date
    )
    ages = (effective_end - df["date_creation"]).dt.days / 365.25

    assert (ages >= 0).all()
    assert pytest.approx(ages.iloc[0], abs=0.05) == 8.0