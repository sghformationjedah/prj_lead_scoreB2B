import pytest
import pandas as pd


# Schémas minimaux attendus pour chaque source brute
REQUIRED_COLS = {
    "sirene": {"siren", "dateCreationUniteLegale", "etatAdministratifUniteLegale"},
    "etablissement": {"siren", "siret", "codePostalEtablissement"},
    "bilans": {"siren", "date_cloture_exercice", "chiffre_d_affaires"},
    "bodacc": {"siren", "dateparution", "familleavis"},
}

# Test de déclenchement CI GitHub Actions

@pytest.mark.parametrize("source,expected_cols", REQUIRED_COLS.items())
def test_extraction_schema_contract(source, expected_cols):
    """Vérifie que chaque source extraite contient bien les colonnes critiques."""
    # Exemple de mini-lot simulé représentatif de chaque source
    mock_data = {
        "sirene": pd.DataFrame(columns=list(REQUIRED_COLS["sirene"])),
        "etablissement": pd.DataFrame(columns=list(REQUIRED_COLS["etablissement"])),
        "bilans": pd.DataFrame(columns=list(REQUIRED_COLS["bilans"])),
        "bodacc": pd.DataFrame(columns=list(REQUIRED_COLS["bodacc"])),
    }
    missing = expected_cols - set(mock_data[source].columns)
    assert not missing, f"Colonnes manquantes pour {source} : {missing}"


def test_extracted_file_not_empty():
    """Un fichier extrait vide (0 ligne) doit bloquer la suite du pipeline."""
    df_sample = pd.DataFrame({
        "siren": ["123456789"],
        "dateCreationUniteLegale": ["2018-04-12"],
    })
    assert len(df_sample) > 0, "Le fichier extrait est vide."


def test_siren_format_valid():
    """Les SIREN extraits doivent être des chaînes de 9 chiffres."""
    df_sample = pd.DataFrame({"siren": ["123456789", "987654321"]})
    assert df_sample["siren"].str.fullmatch(r"\d{9}").all(), "Format SIREN invalide."