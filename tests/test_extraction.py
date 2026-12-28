import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Permet d'importer les scripts situés dans src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from download_bilans import download_bilans
from download_bodacc import PARAMS, parse_json_col
from download_sirene import URL as SIRENE_URL


def test_parse_json_col_valid_string():
    assert parse_json_col('{"nature": "Liquidation judiciaire"}') == {
        "nature": "Liquidation judiciaire"
    }


def test_parse_json_col_already_dict():
    payload = {"nature": "Redressement judiciaire"}
    assert parse_json_col(payload) == payload


def test_parse_json_col_invalid_and_none():
    assert parse_json_col(None) == {}
    assert parse_json_col("{json_invalide") == {}


def test_bodacc_params_filter_collective_since_2016():
    assert "familleavis = 'collective'" in PARAMS["where"]
    assert "dateparution >= '2016-01-01'" in PARAMS["where"]


def test_sirene_url_is_data_gouv():
    assert SIRENE_URL.startswith("https://www.data.gouv.fr/")


def test_download_bilans_rejects_html_response(tmp_path):
    """Vérifie que download_bilans lève une erreur si le serveur renvoie du HTML."""
    fake_resp = MagicMock()
    fake_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    fake_resp.raise_for_status.return_value = None
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.__exit__.return_value = False

    with (
        patch("download_bilans.requests.get", return_value=fake_resp),
        pytest.raises(ValueError, match="HTML"),
    ):
        download_bilans(url="https://example.com/fake", output_path=tmp_path / "out.parquet")