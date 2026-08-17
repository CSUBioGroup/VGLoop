from pathlib import Path


def test_active_mes_profile_template_exists():
    root = Path(__file__).resolve().parents[1]
    mes = root / "configs" / "mes_imputed.yaml"
    assert mes.exists()
    text = mes.read_text(encoding="utf-8")
    assert "profile: mes_imputed" in text
    assert "contact_mode: imputed" in text


def test_hpfc_profile_is_documented_inactive_template():
    root = Path(__file__).resolve().parents[1]
    hpfc = root / "configs" / "hpfc_raw.yaml"
    assert hpfc.exists()
    text = hpfc.read_text(encoding="utf-8")
    assert "INACTIVE_PROFILE: hpfc_raw" in text
    assert "# profile: hpfc_raw" in text
    assert "# contact_mode: raw" in text
    assert "--allow-optional" in text
