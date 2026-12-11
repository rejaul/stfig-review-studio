import pandas as pd
import pytest

from stfig_studio.db.adam_loader import (
    AdamStore,
    ADaMValidationError,
    load_adam_table,
    read_adam_file,
    validate_adam,
    validate_adam_schema,
    validate_cross_domain,
)


def test_sample_adsl_and_adae_load():
    adsl = load_adam_table("data/cdisc_pilot/sample_adsl.csv", "ADSL")
    adae = load_adam_table("data/cdisc_pilot/sample_adae.csv", "ADAE")
    assert len(adsl) == 6
    assert len(adae) == 4


def test_missing_cdisc_column_caught():
    bad_df = pd.DataFrame({"STUDYID": ["S1"], "USUBJID": ["U1"]})
    missing = validate_adam_schema(bad_df, "ADSL")
    assert "TRT01A" in missing and "SAFFL" in missing


def test_strict_load_raises_on_missing_columns(tmp_path):
    p = tmp_path / "adsl.csv"
    pd.DataFrame({"STUDYID": ["S1"], "USUBJID": ["U1"]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing required CDISC columns"):
        load_adam_table(p, "ADSL")


def _adsl(**over):
    d = {"STUDYID": ["S"] * 3, "USUBJID": ["1", "2", "3"], "TRT01A": ["A", "B", "A"], "SAFFL": ["Y", "Y", "N"], "AGE": [50, 60, 70]}
    d.update(over)
    return pd.DataFrame(d)


def test_flag_codelist_violation():
    rep = validate_adam(_adsl(SAFFL=["Y", "yes", "N"]), "ADSL")
    assert not rep.ok and any("codelist" in i.message for i in rep.errors)


def test_duplicate_adsl_subject():
    rep = validate_adam(_adsl(USUBJID=["1", "1", "3"]), "ADSL")
    assert any("one record per USUBJID" in i.message for i in rep.errors)


def test_non_numeric_age():
    rep = validate_adam(_adsl(AGE=[50, "sixty", 70]), "ADSL")
    assert any("non-numeric" in i.message for i in rep.errors)


def test_adlb_nonpositive_uln():
    lb = pd.DataFrame({"STUDYID": ["S"], "USUBJID": ["1"], "TRT01A": ["A"], "PARAMCD": ["ALT"], "AVAL": [10.0], "ANRHI": [0.0]})
    assert not validate_adam(lb, "ADLB").ok


def test_unsupported_domain():
    assert not validate_adam(_adsl(), "ADXX").ok


def test_cross_domain_orphans_and_arm_mismatch():
    adae = pd.DataFrame({"STUDYID": ["S", "S"], "USUBJID": ["1", "9"], "TRT01A": ["B", "A"], "TRTEMFL": ["Y", "Y"],
                         "AEDECOD": ["X", "Y"]})
    issues = validate_cross_domain(_adsl(), {"ADAE": adae})
    msgs = " ".join(i.message for i in issues)
    assert "absent from ADSL" in msgs and "inconsistent" in msgs


def test_xpt_and_parquet_roundtrip(tmp_path):
    import pyreadstat
    df = _adsl()
    pyreadstat.write_xport(df, str(tmp_path / "adsl.xpt"), table_name="ADSL")
    df.to_parquet(tmp_path / "adsl.parquet")
    for ext in ("xpt", "parquet"):
        got = read_adam_file(tmp_path / f"adsl.{ext}")
        assert list(got["USUBJID"].astype(str)) == ["1", "2", "3"]
        assert validate_adam(got, "ADSL").ok


def test_unsupported_extension(tmp_path):
    p = tmp_path / "adsl.sas7bdat"
    p.write_bytes(b"x")
    with pytest.raises(ValueError, match="Unsupported"):
        read_adam_file(p)


def test_duckdb_store_and_strict_rejection():
    s = AdamStore()
    s.load("data/cdisc_pilot/sample_adsl.csv", "ADSL")
    s.load("data/cdisc_pilot/sample_adae.csv", "ADAE")
    assert s.sql("select count(*) as n from adsl")["n"][0] == 6
    assert s.cross_check() == []
    with pytest.raises(ADaMValidationError):
        s.register("ADSL", _adsl(SAFFL=["Y", "maybe", "N"]))
