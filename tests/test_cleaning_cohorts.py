import pandas as pd

from lendingclub.cleaning import (DeterministicCleaner, ExclusionLog,
                                  ReplacementLog)
from lendingclub.cohorts import CohortBuilder
from lendingclub.config import StudyDates


def _clean(loans):
    repl = ReplacementLog()
    log = ExclusionLog("teste")
    log.start(len(loans), "inicio")
    df = DeterministicCleaner(repl).clean_accepted(loans, log)
    return df, repl, log


def test_sentinelas_passam_a_omisso(loans):
    df, repl, _ = _clean(loans)
    assert df["dti"].isna().sum() == 2            # 999 e -1
    assert df["annual_inc"].isna().sum() == 1     # rendimento 0
    assert df["mo_sin_old_rev_tl_op"].isna().sum() == 1
    r = repl.to_frame().set_index("coluna")["n_substituidos"]
    assert r["dti"] == 2 and r["annual_inc"] == 1


def test_excecoes_de_politica_removidas_e_registadas(loans):
    df, _, log = _clean(loans)
    assert not df["loan_status"].str.startswith("Does not").any()
    assert log.to_frame()["n_removidos"].sum() == 1


def test_coortes(loans):
    df, _, _ = _clean(loans)
    cohorts = CohortBuilder(df, StudyDates()).build_all()

    reg = cohorts["regressao"].data
    assert (reg["issue_d"] >= "2013-01-01").all()          # D1
    assert (reg["loan_status"] == "Current").sum() == 2    # inclui Current

    clf = cohorts["classificacao"].data
    assert "Current" not in set(clf["loan_status"])
    assert set(clf["target_class"]) == {0, 1, 2}

    mat = cohorts["madura"].data
    # Margem de 3 meses: corte em 2018-12.
    # 2015-12 + 36 m = 2018-12 (maduro); 2016-01 + 36 m = 2019-01 (não)
    assert StudyDates().maturity_cutoff == pd.Timestamp("2018-12-01")
    assert pd.Timestamp("2015-12-01") in set(mat["issue_d"])
    assert pd.Timestamp("2016-01-01") not in set(mat["issue_d"])
    assert pd.Timestamp("2016-04-01") not in set(mat["issue_d"])
    assert set(mat["target_default"]) <= {0, 1}
