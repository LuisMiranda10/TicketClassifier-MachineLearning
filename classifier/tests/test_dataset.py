import pandas as pd
import pytest

from classifier.config import RAW_CSV, SPLITS_CSV, load_params
from classifier.dataset import (
    DEV,
    TEST,
    DataValidationError,
    LeakageError,
    assert_no_test_leakage,
    dev_tickets,
    load_split,
    load_tickets,
    make_split,
    near_duplicate_groups,
)


def write_csv(tmp_path, rows):
    path = tmp_path / "tickets.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class TestLoadTickets:
    def test_valid_file_is_loaded_with_empty_subject_as_empty_string(self, tmp_path):
        path = write_csv(
            tmp_path,
            [
                {"ticket_id": 1, "subject": None, "body": "corpo"},
                {"ticket_id": 2, "subject": "s", "body": "b"},
            ],
        )
        df = load_tickets(path)
        assert df["subject"].tolist() == ["", "s"]
        assert df["ticket_id"].tolist() == [1, 2]

    def test_missing_column_raises(self, tmp_path):
        path = write_csv(tmp_path, [{"ticket_id": 1, "body": "b"}])
        with pytest.raises(DataValidationError, match="subject"):
            load_tickets(path)

    def test_duplicated_ids_raise(self, tmp_path):
        path = write_csv(tmp_path, [{"ticket_id": 1, "subject": "a", "body": "b"}] * 2)
        with pytest.raises(DataValidationError, match="duplicado"):
            load_tickets(path)

    def test_empty_body_raises(self, tmp_path):
        path = write_csv(tmp_path, [{"ticket_id": 1, "subject": "a", "body": "  "}])
        with pytest.raises(DataValidationError, match="corpo vazio"):
            load_tickets(path)


def test_near_duplicates_share_a_group_and_distinct_texts_do_not():
    texts = [
        "Problema de piscar da tela no Dell XPS 13 após atualização",
        "Problema de piscar da tela do Dell XPS 13 depois da atualização",
        "Cobrança duplicada na fatura do Google Workspace",
    ]
    groups = near_duplicate_groups(texts, threshold=0.5)
    assert groups[0] == groups[1]
    assert groups[2] != groups[0]


class TestSplit:
    @pytest.fixture
    def tickets(self):
        bodies = [f"ticket sobre assunto {i} com detalhes únicos {i * 7}" for i in range(40)]
        bodies[1] = bodies[0] + " complemento"  # quase-duplicata do ticket 0
        return pd.DataFrame({"ticket_id": range(100, 140), "subject": "", "body": bodies})

    def test_split_is_deterministic_and_covers_every_ticket(self, tickets):
        first = make_split(tickets, test_size=0.25, threshold=0.5, random_state=0)
        second = make_split(tickets, test_size=0.25, threshold=0.5, random_state=0)
        pd.testing.assert_frame_equal(first, second)
        assert sorted(first["ticket_id"]) == sorted(tickets["ticket_id"])
        assert set(first["split"]) == {DEV, TEST}

    def test_near_duplicates_stay_on_the_same_side(self, tickets):
        splits = make_split(tickets, test_size=0.25, threshold=0.5, random_state=0)
        assert splits["dup_group"].iloc[0] == splits["dup_group"].iloc[1]
        assert splits.groupby("dup_group")["split"].nunique().max() == 1

    def test_leakage_guard(self, tickets):
        splits = make_split(tickets, test_size=0.25, threshold=0.5, random_state=0)
        dev_ids = splits.loc[splits["split"] == DEV, "ticket_id"]
        test_ids = splits.loc[splits["split"] == TEST, "ticket_id"]
        assert_no_test_leakage(dev_ids, splits)
        with pytest.raises(LeakageError):
            assert_no_test_leakage([*dev_ids, test_ids.iloc[0]], splits)

    def test_dev_tickets_returns_only_dev_with_groups(self, tickets):
        splits = make_split(tickets, test_size=0.25, threshold=0.5, random_state=0)
        dev = dev_tickets(tickets, splits)
        assert set(dev["ticket_id"]) == set(splits.loc[splits["split"] == DEV, "ticket_id"])
        assert "dup_group" in dev.columns


class TestRealData:
    """Garante o contrato do CSV real e que o splits.csv versionado não foi alterado à mão."""

    def test_real_csv_contract(self):
        df = load_tickets(RAW_CSV)
        assert len(df) == 473

    @pytest.mark.skipif(not SPLITS_CSV.exists(), reason="rode `make split`")
    def test_versioned_split_matches_recomputation(self):
        params = load_params()
        expected = make_split(
            load_tickets(RAW_CSV),
            test_size=params["split"]["test_size"],
            threshold=params["split"]["near_duplicate_threshold"],
            random_state=params["random_state"],
        )
        pd.testing.assert_frame_equal(load_split(SPLITS_CSV), expected, check_dtype=False)
