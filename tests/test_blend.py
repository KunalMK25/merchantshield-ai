"""The blended generator: public spending and timing patterns, plus labelled simulated attacks."""

import json

import numpy as np
import pandas as pd
import pytest

from ml.data.blend import (ATTACKS, BLEND_COLUMNS, blend_state, load_profile, make_population, prepare_workspace,
                           simulate_blend_day)
from ml.data.daily_batch import DriftConfig
from ml.datasets.workspace import Workspace
from ml.features.build_features import ALL_FEATURE_COLUMNS, build_features
from ml.features.threat_features import THREAT_FEATURE_COLUMNS

DAY0 = "2026-01-05"


@pytest.fixture(scope="module")
def world():
    profile = load_profile()
    pop = make_population(profile, DAY0, seed=7, n_customers=700)
    state, days = blend_state(DAY0), []
    for d in range(12):
        df, state = simulate_blend_day(pop, profile, d, state, seed=7)
        days.append(df)
    return profile, pop, state, pd.concat(days, ignore_index=True)


def test_the_profile_blends_three_public_datasets():
    p = load_profile()
    assert set(p["sources"]) == {"sparkov", "tabformer", "paysim"}
    for s in p["sources"].values():
        assert sum(s["hours"]) == pytest.approx(1.0, abs=1e-3)


def test_same_inputs_give_the_same_day_and_never_change_the_state(world):
    profile, pop, _, _ = world
    s = blend_state(DAY0)
    before = json.dumps(s)
    a, _ = simulate_blend_day(pop, profile, 0, s, seed=7)
    b, _ = simulate_blend_day(pop, profile, 0, s, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert json.dumps(s) == before


def test_rows_are_well_formed(world):
    _, _, state, df = world
    assert list(df.columns) == BLEND_COLUMNS
    assert df["transaction_id"].is_unique and state["next_day"] == 12
    assert (df["amount"] > 0).all() and df["timestamp"].is_monotonic_increasing
    assert (pd.to_datetime(df["account_created"]) <= df["timestamp"]).all()
    assert df["timestamp"].dt.normalize().nunique() == 12
    assert 0.005 < df["is_fraud"].mean() < 0.04


def test_shopping_hours_follow_the_public_data(world):
    profile, _, _, df = world
    share = df[df.is_fraud == 0]["timestamp"].dt.hour.value_counts(normalize=True).reindex(range(24), fill_value=0)
    assert share[range(9, 18)].sum() > 1.5 * share[range(0, 6)].sum()


def test_every_attack_appears_and_is_labelled_fraud(world):
    df = world[3]
    assert set(ATTACKS) <= set(df["attack_type"].dropna())
    assert (df.loc[df["attack_type"].notna(), "is_fraud"] == 1).all()


def test_attacks_are_neither_always_visible_nor_unique_to_fraud(world):
    """Otherwise detection would look perfect for the wrong reason."""
    f = build_features(world[3])
    signal = (f[THREAT_FEATURE_COLUMNS] > 0).any(axis=1)
    attacks, honest = f["attack_type"].isin(ATTACKS), f["is_fraud"] == 0
    assert 0.6 < signal[attacks].mean() < 1.0
    assert 0.0 < signal[honest].mean() < 0.15


def test_the_label_is_never_a_feature():
    assert not {"attack_type", "is_fraud"} & set(ALL_FEATURE_COLUMNS)


def test_drift_settings_shift_the_day(world):
    profile, pop, _, _ = world
    base, _ = simulate_blend_day(pop, profile, 0, blend_state(DAY0), seed=7)
    big, _ = simulate_blend_day(pop, profile, 0, blend_state(DAY0), seed=7, drift=DriftConfig(amount_scale=3))
    assert big["amount"].median() == pytest.approx(3 * base["amount"].median(), rel=0.05)


def test_prepare_writes_a_workspace_ending_on_the_given_day(tmp_path):
    ws = Workspace("blend", root=tmp_path)
    prepare_workspace(ws, end="2026-02-01", days=5, n_customers=60)
    raw = pd.read_csv(ws.raw_path, parse_dates=["timestamp"])
    assert str(raw["timestamp"].max().date()) == "2026-02-01" and ws.config()["generator"] == "blend"
    with pytest.raises(FileExistsError):
        prepare_workspace(ws, end="2026-02-01", days=5, n_customers=60)
