"""Tests for the skimmer score files."""

from datetime import datetime

from rbn_train.reliability import (
    compute_spotter_reliability,
    compute_spotter_reliability_parallel,
    export_spotter_reliability_by_mode,
)
from rbn_train.types import Cluster, ClusterKey, LabeledCluster, Spot

NEAR_MISS = "spotter_reliability_cw_near_miss.txt"
TRUE_CALL = "K1ABC"
ONE_LETTER = "K1ABD"
TWO_LETTERS = "K1AXY"


def cluster(skimmer, decoded, count, mode="CW"):
    """One labeled cluster with `count` equal spots of TRUE_CALL by one skimmer."""
    when = datetime(2026, 11, 14)
    spots = [Spot(when, 14_025_000.0, "20m", mode, skimmer, decoded, 20.0)] * count
    return LabeledCluster(Cluster(ClusterKey("20m", mode, 1, 1), spots), TRUE_CALL, TRUE_CALL)


def export(clusters, path, min_spots=10):
    return export_spotter_reliability_by_mode(
        compute_spotter_reliability(clusters, min_spots), path
    )


def rows(path):
    lines = (path / NEAR_MISS).read_text().splitlines()
    return [line for line in lines if not line.startswith("#")]


def test_score_is_right_copies_over_right_copies_plus_one_letter_misses(tmp_path):
    export([cluster("W1AA", TRUE_CALL, 9), cluster("W1AA", ONE_LETTER, 2)], tmp_path)
    assert rows(tmp_path) == ["W1AA 0.8182"]


def test_mistakes_of_two_letters_do_not_lower_the_score(tmp_path):
    export([
        cluster("W1AA", TRUE_CALL, 8),
        cluster("W1AA", ONE_LETTER, 1),
        cluster("W1AA", TWO_LETTERS, 30),
    ], tmp_path)
    assert rows(tmp_path) == ["W1AA 0.8889"]


def test_rtty_spots_do_not_count(tmp_path):
    export([
        cluster("W1AA", TRUE_CALL, 9),
        cluster("W1AA", ONE_LETTER, 1),
        cluster("W1AA", ONE_LETTER, 50, mode="RTTY"),
    ], tmp_path)
    assert rows(tmp_path) == ["W1AA 0.9000"]


def test_too_few_cw_spots_is_listed_without_a_real_score(tmp_path):
    export([
        cluster("W1AA", ONE_LETTER, 9),
        cluster("W1AA", TRUE_CALL, 1, mode="RTTY"),
    ], tmp_path)
    assert rows(tmp_path) == ["W1AA 1.0000"]


def test_minimum_is_reached_exactly(tmp_path):
    export([cluster("W1AA", TRUE_CALL, 5), cluster("W1AA", ONE_LETTER, 5)], tmp_path)
    assert rows(tmp_path) == ["W1AA 0.5000"]


def test_too_few_spots_in_all_modes_is_not_listed(tmp_path):
    export([cluster("W1AA", TRUE_CALL, 10), cluster("W1BB", TRUE_CALL, 9)], tmp_path)
    assert rows(tmp_path) == ["W1AA 1.0000"]


def test_only_larger_mistakes_gives_no_score(tmp_path):
    export([cluster("W1AA", TWO_LETTERS, 10)], tmp_path)
    assert rows(tmp_path) == ["W1AA 1.0000"]


def test_no_cw_data_writes_no_file(tmp_path):
    export([cluster("W1AA", TRUE_CALL, 10, mode="RTTY")], tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["spotter_reliability_rtty.txt"]


def test_best_score_first_then_by_name_and_header_explains_the_file(tmp_path):
    export([
        cluster("W1CC", TRUE_CALL, 9), cluster("W1CC", ONE_LETTER, 1),
        cluster("W1BB", TRUE_CALL, 10),
        cluster("W1AA", TRUE_CALL, 10),
    ], tmp_path)
    assert rows(tmp_path) == ["W1AA 1.0000", "W1BB 1.0000", "W1CC 0.9000"]
    text = (tmp_path / NEAR_MISS).read_text()
    header = "\n".join(line for line in text.splitlines() if line.startswith("#"))
    assert text.startswith("#") and text.endswith("\n")
    for words in ("one-letter misses", "fewer than 10 CW spots", ">= 10 spots",
                  "cw_established_call_enabled", "README", "SKIMMER RELIABILITY"):
        assert words in header


def test_parallel_training_writes_the_same_file(tmp_path):
    clusters = [cluster("W1AA", TRUE_CALL, 7), cluster("W1AA", ONE_LETTER, 4),
                cluster("W1BB", TRUE_CALL, 12), cluster("W1AA", TRUE_CALL, 5)]
    one, many = tmp_path / "one", tmp_path / "many"
    one.mkdir(), many.mkdir()
    export(clusters, one)
    export_spotter_reliability_by_mode(
        compute_spotter_reliability_parallel(clusters, 10, workers=2, chunk_size=1), many
    )
    assert rows(one) == ["W1BB 1.0000", "W1AA 0.7500"]
    assert (one / NEAR_MISS).read_bytes() == (many / NEAR_MISS).read_bytes()


def test_old_files_and_returned_counts_stay_the_same(tmp_path):
    counts = export([
        cluster("W1AA", TRUE_CALL, 9), cluster("W1AA", TWO_LETTERS, 1),
        cluster("W1BB", TRUE_CALL, 10, mode="RTTY"),
    ], tmp_path)
    assert counts == {"CW": 1, "RTTY": 1}
    assert (tmp_path / "spotter_reliability_cw.txt").read_text() == (
        "# Spotter reliability weights for CW\n"
        "# Generated from RBN analysis\n"
        "# Filtered to skimmers with >= 10 CW spots\n"
        "# Format: SKIMMER RELIABILITY\n"
        "W1AA 0.9\n"
    )
    assert (tmp_path / "spotter_reliability_rtty.txt").read_text() == (
        "# Spotter reliability weights for RTTY\n"
        "# Generated from RBN analysis\n"
        "# Filtered to skimmers with >= 10 RTTY spots\n"
        "# Format: SKIMMER RELIABILITY\n"
        "W1BB 1.0\n"
    )
