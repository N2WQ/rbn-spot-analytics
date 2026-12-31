"""Checks the rounds that train.py wrote in DATA_DIR."""
import json
import statistics
import sys
from pathlib import Path

import numpy as np

if len(sys.argv) < 2:
    sys.exit("usage: python retrain/verify.py DATA_DIR [LAST_ROUND]")
ROOT = Path(sys.argv[1]).resolve()
SELECTION = json.loads((ROOT / "selection.json").read_text())
MODELS = (
    "confusion_model.json", "priors.json", "spotter_reliability.json",
    "spotter_reliability.txt", "spotter_reliability_cw.txt",
    "spotter_reliability_rtty.txt", "spotter_reliability_cw_near_miss.txt",
    "band_priors.json",
    "call_quality_priors.txt", "segment_priors.json",
)


def check_round(rank):
    directory = ROOT / f"round-{rank}"
    summary = json.loads((directory / "summary.json").read_text())
    expected_days = {row["date"] for row in SELECTION if row["rank"] <= rank}
    assert len(expected_days) == len(summary["dates"]) == rank * 13
    assert set(summary["dates"]) == expected_days
    for artifact in MODELS:
        assert (directory / artifact).stat().st_size > 0
    for name in ("spots", "clusters", "labeled_clusters"):
        assert sum(day[name] for day in summary["dates"].values()) == summary[name]
    assert all(sum(day["modes"].values()) == day["spots"] for day in summary["dates"].values())
    weights = json.loads((directory / "spotter_reliability.json").read_text())
    assert weights["skimmers_included"] == len(weights["skimmers"]) == summary["skimmers_exported"]
    assert weights["skimmers_total"] == summary["skimmers_scored"]
    assert weights["skimmers_included"] + weights["skimmers_filtered"] == weights["skimmers_total"]
    for entry in weights["skimmers"].values():
        assert entry["total"] >= weights["min_spots_threshold"]
        assert entry["exact"] + entry["close"] + entry["busted"] == entry["total"]
        assert round(entry["exact"] / entry["total"], 4) == entry["reliability"]
    priors = json.loads((directory / "priors.json").read_text())
    assert sum(priors["calls"].values()) == summary["labeled_clusters"]
    model = json.loads((directory / "confusion_model.json").read_text())
    edit_arrays = []
    for kind, count_name in (("sub_counts", "substitutions"), ("del_counts", "deletions"), ("ins_counts", "insertions")):
        counts = np.asarray(model[kind], dtype=np.int64)
        assert np.all(counts >= 0) and counts.sum() == summary[count_name] > 0
        edit_arrays.append(counts.ravel())
    edits = np.concatenate(edit_arrays)
    scores = {skimmer: item["reliability"] for skimmer, item in weights["skimmers"].items()}
    return scores, edits / edits.sum(), summary


def main():
    max_rank = int(sys.argv[2]) if len(sys.argv) > 2 else max(row["rank"] for row in SELECTION)
    previous = None
    comparisons = []
    for rank in range(1, max_rank + 1):
        scores, edit_shares, summary = check_round(rank)
        print(f"Verified round {rank}: {summary['archive_days']} archives, {summary['spots']:,} eligible spots")
        if previous:
            old_scores, old_edit_shares, old_summary = previous
            common = old_scores.keys() & scores.keys()
            changes = [abs(scores[s] - old_scores[s]) * 100 for s in common]
            comparisons.append({
                "round": rank,
                "common_skimmers": len(common),
                "added_skimmer_entries": len(scores.keys() - old_scores.keys()),
                "removed_skimmer_entries": len(old_scores.keys() - scores.keys()),
                "median_absolute_reliability_change_percentage_points": round(statistics.median(changes), 3),
                "p90_absolute_reliability_change_percentage_points": round(float(np.percentile(changes, 90)), 3),
                "pooled_edit_count_share_total_variation": round(float(np.abs(edit_shares - old_edit_shares).sum()/2), 6),
            })
            assert set(old_summary["dates"]) < set(summary["dates"])
            assert all(summary["dates"][day] == item for day, item in old_summary["dates"].items())
        previous = scores, edit_shares, summary
    (ROOT / "verification.json").write_text(json.dumps({"rounds_verified": max_rank, "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
