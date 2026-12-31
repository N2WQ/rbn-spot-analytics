"""Retrains on the archives of DATA_DIR in rounds. See Refreshing GoCluster's CW scores in README.md."""
import csv
import hashlib
import json
import pickle
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from rbn_train import confusion, reliability
from rbn_train.band_priors import (
    BandPriors, SegmentPriors, compute_band_priors, compute_segment_priors,
    export_band_priors, export_band_priors_simple, export_segment_priors,
)
from rbn_train.clustering import build_micro_clusters, label_provisional_truth
from rbn_train.config import AnalysisConfig, finalize_config
from rbn_train.io import _process_chunk
from rbn_train.priors import Priors, export_priors
from rbn_train.stability import build_stability_bins, refine_truth
from rbn_train.types import StableBin

if len(sys.argv) < 2:
    sys.exit("usage: python retrain/train.py DATA_DIR")
ROOT = Path(sys.argv[1]).resolve()
CACHE = ROOT / "cache"
CONFIG = finalize_config(AnalysisConfig())
ALPHABET = confusion.build_alphabet(CONFIG.charset, CONFIG.unknown_char)
# The trainer reads, but never modifies, the alignment returned by this function.
confusion.align_calls = lru_cache(maxsize=65536)(confusion.align_calls)
reliability.levenshtein_distance_fast = lru_cache(maxsize=65536)(reliability.levenshtein_distance_fast)


def save(path, obj):
    partial = path.with_suffix(".partial")
    with partial.open("wb") as stream:
        pickle.dump(obj, stream, protocol=pickle.HIGHEST_PROTOCOL)
    partial.replace(path)


def read(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def score(labels):
    model, priors, _ = confusion.build_confusion_and_priors(labels, CONFIG)
    weights = reliability.compute_spotter_reliability(labels, CONFIG.min_spotter_spots)
    bands = compute_band_priors(labels, ALPHABET)
    segments = compute_segment_priors(labels, alphabet=ALPHABET)
    stats = Counter()
    for kind, groups in (
        ("global", {"": weights.global_stats}),
        ("band", weights.by_band),
        ("mode", weights.by_mode),
    ):
        for group, skimmers in groups.items():
            for skimmer, item in skimmers.items():
                for field in ("total", "exact_matches", "close_matches", "busted"):
                    stats[kind, group, skimmer, field] = getattr(item, field)
    return (
        (model.sub_counts, model.del_counts, model.ins_counts),
        Counter(priors.counts), stats,
        Counter({(band, call): n for band, calls in bands.by_band.items() for call, n in calls.items()}),
        Counter({(segment, call): n for segment, calls in segments.by_segment.items() for call, n in calls.items()}),
        segments.segment_info,
    )


def combine(target, update, sign=1):
    for dest, source in zip(target[0], update[0]):
        if sign == 1:
            dest += source
        else:
            dest -= source
    for dest, source in zip(target[1:5], update[1:5]):
        if sign == 1:
            dest.update(source)
        else:
            dest.subtract(source)
    target[5].update(update[5])


def prep_day(day):
    meta_path = CACHE / f"{day}-meta.pkl"
    if meta_path.exists():
        return day, *read(meta_path)[:3]
    start = time.perf_counter()
    path = ROOT / "archives" / f"{day}.zip"
    spots = []
    with zipfile.ZipFile(path) as archive:
        member, = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        with archive.open(member) as stream:
            for index, chunk in enumerate(pd.read_csv(stream, chunksize=100_000)):
                if index == 0:
                    assert {"callsign", "dx", "freq", "band", "tx_mode", "date", "db"} <= set(chunk.columns)
                spots.extend(_process_chunk(chunk, CONFIG, Path(member), index))
    assert spots, day
    spot_count = len(spots)
    modes = Counter(spot.mode for spot in spots)
    # The default minute bins cannot cross a UTC midnight. Verify archive membership.
    expected_date = pd.Timestamp(day).date()
    assert all(spot.timestamp.date() == expected_date for spot in spots), day
    clusters = build_micro_clusters(spots, CONFIG)
    cluster_count = len(clusters)
    del spots
    labels = label_provisional_truth(clusters, CONFIG)
    del clusters
    bins = build_stability_bins(labels, CONFIG)
    del labels
    hist = {key: Counter(c.provisional_true_call for c in group) for key, group in bins.items()}
    labels = [cluster for group in bins.values() for cluster in group]
    labeled_count = len(labels)
    save(CACHE / f"{day}-bins.pkl", bins)
    refine_truth(labels, {}, CONFIG)
    save(CACHE / f"{day}-base.pkl", score(labels))
    meta = (spot_count, cluster_count, labeled_count, hist, dict(modes))
    save(meta_path, meta)
    print(f"  Prepared {day}: {spot_count:,} spots, {labeled_count:,} labeled clusters ({time.perf_counter()-start:.0f}s)", flush=True)
    return day, *meta[:3]


def stable_plan(days):
    combined = defaultdict(Counter)
    for day in days:
        for key, counts in read(CACHE / f"{day}-meta.pkl")[3].items():
            combined[key].update(counts)
    # Same winner, tie rejection, and thresholds as compute_stable_calls.
    result = {}
    for key, counts in combined.items():
        top = counts.most_common(2)
        call, count = top[0]
        if len(top) == 2 and top[1][1] == count:
            continue
        if count >= CONFIG.stability_min_clusters and 100.0 * count / counts.total() >= CONFIG.stability_min_share_percent:
            result[key] = call
    return result


def adjustment(day, stable):
    day_hist = read(CACHE / f"{day}-meta.pkl")[3]
    applicable = {key: call for key, call in stable.items() if key in day_hist and set(day_hist[key]) != {call}}
    if not applicable:
        return day, None, 0
    signature = repr(sorted((key.band, key.mode, key.freq_bin, call) for key, call in applicable.items()))
    digest = hashlib.sha256(signature.encode()).hexdigest()[:20]
    path = CACHE / f"{day}-delta-{digest}.pkl"
    if path.exists():
        return day, path, read(path)[1]
    bins = read(CACHE / f"{day}-bins.pkl")
    labels = [cluster for key in applicable for cluster in bins[key]]
    del bins
    stable_bins = {key: StableBin(key, call) for key, call in applicable.items()}
    refine_truth(labels, stable_bins, CONFIG)
    changed = [c for c in labels if c.true_call_final != c.provisional_true_call]
    delta = score(changed)
    refine_truth(changed, {}, CONFIG)
    combine(delta, score(changed), -1)
    save(path, (delta, len(changed)))
    return day, path, len(changed)


def nested(counts):
    result = defaultdict(dict)
    for (group, call), count in sorted(counts.items()):
        assert count >= 0
        if count:
            result[group][call] = count
    return dict(result)


def publish(path, total, summary):
    path.mkdir(exist_ok=True)
    assert sum(total[1].values()) == summary["labeled_clusters"]
    assert all(np.all(array >= 0) for array in total[0])
    groups = {"global": defaultdict(dict), "band": defaultdict(dict), "mode": defaultdict(dict)}
    values = defaultdict(dict)
    for (kind, group, skimmer, field), count in total[2].items():
        assert count >= 0
        values[kind, group, skimmer][field] = count
    for (kind, group, skimmer), counts in sorted(values.items()):
        item = reliability.SpotterStats(**counts)
        assert item.total == item.exact_matches + item.close_matches + item.busted
        if item.total:
            groups[kind][group][skimmer] = item
    weights = reliability.SpotterReliability(groups["global"][""], dict(groups["band"]), dict(groups["mode"]), CONFIG.min_spotter_spots)
    summary["scored_spots"] = sum(item.total for item in weights.global_stats.values())
    summary["skimmers_scored"] = len(weights.global_stats)
    summary["substitutions"], summary["deletions"], summary["insertions"] = [int(a.sum()) for a in total[0]]
    confusion.export_confusion_model(confusion.ConfusionCounts(*total[0]), ALPHABET, CONFIG.modes, CONFIG.snr_bands, path / "confusion_model.json")
    priors = {call: n for call, n in sorted(total[1].items()) if n > 0}
    assert all(n >= 0 for n in total[1].values())
    export_priors(Priors(priors), path / "priors.json")
    summary["skimmers_exported"], _ = reliability.export_spotter_reliability(weights, path / "spotter_reliability.json")
    reliability.export_spotter_reliability_simple(weights, path / "spotter_reliability.txt")
    summary["skimmers_exported_by_mode"] = reliability.export_spotter_reliability_by_mode(weights, path)
    by_band = nested(total[3])
    bands = BandPriors(priors, by_band, sorted(by_band))
    export_band_priors(bands, path / "band_priors.json")
    export_band_priors_simple(bands, path / "call_quality_priors.txt")
    by_segment = nested(total[4])
    export_segment_priors(SegmentPriors(by_segment, {k: total[5][k] for k in by_segment}), path / "segment_priors.json")
    (path / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    selection = json.loads((ROOT / "selection.json").read_text())
    max_rank = max(row["rank"] for row in selection)
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rank in range(1, max_rank + 1):
            start = time.perf_counter()
            path = ROOT / f"round-{rank}"
            if (path / "summary.json").exists():
                print(f"Round {rank} already complete", flush=True)
                continue
            new_days = [row["date"] for row in selection if row["rank"] == rank]
            days = sorted(row["date"] for row in selection if row["rank"] <= rank)
            assert len(new_days) == 13 and len(days) == 13 * rank
            print(f"Round {rank}: {len(days)} total days, {len(new_days)} new days", flush=True)
            pending = []
            submitted = set()
            # Submit only verified complete ZIPs, which the downloader publishes by rename.
            deadline = time.monotonic() + 1800
            while len(submitted) < len(new_days):
                for day in new_days:
                    if day not in submitted and (ROOT / "archives" / f"{day}.zip").exists():
                        pending.append(pool.submit(prep_day, day))
                        submitted.add(day)
                for future in pending:
                    if future.done():
                        future.result()
                if len(submitted) < len(new_days):
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Missing downloads: {set(new_days)-submitted}")
                    time.sleep(3)
            for future in as_completed(pending):
                future.result()
            stable = stable_plan(days)
            print(f"  Applying cumulative stability across {len(days)} days, {len(stable)} stable frequency bins", flush=True)
            pending = [pool.submit(adjustment, day, stable) for day in days]
            patches = {}
            for future in as_completed(pending):
                day, delta, changed = future.result()
                patches[day] = (delta, changed)
                if len(patches) % 10 == 0 or len(patches) == len(days):
                    print(f"  Checked refined contributions {len(patches)}/{len(days)}", flush=True)
            total = score([])
            summary = {"round": rank, "archive_days": len(days), "stable_frequency_bins": len(stable),
                       "refined_labels_changed": sum(n for _, n in patches.values()), "dates": {}}
            for day in days:
                spot_count, cluster_count, labeled_count, _, modes = read(CACHE / f"{day}-meta.pkl")
                summary["dates"][day] = {"spots": spot_count, "clusters": cluster_count, "labeled_clusters": labeled_count, "modes": modes}
                combine(total, read(CACHE / f"{day}-base.pkl"))
                delta, _ = patches[day]
                if delta:
                    combine(total, read(delta)[0])
            for name in ("spots", "clusters", "labeled_clusters"):
                summary[name] = sum(item[name] for item in summary["dates"].values())
            summary["elapsed_seconds"] = round(time.perf_counter() - start, 1)
            publish(path, total, summary)
            print(f"Round {rank} complete: {len(days)} archives, {summary['spots']:,} eligible spots, {summary['scored_spots']:,} scored, {summary['skimmers_exported']} skimmers exported", flush=True)
    summaries = [json.loads((ROOT / f"round-{rank}" / "summary.json").read_text()) for rank in range(1, max_rank + 1)]
    fields = ["round", "archive_days", "spots", "clusters", "labeled_clusters", "scored_spots",
              "skimmers_scored", "skimmers_exported", "refined_labels_changed", "substitutions",
              "deletions", "insertions", "elapsed_seconds"]
    with (ROOT / "rounds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    print(f"All {max_rank} rounds complete.", flush=True)


if __name__ == "__main__":
    main()
