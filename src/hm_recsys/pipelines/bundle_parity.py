from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from hm_recsys.serving import ModelBundle, Recommender
from hm_recsys.serving.bundle import EXTENDED


def compare_reference(bundle: ModelBundle, run: Path, user_mapping: Path) -> dict[str, Any]:
    m = bundle.manifest
    if run.name != m["source_run_id"]:
        raise ValueError("Parity reference run ID mismatch.")
    exp = run / m["source_experiment"]
    users = (
        pl.read_parquet(run / "extended/per_user.parquet", columns=["user_idx"])
        .unique()
        .sort("user_idx")
        .join(pl.read_parquet(user_mapping), on="user_idx", how="left", validate="1:1")
    )
    if users.is_empty() or users["customer_id"].null_count():
        raise ValueError("Invalid validation recipient mapping.")
    api = Recommender(bundle)
    paths = [
        run / "validation/sources.parquet",
        exp / "validation/candidates.parquet",
        exp / "validation.parquet",
        run / "extended/validation_predictions.parquet",
    ]
    max_feature = max_prediction = 0.0
    total = 0
    for batch in users.sort("user_idx").iter_slices(128):
        refs = []
        for path in paths:
            ref = (
                pl.scan_parquet(path)
                .filter(pl.col("user_idx").is_between(batch["user_idx"][0], batch["user_idx"][-1]))
                .collect()
            )
            refs.append(ref.partition_by("user_idx", as_dict=True))
        for idx, customer in batch.select("user_idx", "customer_id").iter_rows():
            pool, ranked, positions = api.infer(customer)
            src, candidates, features, pred = [d[(idx,)] for d in refs]
            for source in ("als", "item_to_item"):
                rank = source + "_rank"
                keys = ["item_idx", rank]
                left, right = [v.filter(pl.col(rank).is_not_null()).sort(rank) for v in (pool, src)]
                if not left.select(keys).equals(right.select(keys)):
                    raise ValueError(f"{source} candidate order mismatch at recipient {total}.")
                np.testing.assert_allclose(
                    left[source + "_score"], right[source + "_score"], rtol=0, atol=1e-6
                )
            actual = ranked.sort("hybrid_rank")
            fields = [c for c in candidates.columns if c != "user_idx"]
            expected = candidates.sort("hybrid_rank")
            for c in fields:
                if c.endswith("_score"):
                    np.testing.assert_allclose(
                        actual[c], expected[c], rtol=0, atol=1e-6, equal_nan=True
                    )
                elif not actual[c].equals(expected[c]):
                    raise ValueError(f"Hybrid candidate mismatch in {c} at recipient {total}.")
            features = features.sort("hybrid_rank")
            for c, dtype in EXTENDED.items():
                a, b = actual[c], features[c]
                if a.dtype != dtype or b.dtype != dtype or not a.is_null().equals(b.is_null()):
                    raise ValueError(f"Feature dtype or missingness mismatch in {c}.")
                if dtype == pl.Float32:
                    np.testing.assert_allclose(a, b, atol=1e-6, rtol=0, equal_nan=True)
                    diff = (a - b).abs().max()
                    if isinstance(diff, (float, int)):
                        max_feature = max(max_feature, float(diff))
                elif not a.equals(b):
                    raise ValueError(f"Feature mismatch in {c}.")
            pred = pred.sort("ranking_rank")
            if not ranked["article_id"].equals(pred["article_id"]):
                raise ValueError("Ranker order mismatch.")
            diff_scores = np.abs(
                ranked["ranking_score"].to_numpy() - pred["ranking_score"].to_numpy()
            )
            max_prediction = max(max_prediction, float(diff_scores.max(initial=0)))
            np.testing.assert_allclose(diff_scores, 0, atol=1e-9, rtol=0)
            final = ranked[positions]
            expected_final = pred.filter(pl.col("final_rank").is_not_null()).sort("final_rank")
            if not final["article_id"].equals(expected_final["article_id"]):
                raise ValueError(f"Final recommendation mismatch at recipient {total}.")
            rules = m["reranking"]
            if (
                final.height > rules["top_k"]
                or final["article_id"].n_unique() != final.height
                or any(
                    (final.group_by(col).len()["len"] > rules[key]).any()
                    for col, key in [
                        ("product_code", "max_per_product_code"),
                        (rules["category_column"], "max_per_category"),
                    ]
                )
            ):
                raise ValueError("Final exposure rule violation.")
            total += 1
    return dict(
        compared_users=total,
        mismatch_users=0,
        exact_top10_rate=1.0,
        exact_top100_rate=1.0,
        max_abs_feature_error=max_feature,
        max_abs_prediction_error=max_prediction,
        feature_atol=1e-6,
        prediction_atol=1e-9,
    )
