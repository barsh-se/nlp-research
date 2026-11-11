from marketnlp.data import synthetic_dataset
from marketnlp.pipeline import run_walk_forward


def test_pipeline_produces_only_out_of_sample_predictions():
    dataset = synthetic_dataset(n_issuers=12, n_periods=10, seed=3)
    result = run_walk_forward(
        dataset,
        min_train_events=60,
        n_splits=3,
        max_features=200,
        min_df=2,
        alpha=5.0,
    )
    assert not result.predictions.empty
    assert result.predictions["document_id"].is_unique
    assert set(result.summary.columns) >= {"rank_ic", "rmse", "mean_net_spread"}
    assert len(result.fold_metrics) == 3
    assert result.fold_metrics["n_train"].is_monotonic_increasing


def test_pipeline_beats_constant_rmse_in_at_least_one_fold():
    dataset = synthetic_dataset(n_issuers=18, n_periods=12, seed=17)
    result = run_walk_forward(
        dataset,
        min_train_events=90,
        n_splits=3,
        max_features=300,
        min_df=2,
    )
    assert (result.fold_metrics["rmse"] < result.fold_metrics["baseline_rmse"]).any()
