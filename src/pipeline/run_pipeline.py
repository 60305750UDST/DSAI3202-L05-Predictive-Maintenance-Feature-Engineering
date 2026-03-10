import argparse, json, logging, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-8s | %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("pipeline")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.ingest import preprocess_pipeline
from data.eda import run_eda
from features.extract import extract_tsfresh_features, align_features_labels
from selection.filter_methods import run_filter_pipeline
from selection.genetic_algorithm import genetic_feature_selection, apply_ga_selection
from models.train_evaluate import train_model, evaluate_model, cross_validate_model, predict_test_rul

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir",      default="data/raw")
    p.add_argument("--subset",        default="FD001")
    p.add_argument("--output-dir",    default="outputs")
    p.add_argument("--max-rul",       type=int,   default=125)
    p.add_argument("--window-size",   type=int,   default=30)
    p.add_argument("--step-size",     type=int,   default=5)
    p.add_argument("--fc-params",     default="efficient",
                   choices=["minimal","efficient","comprehensive"])
    p.add_argument("--n-jobs",        type=int,   default=-1)
    p.add_argument("--mi-top-k",      type=int,   default=150)
    p.add_argument("--ga-pop-size",   type=int,   default=80)
    p.add_argument("--ga-generations",type=int,   default=50)
    p.add_argument("--ga-seed",       type=int,   default=42)
    p.add_argument("--skip-ga",       action="store_true")
    p.add_argument("--skip-eda",      action="store_true")
    p.add_argument("--model",         default="lightgbm")
    p.add_argument("--no-cache",      action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    t_start = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timings = {}

    logger.info("="*60)
    logger.info("STEP 1: Preprocessing")
    t0 = time.perf_counter()
    train_df, test_df, rul_true = preprocess_pipeline(
        args.data_dir, args.subset, args.max_rul, str(output_dir/"processed"))
    timings["preprocessing_s"] = round(time.perf_counter()-t0, 2)

    if not args.skip_eda:
        logger.info("STEP 2: EDA")
        run_eda(train_df, str(output_dir/"eda"))

    logger.info("STEP 3: Feature Extraction")
    t0 = time.perf_counter()
    cache_dir = None if args.no_cache else str(output_dir/"cache")
    train_features, rul_labels = extract_tsfresh_features(
        train_df, window_size=args.window_size, step_size=args.step_size,
        fc_params=args.fc_params, n_jobs=args.n_jobs, cache_dir=cache_dir)
    timings["feature_extraction_s"] = round(time.perf_counter()-t0, 2)
    logger.info("Extracted %d features from %d windows in %.2fs",
                train_features.shape[1], train_features.shape[0], timings["feature_extraction_s"])

    feat_dir = output_dir/"features"
    feat_dir.mkdir(exist_ok=True)
    train_features.to_parquet(feat_dir/"train_features_raw.parquet")
    if rul_labels is not None:
        rul_labels.to_csv(feat_dir/"rul_labels.csv")
    train_features, rul_labels = align_features_labels(train_features, rul_labels)

    logger.info("STEP 4: Filter Selection")
    t0 = time.perf_counter()
    filtered, filter_report = run_filter_pipeline(train_features, rul_labels,
                                                   mi_top_k=args.mi_top_k)
    timings["filter_selection_s"] = round(time.perf_counter()-t0, 2)
    filtered.to_parquet(feat_dir/"train_features_filtered.parquet")

    ga_selected = filtered.columns.tolist()
    if not args.skip_ga:
        logger.info("STEP 5: Genetic Algorithm")
        t0 = time.perf_counter()
        ga_selected, ga_report = genetic_feature_selection(
            filtered, rul_labels, population_size=args.ga_pop_size,
            n_generations=args.ga_generations, seed=args.ga_seed)
        timings["ga_selection_s"] = round(time.perf_counter()-t0, 2)
        ga_out = {k:v for k,v in ga_report.items() if k != "fitness_history"}
        ga_out["fitness_history"] = ga_report.get("fitness_history",[])
        with open(output_dir/"ga_report.json","w") as f:
            json.dump(ga_out, f, indent=2)

    final_train = apply_ga_selection(filtered, ga_selected)
    final_train.to_parquet(feat_dir/"train_features_final.parquet")
    with open(output_dir/"selected_features.json","w") as f:
        json.dump(ga_selected, f, indent=2)
    logger.info("Final features: %d", len(ga_selected))

    logger.info("Extracting TEST features")
    t0 = time.perf_counter()
    test_features_raw, _ = extract_tsfresh_features(
        test_df, window_size=args.window_size, step_size=args.step_size,
        fc_params=args.fc_params, n_jobs=args.n_jobs, cache_dir=cache_dir,
        use_last_window_only=True, disable_progressbar=True)
    timings["test_feature_extraction_s"] = round(time.perf_counter()-t0, 2)
    test_features_final = apply_ga_selection(test_features_raw, ga_selected)
    test_features_final.to_parquet(feat_dir/"test_features_final.parquet")

    logger.info("STEP 6: Training %s", args.model)
    n = len(final_train)
    split = int(n*0.8)
    X_tr, y_tr = final_train.iloc[:split], rul_labels.loc[final_train.index[:split]]
    X_val, y_val = final_train.iloc[split:], rul_labels.loc[final_train.index[split:]]
    model, train_time = train_model(X_tr, y_tr, args.model, seed=args.ga_seed, X_val=X_val, y_val=y_val)
    timings["model_training_s"] = round(train_time, 2)

    val_metrics, _ = evaluate_model(model, X_val, y_val, "validation")
    cv_metrics = cross_validate_model(model, final_train, rul_labels)

    logger.info("STEP 7: Test Evaluation")
    test_metrics, preds_df = predict_test_rul(model, test_features_final, rul_true)

    model_dir = output_dir/"model"
    model_dir.mkdir(exist_ok=True)
    with open(model_dir/"model.pkl","wb") as f:
        pickle.dump(model, f)
    preds_df.to_csv(model_dir/"test_predictions.csv")

    total = time.perf_counter()-t_start
    timings["total_pipeline_s"] = round(total, 2)

    report = {"subset": args.subset, "model": args.model, "fc_params": args.fc_params,
              "n_initial_features": train_features.shape[1],
              "n_after_filter": filtered.shape[1],
              "n_final_features": len(ga_selected),
              **val_metrics, **cv_metrics, **test_metrics, **timings}

    with open(output_dir/"pipeline_report.json","w") as f:
        json.dump(report, f, indent=2)

    logger.info("="*60)
    logger.info("DONE | Total: %.1fs | Features: %d | Test RMSE: %.4f | R2: %.4f",
                total, len(ga_selected), test_metrics["test_RMSE"], test_metrics["test_R2"])
    return report

if __name__ == "__main__":
    main()
