# debug_pipeline.py
import sys
import json
import joblib
import pandas as pd
import numpy as np
import traceback
from pathlib import Path

ARTIFACT = Path("artifacts/fraud_detection_pipeline.pkl")
FEATURES_JSON = Path("artifacts/features.json")

def try_float_convert(df):
    # attempt to convert all columns to numeric if they are strings
    try:
        return df.apply(pd.to_numeric, errors='raise')
    except Exception:
        # return both converted (coerced to NaN) and original for inspection
        coerced = df.apply(pd.to_numeric, errors='coerce')
        return coerced

def main():
    print("=== DEBUG: Starting pipeline inspection ===\n")
    print("CWD:", Path.cwd())
    print("Artifact exists:", ARTIFACT.exists())
    print("Features JSON exists:", FEATURES_JSON.exists())
    print()

    # 1) Load artifacts
    try:
        print("Loading pipeline artifact:", ARTIFACT)
        obj = joblib.load(ARTIFACT)
        print("joblib.load returned type:", type(obj))
    except Exception as e:
        print("ERROR loading artifact:", e)
        traceback.print_exc()
        return

    # If it's a dict wrapper (sometimes mlflow saved forms), extract pipeline if present
    pipeline = None
    if isinstance(obj, dict):
        print("Loaded object is a dict. keys():", list(obj.keys()))
        # heuristics: pipeline stored as 'pipeline' or 'model' or 'estimator'
        for k in ("pipeline", "model", "estimator", "best_estimator"):
            if k in obj:
                pipeline = obj[k]
                print(f"Using obj['{k}'] as pipeline (type {type(pipeline)})")
                break
        if pipeline is None:
            # try to find any sklearn Pipeline inside
            for k, v in obj.items():
                t = type(v)
                if "Pipeline" in str(t) or "sklearn.pipeline" in str(t):
                    pipeline = v
                    print(f"Found pipeline-like object at key '{k}'")
                    break
    else:
        pipeline = obj

    if pipeline is None:
        print("ERROR: Could not extract a usable pipeline from the artifact. object type:", type(obj))
        return

    print("\nPIPELINE TYPE:", type(pipeline))
    # print repr but avoid huge dumps
    try:
        print("Pipeline repr:", repr(pipeline)[:1000])
    except Exception:
        pass

    # If its a sklearn Pipeline
    named_steps = {}
    try:
        named_steps = getattr(pipeline, "named_steps", None)
        if named_steps:
            print("\nPipeline steps:", list(named_steps.keys()))
            for name, step in named_steps.items():
                print(f" - {name}: {type(step)}")
                # If scaler: print mean/var if present
                if "scaler" in name.lower():
                    try:
                        mean = getattr(step, "mean_", None)
                        var = getattr(step, "var_", None)
                        scale = getattr(step, "scale_", None)
                        print(f"    scaler has mean_ shape: {None if mean is None else np.shape(mean)}")
                    except Exception as e:
                        print("    scaler inspect error:", e)
        else:
            print("No named_steps attribute on pipeline. It might be a raw estimator:", type(pipeline))
    except Exception as e:
        print("Error introspecting pipeline:", e)
        traceback.print_exc()

    # Check for model object and its capabilities
    model = None
    try:
        if named_steps:
            # assume last step
            last_name = list(named_steps.keys())[-1]
            model = named_steps[last_name]
        else:
            model = pipeline
        print("\nModel type:", type(model))
        print("Has predict:", hasattr(model, "predict"))
        print("Has predict_proba:", hasattr(model, "predict_proba"))
        if hasattr(model, "classes_"):
            try:
                print("Model classes_:", getattr(model, "classes_"))
            except Exception:
                pass
    except Exception as e:
        print("Error getting model:", e)
        traceback.print_exc()

    # 2) Load features.json
    try:
        with open(FEATURES_JSON, "r") as f:
            features = json.load(f)
        print("\nLoaded features.json =>", features)
        print("Num features:", len(features))
    except Exception as e:
        print("Error reading features.json:", e)
        features = None

    # 3) Optional: inspect feature_order.json / feature_names files if exist
    for alt in ["artifacts/feature_order.json", "artifacts/feature_names.json", "artifacts/feature_names.pkl"]:
        p = Path(alt)
        if p.exists():
            print("\nFound", alt)
            try:
                if p.suffix == ".pkl":
                    import pickle
                    with open(p, "rb") as fh:
                        print("pickle keys/types:", type(pickle.load(fh)))
                else:
                    print(p.read_text()[:1000])
            except Exception as e:
                print("Could not read", alt, e)

    # 4) Read user CSV file (path provided as cmd arg)
    csv_path = None
    if len(sys.argv) >= 2:
        csv_path = Path(sys.argv[1])
    else:
        print("\nNo CSV path provided. To test, run: python debug_pipeline.py path/to/test.csv")
        return

    if not csv_path.exists():
        print("\nCSV file not found:", csv_path)
        return

    print("\nReading test CSV:", csv_path)
    # try with header = features if present, else no header
    try:
        df_try_header = pd.read_csv(csv_path, sep=None, engine="python", header=0)
        print("Read with header=0 -- shape:", df_try_header.shape)
        print("First row values (header present):", list(df_try_header.columns)[:10])
    except Exception as e:
        print("Read with header=0 failed:", e)

    try:
        df_no_header = pd.read_csv(csv_path, sep=None, engine="python", header=None)
        print("Read with header=None -- shape:", df_no_header.shape)
        print("First row (no header):", df_no_header.iloc[0].tolist()[:6])
    except Exception as e:
        print("Read with header=None failed:", e)
        df_no_header = None

    # Decide which to use: if features.json column names match df_try_header.columns -> use that
    use_df = None
    if features and 'df_try_header' in locals():
        header_cols = [c.strip() for c in df_try_header.columns.astype(str).tolist()]
        if header_cols == features:
            print("\nHeader exactly matches features.json -> using header read")
            use_df = df_try_header
        else:
            # sometimes header has an extra 'Time' etc; show diff
            print("\nHeader does NOT match features.json")
            print("Header cols sample:", header_cols[:10])
            print("features.json sample:", features[:10])
            # if number of columns equal and header values are 'V1','V2' etc, still ok
    if use_df is None and df_no_header is not None:
        print("\nUsing no-header DataFrame (treat rows as pure numeric).")
        use_df = df_no_header.copy()
        # set column names to features.json if available and length matches
        if features and use_df.shape[1] == len(features):
            use_df.columns = features
            print("Assigned features.json as column names.")
        else:
            print("Cannot assign features.json as column names: shapes:", use_df.shape, "vs", (len(features) if features else None))

    # Try to coerce numeric types
    if use_df is None:
        print("No usable DataFrame loaded.")
        return

    print("\nDF dtypes before conversion:")
    print(use_df.dtypes.head(20))

    df_conv = try_float_convert(use_df)
    # If conversion produced NaNs, show counts
    nan_counts = df_conv.isna().sum().sum()
    inf_counts = np.isinf(df_conv.to_numpy()).sum() if df_conv.size else 0
    print(f"\nAfter coercion: total NaNs={nan_counts}, total Infs={inf_counts}")
    print("DF sample (first 3 rows):")
    print(df_conv.head(3))

    # 5) Compare number of columns with expected features
    n_cols = df_conv.shape[1]
    expected = len(features) if features else None
    print("\nNumber of input columns:", n_cols, " Expected:", expected)

    if expected is not None and n_cols != expected:
        print("Mismatch in column counts. This will cause misalignment. Aborting predict steps.")
        # still print columns for debugging
        print("Columns index or names (first 30):", list(df_conv.columns)[:30])
        return

    # 6) Now attempt predictions
    X = df_conv.copy()
    # if columns are numeric and fine, attempt to call pipeline.predict_proba
    print("\nAttempting pipeline.predict_proba(X) ...")
    try:
        proba = pipeline.predict_proba(X)
        preds = pipeline.predict(X)
        print("predict_proba shape:", np.shape(proba))
        print("preds shape:", np.shape(preds))
        # print first rows
        for i in range(min(10, len(preds))):
            print(i, "pred:", preds[i], "proba:", proba[i])
    except Exception as e:
        print("pipeline.predict_proba failed:", e)
        traceback.print_exc()
        # try model directly on transformed X
        try:
            print("\nTrying to manually transform then predict with model")
            # if pipeline has transform step(s) get transformer/transform method until model
            if named_steps:
                # build X_transformed by applying all but last step if they have transform
                Xt = X
                step_names = list(named_steps.keys())
                for sname in step_names[:-1]:
                    step = named_steps[sname]
                    if hasattr(step, "transform"):
                        print("Applying transform of step:", sname)
                        Xt = step.transform(Xt)
                    else:
                        print("Step has no transform:", sname, type(step))
                # Now call model
                last = named_steps[step_names[-1]]
                print("Model type for direct call:", type(last))
                if hasattr(last, "predict_proba"):
                    p2 = last.predict_proba(Xt)
                    print("Direct model.predict_proba shape:", np.shape(p2))
                    for i in range(min(10, len(p2))):
                        print("direct", i, p2[i])
                elif hasattr(last, "predict"):
                    p2 = last.predict(Xt)
                    print("direct predict ->", p2[:10])
                else:
                    print("Model has no predict/predict_proba")
            else:
                print("No named_steps; pipeline is raw estimator; try calling .predict/_proba on pipeline itself above.")
        except Exception as e2:
            print("Manual transform+predict failed:", e2)
            traceback.print_exc()

    # 7) Print model attributes helpful to debugging
    try:
        if hasattr(model, "feature_importances_"):
            print("\nModel feature_importances_ (first 10):", model.feature_importances_[:10])
        if hasattr(model, "get_params"):
            print("\nModel.get_params() sample keys:", list(model.get_params().keys())[:20])
    except Exception as e:
        print("Error reading model attributes:", e)

    print("\n=== DEBUG: Finished ===")

if __name__ == "__main__":
    main()
