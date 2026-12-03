"""Rebuild the dashboard's review-level predictions from the saved Module B inputs."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from snapshot import notebook_summary

FEATURES = ["playtime_at_review_hrs", "is_refund_window", "stopped_after_review",
            "was_edited", "funny_ratio", "hourly_velocity", "word_count", "caps_ratio",
            "exclamation_count", "vader_compound"]


def build(root, destination):
    clean_path = root / "data/processed/big_walk_reviews_clean.parquet"
    gold_path = root / "data/annotation/gold_labels.csv"
    saved = notebook_summary(root / "notebooks/big_walk_kdd_pipeline.ipynb")
    clean = pd.read_parquet(clean_path, columns=["recommendationid", "text_clean", *FEATURES])
    clean["recommendationid"] = clean["recommendationid"].astype(str)
    gold = pd.read_csv(gold_path, dtype={"recommendationid": str})
    gold = gold[gold.gold_label.isin(saved["stance"])].copy()
    # The notebook keeps the annotation CSV's feature values and its row order.
    extras = [c for c in clean if c not in gold]
    labeled = gold.merge(clean[["recommendationid", *extras]], on="recommendationid", validate="one_to_one")
    for frame in (clean, labeled):
        frame["text_clean"] = frame.text_clean.fillna("")
        frame[FEATURES] = frame[FEATURES].astype("float64")

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train, test = next(split.split(labeled, labeled.gold_label))
    features = ColumnTransformer([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9,
                                  sublinear_tf=True, max_features=5000), "text_clean"),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), FEATURES),
    ])
    model = Pipeline([("features", features),
                      ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42))])
    search = GridSearchCV(model, {"clf__C": [0.1, 1.0, 5.0, 10.0]}, scoring="f1_macro",
                          cv=StratifiedKFold(5, shuffle=True, random_state=42))
    search.fit(labeled.iloc[train], labeled.gold_label.iloc[train])
    held_out = f1_score(labeled.gold_label.iloc[test], search.predict(labeled.iloc[test]), average="macro")
    index = clean[["recommendationid"]].assign(predicted_stance=search.predict(clean))
    print("Refit", search.best_params_, "held-out macro F1", held_out)
    print(index.predicted_stance.value_counts().to_string())
    reference = next(row for row in saved["models"] if row["Regime"] == "Multimodal"
                     and row["Model"] == "LogisticRegression")
    if (index.predicted_stance.value_counts().to_dict() != saved["stance"]
        or round(held_out, 4) != reference["Macro_F1"]
        or round(search.best_score_, 4) != reference["CV_Macro_F1"]):
        raise ValueError("Refit differs from saved notebook benchmarks")
    table = pa.Table.from_pandas(index, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    for name, path in [("clean_sha256", clean_path), ("gold_sha256", gold_path)]:
        metadata[name.encode()] = hashlib.sha256(path.read_bytes()).hexdigest().encode()
    # Publish the derived cache only after validation and a successful write.
    temp = destination.with_suffix(".tmp")
    pq.write_table(table.replace_schema_metadata(metadata), temp)
    temp.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_root", type=Path)
    args = parser.parse_args()
    build(args.project_root, Path(__file__).with_name("stance_index.parquet"))

