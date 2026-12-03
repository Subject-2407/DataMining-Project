"""Read the local checkpoints and saved notebook output without executing cells."""
import hashlib
from io import StringIO
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def notebook_summary(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    streams = ["".join(o["text"]) for c in document["cells"]
               for o in c.get("outputs", []) if o.get("output_type") == "stream"]
    output = "\n".join(streams)

    def table(heading):
        tail = output.split(heading, 1)[1].strip()
        return re.split(r"\n\s*\n", tail, maxsplit=1)[0]

    shock = []
    for line in table("Chapter 4A Quantitative Shock & Recovery Summary:").splitlines()[1:]:
        key, value, detail = line.strip().split(maxsplit=2)
        shock.append(dict(metric=key, value=float(value), detail=detail))
    stance = {}
    for line in table("Full-Corpus Predicted Stance Counts:").splitlines()[1:]:
        name, count = line.split()
        stance[name] = int(count)
    models = pd.read_csv(StringIO(table("Held-Out Test Classification Metrics (Text_Only vs Multimodal):")),
                         sep=r"\s+").to_dict("records")
    split = re.search(r"Train rows: (\d+) \| Held-Out Test rows: (\d+) \| Inner CV folds: (\d+)", output)
    train, test, folds = map(int, split.groups())
    peak = next(row for row in shock if row["metric"] == "Peak_NegRate")
    peak_time = re.search(r"UTC=([^ ]+)", peak["detail"]).group(1)
    return dict(shock=shock, stance=stance, models=models, train=train, test=test, folds=folds,
                peak=peak_time)


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso", force_ascii=False))


class Snapshot:
    def __init__(self, root: Path):
        data = root / "data"
        self.manifest = json.loads((data / "raw/scrape_manifest.json").read_text())
        clean = pd.read_parquet(data / "processed/big_walk_reviews_clean.parquet")
        clean["recommendationid"] = clean["recommendationid"].astype(str)
        clean["created_utc"] = pd.to_datetime(clean["created_utc"], utc=True)
        for filename, field in [("gold_labels", "gold_label"), ("annotation_candidates", "suggested_label")]:
            labels = pd.read_csv(data / f"annotation/{filename}.csv", dtype=str,
                                 usecols=["recommendationid", field]).dropna()
            if field == "gold_label":
                labels[field] = labels[field].str.strip()
                labels = labels[labels[field].isin(["Gameplay_Genuine", "Anti_AI_Backlash", "Pro_Dev_Clarification"])]
            clean = clean.merge(labels, on="recommendationid", how="left", validate="one_to_one")
        # Apply the follow-up only to the exact review text the annotator read.
        followup = pd.read_csv(Path(__file__).with_name("peak_followup_labels.csv"), dtype=str)
        followup = followup.rename(columns={"gold_label": "followup_label"})
        clean = clean.merge(followup, on=["recommendationid", "review"], how="left", validate="one_to_one")
        clean["label_source"] = pd.Series(index=clean.index, dtype="string")
        clean.loc[clean.followup_label.notna(), "label_source"] = "Peak follow-up annotation"
        clean.loc[clean.gold_label.notna(), "label_source"] = "Project gold labels"
        clean["gold_label"] = clean.gold_label.fillna(clean.pop("followup_label"))
        index_path = Path(__file__).with_name("stance_index.parquet")
        clean["predicted_stance"] = pd.NA
        if index_path.exists():
            hashes = pq.read_schema(index_path).metadata or {}
            sources = [(b"clean_sha256", data / "processed/big_walk_reviews_clean.parquet"),
                       (b"gold_sha256", data / "annotation/gold_labels.csv")]
            if all(hashlib.sha256(path.read_bytes()).hexdigest().encode() == hashes.get(key)
                   for key, path in sources):
                index = pd.read_parquet(index_path).set_index("recommendationid", verify_integrity=True)
                if set(index.index) == set(clean.recommendationid) and index.predicted_stance.notna().all():
                    clean["predicted_stance"] = clean.recommendationid.map(index.predicted_stance)
        self.clean = clean.sort_values(["created_utc", "recommendationid"], ascending=False)
        self.by_id = self.clean.set_index("recommendationid", drop=False)
        self.raw_path = data / "raw/big_walk_reviews_raw.parquet"
        self.raw_count = pq.ParquetFile(self.raw_path).metadata.num_rows
        raw_cols = [c for c in pq.read_schema(self.raw_path).names if c != "author_steamid"]
        raw = pd.read_parquet(self.raw_path, columns=raw_cols)
        raw["recommendationid"] = raw["recommendationid"].astype(str)
        self.excluded = raw.loc[~raw["recommendationid"].isin(self.by_id.index)].sort_values(
            "timestamp_created", ascending=False)
        self.results = notebook_summary(root / "notebooks/big_walk_kdd_pipeline.ipynb")
        start = pd.Timestamp(self.results["peak"])
        end = start + pd.Timedelta(hours=6)
        peak = self.clean.loc[self.clean.created_utc.between(start, end, inclusive="left")]
        negative = peak.loc[~peak.voted_up]
        self.peak_case = dict(start=start.isoformat(), end=end.isoformat(), total=len(peak),
                              negative=len(negative), stances=negative.gold_label.value_counts().to_dict(),
                              verified=int(negative.gold_label.notna().sum()))
        columns = ["recommendationid", "created_utc", "phase", "voted_up", "playtime_at_review_hrs",
                   "timestamp_updated", "review", "gold_label", "label_source"]
        self.peak_worksheet = negative.loc[:, columns].copy()
        self.peak_worksheet["updated_utc"] = pd.to_datetime(
            self.peak_worksheet.pop("timestamp_updated"), unit="s", utc=True)
        self.meta = self.summary()

    def summary(self):
        df = self.clean
        phases = df.groupby("phase", observed=True)["voted_up"].agg(["size", "sum"]).sort_index()
        phases["negative"] = phases["size"] - phases["sum"]
        matrix = df.groupby(["voted_up", "vader_label"], observed=True).size().reset_index(name="count")
        # Match the notebook's crisis zoom, from two days before T1 through Nov 18.
        peak_day = pd.Timestamp(self.results["peak"]).normalize()
        zoom_start, zoom_end = peak_day - pd.Timedelta(days=3), peak_day + pd.Timedelta(days=9)
        def histogram(frame, freq):
            groups = frame.groupby([frame.created_utc.dt.floor(freq), "voted_up"]).size().unstack(fill_value=0)
            groups = groups.reindex(pd.date_range(groups.index.min(), groups.index.max(), freq=freq), fill_value=0)
            return [dict(start=t.isoformat(), yes=int(r.get(True, 0)), no=int(r.get(False, 0)))
                    for t, r in groups.iterrows()]
        zoom = df[df.created_utc.between(zoom_start, zoom_end, inclusive="left")]
        return dict(manifest={k: self.manifest[k] for k in ("app_id", "game_name", "scrape_utc",
                    "params", "pages_fetched", "utc_date_min", "utc_date_max")}, clean=len(df),
                    yes=int(df.voted_up.sum()), raw=self.raw_count, excluded=len(self.excluded),
                    phases=records(phases.reset_index()), matrix=records(matrix),
                    buckets=list(dict.fromkeys(df.sort_values("playtime_at_review_hrs").playtime_bucket)),
                    predicted_counts=df.predicted_stance.value_counts().to_dict(),
                    peak_case=self.peak_case, gold_counts=df.gold_label.value_counts().to_dict(), daily=histogram(df, "D"), event=histogram(zoom, "6h"), results=self.results)

    def page(self, params):
        raw = params.get("view") == "raw"
        df = self.excluded if raw else self.clean
        if query := params.get("q"):
            df = df[df.review.str.contains(query, regex=False, case=False, na=False)]
        if not raw:
            for key, column in [("phase", "phase"), ("bucket", "playtime_bucket"), ("sentiment", "vader_label"),
                                ("predicted", "predicted_stance")]:
                if value := params.get(key):
                    df = df[df[column] == value]
            if stance := params.get("stance"):
                if stance == "unlabeled":
                    df = df[df.gold_label.isna()]
                elif stance == "annotated":
                    df = df[df.gold_label.notna()]
                else:
                    df = df[df.gold_label == stance]
            if vote := params.get("vote"):
                df = df[df.voted_up == (vote == "yes")]
            if start := params.get("start"):
                df = df[df.created_utc >= pd.to_datetime(start, utc=True)]
            if end := params.get("end"):
                df = df[df.created_utc < pd.to_datetime(end, utc=True)]
            sort = {"helpful": "votes_up", "funny": "votes_funny"}.get(params.get("sort"))
            if sort:
                df = df.sort_values(sort, ascending=False, kind="stable")
        size = 10
        pages = max(1, (len(df) + size - 1) // size)
        page = max(1, min(int(params.get("page", 1)), pages))
        subset = df.iloc[(page - 1) * size:page * size]
        if not raw:
            subset = subset[["recommendationid", "created_utc", "timestamp_updated", "review", "voted_up", "votes_up",
                             "votes_funny", "author_id_hash", "playtime_at_review_hrs", "predicted_stance", "gold_label"]]
        return dict(total=len(df), page=page, pages=pages, size=size, items=records(subset))

