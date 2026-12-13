

import hashlib
import json
import re
import shutil
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import config as cfg


def clean_classical(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-z0-9ăâîșțéèçüöäß\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_transformer(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " <URL> ", text)
    text = re.sub(r"@\w+", " <USER> ", text).lower()
    text = re.sub(r"([!?.,])\1{2,}", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path, columns):
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    return df


def checked_labels(series, allowed, name):
    values = pd.to_numeric(series, errors="raise")
    if not values.isin(allowed).all():
        raise ValueError(f"Invalid or missing labels in {name}")
    return values.astype(int)


def counts(df):
    return {"total": len(df), "non_toxic": int((df.label == 0).sum()),
            "toxic": int((df.label == 1).sum())}


def by_source(df):
    return {str(s): counts(g) for s, g in df.groupby("source", sort=True)}


def load_sources():
    d = read_csv(cfg.DAVIDSON_FILE, ["tweet", "class"])
    j = read_csv(cfg.JIGSAW_FILE, ["comment_text", "id"] + cfg.JIGSAW_LABEL_COLUMNS)
    dclass = checked_labels(d["class"], [0, 1, 2], "Davidson.class")
    for col in cfg.JIGSAW_LABEL_COLUMNS:
        j[col] = checked_labels(j[col], [0, 1], "Jigsaw." + col)
    if j.id.duplicated().any() or j.id.str.strip().eq("").any():
        raise ValueError("Invalid Jigsaw IDs")

    davidson = pd.DataFrame({"sample_id": [f"davidson:{i}" for i in range(len(d))],
                            "source": "davidson", "text": d.tweet,
                            "label": (dclass != 2).astype(int),
                            "original_binary_label": (dclass != 2).astype(int)})
    jigsaw = pd.DataFrame({"sample_id": "jigsaw:" + j.id,
                           "source": "jigsaw", "text": j.comment_text,
                           "label": j[cfg.JIGSAW_LABEL_COLUMNS].max(axis=1),
                           "original_binary_label": j.toxic})
    return pd.concat([davidson, jigsaw], ignore_index=True)


def audit_old_combined(pool, out):
    old = read_csv(cfg.ORIGINAL_COMBINED_FILE, ["text", "label"])
    old["label"] = checked_labels(old.label, [0, 1], "Combined.label")

    lookup = pool.loc[~pool.text.duplicated(keep=False),
                      ["text", "source", "sample_id", "label", "original_binary_label"]]
    lookup = lookup.rename(columns={"label": "harmonized_label"})
    m = old.merge(lookup, on="text", how="left", validate="many_to_one")
    matched = m[m.sample_id.notna()].copy()
    ambiguous = m.sample_id.isna() & m.text.isin(pool.text)
    m.drop(columns="text").to_csv(out / "original_combined_provenance.csv", index=False)
    return {"original": counts(old), "exact_duplicate_rows": int(old.text.duplicated().sum()),
            "matched_unique_source": len(matched), "ambiguous_matches": int(ambiguous.sum()),
            "unmatched": int((m.sample_id.isna() & ~ambiguous).sum()),
            "original_labels_by_source": by_source(matched),
            "different_from_original_binary_rule": int((matched.label != matched.original_binary_label).sum()),
            "different_from_harmonized_rule": int((matched.label != matched.harmonized_label).sum())}


def clean_pool(pool, out):
    df = pool.copy()
    df["text_lr"] = df.text.map(clean_classical)
    df["text_xlm"] = df.text.map(clean_transformer)


    no_tokens = ~df.text_lr.str.contains(r"(?u)\b\w\w+\b", regex=True)
    empty = df.text_lr.eq("") | df.text_xlm.eq("") | no_tokens

    conflict = pd.Series(False, index=df.index)
    for col in ("text", "text_lr", "text_xlm"):
        conflict |= df.groupby(col, sort=False).label.transform("nunique").gt(1)
    removed = []
    def remove(mask, reason):
        nonlocal df
        part = df.loc[mask, ["sample_id", "source", "label"]].copy()
        part["reason"] = reason
        removed.append(part)
        df = df.loc[~mask].copy()

    remove(empty, "empty_or_no_classical_token")
    remove(conflict.loc[df.index], "conflicting_normalized_labels")

    for col in ("text", "text_lr", "text_xlm"):
        remove(df[col].duplicated(), "duplicate_" + col)
    audit = pd.concat(removed, ignore_index=True)
    audit.to_csv(out / "excluded_samples.csv", index=False)
    assert len(df) + len(audit) == len(pool)
    assert df.sample_id.is_unique
    for col in ("text", "text_lr", "text_xlm"):
        assert df[col].is_unique, col
    return df, audit


def build_combined(pool):


    n = int(pool.label.value_counts().min())
    if n < 1:
        raise ValueError("Combined requires both classes")
    parts = []
    for label in (0, 1):
        group = pool[pool.label == label]
        parts.append(group if len(group) == n else group.sample(n=n, replace=False, random_state=cfg.DATASET_SEED))
    return pd.concat(parts).sample(frac=1, random_state=cfg.DATASET_SEED).reset_index(drop=True)


def save_splits(df, dataset, out):
    folder = out / dataset
    folder.mkdir()
    df = df.reset_index(drop=True)
    df.to_csv(folder / "dataset.csv", index=False, encoding="utf-8")
    summaries = []
    for seed in cfg.SEEDS:
        train, rest = train_test_split(df.index.to_numpy(),
                                      test_size=cfg.VALIDATION_RATIO + cfg.TEST_RATIO,
                                      stratify=df.label, random_state=seed)
        val, test = train_test_split(rest,
                                    test_size=cfg.TEST_RATIO / (cfg.VALIDATION_RATIO + cfg.TEST_RATIO),
                                    stratify=df.label.iloc[rest], random_state=seed)
        partitions = {"train": train, "validation": val, "test": test}
        all_indices = np.concatenate(list(partitions.values()))
        assert len(all_indices) == len(df) and len(np.unique(all_indices)) == len(df)
        assignments = []
        for name, idx in partitions.items():
            subset = df.iloc[idx]
            assert set(subset.label.unique()) == {0, 1}
            assignments.append(pd.DataFrame({"sample_id": subset.sample_id, "split": name}))
            summaries.append({"dataset": dataset, "seed": seed, "split": name, **counts(subset)})
        manifest = pd.concat(assignments, ignore_index=True)
        assert manifest.sample_id.is_unique
        manifest.to_csv(folder / f"split_{seed}.csv", index=False)
    return summaries


def main():
    cfg.validate_config()
    target = cfg.PREPARED_DIR
    if any(target.iterdir()):
        raise FileExistsError(f"{target} is not empty. Archive it before rerunning; nothing overwritten.")
    work = Path(tempfile.mkdtemp(prefix="prepared_tmp_", dir=str(target.parent)))
    try:
        pool = load_sources()
        print("Original datasets:", by_source(pool), flush=True)
        old_audit = audit_old_combined(pool, work) if cfg.ORIGINAL_COMBINED_FILE.is_file() else None
        print("Original Combined audit:", old_audit, flush=True)
        clean, excluded = clean_pool(pool, work)
        datasets = {s: clean[clean.source == s].copy() for s in ("davidson", "jigsaw")}
        datasets["combined"] = build_combined(clean)
        report = {"original_sources": by_source(pool),
                  "original_combined_audit": old_audit,
                  "jigsaw_label_changes": int((pool.label != pool.original_binary_label).sum()),
                  "original_exact_duplicates": int(pool.text.duplicated().sum()),
                  "excluded_by_reason_and_source": excluded.groupby(["source", "reason"]).size().rename("count").reset_index().to_dict("records"),
                  "prepared_datasets": {k: counts(v) for k, v in datasets.items()},
                  "combined_by_source": by_source(datasets["combined"]),
                  "cyrillic_character_rows_original": {s: int(g.text.str.contains(r"[\u0400-\u04ff]").sum()) for s, g in pool.groupby("source")},
                  "dataset_seed": cfg.DATASET_SEED, "split_seeds": list(cfg.SEEDS),
                  "split_ratios": [cfg.TRAIN_RATIO, cfg.VALIDATION_RATIO, cfg.TEST_RATIO],
                  "source_sha256": {p.name: sha256(p) for p in (cfg.DAVIDSON_FILE, cfg.JIGSAW_FILE, cfg.ORIGINAL_COMBINED_FILE) if p.is_file()},
                  "note": "Combined reuses source examples; datasets are separate experiments, not independent evidence. Cyrillic counts are not language identification."}
        summaries = []
        for name, df in datasets.items():
            print("Prepared", name, counts(df), flush=True)
            summaries.extend(save_splits(df, name, work))
        pd.DataFrame(summaries).to_csv(work / "split_summary.csv", index=False)
        (work / "dataset_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        target.rmdir()
        work.rename(target)
        print("Combined composition:", report["combined_by_source"])
        print("Excluded rows:", len(excluded))
        print("All split checks passed.")
        print("PREPARATION COMPLETED SUCCESSFULLY")
        print("Output:", target)
    finally:
        if work.exists():
            shutil.rmtree(work)


if __name__ == "__main__":
    main()
