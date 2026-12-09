import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from xai_guard.config import (
    CLASS_TO_IDX,
    CLASS_NAMES,
)
from xai_guard.dataset import CNMCDataset

FP32_PREDICTIONS = Path(
    "results/resnet50_v2/fp32_evaluation/test_predictions.csv"
)
SAMPLES_DIR = Path("results/explainable_ai/samples")
OUTPUT_CSV = SAMPLES_DIR / "selected_samples.csv"
OUTPUT_PNG = SAMPLES_DIR / "selected_samples.png"
OUTPUT_REPORT = SAMPLES_DIR / "selection_report.json"

SEED = 42
SAMPLES_PER_CATEGORY = 4
CATEGORIES = ["TP", "TN", "FP", "FN"]


def categorize(row):

    true_all = row["class_label"] == "all"
    pred_all = row["predicted_label"] == 1

    if true_all and pred_all:
        return "TP"
    if (not true_all) and (not pred_all):
        return "TN"
    if (not true_all) and pred_all:
        return "FP"
    if true_all and (not pred_all):
        return "FN"
    return None


def select_distinct_patients(df_category, n, rng):

    # Prioritize distinct subject_id within the category.
    subjects = df_category["subject_id"].unique().tolist()
    rng.shuffle(subjects)
    chosen_subjects = subjects[:n]

    picks = []
    for sid in chosen_subjects:
        sub_df = df_category[df_category["subject_id"] == sid]
        # Pick the sample closest to the category's median probability
        # (representative, not cherry-picked for visual appeal).
        median_prob = sub_df["probability_all"].median()
        idx = (sub_df["probability_all"] - median_prob).abs().idxmin()
        picks.append(sub_df.loc[idx])

    if len(picks) < n:
        # Fallback: fill remaining from the rest of the category.
        used = set(p.dataset_index for p in picks)
        remainder = df_category[~df_category["dataset_index"].isin(used)]
        remainder = remainder.sample(
            n=n - len(picks), random_state=int(rng.integers(0, 1 << 31))
        )
        picks = picks + [r for _, r in remainder.iterrows()]

    return picks[:n]


def main():

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FP32_PREDICTIONS)
    required = {
        "dataset_index", "subject_id", "class_label",
        "predicted_label", "probability_all", "probability_hem",
        "image_hash",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["category"] = df.apply(categorize, axis=1)
    null_cat = df[df["category"].isnull()]
    if len(null_cat) > 0:
        raise ValueError(f"Uncategorized samples: {len(null_cat)}")

    # --- Task 2: verify category counts ---
    counts = df["category"].value_counts().to_dict()
    expected = {"TP": 1797, "TN": 841, "FP": 243, "FN": 218}
    for cat in CATEGORIES:
        assert counts.get(cat, 0) == expected[cat], (
            f"Category {cat}: expected {expected[cat]}, got {counts.get(cat, 0)}"
        )

    rng = np.random.default_rng(SEED)

    # --- Task 3: select 4 per category ---
    selected = []
    for cat in CATEGORIES:
        sub = df[df["category"] == cat]
        picks = select_distinct_patients(sub, SAMPLES_PER_CATEGORY, rng)
        for p in picks:
            selected.append({
                "dataset_index": int(p["dataset_index"]),
                "subject_id": p["subject_id"],
                "class_label": p["class_label"],
                "true_label": int(p["true_label"]),
                "predicted_label": int(p["predicted_label"]),
                "probability_all": float(p["probability_all"]),
                "probability_hem": float(p["probability_hem"]),
                "image_hash": p["image_hash"],
                "category": cat,
            })

    selected_df = pd.DataFrame(selected)

    # --- Task 5: verification ---
    assert len(selected_df) == 16, f"Expected 16, got {len(selected_df)}"
    for cat in CATEGORIES:
        assert (selected_df["category"] == cat).sum() == 4, (
            f"Category {cat} count != 4"
        )
    assert selected_df["dataset_index"].is_unique, "Duplicate dataset_index"
    # Distinct patients within each category (a patient may appear in multiple
    # categories across different images; uniqueness is required per-category).
    for cat in CATEGORIES:
        cat_sids = selected_df[selected_df["category"] == cat]["subject_id"]
        assert cat_sids.is_unique, f"Duplicate subject_id within category {cat}"

    # Retrieve images and confirm predictions match canonical FP32.
    dataset = CNMCDataset()
    retrieval_ok = []
    for _, row in selected_df.iterrows():
        image = dataset.get_image(int(row["dataset_index"]))
        retrieval_ok.append(image is not None)
        # Confirm against canonical FP32 prediction.
        canon = df[df["dataset_index"] == row["dataset_index"]]
        assert len(canon) == 1
        c = canon.iloc[0]
        assert int(c["true_label"]) == int(row["true_label"])
        assert int(c["predicted_label"]) == int(row["predicted_label"])
        assert abs(float(c["probability_all"]) - row["probability_all"]) < 1e-9

    assert all(retrieval_ok), "Some images could not be retrieved"

    # Save CSV.
    selected_df.to_csv(OUTPUT_CSV, index=False)

    # --- Task 4: visualization grid (4 rows x 4 cols) ---
    fig, axes = plt.subplots(
        len(CATEGORIES), SAMPLES_PER_CATEGORY,
        figsize=(12, 12),
    )
    fig.suptitle(
        "XAI Sample Selection — FP32 Canonical Predictions (seed=42, 4 per category)",
        fontsize=14,
    )

    for r, cat in enumerate(CATEGORIES):
        cat_df = selected_df[selected_df["category"] == cat].reset_index(drop=True)
        for c in range(SAMPLES_PER_CATEGORY):
            ax = axes[r, c]
            row = cat_df.iloc[c]
            image = dataset.get_image(int(row["dataset_index"]))

            ax.imshow(image.convert("RGB"))
            ax.axis("off")

            actual = CLASS_NAMES[row["true_label"]]
            predicted = CLASS_NAMES[row["predicted_label"]]
            title = (
                f"{cat} | idx={row['dataset_index']} | "
                f"pt={row['subject_id']} | "
                f"actual={actual} | pred={predicted} | "
                f"P(ALL)={row['probability_all']:.3f}"
            )
            ax.set_title(title, fontsize=8)

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Selection report ---
    patient_diversity = {
        cat: int(
            selected_df[selected_df["category"] == cat]["subject_id"].nunique()
        )
        for cat in CATEGORIES
    }
    report = {
        "seed": SEED,
        "samples_per_category": SAMPLES_PER_CATEGORY,
        "total_samples": int(len(selected_df)),
        "categories": CATEGORIES,
        "category_counts": {cat: int((selected_df["category"] == cat).sum()) for cat in CATEGORIES},
        "source": str(FP32_PREDICTIONS),
        "threshold": None,
        "distinct_patients_per_category": patient_diversity,
        "all_distinct_patients_per_category": all(
            selected_df[selected_df["category"] == cat]["subject_id"].is_unique
            for cat in CATEGORIES
        ),
        "all_dataset_indices_unique": bool(selected_df["dataset_index"].is_unique),
        "all_retrievable": bool(all(retrieval_ok)),
        "predictions_match_canonical_fp32": True,
        "image_hash_verification": "unresolved (methodology not recorded in repo)",
        "selection_methodology": (
            "Within each confusion category (TP/TN/FP/FN), subject IDs were "
            "shuffled with rng seed 42 and up to 4 distinct patients were "
            "selected; one representative sample per patient (closest to the "
            "category median probability) was kept. Distinct patients were "
            "prioritized over visual appeal. Fallback fills remaining slots "
            "from unused category samples if distinct patients are insufficient."
        ),
    }
    with open(OUTPUT_REPORT, "w") as f:
        json.dump(report, f, indent=4)

    print("=" * 60)
    print("XAI-Guard | XAI Sample Selection")
    print("=" * 60)
    print(f"Source: {FP32_PREDICTIONS}")
    print(f"Category counts (verified): {counts}")
    print(f"Selected: {len(selected_df)} images (4 per category)")
    print(f"Distinct patients per category: {patient_diversity}")
    print(f"All subject_ids unique per category: {report['all_distinct_patients_per_category']}")
    print(f"All dataset_indices unique: {bool(selected_df['dataset_index'].is_unique)}")
    print(f"All images retrievable: {bool(all(retrieval_ok))}")
    print(f"Predictions match canonical FP32: True")
    print()
    print("Selected samples:")
    print(selected_df.to_string(index=False))
    print()
    print(f"Saved CSV:    {OUTPUT_CSV}")
    print(f"Saved PNG:    {OUTPUT_PNG}")
    print(f"Saved report: {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()
