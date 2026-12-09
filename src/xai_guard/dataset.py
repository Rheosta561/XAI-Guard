import pandas as pd

from datasets import load_dataset

from xai_guard.config import (
    DATASET_NAME,
    DATASET_SPLIT,
    HF_CACHE_DIR,
    TRAIN_MANIFEST,
    VAL_MANIFEST,
    TEST_MANIFEST
)

from xai_guard.preprocessing import decode_image


class CNMCDataset:

    def __init__(self):

        HF_CACHE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        print("Loading C-NMC dataset...")

        self.dataset = load_dataset(
            DATASET_NAME,
            split=DATASET_SPLIT,
            cache_dir=str(HF_CACHE_DIR)
        )

        self.manifests = {
            "train": pd.read_csv(TRAIN_MANIFEST),
            "validation": pd.read_csv(VAL_MANIFEST),
            "test": pd.read_csv(TEST_MANIFEST)
        }

        print("Dataset loaded successfully.")
        print("Total raw images:", len(self.dataset))


    def get_image(self, dataset_index):

        record = self.dataset[int(dataset_index)]

        return decode_image(record["image"])


    def get_record(self, dataset_index):

        return self.dataset[int(dataset_index)]


    def get_manifest(self, split):

        if split not in self.manifests:
            raise ValueError(f"Invalid split: {split}")

        return self.manifests[split].copy()


    def get_sample(self, split, index):

        row = self.manifests[split].iloc[index]

        image = self.get_image(
            row["dataset_index"]
        )

        return {
            "image": image,
            "metadata": row.to_dict()
        }


    def __len__(self):

        return len(self.dataset)