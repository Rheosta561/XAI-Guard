from xai_guard.dataset import CNMCDataset
from xai_guard.config import HF_CACHE_DIR
from xai_guard.preprocessing import image_to_tensor

print("=" * 60)
print("XAI-Guard | Dataset Verification")
print("=" * 60)

dataset = CNMCDataset()

print("\nCache Directory:", HF_CACHE_DIR)

assert len(dataset) == 10661

expected_counts = {
    "train": 5535,
    "validation": 1469,
    "test": 3099
}

for split, expected in expected_counts.items():

    manifest = dataset.get_manifest(split)

    assert len(manifest) == expected

    print(f"\nSplit: {split}")
    print("Images:", len(manifest))
    print("Subjects:", manifest["subject_id"].nunique())
    print(manifest["class_label"].value_counts())

    assert manifest["dataset_index"].between(
        0, len(dataset) - 1
    ).all()

# Verify actual image retrieval
sample = dataset.get_sample("test", 0)

image = sample["image"]
metadata = sample["metadata"]

print("\nSample Metadata:")
print(metadata)

print("\nImage Size:", image.size)
print("Image Mode:", image.mode)

tensor = image_to_tensor(image)

print("Tensor Shape:", tensor.shape)

assert tensor.shape == (1, 3, 224, 224)

print("\nImage Retrieval: SUCCESS")
print("Preprocessing: SUCCESS")

print("=" * 60)
print("Dataset verification completed successfully!")