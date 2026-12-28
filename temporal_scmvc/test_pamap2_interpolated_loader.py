
import numpy as np

from dataloader_pamap_temporal import (
    load_pamap2_temporal,
    load_pamap2_temporal_interpolated,
)

COMMON_ARGS = {
    "max_samples": 1000,
    "window_size": 50,
    "stride": 25,
    "selected_view_indices": None,
    "seed": 42,
    "sample_strategy": "stratified",
}

print("\n" + "=" * 65)
print("TEST 1: ORIGINAL BASELINE LOADER")
print("=" * 65)

baseline = load_pamap2_temporal(**COMMON_ARGS)

baseline_dataset, baseline_dims, baseline_views, baseline_size, baseline_classes = baseline

print("\nBaseline summary:")
print("Dimensions:", baseline_dims)
print("Views:", baseline_views)
print("Data size:", baseline_size)
print("Classes:", baseline_classes)

print("\n" + "=" * 65)
print("TEST 2: EXPERIMENTAL INTERPOLATED LOADER")
print("=" * 65)

experimental = load_pamap2_temporal_interpolated(**COMMON_ARGS)

exp_dataset, exp_dims, exp_views, exp_size, exp_classes = experimental

print("\nExperimental summary:")
print("Dimensions:", exp_dims)
print("Views:", exp_views)
print("Data size:", exp_size)
print("Classes:", exp_classes)

print("\n" + "=" * 65)
print("TEST 3: STRUCTURAL COMPARISON")
print("=" * 65)

print("Same dimensions:", baseline_dims == exp_dims)
print("Same number of views:", baseline_views == exp_views)
print("Same data size:", baseline_size == exp_size)
print("Same number of classes:", baseline_classes == exp_classes)

print("\nBaseline tensor shapes:")
for i, view in enumerate(baseline_dataset.views):
    print(f"View {i + 1}:", view.shape)

print("\nExperimental tensor shapes:")
for i, view in enumerate(exp_dataset.views):
    print(f"View {i + 1}:", view.shape)

print("\n" + "=" * 65)
print("TEST 4: FINITE VALUES")
print("=" * 65)

for i, view in enumerate(exp_dataset.views):
    print(
        f"Experimental view {i + 1} all finite:",
        np.isfinite(view).all()
    )

print("\n" + "=" * 65)
print("TEST COMPLETED")
print("=" * 65)
