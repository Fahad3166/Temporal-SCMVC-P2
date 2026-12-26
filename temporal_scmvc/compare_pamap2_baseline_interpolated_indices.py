
from pathlib import Path
import numpy as np


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

indices_dir = Path(__file__).resolve().parents[1] / "p2_results" / "indices"

baseline_file = indices_dir / "pamap2_seed42_indices.npz"
experimental_file = indices_dir / "pamap2_hr_interp025_seed42_indices.npz"


# ---------------------------------------------------------
# Load metadata
# ---------------------------------------------------------

if not baseline_file.exists():
    raise FileNotFoundError(
        f"Baseline metadata not found: {baseline_file}"
    )

if not experimental_file.exists():
    raise FileNotFoundError(
        f"Experimental metadata not found: {experimental_file}"
    )

baseline = np.load(baseline_file)
experimental = np.load(experimental_file)

print("=" * 70)
print("PAMAP2 BASELINE VS INTERPOLATED METADATA COMPARISON")
print("=" * 70)

print("\nBaseline file:", baseline_file.name)
print("Experimental file:", experimental_file.name)

print("\nBaseline metadata keys:", baseline.files)
print("Experimental metadata keys:", experimental.files)


# ---------------------------------------------------------
# Compare metadata arrays
# ---------------------------------------------------------

keys_to_compare = [
    "window_starts",
    "subject_ids",
    "sampled_indices",
    "labels",
]

results = {}

print("\n" + "=" * 70)
print("INDIVIDUAL ARRAY COMPARISON")
print("=" * 70)

for key in keys_to_compare:

    if key not in baseline.files:
        print(f"\n{key}: MISSING FROM BASELINE")
        results[key] = False
        continue

    if key not in experimental.files:
        print(f"\n{key}: MISSING FROM EXPERIMENTAL")
        results[key] = False
        continue

    baseline_array = baseline[key]
    experimental_array = experimental[key]

    same_shape = (
        baseline_array.shape == experimental_array.shape
    )

    same_values = (
        np.array_equal(baseline_array, experimental_array)
        if same_shape
        else False
    )

    results[key] = same_shape and same_values

    print(f"\n{key}")
    print("Baseline shape:", baseline_array.shape)
    print("Experimental shape:", experimental_array.shape)
    print("Same shape:", same_shape)
    print("Same values:", same_values)


# ---------------------------------------------------------
# Final result
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL COMPARISON RESULT")
print("=" * 70)

for key, passed in results.items():
    print(f"{key}: {'PASS' if passed else 'FAIL'}")

all_passed = all(results.values())

print("\nAll metadata comparisons passed:", all_passed)

if all_passed:
    print(
        "\nSUCCESS: Baseline and experimental loaders selected "
        "identical windows, subjects, sampled indices and labels."
    )
    print(
        "The HR interpolation preprocessing is the intended "
        "difference between the two data-loading paths."
    )
else:
    print(
        "\nWARNING: At least one metadata comparison failed. "
        "Do not start model training until the difference is investigated."
    )

baseline.close()
experimental.close()
