"""
Diagnostic script: checks CSI samples and compares categories.
Run: python diagnose_data.py
"""
import numpy as np
import os
import matplotlib.pyplot as plt

def diagnose(category):
    folder = f'data/{category}'
    if not os.path.exists(folder):
        print(f"  Folder not found: {folder}")
        return None, []

    files = sorted([f for f in os.listdir(folder) if f.endswith('.npy')])
    if not files:
        print(f"  No samples found in data/{category}/")
        return None, []

    print(f"\n=== '{category.upper()}' — {len(files)} samples ===")
    samples = [np.load(f'{folder}/{f}') for f in files]

    # TEST 1: Byte-for-byte identity
    print("\n[TEST 1] Byte-for-byte identity check:")
    identical_pairs = 0
    for i in range(len(samples)):
        for j in range(i+1, len(samples)):
            if np.array_equal(samples[i], samples[j]):
                print(f"  ⚠️  sample_{i+1} and sample_{j+1} are IDENTICAL")
                identical_pairs += 1
    if identical_pairs == 0:
        print("  ✅ No two samples are byte-for-byte identical.")

    # TEST 2: Variance stats
    print("\n[TEST 2] Variance check:")
    within_vars = [np.var(s) for s in samples]
    means       = [np.mean(s) for s in samples]
    print(f"  Within-sample variance  (avg): {np.mean(within_vars):>12.1f}")
    print(f"  Between-sample variance       : {np.var(means):>12.4f}")
    print(f"  Per-sample means: {np.round(means, 1)}")

    if np.var(means) < 0.01:
        print("  ⚠️  Samples have nearly identical means — data may not be varying!")
    else:
        print("  ✅ Samples have different means — data IS varying between samples.")

    # TEST 3: Per-sample first-packet plot (up to 6)
    n = min(len(samples), 6)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.5 * n), sharex=True)
    if n == 1: axes = [axes]
    for i, ax in enumerate(axes):
        ax.plot(samples[i][0], linewidth=0.8, color='steelblue' if category == 'quiet' else 'crimson')
        ax.set_title(f'{files[i]} — first packet  (var={np.var(samples[i][0]):.0f})')
        ax.set_ylabel('int16')
    plt.suptitle(f"CSI First-Packet — '{category.upper()}'", fontsize=13)
    plt.tight_layout()
    plt.savefig(f'diagnose_{category}.png', dpi=100)
    plt.show()
    print(f"\n  Plot saved: diagnose_{category}.png")

    return samples, files


def compare_categories(cat_a, cat_b):
    """Compare average CSI magnitude between two categories."""
    def load(cat):
        folder = f'data/{cat}'
        files = sorted([f for f in os.listdir(folder) if f.endswith('.npy')])
        return [np.load(f'{folder}/{f}') for f in files] if files else []

    a_samples = load(cat_a)
    b_samples = load(cat_b)

    if not a_samples or not b_samples:
        print(f"\n⚠️  Need samples for BOTH '{cat_a}' and '{cat_b}' to compare.")
        return

    print(f"\n=== COMPARISON: '{cat_a.upper()}' vs '{cat_b.upper()}' ===")

    a_mean_var = np.mean([np.var(s) for s in a_samples])
    b_mean_var = np.mean([np.var(s) for s in b_samples])
    print(f"  Avg within-sample variance  '{cat_a}': {a_mean_var:>12.1f}")
    print(f"  Avg within-sample variance  '{cat_b}': {b_mean_var:>12.1f}")

    if b_mean_var > a_mean_var * 1.2:
        print(f"  ✅ '{cat_b}' has significantly MORE variation than '{cat_a}' — categories ARE distinguishable!")
    elif b_mean_var < a_mean_var * 0.8:
        print(f"  ✅ '{cat_b}' has significantly LESS variation than '{cat_a}' — categories ARE distinguishable!")
    else:
        print(f"  ⚠️  Variation is similar — categories may be hard to distinguish. Check antenna placement.")

    # Heatmap side-by-side: first sample of each
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, samples, cat, cmap in zip(axes,
                                       [a_samples, b_samples],
                                       [cat_a, cat_b],
                                       ['Blues', 'Reds']):
        im = ax.imshow(np.abs(samples[0]).T, aspect='auto', cmap=cmap, vmin=0)
        ax.set_title(f"'{cat.upper()}' — sample_1  (var={np.var(samples[0]):.0f})")
        ax.set_xlabel('Packet #')
        ax.set_ylabel('Subcarrier Index')
        plt.colorbar(im, ax=ax, label='|CSI|')
    plt.suptitle(f"CSI Heatmap: '{cat_a.upper()}' vs '{cat_b.upper()}'", fontsize=13)
    plt.tight_layout()
    plt.savefig(f'compare_{cat_a}_vs_{cat_b}.png', dpi=100)
    plt.show()
    print(f"  Comparison plot saved: compare_{cat_a}_vs_{cat_b}.png")


# ── Main ──────────────────────────────────────────────────────────────────────
print("What do you want to do?")
print("  1. Diagnose a single category")
print("  2. Compare quiet vs human")
print("  3. Compare quiet vs seismic")
choice = input("\nEnter choice (1/2/3): ").strip()

if choice == '1':
    cat = input("Category (quiet/human/seismic): ").strip().lower() or 'quiet'
    diagnose(cat)
elif choice == '2':
    diagnose('quiet')
    diagnose('human')
    compare_categories('quiet', 'human')
elif choice == '3':
    diagnose('quiet')
    diagnose('seismic')
    compare_categories('quiet', 'seismic')
else:
    print("Invalid choice.")
