import numpy as np
import matplotlib.pyplot as plt
import os

def plot_sample(filepath):
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    # Load data
    data = np.load(filepath)
    print(f"Loaded {filepath}")
    print(f"Shape: {data.shape}")

    if data.size == 0:
        print("Warning: Sample is empty!")
        return

    # Basic visualization: Magnitude of the first packet
    plt.figure(figsize=(12, 6))
    
    # Subplot 1: Raw values of the first packet
    plt.subplot(2, 1, 1)
    plt.plot(data[0])
    plt.title("Raw CSI values (First Packet)")
    plt.ylabel("Amplitude")

    # Subplot 2: Heatmap of all packets in the sample
    plt.subplot(2, 1, 2)
    # We use absolute values for the heatmap
    plt.imshow(np.abs(data).T, aspect='auto', cmap='jet')
    plt.colorbar(label="Magnitude")
    plt.title("CSI Heatmap (All Packets)")
    plt.xlabel("Packet Number")
    plt.ylabel("Subcarrier Index")

    plt.tight_layout()
    plt.show()

# List available data
print("Available categories:")
if os.path.exists("data"):
    categories = os.listdir("data")
    for idx, cat in enumerate(categories):
        print(f"{idx}: {cat}")
    
    cat_idx = int(input("\nEnter category index: "))
    category = categories[cat_idx]
    
    samples = [f for f in os.listdir(f"data/{category}") if f.endswith(".npy")]
    for idx, s in enumerate(samples):
        print(f"{idx}: {s}")
    
    s_idx = int(input("\nEnter sample index: "))
    plot_sample(f"data/{category}/{samples[s_idx]}")
else:
    print("No 'data' folder found. Record some data first!")
