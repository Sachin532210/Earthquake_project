import numpy as np, os

print('=== Full Data Status ===')
results = {}
for c in ['quiet', 'human', 'seismic']:
    folder = f'data/{c}'
    files = [f for f in os.listdir(folder) if f.endswith('.npy')] if os.path.exists(folder) else []
    if files:
        tv = sum([np.mean(np.var(np.load(f'{folder}/{f}'), axis=0)) for f in files]) / len(files)
        print(f'{c:8}: {len(files):2}/20 samples | temporal_var = {tv:.0f}')
        results[c] = (len(files), tv)
    else:
        print(f'{c:8}:  0/20 samples | NO DATA')

if 'quiet' in results and 'human' in results:
    print(f"\nRatio human/quiet   = {results['human'][1]/results['quiet'][1]:.2f}x")
if 'quiet' in results and 'seismic' in results:
    print(f"Ratio seismic/quiet = {results['seismic'][1]/results['quiet'][1]:.2f}x")

ready = all(c in results and results[c][0] >= 20 for c in ['quiet', 'human', 'seismic'])
print(f"\n{'READY TO TRAIN!' if ready else 'Not ready yet - collect more samples.'}")
