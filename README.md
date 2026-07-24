# Avalanche Danger Classification — CPU vs. GPU
Final project for High Performance Computing. The goal was less about building the best avalanche model and more about seeing how much faster a GPU trains a neural net compared to a CPU, and how batch size affects that gap. 
I train a small feed-forward net to predict avalanche danger level (1–5) and benchmark it across devices and batch sizes on an HPC cluster running SLURM.

## What it does
- Loads Swiss avalanche forecast data and cleans it (drops IDs/dates, fills missing values, etc.).
- Uses a random forest to pick the 20 most useful features, then trains a PyTorch net on just those.
- Trains for 100 epochs and reports training time, throughput (samples/sec), and a per-class classification report.
- Runs the same thing on CPU and GPU so the timings can be compared.

## Files
- `avalanche_classification_comparison.py` — the main script. Loads data, trains, benchmarks, evaluates.
- `avalanche_classification.ipynb` — exploratory notebook where I worked things out first.
- `cpu_sbatch.txt` / `gpu_sbatch.txt` — SLURM batch scripts for submitting jobs to the cluster.
- `Switzerland Datasets/` — training data (`data_rf2_tidy.csv` is the one actually used).
- `PNW Datasets/` — Pacific Northwest forecast data (kept for reference, not used in the final run).
- `Results/` — raw `.out` logs from each cluster run, named `<device>-<batch>-<jobid>.out`.
 
## Results 
Same model, 100 epochs, varying batch size:
 
| Device | Batch | Train time | Throughput      | Accuracy |
|--------|-------|-----------|------------------|----------|
| CPU    | 128   | 42.4s     | 55,337 samp/s    | 0.72     |
| CPU    | 256   | 30.6s     | 76,487 samp/s    | 0.70     |
| CPU    | 512   | 32.9s     | 71,304 samp/s    | 0.71     |
| GPU    | 128   | 28.6s     | 81,941 samp/s    | 0.72     |
| GPU    | 256   | 14.3s     | 163,516 samp/s   | 0.70     |
| GPU    | 512   | 14.1s     | 166,009 samp/s   | 0.70     |
 
Takeaways: the GPU wins, but only once the batch size is big enough to keep it busy. At batch 128 it barely beats the CPU, and by batch 256+ it's roughly 2x faster. 
Accuracy stays ~0.70–0.72 across the board, so the speedup is basically free. This is a small model on tabular data, so the GPU never gets to fully stretch its legs; a bigger net would widen the gap a lot more.

## Notes
Danger levels are mapped 1–5 → 0–4 internally, then reported back. The class imbalance is real (thousands of low-danger days, only a couple dozen extreme ones), which is why I use `sqrt`-scaled class weights instead of plain inverse frequency — it stopped the model from ignoring the rare classes entirely.
