# Code for the six predictors

Code for the manuscript "Effects of Lead Time, Wave Heading, and Input Noise on Statistical and Neural Network Predictions of Six-Degree-of-Freedom Ship Motions". Each predictor has one folder. All predictors share the data partition, the windowing, and the error measures in `common`. The folder `study` holds the evaluations by test condition and with noise in the input.

| Folder | Predictor | Class | Main files |
|---|---|---|---|
| `common` | – | – | `data.py` (records, fixed partition, windows, scaling), `metrics.py` (error accumulation by lead and component), `local.py` (evaluation of the statistical predictors), `train.py` (training and testing of the networks) |
| `acf` | ACF predictor | Statistical | `predictor.py`, `run.py` |
| `dmd` | Stabilized Hankel-DMD | Statistical | `predictor.py`, `run.py` |
| `timecnn` | TimeCNN | Neural network | `model.py`, `run.py` |
| `moderntcn` | Causal ModernTCN | Neural network | `model.py`, `run.py` |
| `bilstm` | Bi-LSTM | Neural network | `model.py`, `run.py` |
| `transformer` | Patch Transformer | Neural network | `model.py`, `run.py` |
| `study` | – | – | `base.py` (test windows, noise), `statistical.py` and `networks.py` (errors by test condition and noise level), `gain.py` (response to a small perturbation) |

## Environment

Python 3.12, NumPy, pandas, and PyTorch 2.2. The networks were trained on RTX 3090 GPUs.

## Data

`--data` takes either a folder of motion CSV files or a `.npy` array of shape `(conditions, 10000, 6)`. CSV files are named `{heading}_Tm_{Tm}_HS_{Hs}_V_{V}.csv`; the first column is time, and the next six columns are surge, sway, heave (m), roll, pitch, and yaw (deg). Files whose names start with `Wave_` are not read. The first 10,000 rows of each file are used.

Reading the CSV files takes some tens of seconds. For repeated runs, and for the statistical predictors, which read the records in every worker process, save the records once as an array and pass the array to `--data`:

```bash
python -c "import numpy as np; from common.data import load_records; np.save('records.npy', load_records('<folder of CSV files>'))"
```

The conditions are partitioned by a permutation with seed 42 into 152 test, 152 validation, and 711 training-pool conditions. Repetition `r` draws 700 training conditions with seed `42 + 700 × 100 + r`. Windows have 128 input samples and 64 output samples and are taken every 16 samples.

## Commands

Run from this folder.

```bash
# Statistical predictors (no training; parameters are estimated from the history of each test window)
python -m acf.run --data <data> --history 128  --order 64  --ridge 0.001      # ACF, same history
python -m dmd.run --data <data> --history 128  --delay 32  --rank 96          # Hankel-DMD, same history
python -m acf.run --data <data> --history 2048 --order 128 --ridge 0.001      # ACF, long history
python -m dmd.run --data <data> --history 1024 --delay 8   --rank 48          # Hankel-DMD, long history

# Networks of the main comparison (repetitions 1 to 5)
python -m timecnn.run     --data <data> --repeat 1 --no-cudnn
python -m moderntcn.run   --data <data> --repeat 1 --no-cudnn
python -m bilstm.run      --data <data> --repeat 1 --grad-clip 5.0
python -m transformer.run --data <data> --repeat 1

# Additional network settings (Section 2.4.5); --min-origin 512 restricts the test to the 89,680 common windows
python -m bilstm.run    --data <data> --repeat 1 --grad-clip 5.0 --min-origin 512 --history 256
python -m bilstm.run    --data <data> --repeat 1 --grad-clip 5.0 --min-origin 512 --history 512
python -m bilstm.run    --data <data> --repeat 1 --grad-clip 5.0 --min-origin 512 --train-stride 4
python -m moderntcn.run --data <data> --repeat 1 --no-cudnn --min-origin 512 --history 256
python -m moderntcn.run --data <data> --repeat 1 --no-cudnn --min-origin 512 --history 512
# 128-sample networks on the common windows: test the saved weights again
python -m bilstm.run    --data <data> --min-origin 512 --checkpoint <out>/best_model.pt
python -m moderntcn.run --data <data> --min-origin 512 --no-cudnn --checkpoint <out>/best_model.pt
```

- The statistical predictors take `--workers` (CPU processes), `--split val` (validation conditions), and `--subsample N` (every N-th window). `dmd.run --no-stabilize` turns off the eigenvalue stabilization.
- A network run trains, keeps the weights with the lowest validation loss, and tests them. `--checkpoint <file>` skips training and tests saved weights. `--train-conditions`, `--train-stride`, `--learning-rate`, `--max-epochs`, and `--patience` change the training settings.
- `--history N` sets the input length of a network, `--grad-clip X` clips the gradient norm, and `--min-origin K` restricts the test windows to those whose forecast begins at sample K or later.
- `--no-cudnn` disables cuDNN. `--allow-tf32` allows TensorFloat-32 arithmetic on the GPU; the default is full single precision. The Bi-LSTM of the manuscript was trained in full single precision with `--grad-clip 5.0`. The earlier training mentioned in Section 2.4.3 corresponds to `--allow-tf32` without `--grad-clip`.

## Heading and noise evaluations

The modules in `study` evaluate saved predictors on the test windows and store the squared errors for each test condition, lead, and component, so that the errors can be grouped by wave heading. They also repeat the evaluation with Gaussian white noise added to the history. The noise has a standard deviation of `level` times the standard deviation of each component over the latest 128 samples of the window; the levels are 0, 1e-5, 1e-4, 1e-3, 1e-2, and 1e-1, and the noise sequence of a record depends only on the record. The networks are applied with their saved weights and are not retrained.

```bash
# Statistical predictors: level 0 on all 93,328 test windows, all levels on every fourth window (23,408 windows)
python -m study.statistical --data <data> --variant ACF_common --workers 8 --out <out>/ACF_common.npz
python -m study.statistical --data <data> --variant DMD_common --workers 8 --out <out>/DMD_common.npz
python -m study.statistical --data <data> --variant ACF_long   --workers 8 --out <out>/ACF_long.npz
python -m study.statistical --data <data> --variant DMD_long   --workers 8 --out <out>/DMD_long.npz

# Networks: all levels on all test windows, from saved weights
python -m study.networks --data <data> --model BiLSTM          --checkpoint <run>/best_model.pt --out <out>/BiLSTM_r1.npz
python -m study.networks --data <data> --model Transformer     --checkpoint <run>/best_model.pt --out <out>/Transformer_r1.npz
python -m study.networks --data <data> --model TimeCNN         --checkpoint <run>/best_model.pt --out <out>/TimeCNN_r1.npz --no-cudnn
python -m study.networks --data <data> --model CausalModernTCN --checkpoint <run>/best_model.pt --out <out>/CausalModernTCN_r1.npz --no-cudnn

# Gain: change in the forecast for a perturbation of 1e-9 and 1e-8 of the history (608 test windows, CPU, double precision);
# for a network, also the difference between its single- and double-precision forecasts
python -m study.gain --data <data> --out <out>/gain_statistical.csv --variants ACF_common,DMD_common,ACF_long,DMD_long
python -m study.gain --data <data> --out <out>/gain_networks.csv --network BiLSTM_r1=BiLSTM:<run>/best_model.pt
```

An `.npz` file holds `sse_all` (squared errors on all test windows; for the statistical predictors at level 0 only), `sse_sub` (every fourth window, all levels), the numbers of windows `count_*`, and the sums `total_*` and sums of squares `square_*` of the targets, each by test condition. The arrays have the dimensions noise level, test condition, lead, and component.

## Output

Each run writes to the folder given by `--out`.

| File | Content |
|---|---|
| `test_metrics.csv` | MAE, RMSE, R², NRMSE, and target standard deviation of each component |
| `lead_time_rmse.csv` | RMSE of each component and mean NRMSE at each lead |
| `summary.json` | number of windows, mean R², mean NRMSE, and settings |
| `history.csv`, `best_model.pt` | training and validation loss by epoch, and the saved weights (networks) |

## Reference values

On the 93,328 test windows with the 128-sample history, the mean R² is 0.3630 for the ACF predictor and 0.5065 for the stabilized Hankel-DMD. The means of five repetitions are 0.7408 for TimeCNN, 0.7700 for the Causal ModernTCN, 0.8026 for the Bi-LSTM, and 0.7300 for the patch Transformer.

Checks made with this folder on 26 November 2026, using saved weights and `--checkpoint`:

| Run | Windows | Mean R² |
|---|---|---|
| `acf.run`, same history | 93,328 | 0.3630 |
| `bilstm.run`, main comparison, repetition 1 | 93,328 | 0.8039 |
| `bilstm.run --history 256 --min-origin 512`, repetition 1 | 89,680 | 0.8288 |
| `moderntcn.run --min-origin 512`, main comparison, repetition 1 | 89,680 | 0.7730 |
| `moderntcn.run --history 512 --min-origin 512`, repetition 1 | 89,680 | 0.7684 |
