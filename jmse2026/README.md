# Statistical and neural network predictions of six-degree-of-freedom ship motions

Code, condition table, and result tables for the manuscript "Effects of Lead Time, Wave Heading, and Input Noise on Statistical and Neural Network Predictions of Six-Degree-of-Freedom Ship Motions", prepared for submission to the *Journal of Marine Science and Engineering*.

The study compares two statistical predictors, an autocorrelation-function (ACF) predictor and a stabilized Hankel dynamic mode decomposition (Hankel-DMD), with four neural networks (TimeCNN, Causal ModernTCN, Bi-LSTM, and patch Transformer). Every predictor receives the latest 128 samples (64 s at 2 Hz) of surge, sway, heave, roll, pitch, and yaw and predicts the next 64 samples (32 s). The errors are evaluated by lead time, by motion component, by wave heading, and with white noise added to the input.

## Contents

| Path | Content |
|---|---|
| [`../dataset/`](../dataset/) | Simulated motion records of the KRISO Container Ship: 1015 conditions, one CSV file each |
| [`data/conditions.csv`](data/conditions.csv) | Wave heading, mean wave period, significant wave height, ship speed `V` as in the file name, and partition (training pool, validation, or test) of each condition |
| [`code/`](code/) | The six predictors, the training and evaluation code, and the heading and noise evaluations; see [`code/README.md`](code/README.md) |
| [`results/`](results/) | Result tables behind the tables and figures of the manuscript; see [`results/README.md`](results/README.md) |

## Data

The motion records are in the folder [`dataset`](../dataset/) of this repository. A file is named `{heading}_Tm_{Tm}_HS_{Hs}_V_{V}.csv`, with the wave heading in degrees (180 = head seas), the mean wave period in seconds, the significant wave height in meters, and the ship speed in meters per second (see the note on units below). The first column is the time in seconds, and the next six columns are surge, sway, and heave in meters and roll, pitch, and yaw in degrees. The sampling interval is 0.5 s.

- Only the motion files are used. Files whose names start with `Wave_` and the `.out` files are not read.
- The first 10,000 rows (5000 s) of every file are used. Three files have 125 additional rows with discontinuous time stamps after row 10,000: `015_Tm_12.9_HS_7.1_V_5.6.csv`, `015_Tm_18.1_HS_3.8_V_8.3.csv`, and `120_Tm_14.4_HS_13.1_V_8.5.csv`. The code reads the first 10,000 rows of each file.
- `data/conditions.csv` lists the 1015 conditions in the order used by the code (file names sorted) and their partition. The partition is a permutation with seed 42: 152 test, 152 validation, and 711 training-pool conditions. Repetition `r` of a network draws 700 training conditions from the pool with seed `42 + 700 × 100 + r`.

## Note on units

The manuscript takes the speed `V` of the file names as the forward speed in meters per second and `Tm` as the mean zero-up-crossing wave period. Both follow from the records:

- In the 67 records with a heading of 0°, the frequency below which 99.9% of the heave variance lies is 0.99 to 1.09 times g/(8πV) (interquartile range), the highest encounter frequency of overtaking waves, when `V` is in meters per second. With `V` in knots, the ratio would be 0.51 to 0.56. The wave elevation records (`Wave_*.csv`) give 1.07 to 1.11.
- In the 85 wave elevation records with a heading of 90°, the zero-up-crossing period estimated from the spectrum is 1.05 times `Tm` and the peak period is about 1.35 times `Tm` in the median, and the significant wave height estimated from the spectrum is 1.00 times `HS`.

## Quick start

```bash
cd jmse2026/code
# Statistical predictors on the 152 test conditions (no training)
python -m acf.run --data ../../dataset --history 128 --order 64 --ridge 0.001 --out ../runs/acf
python -m dmd.run --data ../../dataset --history 128 --delay 32 --rank 96 --out ../runs/dmd
# One network (training and test), repetition 1
python -m bilstm.run --data ../../dataset --repeat 1 --grad-clip 5.0 --out ../runs/bilstm_r1
```

Reading the 1015 CSV files takes some tens of seconds. All commands, including the additional network settings and the heading and noise evaluations, are listed in [`code/README.md`](code/README.md).

## Environment

Python 3.12, NumPy, pandas, and PyTorch 2.2. The networks were trained on RTX 3090 graphics processing units.
