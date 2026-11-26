# Result tables

Values behind the tables and figures of the manuscript. NRMSE is the root-mean-square error divided by the standard deviation of the test targets, and the lead-time limit is the last lead before the NRMSE first reaches the stated level (99 means that the level is not reached within the 32 s forecast). Network values are means of five repetitions unless a file lists the repetitions. Column names use `ACF_common` and `DMD_common` for the statistical predictors with the 128-sample history and `ACF_extended` and `DMD_extended` for their long-history settings.

| File | Content |
|---|---|
| `overall.csv` | Mean R² and mean NRMSE over the 32 s forecast (93,328 test windows) |
| `component.csv` | RMSE, R², and NRMSE of each motion component |
| `lead_mean_nrmse.csv` | Mean NRMSE of the six components at each of the 64 leads |
| `lead_nrmse_{surge,sway,heave,roll,pitch,yaw}.csv` | NRMSE of one component at each lead |
| `lead_selected.csv` | Mean NRMSE at selected leads |
| `lead_limits.csv` | Lead-time limits at NRMSE levels of 0.3 and 0.5 |
| `crossover.csv` | Last lead at which a statistical predictor has a lower NRMSE than a network |
| `supp_transformer_search.csv` | Validation search of the patch Transformer |
| `supp_network_runs.csv` | Each repetition of the four networks of the main comparison |
| `network_settings.csv`, `network_settings_runs.csv` | Additional network settings (history of 256 and 512 samples, training-window spacing of 4 samples), summary and each repetition |
| `study_condition_limits.csv` | Each of the 152 test conditions: condition variables, heading sector, mean period `T1_*` and bandwidth parameter `nu_*` of each component, ratio `amplitude_*` of the condition standard deviation to the pooled standard deviation, lead-time limit `tau_*` at an NRMSE of 0.5, and NRMSE at the first lead `nrmse1_*`, with the errors normalized by the standard deviation of the targets of the condition |
| `study_heading_limits.csv`, `study_sector_limits.csv` | Medians of the condition values by wave heading and by heading sector; `taucens_*` and `cyclescens_*` mark medians that exceed the 32 s forecast, and `over32_*` counts the conditions whose limit exceeds 32 s |
| `study_noise.csv` | Errors of every predictor at each noise level (23,408 test windows) |
| `study_noise_lead_mean.csv` | Mean NRMSE at each lead for every predictor and noise level (`level0` to `level5` are noise levels of 0, 1e-5, 1e-4, 1e-3, 1e-2, and 1e-1) |
| `study_gain.csv` | Gain of every predictor for a small perturbation of the input (608 test windows; median over the windows, and mean, minimum, and maximum over the repetitions of a network). `single_precision_change` is the root-mean-square difference between the single- and double-precision forecasts of a network, scaled by the standard deviation of the history; `ratio_between_epsilons_*` is the ratio of the gains obtained with perturbations of 1e-8 and 1e-9 |
