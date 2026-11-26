import numpy as np
import pandas as pd

from .data import DOF_NAMES, DOF_UNITS, SAMPLING_INTERVAL


class MetricAccumulator:
    def __init__(self, out_len, num_dof=6):
        self.out_len = out_len
        self.sae = np.zeros(num_dof)
        self.sy = np.zeros(num_dof)
        self.syy = np.zeros(num_dof)
        self.sse_lead = np.zeros((out_len, num_dof))
        self.windows = 0

    def update(self, prediction, target):
        prediction = np.asarray(prediction, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        error = prediction - target
        self.sae += np.abs(error).sum(axis=(0, 1))
        self.sse_lead += np.square(error).sum(axis=0)
        self.sy += target.sum(axis=(0, 1))
        self.syy += np.square(target).sum(axis=(0, 1))
        self.windows += len(target)

    def merge(self, other):
        self.sae += other.sae
        self.sy += other.sy
        self.syy += other.syy
        self.sse_lead += other.sse_lead
        self.windows += other.windows

    def target_sd(self):
        count = self.windows * self.out_len
        return np.sqrt(self.syy / count - (self.sy / count) ** 2)

    def table(self):
        count = self.windows * self.out_len
        sse = self.sse_lead.sum(axis=0)
        sigma = self.target_sd()
        rmse = np.sqrt(sse / count)
        r2 = 1 - sse / (self.syy - self.sy ** 2 / count)
        return pd.DataFrame(dict(DOF=DOF_NAMES, unit=DOF_UNITS, MAE=self.sae / count, RMSE=rmse, R2=r2,
                                 NRMSE=rmse / sigma, target_sd=sigma))

    def lead_table(self):
        rmse = np.sqrt(self.sse_lead / self.windows)
        frame = pd.DataFrame(rmse, columns=DOF_NAMES)
        frame.insert(0, "lead_s", np.arange(1, self.out_len + 1) * SAMPLING_INTERVAL)
        frame.insert(0, "lead_step", np.arange(1, self.out_len + 1))
        frame["mean_nrmse"] = (rmse / self.target_sd()).mean(axis=1)
        return frame

    def summary(self):
        table = self.table()
        return dict(windows=int(self.windows), mean_r2=float(table.R2.mean()), mean_nrmse=float(table.NRMSE.mean()))
