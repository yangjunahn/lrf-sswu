import argparse
import importlib
import time
from pathlib import Path

import numpy as np
import torch

from common.data import IN_LEN, OUT_LEN, load_records

from .base import LEVELS, noise_record, pooled_r2, target_moments, test_windows

MODELS = {"TimeCNN": ("timecnn.model", "TimeCNNRegressor"), "CausalModernTCN": ("moderntcn.model", "CausalModernTCN"),
          "BiLSTM": ("bilstm.model", "BiLSTMRegressor"), "Transformer": ("transformer.model", "PatchTransformerRegressor")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--levels", default=",".join(str(v) for v in LEVELS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--no-cudnn", action="store_true")
    args = parser.parse_args()
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    levels = [float(v) for v in args.levels.split(",")]
    module, name = MODELS[args.model]
    module = importlib.import_module(module)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = getattr(module, name)(**module.CONFIG).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    mean = np.asarray(checkpoint["data_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["data_std"], dtype=np.float32)
    records = np.asarray(load_records(args.data))
    test, index, position, subset = test_windows(len(records))
    num = len(test)
    noise = {int(c): noise_record(c) for c in test}
    offsets = np.arange(-IN_LEN, 0)
    sse_all = np.zeros((len(levels), num, OUT_LEN, 6))
    sse_sub = np.zeros((len(levels), num, OUT_LEN, 6))
    started = time.time()
    for i, level in enumerate(levels):
        for a in range(0, len(index), args.batch_size):
            rows = index[a:a + args.batch_size]
            past = records[rows[:, 0, None], rows[:, 1, None] + offsets]
            if level > 0:
                clean = past.astype(np.float64)
                scale = clean.std(axis=1, keepdims=True)
                past = (clean + level * scale * np.stack([noise[int(c)][t - IN_LEN:t] for c, t in rows])).astype(np.float32)
            future = records[rows[:, 0, None], rows[:, 1, None] + np.arange(OUT_LEN)].astype(np.float64)
            with torch.no_grad():
                scaled = model(torch.from_numpy(((past - mean) / std).astype(np.float32)).to(device)).cpu().numpy().astype(np.float64)
            error = np.square(scaled * std.astype(np.float64) + mean.astype(np.float64) - future)
            np.add.at(sse_all[i], position[a:a + args.batch_size], error)
            keep = subset[a:a + args.batch_size]
            np.add.at(sse_sub[i], position[a:a + args.batch_size][keep], error[keep])
        print(f"{args.model} level {level}: {time.time() - started:.0f} s", flush=True)
    total_all, square_all, count_all = target_moments(records, index, position, num)
    total_sub, square_sub, count_sub = target_moments(records, index[subset], position[subset], num)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, model=args.model, checkpoint=str(args.checkpoint), levels=np.asarray(levels), test_conditions=test,
                        sse_all=sse_all, sse_sub=sse_sub, count_all=count_all, count_sub=count_sub, total_all=total_all,
                        square_all=square_all, total_sub=total_sub, square_sub=square_sub)
    print(f"{args.model} mean R2 all windows by level {[round(pooled_r2(s, total_all, square_all, count_all), 4) for s in sse_all]}", flush=True)


if __name__ == "__main__":
    main()
