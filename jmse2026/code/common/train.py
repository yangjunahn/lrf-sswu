import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .data import (EVAL_STRIDE, IN_LEN, OUT_LEN, fit_scaler, fixed_split, load_records, run_seed,
                   select_train_conditions, window_index)
from .metrics import MetricAccumulator


class WindowDataset(Dataset):
    def __init__(self, records, index, mean, std, in_len, out_len):
        self.records, self.index, self.mean, self.std = records, index, mean, std
        self.in_len, self.out_len = in_len, out_len

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        c, t = self.index[item]
        past = ((self.records[c, t - self.in_len:t] - self.mean) / self.std).astype(np.float32)
        raw = np.array(self.records[c, t:t + self.out_len], copy=True)
        future = ((raw - self.mean) / self.std).astype(np.float32)
        return torch.from_numpy(past), torch.from_numpy(future), torch.from_numpy(raw)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_parser(default_out, learning_rate=1e-3):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default=default_out)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--train-conditions", type=int, default=700)
    parser.add_argument("--train-stride", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=learning_rate)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-cudnn", action="store_true")
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--history", type=int, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--min-origin", type=int, default=None)
    return parser


def make_loader(dataset, args, shuffle):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.num_workers,
                      pin_memory=True, persistent_workers=args.num_workers > 0, drop_last=False)


def run_epoch(model, loader, device, optimizer=None, grad_clip=None):
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for past, future, _ in loader:
            past, future = past.to(device, non_blocking=True), future.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(past), future)
            if training:
                loss.backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total += loss.item() * past.size(0)
            count += past.size(0)
    return total / count


def test_model(model, loader, device, mean, std, out_len):
    model.eval()
    accumulator = MetricAccumulator(out_len)
    mean64, std64 = mean.astype(np.float64), std.astype(np.float64)
    with torch.no_grad():
        for past, _, raw in loader:
            scaled = model(past.to(device, non_blocking=True)).cpu().numpy().astype(np.float64)
            accumulator.update(scaled * std64 + mean64, raw.numpy())
    return accumulator


def write_results(accumulator, out_dir, extra):
    accumulator.table().to_csv(out_dir / "test_metrics.csv", index=False)
    accumulator.lead_table().to_csv(out_dir / "lead_time_rmse.csv", index=False)
    summary = dict(accumulator.summary(), **extra)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def train_and_test(model_class, config, args):
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(args.data)
    pool, val, test = fixed_split(len(records))
    config = dict(config)
    if args.history:
        config["in_len"] = args.history
    in_len, out_len = config["in_len"], config["out_len"]
    test_index = window_index(test, max(in_len, args.min_origin or 0), out_len, EVAL_STRIDE)

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = model_class(**config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        mean, std = np.asarray(checkpoint["data_mean"]), np.asarray(checkpoint["data_std"])
        loader = make_loader(WindowDataset(records, test_index, mean, std, in_len, out_len), args, False)
        write_results(test_model(model, loader, device, mean, std, out_len), out_dir,
                      dict(checkpoint=str(args.checkpoint)))
        return

    seed = run_seed(args.train_conditions, args.repeat)
    set_seed(seed)
    train_conditions = select_train_conditions(pool, args.train_conditions, args.repeat)
    mean, std = fit_scaler(records, train_conditions)
    train_index = window_index(train_conditions, in_len, out_len, args.train_stride)
    val_index = window_index(val, in_len, out_len, EVAL_STRIDE)
    train_loader = make_loader(WindowDataset(records, train_index, mean, std, in_len, out_len), args, True)
    val_loader = make_loader(WindowDataset(records, val_index, mean, std, in_len, out_len), args, False)
    test_loader = make_loader(WindowDataset(records, test_index, mean, std, in_len, out_len), args, False)
    model = model_class(**config).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=0)
    history, best_val, best_epoch, wait = [], float("inf"), 0, 0
    best_path = out_dir / "best_model.pt"
    started = time.time()
    for epoch in range(1, args.max_epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer, args.grad_clip)
        val_loss = run_epoch(model, val_loader, device)
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss))
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        if val_loss < best_val:
            best_val, best_epoch, wait = val_loss, epoch, 0
            torch.save(dict(model_state_dict=model.state_dict(), model_config=config, data_mean=mean, data_std=std,
                            best_epoch=best_epoch, best_val_loss=best_val, train_conditions=train_conditions,
                            val_conditions=val, test_conditions=test, seed=seed), best_path)
        else:
            wait += 1
        print(f"epoch {epoch:03d} train {train_loss:.6f} val {val_loss:.6f} best {best_epoch}", flush=True)
        if wait >= args.patience:
            break
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model_state_dict"])
    write_results(test_model(model, test_loader, device, mean, std, out_len), out_dir,
                  dict(parameters=parameters, seed=seed, best_epoch=best_epoch, best_val_loss=best_val,
                       epochs=len(history), train_windows=len(train_index), history=in_len,
                       grad_clip=args.grad_clip, min_origin=args.min_origin, seconds=time.time() - started))
