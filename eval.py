#!/usr/bin/env python3
"""
按「伪造算法」划分测试集子任务，分别计算 EER / AUC / AP / ACC。
真实样本（负类）始终为当前数据集测试集中的全部 bonafide；伪造样本（正类）为各算法前缀下的 spoof。

文件名规则（与 EmoFake / EmoTODO 一致）：spoof 为 `{算法ID}_{...}.wav`，算法 ID 为第一个下划线前的字段（如 S4、E5）。
参考 main.py 的命令行风格；模型与数据预处理与 train_pipeline 一致。
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from train_pipeline import _load_config, _resolve_input_path, get_model
from utils import seed_worker, set_seed
from utils.data.data_utils import Dataset_ASVspoof2019_devNeval, genSpoof_list

warnings.filterwarnings("ignore", category=FutureWarning)


def _parse_label_file(
    label_path: Path,
) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """
    返回：
    - utt -> bonafide|spoof
    - 伪造算法 ID -> 该算法下 spoof utt 列表（仅 spoof 参与）
    """
    labels: Dict[str, str] = {}
    algo_to_spoof: Dict[str, List[str]] = {}

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            utt, lab = parts[0], parts[1]
            labels[utt] = lab
            if lab == "spoof":
                algo = utt.split("_", 1)[0]
                algo_to_spoof.setdefault(algo, []).append(utt)
    return labels, algo_to_spoof


def _bonafide_utts(labels: Dict[str, str]) -> List[str]:
    return sorted([u for u, y in labels.items() if y == "bonafide"])


def _build_test_loader(
    database_path: Path,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> DataLoader:
    eval_trial_path = database_path / "test/label.txt"
    eval_wav_dir = database_path / "test"
    if not eval_trial_path.exists():
        raise FileNotFoundError(f"Missing test list: {eval_trial_path}")
    file_eval = genSpoof_list(dir_meta=eval_trial_path, is_train=False, is_eval=True)
    eval_set = Dataset_ASVspoof2019_devNeval(list_IDs=file_eval, base_dir=eval_wav_dir)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        eval_set,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=True,
        num_workers=num_workers,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=gen,
    )


def _infer_spoof_scores(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    with torch.no_grad():
        for batch_x, utt_id in tqdm(loader, desc="Inference", unit="batch", leave=False):
            batch_x = batch_x.to(device)
            logits, _ = model(batch_x)
            scores = logits[:, 1].detach().float().cpu().numpy().ravel()
            for u, s in zip(utt_id, scores):
                out[str(u)] = float(s)
    return out


def _eer_and_threshold(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    """二元分类，正类为 y_true==1。返回 (EER, 在 EER 工作点的阈值)。

    约定：y_score 越大表示越倾向于正类（这里 eval 的分数来自 logits[:,1]，对应 bonafide logit）。
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if np.unique(y_true).size < 2:
        return float("nan"), float("nan")
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    thr = float(thresholds[idx]) if idx < len(thresholds) else float(thresholds[-1])
    return eer, thr


def evaluate_dataset(
    name: str,
    database_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> Dict:
    label_path = database_path / "test/label.txt"
    labels, algo_to_spoof = _parse_label_file(label_path)
    bonafide = _bonafide_utts(labels)

    loader = _build_test_loader(database_path, batch_size, num_workers, seed)
    scores = _infer_spoof_scores(model, loader, device)

    missing = [u for u in bonafide if u not in scores]
    for algo, uts in algo_to_spoof.items():
        missing.extend([u for u in uts if u not in scores])
    if missing:
        raise RuntimeError(f"[{name}] Missing scores for {len(missing)} utterances (showing 5): {missing[:5]}")

    per_algo: Dict[str, Dict[str, float]] = {}
    sb = np.array([scores[u] for u in bonafide], dtype=np.float64)

    for algo in sorted(algo_to_spoof.keys()):
        spoof_list = algo_to_spoof[algo]
        if not spoof_list or not bonafide:
            continue
        ss = np.array([scores[u] for u in spoof_list], dtype=np.float64)
        # 分数越大越像 bonafide，因此 bonafide 作为正类（1），spoof 作为负类（0）
        y_true = np.concatenate([np.ones(len(sb), dtype=np.int64), np.zeros(len(ss), dtype=np.int64)])
        y_score = np.concatenate([sb, ss])
        eer, thr = _eer_and_threshold(y_true, y_score)
        y_pred = (y_score >= thr).astype(np.int64)
        # ACC@50%：因为 y_score 来自 logits[:,1]，logit=0 对应 sigmoid 概率=0.5
        y_pred_50 = (y_score >= 0.0).astype(np.int64)
        per_algo[algo] = {
            "eer": eer,
            "thr_at_eer": thr,
            "auc": float(roc_auc_score(y_true, y_score)),
            "ap": float(average_precision_score(y_true, y_score)),
            "acc": float(accuracy_score(y_true, y_pred)),
            "acc_at_50": float(accuracy_score(y_true, y_pred_50)),
            "n_bonafide": len(bonafide),
            "n_spoof": len(spoof_list),
        }

    return {
        "dataset": name,
        "database_path": str(database_path.resolve()),
        "n_bonafide_total": len(bonafide),
        "n_spoof_algorithms": len(algo_to_spoof),
        "per_spoof_algorithm": per_algo,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Per-spoof-algorithm EER/AUC/AP/ACC on EmoFake / EmoTODO test sets"
    )
    parser.add_argument(
        "--exp_dir",
        type=str,
        default=None,
        help="实验目录（默认从中读取 config.yaml 与 weights/best_dev_model.pth）",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="可选：覆盖配置文件路径（默认 exp_dir/config.yaml；无 exp_dir 时必填）",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["emofake", "emotodo", "both"],
        default="both",
        help="选择评估数据：emofake | emotodo | both",
    )
    parser.add_argument(
        "--emofake_root",
        type=str,
        default=None,
        help="EmoFake 数据根目录（默认 <项目>/datasets/EmoFake）",
    )
    parser.add_argument(
        "--emotodo_root",
        type=str,
        default=None,
        help="EmoTODO 数据根目录（默认 <项目>/datasets/EmoTODO）",
    )
    parser.add_argument(
        "--eval_model_weights",
        type=str,
        default=None,
        help="可选：覆盖权重路径（默认 exp_dir/weights/best_dev_model.pth）",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="JSON 输出目录（默认：若给定 exp_dir 则为 exp_dir/metrics，否则 ./exp_result）",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
        help="JSON 文件名（不含路径）；默认 eval_per_algorithm_<dataset>.json",
    )
    parser.add_argument(
        "--comment",
        type=str,
        default="default",
        help="结果子目录名，输出到 results/<comment>/",
    )
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU 序号")
    parser.add_argument("--batch_size", type=int, default=None, help="覆盖配置中的 batch_size")
    parser.add_argument("--num_workers", type=int, default=16, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=1024, help="随机种子")

    args = parser.parse_args()

    # python eval.py --exp_dir exp_result/main_emofake_warm_0401 --dataset both --comment main --gpu_id 5 --num_workers 16
    # python eval.py --exp_dir exp_result/main_emofake_freeze_0401 --dataset both --comment main --gpu_id 6 --num_workers 16

    # args.exp_dir = 'exp_result/main_emofake_warm_0401'
    # args.dataset = 'both'
    # args.comment = 'main'
    # args.gpu_id = 5
    # args.num_workers = 16

    project_root = Path(__file__).resolve().parent
    if args.exp_dir:
        exp_dir = Path(args.exp_dir).expanduser()
        if not exp_dir.is_absolute():
            exp_dir = (project_root / exp_dir).resolve()
        else:
            exp_dir = exp_dir.resolve()
    else:
        exp_dir = None

    if args.exp_dir:
        default_cfg = exp_dir / "config.yaml"
        if args.config:
            config_path = Path(args.config).expanduser()
            if not config_path.is_absolute():
                config_path = (project_root / config_path).resolve()
            else:
                config_path = config_path.resolve()
        elif default_cfg.exists():
            config_path = default_cfg
        else:
            raise FileNotFoundError(
                f"未找到配置：请在实验目录提供 config.yaml，或通过 --config 指定。期望路径: {default_cfg}"
            )
    else:
        if not args.config:
            parser.error("请指定 --exp_dir，或使用 --config 提供配置文件")
        config_path = Path(args.config).expanduser().resolve()
        if not config_path.is_absolute():
            config_path = (project_root / config_path).resolve()

    config = _load_config(config_path)
    config_dir = config_path.parent

    if args.batch_size is not None:
        config["batch_size"] = int(args.batch_size)

    set_seed(args.seed, config)

    emofake_default = project_root / "datasets" / "EmoFake"
    emotodo_default = project_root / "datasets" / "EmoTODO"
    emofake_path = Path(args.emofake_root).expanduser() if args.emofake_root else emofake_default
    emotodo_path = Path(args.emotodo_root).expanduser() if args.emotodo_root else emotodo_default
    if not emofake_path.is_absolute():
        emofake_path = (project_root / emofake_path).resolve()
    if not emotodo_path.is_absolute():
        emotodo_path = (project_root / emotodo_path).resolve()

    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA；当前未检测到 GPU。")
    gpu_id = int(args.gpu_id)
    n_gpu = torch.cuda.device_count()
    if gpu_id < 0 or gpu_id >= n_gpu:
        raise ValueError(f"无效 gpu_id={gpu_id}，当前可用 GPU 数量: {n_gpu}")
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)

    model_config = config["model_config"]
    model = get_model(model_config, device)

    if args.eval_model_weights:
        weights_path = _resolve_input_path(
            args.eval_model_weights, project_root, config_dir
        )
    elif exp_dir is not None:
        weights_path = exp_dir / "weights" / "best_dev_model.pth"
    elif config.get("model_path"):
        weights_path = _resolve_input_path(
            config["model_path"], project_root, config_dir
        )
    else:
        raise ValueError(
            "未指定权重：请使用 --exp_dir（默认 weights/best_dev_model.pth）、"
            "--eval_model_weights，或配置中的 model_path（旧版）。"
        )
    if not weights_path.exists():
        raise FileNotFoundError(f"权重不存在: {weights_path}")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    print(f"Loaded weights: {weights_path}")

    to_run: List[Tuple[str, Path]] = []
    if args.dataset in ("emofake", "both"):
        to_run.append(("EmoFake", emofake_path))
    if args.dataset in ("emotodo", "both"):
        to_run.append(("EmoTODO", emotodo_path))

    results_all: Dict[str, dict] = {}
    for name, root in to_run:
        print(f"\n========== {name} @ {root} ==========")
        rep = evaluate_dataset(
            name=name,
            database_path=root,
            model=model,
            device=device,
            batch_size=int(config["batch_size"]),
            num_workers=int(args.num_workers),
            seed=args.seed,
        )
        results_all[name] = rep

        for algo, m in rep["per_spoof_algorithm"].items():
            print(
                f"  [{algo}] EER={m['eer']:.4f}  AUC={m['auc']:.4f}  AP={m['ap']:.4f}  "
                f"ACC@EERthr={m['acc']:.4f}  ACC@50={m['acc_at_50']:.4f}  "
                f"(bonafide={m['n_bonafide']}, spoof={m['n_spoof']})"
            )

    comment = args.comment.strip() if args.comment and args.comment.strip() else "default"
    out_dir = (project_root / "results" / comment).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.output_name:
        out_name = args.output_name
    elif exp_dir is not None:
        out_name = f"{exp_dir.name}.json"
    else:
        out_name = f"eval_per_algorithm_{args.dataset}.json"
    out_path = out_dir / out_name
    payload = {
        "exp_dir": str(exp_dir) if exp_dir else None,
        "config": str(config_path),
        "weights": str(weights_path),
        "dataset_flag": args.dataset,
        "results": results_all,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved JSON report: {out_path}")


if __name__ == "__main__":
    main()
