"""
训练/评估公共流水线（中文说明版）。

本模块将以下两个入口脚本中的重复逻辑统一到一个位置：
- main_en.py（普通训练/测试）
- main_en_freeze_feature_extraction.py（冻结 SSL 特征提取层）

核心目标：
1) 保持原有训练与评估行为一致；
2) 提升可维护性，减少双入口重复代码；
3) 为关键流程补充清晰注释，便于二次开发与排错。
"""

import argparse
from copy import deepcopy
from datetime import datetime
import json
import os
import re
import sys
from importlib import import_module
from pathlib import Path
from shutil import copy
from typing import Dict, List, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchcontrib.optim import SWA
from tqdm import tqdm

from utils import create_optimizer, seed_worker, set_seed
from utils.data.data_utils import (
    Dataset_ASVspoof2019_devNeval,
    Dataset_ASVspoof2019_train,
    genSpoof_list,
)
from utils.evaluation.evaluation_emo_evc import calculate_tDCF_EER

try:
    import yaml
except ImportError:  # pragma: no cover - optional dependency at import time
    yaml = None


def _as_bool(value, default: bool = False) -> bool:
    """兼容 bool/字符串布尔值配置。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _strip_json_comments(text: str) -> str:
    """移除 JSONC 注释（// 与 /* */），便于配置写说明。"""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"^\s*//.*$", "", text, flags=re.MULTILINE)
    return text


def _load_config(config_path: Path) -> dict:
    """读取配置文件：支持 JSONC（.conf/.json）与 YAML（.yaml/.yml）。"""
    with open(config_path, "r", encoding="utf-8") as f_json:
        raw = f_json.read()
    suffix = config_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise ImportError(
                "PyYAML is required to parse YAML config files. Install it via "
                "`pip install pyyaml` or `pip install -r requirements.txt`."
            )
        loaded = yaml.safe_load(raw)
        return loaded if loaded is not None else {}
    return json.loads(_strip_json_comments(raw))


def _resolve_input_path(path_str: str, project_root: Path, config_dir: Path) -> Path:
    """将路径解析为绝对路径：优先按项目根解析，再按配置文件目录解析。"""
    candidate = Path(path_str).expanduser()
    if candidate.is_absolute():
        return candidate
    by_project = (project_root / candidate).resolve()
    by_config = (config_dir / candidate).resolve()
    if by_project.exists():
        return by_project
    if by_config.exists():
        return by_config
    return by_project


def _validate_input_paths(database_path: Path) -> None:
    """检查数据根目录与 train/dev/test 列表，缺失时尽早失败。"""
    required_paths = [
        database_path,
        database_path / "train/label.txt",
        database_path / "dev/label.txt",
        database_path / "test/label.txt",
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")


def _resolve_eval_model_path(
    config: dict, args: argparse.Namespace, project_root: Path, config_dir: Path
) -> Path:
    """解析评估权重路径：--eval_model_weights > --exp_dir 下 best_dev_model > 配置 model_path（兼容旧版）。"""
    if getattr(args, "eval_model_weights", None):
        return _resolve_input_path(args.eval_model_weights, project_root, config_dir)
    if getattr(args, "exp_dir", None) and getattr(args, "eval", False):
        p = Path(args.exp_dir).expanduser().resolve() / "weights" / "best_dev_model.pth"
        return p
    if config.get("model_path"):
        return _resolve_input_path(config["model_path"], project_root, config_dir)
    raise ValueError(
        "评估权重未指定：请使用 --eval_model_weights，或在实验目录下使用 --eval --exp_dir，"
        "或在配置中提供 model_path（旧版兼容）。"
    )


def run_main(
    args: argparse.Namespace, freeze_ssl_feature_extraction: Union[bool, None] = None
) -> None:
    """
    执行统一训练/评估流程。

    参数:
    - freeze_ssl_feature_extraction:
      True 时冻结 SSL 的特征提取层（对应 freeze 入口脚本行为）。
    """
    project_root = Path(__file__).resolve().parent
    exp_dir_arg = getattr(args, "exp_dir", None)
    if exp_dir_arg and getattr(args, "eval", False):
        model_tag_pre = Path(exp_dir_arg).expanduser().resolve()
        config_path = model_tag_pre / "config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"实验目录缺少 config.yaml: {config_path}")
    elif exp_dir_arg:
        raise ValueError("--exp_dir 仅支持与 --eval 同时使用。")
    else:
        model_tag_pre = None
        if not getattr(args, "config", None):
            raise ValueError("请通过 --config 指定配置文件，或与 --eval 同时使用 --exp_dir。")
        config_path = Path(args.config).resolve()

    config = _load_config(config_path)
    config_dir = config_path.parent
    model_config = config["model_config"]
    optim_config = config["optim_config"]
    optim_config["epochs"] = config["num_epochs"]

    # 读取任务轨道配置，限制在当前项目支持的范围内。
    track = config["track"]
    assert track in [
        "LA",
        "PA",
        "DF",
        "emofake",
        "emofakefinetune",
        "emofakefinetune1",
    ], "Invalid track given"

    if "eval_all_best" not in config:
        config["eval_all_best"] = "True"
    if "freq_aug" not in config:
        config["freq_aug"] = "False"

    database_path = _resolve_input_path(config["database_path"], project_root, config_dir)

    # 先进行路径与随机种子初始化，避免训练中途因路径错误中断。
    _validate_input_paths(database_path)
    set_seed(args.seed, config)

    output_dir = Path(args.output_dir)
    eval_trial_path = database_path / "test/label.txt"
    freeze_ssl_in_config = _as_bool(
        model_config.get("freeze_ssl_feature_extraction", False), default=False
    )
    effective_freeze = (
        freeze_ssl_in_config
        if freeze_ssl_feature_extraction is None
        else bool(freeze_ssl_feature_extraction)
    )

    # 统一实验目录命名，便于回溯配置与结果。
    mode_tag = "freeze" if effective_freeze else "warm"
    date_tag = datetime.now().strftime("%m%d")
    comment_tag = args.comment.strip() if args.comment and args.comment.strip() else "run"
    if model_tag_pre is not None:
        model_tag = model_tag_pre
    else:
        model_tag = "{}_{}_{}_{}".format(comment_tag, track, mode_tag, date_tag)
        model_tag = output_dir / model_tag

    model_save_path = model_tag / "weights"
    metric_path = model_tag / "metrics"
    os.makedirs(metric_path, exist_ok=True)
    os.makedirs(model_save_path, exist_ok=True)
    eval_score_path = metric_path / "eval_spoof_scores.txt"
    eval_score_path_emotion = metric_path / "eval_emotion.txt"

    writer = SummaryWriter(model_tag)
    if not getattr(args, "eval", False):
        if config_path.suffix.lower() not in {".yaml", ".yml"}:
            raise ValueError(
                "训练仅支持 YAML 配置；请将 --config 设为 .yaml / .yml，并在实验目录保存为 config.yaml。"
            )
        copy(str(config_path), model_tag / "config.yaml")
    resolved_config = deepcopy(config)
    resolved_config["resolved_paths"] = {
        "config_file": str(config_path),
        "database_path": str(database_path),
        "experiment_dir": str(model_tag.resolve()),
    }
    if getattr(args, "eval_model_weights", None):
        resolved_config["resolved_paths"]["eval_model_weights"] = str(
            _resolve_input_path(args.eval_model_weights, project_root, config_dir)
        )
    resolved_config["runtime"] = {
        "freeze_ssl_feature_extraction": effective_freeze
    }
    with open(model_tag / "config.resolved.json", "w", encoding="utf-8") as f_json:
        json.dump(resolved_config, f_json, indent=2, ensure_ascii=False)

    # 当前实现要求 GPU 执行；支持通过命令行参数指定 GPU 序号。
    if torch.cuda.is_available():
        gpu_id = int(getattr(args, "gpu_id", 0))
        gpu_count = torch.cuda.device_count()
        if gpu_id < 0 or gpu_id >= gpu_count:
            raise ValueError(f"Invalid gpu_id={gpu_id}. Available GPU count: {gpu_count}")
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    print("Device: {}".format(device))
    if device.type == "cpu":
        raise ValueError("GPU not detected!")

    # 是否冻结 SSL 特征提取层：优先兼容入口显式传参，否则读取配置。
    freeze_ssl_feature_extraction = effective_freeze

    # 按配置动态加载模型。
    model = get_model(model_config, device)
    if freeze_ssl_feature_extraction and hasattr(model, "ssl"):
        # 通过开关复用“冻结版入口脚本”的历史行为。
        model.ssl.freeze_feature_extraction()

    num_workers = int(getattr(args, "num_workers", 16))
    trn_loader, dev_loader, eval_loader = get_loader(
        database_path, args.seed, config, num_workers=num_workers
    )

    # 仅评估模式：加载已有权重，生成评估输出后直接退出。
    if args.eval:
        eval_model_path = _resolve_eval_model_path(config, args, project_root, config_dir)
        if not eval_model_path.exists():
            raise FileNotFoundError(f"Eval model weights not found: {eval_model_path}")
        model.load_state_dict(torch.load(eval_model_path, map_location=device))
        print("Model loaded : {}".format(eval_model_path))
        print("Start evaluation...")
        produce_evaluation_file_save(
            eval_loader,
            model,
            device,
            eval_score_path,
            eval_trial_path,
            feature_npy_path=metric_path / "features_cache.npy",
        )
        asv_unused = Path(__file__).resolve()
        eval_eer_only = calculate_tDCF_EER(
            cm_scores_file=eval_score_path,
            asv_score_file=asv_unused,
            output_file=metric_path / "_unused_tdcf.txt",
            printout=False,
        )
        print("DONE. EER (CM): {:.3f}".format(eval_eer_only))
        sys.exit(0)

    # 训练模式：构建优化器/调度器并进入 epoch 循环。
    optim_config["steps_per_epoch"] = len(trn_loader)
    optimizer, scheduler = create_optimizer(model.parameters(), optim_config)
    SWA(optimizer)

    best_dev_acc = 100.0
    best_epoch = -1

    # 按验证集损失做早停，避免过拟合和无效训练。
    early_stopper = EarlyStopping(patience=5, min_delta=0.0001, mode="min")
    for epoch in range(config["num_epochs"]):
        print("Start training epoch{:03d}".format(epoch))
        # 单轮训练返回：总损失与情感分支损失。
        running_loss, loss_2 = train_epoch(
            trn_loader, model, optimizer, device, scheduler, config
        )
        dev_loss = evaluate_accuracy(dev_loader, model, device)
        print(
            "DONE.\nLoss:{:.5f},Loss:{:.5f},dev_loss: {:.5f}".format(
                running_loss, loss_2, dev_loss
            )
        )
        writer.add_scalar("loss", running_loss, epoch)
        writer.add_scalar("dev_loss", dev_loss, epoch)
        early_stopper(dev_loss)
        # 保存当前最优（最小 dev_loss）权重。
        if best_dev_acc >= dev_loss:
            best_dev_acc = dev_loss
            best_epoch = epoch
            torch.save(model.state_dict(), model_save_path / "best_dev_model.pth")

        if early_stopper.early_stop:
            print("Early stopping triggered.")
            break

    print(f"Best epoch: {best_epoch}")
    # 训练结束后加载最佳权重，在测试集上输出最终指标与文件。
    print("Start final evaluation")
    model.load_state_dict(torch.load(model_save_path / "best_dev_model.pth", map_location=device))
    produce_evaluation_file(
        eval_loader,
        model,
        device,
        eval_score_path,
        eval_trial_path,
        eval_score_path_emotion,
    )
    asv_unused = Path(__file__).resolve()
    eval_eer = calculate_tDCF_EER(
        cm_scores_file=eval_score_path,
        asv_score_file=asv_unused,
        output_file=metric_path / "_unused_tdcf.txt",
        printout=False,
    )
    evaluate_emotion_performance(
        eval_score_path_emotion, eval_trial_path, metric_path / "emotion_performance.txt"
    )
    print("Exp FIN. EER: {:.3f}".format(eval_eer))


def get_model(model_config: Dict, device: torch.device):
    """按配置动态导入并实例化模型。"""
    module = import_module("models.{}".format(model_config["architecture"]))
    _model = getattr(module, "Model")
    model = _model(
        ssl_checkpoint_path=model_config.get("ssl_checkpoint_path")
    ).to(device)
    nb_params = sum([param.view(-1).size()[0] for param in model.parameters()])
    print("no. model params:{}".format(nb_params))
    return model


class EarlyStopping:
    """早停工具：当指标连续若干轮无改进时终止训练。"""

    def __init__(self, patience=5, min_delta=0.0, mode="min", verbose=False):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.best_score = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, current_score):
        if self.best_score is None:
            self.best_score = current_score
            return

        improvement = (
            (self.best_score - current_score)
            if self.mode == "min"
            else (current_score - self.best_score)
        )
        if improvement > self.min_delta:
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} / {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True


def evaluate_accuracy(dev_loader, model, device):
    """在验证集上计算损失，并打印准确率用于监控。"""
    val_loss = 0.0
    num_total = 0.0
    correct = 0
    model.eval()
    weight = torch.FloatTensor([0.1, 0.9]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    with torch.no_grad():
        progress = tqdm(
            dev_loader,
            desc="Validation",
            unit="batch",
            leave=False,
        )
        for batch_x, batch_y, _, _ in progress:
            batch_size = batch_x.size(0)
            target = torch.LongTensor(batch_y).to(device)
            num_total += batch_size
            batch_x = batch_x.to(device)
            batch_y = batch_y.view(-1).type(torch.int64).to(device)
            batch_out, _ = model(batch_x)
            pred = batch_out.max(1)[1]
            correct += pred.eq(target).sum().item()
            batch_loss = criterion(batch_out, batch_y)
            val_loss += batch_loss.item() * batch_size
            progress.set_postfix(
                {
                    "loss": f"{(val_loss / max(num_total, 1.0)):.4f}",
                    "mem": f"{torch.cuda.max_memory_allocated(device) / (2**30):.2f}/{torch.cuda.max_memory_reserved(device) / (2**30):.2f}G",
                }
            )

    val_loss /= num_total
    test_accuracy = 100.0 * correct / len(dev_loader.dataset)
    print("Test accuracy: " + str(test_accuracy) + "%")
    return val_loss


def get_loader(
    database_path: str, seed: int, config: dict, num_workers: int = 16
) -> List[torch.utils.data.DataLoader]:
    """根据数据根目录构建 train/dev/test 三个 DataLoader。"""
    trn_database_path = database_path / "train/"
    dev_database_path = database_path / "dev/"
    eval_database_path = database_path / "test/"

    trn_list_path = database_path / "train/label.txt"
    dev_trial_path = database_path / "dev/label.txt"
    eval_trial_path = database_path / "test/label.txt"
    # 训练/验证阶段都读取多任务标签（spoof + emotion）。
    d_label_trn, file_train, oe_label_trn, fe_label_trn = genSpoof_list(
        dir_meta=trn_list_path, is_train=True, is_eval=False
    )
    print("no. training files:", len(file_train))

    train_set = Dataset_ASVspoof2019_train(
        list_IDs=file_train,
        labels1=d_label_trn,
        labels2=oe_label_trn,
        labels3=fe_label_trn,
        base_dir=trn_database_path,
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    trn_loader = DataLoader(
        train_set,
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=gen,
    )

    d_label_dev, file_dev, oe_label_dev, fe_label_dev = genSpoof_list(
        dir_meta=dev_trial_path, is_train=False, is_eval=False
    )
    print("no. validation files:", len(file_dev))
    dev_set = Dataset_ASVspoof2019_train(
        list_IDs=file_dev,
        labels1=d_label_dev,
        labels2=oe_label_dev,
        labels3=fe_label_dev,
        base_dir=dev_database_path,
    )
    dev_loader = DataLoader(
        dev_set,
        batch_size=config["batch_size"],
        shuffle=False,
        drop_last=False,
        pin_memory=True,
        num_workers=num_workers,
    )

    # 测试阶段只需要样本列表，不含监督标签。
    file_eval = genSpoof_list(dir_meta=eval_trial_path, is_train=False, is_eval=True)
    eval_set = Dataset_ASVspoof2019_devNeval(list_IDs=file_eval, base_dir=eval_database_path)
    eval_loader = DataLoader(
        eval_set,
        batch_size=config["batch_size"],
        shuffle=False,
        drop_last=False,
        pin_memory=True,
        num_workers=num_workers,
    )
    return trn_loader, dev_loader, eval_loader


def produce_evaluation_file(
    data_loader: DataLoader,
    model,
    device: torch.device,
    save_path: str,
    trial_path: str,
    emotion_save_path: str = None,
) -> None:
    """在测试集推理并保存 spoof 分数与 emotion 预测结果。"""
    model.eval()
    with open(trial_path, "r", encoding="utf-8") as f_trl:
        trial_lines = f_trl.readlines()
    fname_list = []
    score_list = []
    emotion_score_list = []
    emotion_pred_list = []

    for batch_x, utt_id in tqdm(data_loader, desc="Test", unit="batch", leave=False):
        batch_x = batch_x.to(device)
        with torch.no_grad():
            batch_out, batch_out_emo = model(batch_x)
            batch_score = (batch_out[:, 1]).data.cpu().numpy().ravel()
            batch_emo_pred = torch.argmax(batch_out_emo, dim=1).data.cpu().numpy().ravel()
            batch_emo_probs = torch.softmax(batch_out_emo, dim=1).data.cpu().numpy()
        fname_list.extend(utt_id)
        score_list.extend(batch_score.tolist())
        emotion_pred_list.extend(batch_emo_pred.tolist())
        emotion_score_list.extend(batch_emo_probs.tolist())

    assert (
        len(trial_lines)
        == len(fname_list)
        == len(score_list)
        == len(emotion_pred_list)
        == len(emotion_score_list)
    )

    # 输出格式与原始实现保持一致，避免后处理脚本失配。
    with open(save_path, "w", encoding="utf-8") as fh:
        for fn, sco, trl in zip(fname_list, score_list, trial_lines):
            utt_id, key = trl.strip().split(" ")
            src = "_"
            if key == "spoof":
                src = utt_id.split("_")[0]
            assert fn == utt_id
            fh.write("{} {} {} {}\n".format(utt_id, src, key, sco))
    print("Scores saved to {}".format(save_path))

    if emotion_save_path is not None:
        emotion_labels = ["Happy", "Surprise", "Neutral", "Angry", "Sad"]
        with open(emotion_save_path, "w", encoding="utf-8") as fh:
            fh.write("utt_id emotion_pred emotion_probs\n")
            for fn, emo_pred, emo_probs in zip(fname_list, emotion_pred_list, emotion_score_list):
                emotion_name = emotion_labels[emo_pred]
                probs_str = " ".join([f"{prob:.4f}" for prob in emo_probs])
                fh.write("{} {} {}\n".format(fn, emotion_name, probs_str))
        print("Emotion classification results saved to {}".format(emotion_save_path))


def evaluate_emotion_performance(
    emotion_results_path: str, trial_path: str, output_path: str = None
) -> dict:
    """基于预测文件与命名规则计算情感分类指标。"""
    emotion_mapping = {"Happy": 0, "Surprise": 1, "Neutral": 2, "Angry": 3, "Sad": 4}

    def extract_emotions(filename):
        filename = filename.replace(".wav", "")
        import re

        pattern = re.compile(
            r"_(Sad|Happy|Neutral|Angry|Surprise)2?(Sad|Happy|Neutral|Angry|Surprise)?_"
        )
        match = pattern.search(filename)
        if match:
            emotion_start = match.group(1)
            emotion_end = match.group(2) if match.group(2) else emotion_start
            return emotion_end
        return None

    # 使用 trial 文件限定评估范围，避免混入无关样本。
    with open(trial_path, "r", encoding="utf-8") as f_trial:
        eval_utts = {line.strip().split()[0] for line in f_trial if line.strip()}

    pred_labels = []
    true_labels = []
    with open(emotion_results_path, "r", encoding="utf-8") as f:
        lines = f.readlines()[1:]
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            utt_id = parts[0]
            if utt_id not in eval_utts:
                continue
            pred_emotion = parts[1]
            true_emotion = extract_emotions(utt_id)
            if true_emotion is None or pred_emotion not in emotion_mapping:
                continue
            pred_labels.append(emotion_mapping[pred_emotion])
            true_labels.append(emotion_mapping[true_emotion])

    pred_labels = np.array(pred_labels)
    true_labels = np.array(true_labels)
    accuracy = accuracy_score(true_labels, pred_labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, pred_labels, average="weighted", zero_division=0
    )
    conf_matrix = confusion_matrix(true_labels, pred_labels)
    class_precision, class_recall, class_f1, class_support = precision_recall_fscore_support(
        true_labels, pred_labels, average=None, zero_division=0
    )

    emotion_names = ["Happy", "Surprise", "Neutral", "Angry", "Sad"]
    results = {
        "overall_accuracy": accuracy,
        "overall_precision": precision,
        "overall_recall": recall,
        "overall_f1": f1,
        "confusion_matrix": conf_matrix,
        "class_metrics": {},
    }
    for i, emotion in enumerate(emotion_names):
        results["class_metrics"][emotion] = {
            "precision": class_precision[i],
            "recall": class_recall[i],
            "f1": class_f1[i],
            "support": class_support[i],
        }

    print("=" * 50)
    print("情感分类性能评估结果")
    print("=" * 50)
    print(f"总体准确率: {accuracy:.4f}")
    print(f"总体精确率: {precision:.4f}")
    print(f"总体召回率: {recall:.4f}")
    print(f"总体F1分数: {f1:.4f}")

    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("情感分类性能评估结果\n")
            f.write("=" * 50 + "\n")
            f.write(f"总体准确率: {accuracy:.4f}\n")
            f.write(f"总体精确率: {precision:.4f}\n")
            f.write(f"总体召回率: {recall:.4f}\n")
            f.write(f"总体F1分数: {f1:.4f}\n\n")
            f.write("各类别性能指标:\n")
            f.write("-" * 30 + "\n")
            for emotion in emotion_names:
                metrics = results["class_metrics"][emotion]
                f.write(
                    f"{emotion:>10}: 精确率={metrics['precision']:.4f}, "
                    f"召回率={metrics['recall']:.4f}, F1={metrics['f1']:.4f}, "
                    f"样本数={metrics['support']}\n"
                )
            f.write("\n混淆矩阵:\n")
            f.write(str(conf_matrix))
        print(f"\n详细结果已保存到: {output_path}")
    return results


def produce_evaluation_file_save(
    data_loader: DataLoader,
    model,
    device: torch.device,
    save_path: str,
    trial_path: str,
    feature_npy_path: str,
) -> None:
    """
    评估并写出分数，同时保存可追踪的中间特征字典。

    历史代码虽然提供了 feature_npy_path 参数，但未真正落盘；
    此处在不改变原分数输出格式的前提下，补充了 .npy 保存。
    """
    model.eval()
    with open(trial_path, "r", encoding="utf-8") as f_trl:
        trial_lines = f_trl.readlines()

    score_dict = {}
    all_data_dict = {}
    for batch_x, utt_id_list in tqdm(data_loader, desc="Test", unit="batch", leave=False):
        batch_x = batch_x.to(device)
        with torch.no_grad():
            batch_out, batch_out_emo = model(batch_x)
            batch_score = batch_out[:, 1].data.cpu().numpy().ravel()
            batch_out_emo_np = batch_out_emo.data.cpu().numpy()
        for i, utt_id in enumerate(utt_id_list):
            score_dict[utt_id] = float(batch_score[i])
            all_data_dict[utt_id] = {
                "emo_logits": batch_out_emo_np[i],
            }

    with open(save_path, "w", encoding="utf-8") as fh:
        for line in trial_lines:
            utt_id, key = line.strip().split()
            src = "_"
            if key == "spoof":
                src = utt_id.split("_")[0]
            assert utt_id in score_dict, f"{utt_id} not found in model predictions"
            score = score_dict[utt_id]
            fh.write(f"{utt_id} {src} {key} {score}\n")
            all_data_dict[utt_id]["label"] = key
            all_data_dict[utt_id]["secondary_label"] = src

    np.save(str(feature_npy_path), all_data_dict, allow_pickle=True)
    print(f"Scores saved to {save_path}")
    print(f"Feature dictionary saved to {feature_npy_path}")


class FocalLoss(nn.Module):
    """可选 Focal Loss（保留用于兼容历史实验）。"""

    def __init__(self, alpha=0.25, gamma=2, weight=None, reduction="mean"):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, inputs, targets):
        probs = F.softmax(inputs, dim=1)
        target_probs = probs.gather(1, targets.view(-1, 1))
        loss = -self.alpha * (1 - target_probs) ** self.gamma * target_probs.log()
        if self.weight is not None:
            loss = loss * self.weight[targets]
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def train_epoch(
    trn_loader: DataLoader,
    model,
    optim: Union[torch.optim.SGD, torch.optim.Adam],
    device: torch.device,
    scheduler: torch.optim.lr_scheduler,
    config: argparse.Namespace,
):
    """执行单个 epoch 的多任务训练（spoof + emotion）。"""
    running_loss = 0
    running_loss1 = 0
    num_total = 0.0
    model.train()
    weight = torch.FloatTensor([0.1, 0.9]).to(device)
    weighte = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0]).to(device)
    criterion_e = nn.CrossEntropyLoss(weight=weighte)
    criterion = nn.CrossEntropyLoss(weight=weight)

    progress = tqdm(
        trn_loader,
        desc="Train",
        unit="batch",
        leave=False,
    )
    for batch_x, batch_y, _, batch_y_emo in progress:
        batch_size = batch_x.size(0)
        num_total += batch_size
        batch_x = batch_x.float().to(device)
        batch_y = batch_y.view(-1).type(torch.int64).to(device)
        batch_y_emo = batch_y_emo.view(-1).type(torch.int64).to(device)
        batch_out, batch_out_emo = model(batch_x)
        batch_loss = criterion(batch_out, batch_y)
        batch_loss_emo = criterion_e(batch_out_emo, batch_y_emo)
        # 与原实现一致：总损失 = spoof_loss + 0.1 * emotion_loss
        total_loss = batch_loss + 0.1 * batch_loss_emo
        running_loss += total_loss.item() * batch_size
        running_loss1 += batch_loss_emo.item() * batch_size
        progress.set_postfix(
            {
                "loss": f"{(running_loss / max(num_total, 1.0)):.4f}",
                "emo_loss": f"{(running_loss1 / max(num_total, 1.0)):.4f}",
            }
        )
        optim.zero_grad()
        total_loss.backward()
        optim.step()

        if config["optim_config"]["scheduler"] in ["cosine", "keras_decay"]:
            scheduler.step()
        elif scheduler is None:
            pass
        else:
            raise ValueError("scheduler error, got:{}".format(scheduler))

    running_loss /= num_total
    running_loss1 /= num_total
    return running_loss, running_loss1
