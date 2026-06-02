"""主训练入口脚本（由 main.py 重命名用于论文代码包）。"""

import argparse
import warnings

from train_pipeline import run_main

warnings.filterwarnings("ignore", category=FutureWarning)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ASVspoof detection system")
    parser.add_argument(
        "--config",
        dest="config",
        type=str,
        help="configuration file",
    )
    parser.add_argument(
        "--output_dir",
        dest="output_dir",
        type=str,
        help="output directory for results",
        default="./exp_result",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1024,
        help="random seed (default: 1024)",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="when this flag is given, evaluates given model and exit",
    )
    parser.add_argument(
        "--comment",
        type=str,
        default=None,
        help="comment to describe the saved model",
    )
    parser.add_argument(
        "--eval_model_weights",
        type=str,
        default=None,
        help="directory to the model weight file (can be also given in the config file)",
    )
    parser.add_argument(
        "--gpu_id",
        type=int,
        default=5,
        help="GPU index to use (default: 0)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=16,
        help="number of DataLoader workers (default: 16)",
    )
    parser.add_argument(
        "--exp_dir",
        type=str,
        default=None,
        help="实验目录（与 --eval 同时使用：读取其中的 config.yaml 与 metrics 输出路径）",
    )

    args = parser.parse_args()
    if getattr(args, "exp_dir", None) and not args.eval:
        parser.error("--exp_dir 需要同时指定 --eval")

    run_main(args)
