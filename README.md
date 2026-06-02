## Repository Structure

- `train.py`: main training/evaluation entry script.
- `eval.py`: per-spoof-algorithm evaluation script.
- `train_pipeline.py`: shared train/eval pipeline used by both entry scripts.
- `models/modelv3.py`: model definition (SSL encoder + multi-branch fusion heads).
- `utils/data/data_utils.py`: data parsing, label generation, dataset classes.
- `utils/evaluation/evaluation_emo_evc.py`: EER/t-DCF and analysis utilities.
- `utils/core/runtime.py`: optimizer/scheduler/seed helpers.
- `config/*.conf`: experiment configurations.
- `datasets/`: dataset assets (excluded from code audit/restructure).

## Environment Setup

Install dependencies (recommended order for `fairseq` compatibility):

```bash
python -m pip install "pip<24.1"
pip install -r requirements.txt
```

Reason: `fairseq==0.12.2` depends on `omegaconf 2.0.x`, and these legacy
packages have metadata that newer pip versions reject.

Optional fallback environment variable:

```bash
export SSL_CP_PATH=/path/to/xlsr2_300m.pt
```

If `model_config.ssl_checkpoint_path` is set in config, that value is used first.
`SSL_CP_PATH` works only as a fallback.

## Pretrained SSL Checkpoint

The package does **not** include pretrained weights under `pretrained/`.
Please download HuBERT/XLSR2 checkpoint yourself and place it locally.

Example (xlsr2_300m.pt):

```bash
mkdir -p pretrained
wget -O pretrained/xlsr2_300m.pt https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt
```

Then either:
- keep `model_config.ssl_checkpoint_path: pretrained/xlsr2_300m.pt` in config, or
- point `model_config.ssl_checkpoint_path` to your absolute local path.

## Data Layout

The configured `database_path` should contain:

```text
<database_path>/
  train/
    label.txt
    wav/
  dev/
    label.txt
    wav/
  test/
    label.txt
    wav/
```

`label.txt` format:

```text
<utt_id> <bonafide|spoof>
```

## How To Run

### 1) Standard training

```bash
python train.py --config config/main/emofake_warm.yaml --comment main --gpu_id 0
```

### 2) Training with frozen SSL feature extraction

```bash
python train.py --config config/main/emofake_freeze.yaml --comment main --gpu_id 0
```

### 3) Evaluation only

```bash
python train.py --config config/main/emofake_warm.yaml --eval --eval_model_weights /path/to/best_dev_model.pth --gpu_id 0
```

Freeze behavior is controlled by `model_config.freeze_ssl_feature_extraction`.

### 4) Per-algorithm evaluation (`eval.py`)

```bash
python eval.py --exp_dir exp_result/main_emofake_warm_0401 --dataset both --comment main --gpu_id 0 --num_workers 16
```

## Outputs

Each run creates:

```text
<output_dir>/<track>_<config_name>_ep<num_epochs>_bs<batch_size>[_comment]/
  config.conf
  config.resolved.json
  metric_log.txt
  t-DCF_EER.txt
  emotion_performance.txt
  eval_scores*.txt
  weights/
    best_dev_model.pth
```

Eval mode additionally writes:
- score file configured by `eval_output`,
- optional feature dictionary file `batch_output_data_with_features_ch.npy`.

## Configs

- `config/main/emofake_warm.yaml`: warm training (`freeze_ssl_feature_extraction: false`).
- `config/main/emofake_freeze.yaml`: freeze SSL front-end (`freeze_ssl_feature_extraction: true`).
