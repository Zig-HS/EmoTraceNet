import numpy as np
import soundfile as sf
import torch
from torch import Tensor
from torch.utils.data import Dataset
import re

"""
数据处理模块。

包含：
- 标签文件解析（spoof 与 emotion 标签）
- 波形长度对齐与随机裁剪
- 训练/验证/测试数据集定义
"""
___author__ = "Hemlata Tak, Jee-weon Jung"
__email__ = "tak@eurecom.fr, jeeweon.jung@navercorp.com"

def extract_emotions(filename):
    """
    提取文件名中的情绪标签
    :param filename: str, 如 'S2_Neutral2Happy_0001_000327.wav'
    :return: tuple, (溯源情感, 表现情感)
    """
    # 去掉文件后缀
    filename = filename.replace('.wav', '')
    pattern = re.compile(r'_(Sad|Happy|Neutral|Angry|Surprise)2?(Sad|Happy|Neutral|Angry|Surprise)?_')
    # 匹配格式 "Neutral2Happy" 或单一情绪 "Neutral"
    match = pattern.search(filename)
    
    if match:
        emotion_start = match.group(1)  # 溯源情感（原始情感）
        emotion_end = match.group(2) if match.group(2) else emotion_start  # 表现情感（目标情感）
        return emotion_start, emotion_end
    else:
        return None, None  # 如果匹配失败
# 定义情绪映射
emo_mapping = {
    "Happy": 0,
    "Surprise": 1,
    "Neutral": 2,
    "Angry": 3,
    "Sad": 4
}

def genSpoof_list(dir_meta,is_train=False, is_eval=False):

    d_meta = {}
    o_emo = {}
    f_emo = {}
    
    file_list = []
    with open(dir_meta, "r") as f:
        l_meta = f.readlines()

    if is_train:
        for line in l_meta:
            key, label = line.strip().split(" ")
            file_list.append(key)
            d_meta[key] = 1 if label == "bonafide" else 0
            e1, e2 = extract_emotions(key)  # e1: 溯源情感, e2: 表现情感
            o_emo[key] = emo_mapping.get(e1, -1)  # 表现情感
            f_emo[key] = emo_mapping.get(e2, -1)  # 溯源情感
        return d_meta, file_list, o_emo ,f_emo

    elif is_eval:
        for line in l_meta:
            key, _ = line.strip().split(" ")
            #key = line.strip()
            file_list.append(key)
        return file_list
    else:
        for line in l_meta:
            key, label = line.strip().split(" ")
            file_list.append(key)
            d_meta[key] = 1 if label == "bonafide" else 0
            e1, e2 = extract_emotions(key)  # e1: 溯源情感, e2: 表现情感
            o_emo[key] = emo_mapping.get(e1, -1)  # 表现情感
            f_emo[key] = emo_mapping.get(e2, -1)  # 溯源情感
        return d_meta, file_list, o_emo ,f_emo


def pad(x, max_len=64600):
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    # need to pad
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (1, num_repeats))[:, :max_len][0]
    return padded_x


def pad_random(x: np.ndarray, max_len: int = 64600):
    x_len = x.shape[0]
    # if duration is already long enough
    if x_len >= max_len:
        if x_len == max_len:
            return x
        stt = np.random.randint(0, x_len - max_len + 1)
        return x[stt : stt + max_len]

    # if too short
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (num_repeats))[:max_len]
    return padded_x


class Dataset_ASVspoof2019_train(Dataset):
    def __init__(self, list_IDs, labels1, labels2, labels3, base_dir ):
        """self.list_IDs	: list of strings (each string: utt key),
           self.labels      : dictionary (key: utt key, value: label integer)"""
        self.list_IDs = list_IDs
        self.labels1 = labels1
        self.labels2 = labels2
        self.labels3 = labels3
        self.base_dir = base_dir
        self.cut = 64600  # take ~4 sec audio (64600 samples)

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        wav_path = self.base_dir / f"wav/{key}"
        if not wav_path.exists():
            raise FileNotFoundError(f"Audio file not found: {wav_path}")
        X, _ = sf.read(str(wav_path))
        X_pad = pad(X, self.cut)
        # Keep the legacy pre-emphasis behavior used by previous experiments.
        pre_emphasized = np.append(X_pad[0], X_pad[1:] - 0.95 * X_pad[:-1])
        x_inp = Tensor(pre_emphasized)
        #inp_emb = Tensor(self.inputemb[key])
        y1 = self.labels1[key]
        y2 = self.labels2[key]
        y3 = self.labels3[key]
        #embedding = self.embeddings[key]
        return  x_inp, y1, y2, y3


class Dataset_ASVspoof2019_devNeval(Dataset):
    def __init__(self, list_IDs, base_dir):
        """self.list_IDs	: list of strings (each string: utt key),
        """
        self.list_IDs = list_IDs
        self.base_dir = base_dir
        #self.embeddings = embeddings
        #self.inputemb = input_emb
        self.cut = 64600  # take ~4 sec audio (64600 samples)

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        wav_path = self.base_dir / f"wav/{key}"
        if not wav_path.exists():
            raise FileNotFoundError(f"Audio file not found: {wav_path}")
        X, _ = sf.read(str(wav_path))
        X_pad = pad(X, self.cut)
        # Use the same pre-emphasis in eval for consistency with train/dev.
        pre_emphasized = np.append(X_pad[0], X_pad[1:] - 0.95 * X_pad[:-1])
        x_inp = Tensor(pre_emphasized)
        #inp_emb = Tensor(self.inputemb[key])
        #embedding = self.embeddings[key]
        return  x_inp, key
