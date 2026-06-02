import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
from collections import OrderedDict
import random
import numpy as np
import fairseq

"""
模型主文件（modelv3）。

整体思路：
1) 先用 SSL 编码器提取多层语音表示；
2) 将层特征拆分为 spoof 分支与 emotion 分支；
3) 分别做多尺度建模并通过跨分支注意力交互；
4) 输出两组 logits（伪造检测 + 情感分类）。
"""

'''
overlap 4 layers
cut the  transformer after fpn
'''
class ScaledDotProductAttention(nn.Module):
    """缩放点积注意力（多头注意力内部基础算子）。"""
    
    def __init__(self):
        super(ScaledDotProductAttention, self).__init__()
        self.softmax = nn.Softmax(dim = -1) # attention score for each query
        
    def forward(self, Q: torch.Tensor, K:torch.Tensor, V:torch.Tensor, mask = None):
        assert len(Q.shape) == len(K.shape) == len(V.shape) == 4 # (batch_size, seq_len, n_head, d_tensor)
        
        d_k = K.shape[3]
        K_t = K.transpose(2, 3)
        score = torch.matmul(Q, K_t) / math.sqrt(d_k)
        score = self.softmax(score)
        V = torch.matmul(score, V)
        
        return V
        
class MultiHeadAttention(nn.Module):
    """多头注意力模块（输入输出形状与 Transformer 一致）。"""
    
    def __init__(self, d_model, n_head):
        super(MultiHeadAttention, self).__init__()
        
        self.n_head = n_head
        
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention()
        
        self.W_after_attention = nn.Linear(d_model, d_model)
        
    def forward(self, Q:torch.Tensor, K:torch.Tensor, V:torch.Tensor, mask = None):
        assert len(Q.shape) == len(K.shape) == len(V.shape) == 3
        
        Q = self.split_for_multi_head( self.W_Q(Q) )
        K = self.split_for_multi_head( self.W_K(K) )
        V = self.split_for_multi_head( self.W_V(V) )
        
        V = self.attention(Q = Q, K = K, V = V)
        V = self.concat_multi_head(V)
        V = self.W_after_attention(V)
        
        return V
        
    def split_for_multi_head(self, tensor:torch.Tensor):
        assert len(tensor.shape) == 3, f"Tensor should be 3-dimensional, but the size is {tensor.shape}"
        batch, seq_len, d_model = tensor.size()
        d_tensor = d_model // self.n_head
        tensor = tensor.view(batch, seq_len, self.n_head, d_tensor).transpose(1, 2)
        return tensor
    
    def concat_multi_head(self, tensor:torch.Tensor):
        assert len(tensor.shape) == 4
        batch, n_head, seq_len, d_tensor = tensor.size()
        tensor = tensor.transpose(1, 2)
        tensor = tensor.reshape(batch, seq_len, n_head * d_tensor)
        return tensor


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-12):
        super(LayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        # '-1' means last dimension. 

        out = (x - mean) / torch.sqrt(var + self.eps)
        out = self.gamma * out + self.beta
        return out
    
class FFN(nn.Module):
    
    def __init__(self, d_model, ffn_hidden, drop_prob=0.1):
        super(FFN, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(d_model, ffn_hidden),
            nn.ReLU(),
            nn.Dropout(p=drop_prob),
            nn.Linear(ffn_hidden, d_model)
        )
        
    def forward(self, x):
        x = self.network(x)
        return x

class ASTP(nn.Module):
    """ Attentive statistics pooling: Channel- and context-dependent
        statistics pooling, first used in ECAPA_TDNN.
    """
    def __init__(self, in_dim, bottleneck_dim=128, global_context_att=False):
        super(ASTP, self).__init__()
        self.global_context_att = global_context_att

        # Use Conv1d with stride == 1 rather than Linear, then we don't
        # need to transpose inputs.
        if global_context_att:
            self.linear1 = nn.Conv1d(
                in_dim * 3, bottleneck_dim,
                kernel_size=1)  # equals W and b in the paper
        else:
            self.linear1 = nn.Conv1d(
                in_dim, bottleneck_dim,
                kernel_size=1)  # equals W and b in the paper
        self.linear2 = nn.Conv1d(bottleneck_dim, in_dim,
                                 kernel_size=1)  # equals V and k in the paper

    def forward(self, x):
        """
        x: a 3-dimensional tensor in tdnn-based architecture (B,F,T)
            or a 4-dimensional tensor in resnet architecture (B,C,F,T)
            0-dim: batch-dimension, last-dim: time-dimension (frame-dimension)
        """
        if len(x.shape) == 4:
            x = x.reshape(x.shape[0], x.shape[1] * x.shape[2], x.shape[3])
        assert len(x.shape) == 3

        if self.global_context_att:
            context_mean = torch.mean(x, dim=-1, keepdim=True).expand_as(x)
            context_std = torch.sqrt(
                torch.var(x, dim=-1, keepdim=True) + 1e-10).expand_as(x)
            x_in = torch.cat((x, context_mean, context_std), dim=1)
        else:
            x_in = x

        # DON'T use ReLU here! ReLU may be hard to converge.
        alpha = torch.tanh(
            self.linear1(x_in))  # alpha = F.relu(self.linear1(x_in))
        alpha = torch.softmax(self.linear2(alpha), dim=2)
        mean = torch.sum(alpha * x, dim=2)
        var = torch.sum(alpha * (x**2), dim=2) - mean**2
        std = torch.sqrt(var.clamp(min=1e-10))
        return torch.cat([mean, std], dim=1)
    
class TransformerEncoderLayer(nn.Module):
    
    def __init__(self, d_model=64, n_head=8, ffn_hidden=2048, drop_prob=0.1):
        """_summary_
        input size: [batch, seq_length, d_model]
        
        Args:
            d_model (int, optional): dimension of this model.
            the length of each embedding of sequence. Defaults to 64.
            
            n_head (int, optional): number of attention heads. Defaults to 8.
            ffn_hidden (int, optional): hidden size of ffn layer. Defaults to 2048.
            drop_prob (float, optional): _description_. Defaults to 0.1.
        """
        super(TransformerEncoderLayer, self).__init__()
        
        self.attention = MultiHeadAttention(d_model=d_model, n_head=n_head)
        
        self.dropout1 = nn.Dropout(p = drop_prob)
        self.norm1 = LayerNorm(d_model=d_model)
        
        self.ffn = FFN(d_model=d_model, ffn_hidden=ffn_hidden, drop_prob=drop_prob)
        self.dropout2 = nn.Dropout(p = drop_prob)
        self.norm2 = LayerNorm(d_model=d_model)
        
    def forward(self, x):
        
        residual = x
        x = self.attention(Q = x, K = x, V = x)
        x = self.dropout1(x)
        x = self.norm1(x + residual)
        
        residual = x
        x = self.ffn(x)
        x = self.dropout2(x)
        x = self.norm2(x + residual)
        
        return x

class SequencePooling(nn.Module):
    """_summary_
    implementation of SeqPool of below
    Li, Changtao, Feiran Yang, and Jun Yang. 
    "The Role of Long-Term Dependency in Synthetic Speech Detection." 
    IEEE Signal Processing Letters 29 (2022): 1142-1146.
    """
    
    def __init__(self, d_model):
        """_summary_
        [batch_size, ]
        Args:
            d_model (_type_): dimension of transformer encoder. 
            This is the dimension of each element of input sequence.
        """
        super(SequencePooling, self).__init__()
        
        self.linear = nn.Linear(in_features=d_model, out_features=1)
        
    def forward(self, x):
        
        w = self.linear(x)
        w = w.transpose(1, 2)
        w = F.softmax(input=w, dim=-1)
        
        x = torch.matmul(w, x)
        x = x.squeeze()
        return x
    
class PerScaleTransformer(nn.Module):
    
    def __init__(self, dim:int, n_encoder:int, transformer_hidden:int):
        """_summary_
        [batch_size, f*t, C] -> [batch_size, 2]
        
        Args:
            C (int): number of channels of HFM
            n_encoder (int): number of transformer encoder blocks. (`N` in the paper)
            transformer_hidden (int): 
        """
        super(PerScaleTransformer, self).__init__()
        # ------------------- encoder blocks ------------------- #
        self.encoders = OrderedDict()
        for i in range(0, n_encoder):
            self.encoders[f"encoder{i}"] = TransformerEncoderLayer(d_model=dim, ffn_hidden=transformer_hidden)
        
        self.encoders = nn.Sequential(self.encoders)
        
    def forward(self, x):
        
        x = self.encoders(x)
        return x
        
    

class RotaryPositionalAggregator1D(nn.Module):
    
    def __init__(self, max_C:int, max_ft:int, device):
        """Rotary Position Encoding for 1D positional aggregation
        
        Args:
            max_C (int): for HFM, max size of C (must be even)
            max_ft (int): for HFM, max size of f*t
        """
        super(RotaryPositionalAggregator1D, self).__init__()
        
        self.flattener = nn.Flatten(start_dim=-2, end_dim=-1)
        self.max_C = max_C
        self.max_ft = max_ft
        self.device = device
        
        # ------------------ rotary positional encoding -------------------- #
        # Create frequency bands
        self.freq = 1.0 / (10000 ** (torch.arange(0, max_C, 2, device=device).float() / max_C))
        
    def _rotate_half(self, x):
        """Rotates half the hidden dims of the input."""
        x1 = x[..., :x.shape[-1]//2]
        x2 = x[..., x.shape[-1]//2:]
        return torch.cat((-x2, x1), dim=-1)
    
    def apply_rotary_pos_emb(self, x, position_ids):
        """Apply rotary position encoding to input tensor.
        
        Args:
            x: [batch, seq_len, dim]
            position_ids: [seq_len]
            
        Returns:
            Tensor with rotary position encoding applied
        """
        # Create position-dependent rotation
        cos = torch.cos(position_ids.unsqueeze(-1) * self.freq)
        sin = torch.sin(position_ids.unsqueeze(-1) * self.freq)
        
        # Expand dimensions for broadcasting
        cos = cos.unsqueeze(0)  # [1, seq_len, dim/2]
        sin = sin.unsqueeze(0)  # [1, seq_len, dim/2]
        
        # Duplicate cos and sin to match the original shape
        cos = torch.cat([cos, cos], dim=-1)  # [1, seq_len, dim]
        sin = torch.cat([sin, sin], dim=-1)  # [1, seq_len, dim]
        
        # Apply rotation using complex number multiplication formulation
        # (a + ib) * (c + id) = (ac - bd) + i(ad + bc)
        # where x is (a + ib) and (cos, sin) is (c + id)
        return x * cos + self._rotate_half(x) * sin
        
    def forward(self, HFM):
        batch, C, f, t = HFM.shape
        seq_len = f * t
        
        # Get position ids
        position_ids = torch.arange(seq_len, device=self.device).float()
        
        # Flatten and transpose to [batch, seq_len, channels]
        out = self.flattener(HFM).transpose(1, 2)  # [batch, f*t, C]
        
        # Apply rotary position encoding
        out = self.apply_rotary_pos_emb(out, position_ids)
        
        return out

class PositionalAggregator1D(nn.Module):
    
    def __init__(self, max_C:int, max_ft:int, device):
        """_summary_

        Args:
            max_channels (int): for HFM, max size of C
            max_ft (int): for HFM, max size of f*t
        """
        super(PositionalAggregator1D, self).__init__()
        
        self.flattener = nn.Flatten(start_dim=-2, end_dim=-1)
        
        # ------------------ positional encoding -------------------- #        
        x = torch.arange(1, max_ft-1, device=device).float()
        x = x.float().unsqueeze(1)
        _2i = torch.arange(0, max_C, step=2, device=device).float().unsqueeze(0)
        
        self.encoding = torch.zeros(max_ft, max_C, device=device, requires_grad=False)
        self.encoding[1:-1, 0::2] = torch.sin(x / (10000 ** (_2i / max_C)))
        self.encoding[1:-1, 1::2] = torch.cos(x / (10000 ** (_2i / max_C)))
        
    def forward(self, HFM):
        batch, C, f, t = HFM.shape
        out = self.flattener(HFM).transpose(1, 2)# [batch, f*t, C]
        out = out + self.encoding[:f*t, :C].unsqueeze(0)
        return out
    


def _strip_fairseq_legacy_task_keys(state: dict, keys=("multiple_train_files",)) -> None:
    """
    Remove task keys present in newer fairseq checkpoints but absent in fairseq 0.12.2
    dataclasses (e.g. AudioPretrainingConfig), avoiding OmegaConf merge errors on load.
    """
    args = state.get("args")
    if args is not None:
        if isinstance(args, dict):
            for key in keys:
                args.pop(key, None)
        else:
            for key in keys:
                if hasattr(args, key):
                    delattr(args, key)

    cfg = state.get("cfg")
    if cfg is None:
        return
    try:
        from omegaconf import OmegaConf, open_dict
    except ImportError:
        OmegaConf = None
        open_dict = None

    if OmegaConf is not None and OmegaConf.is_config(cfg):
        with open_dict(cfg):
            if hasattr(cfg, "task") and cfg.task is not None:
                with open_dict(cfg.task):
                    for key in keys:
                        if key in cfg.task:
                            del cfg.task[key]
    elif isinstance(cfg, dict):
        task_cfg = cfg.get("task")
        if isinstance(task_cfg, dict):
            for key in keys:
                task_cfg.pop(key, None)


class SSLModel(nn.Module):
    """SSL 特征提取封装（基于 fairseq 加载预训练模型）。"""
    
    def __init__(self, n_layers, checkpoint_path: str = None):
        super(SSLModel, self).__init__()
        cp_path = checkpoint_path or os.getenv("SSL_CP_PATH")
        if not cp_path:
            raise EnvironmentError(
                "SSL checkpoint path is not set. Provide model_config.ssl_checkpoint_path "
                "in config or export SSL_CP_PATH."
            )
        if not os.path.exists(cp_path):
            raise FileNotFoundError(
                f"SSL checkpoint not found: {cp_path}. "
                "Set model_config.ssl_checkpoint_path in config or SSL_CP_PATH."
            )
        # fairseq 0.12.2 cannot merge some keys from newer XLSR checkpoints (e.g.
        # multiple_train_files). Sanitize in-memory state before setup_task().
        state = fairseq.checkpoint_utils.load_checkpoint_to_cpu(cp_path)
        _strip_fairseq_legacy_task_keys(state)
        model, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task(
            [cp_path], state=state
        )
        self.model = model[0]   
        self.n_layers = n_layers

        return 
    
    def extract_feat(self, input_data):
        input_data = input_data.squeeze(1)
        # dict_ = self.model(input_data, mask=False, features_only=True)
        # # 使用 extract_features 替代直接调用 self.model，使用 output_layer 参数
        # dict_ = self.model.extract_features(
        #     input_data, 
        #     padding_mask=None, 
        #     mask=False, 
        #     output_layer=self.n_layers  # <--- 使用 output_layer
        # )
        # 在这里显式传入 layer 参数，强制 fairseq 输出直到 n_layers 的中间特征
        dict_ = self.model(
            input_data, 
            mask=False, 
            features_only=True, 
            layer=self.n_layers  # <--- 新增此参数
        )
        #print(dict_.keys())
        x, layerresult = dict_['x'], dict_['layer_results']
        return torch.stack([t[0].permute(1,0,2) if isinstance(t, tuple) else t for t in layerresult[:self.n_layers]], dim=1)

    def freeze_feature_extraction(self):
        """Freezes the feature extraction layers of the base SSL model."""
        for param in self.model.feature_extractor.parameters():
            param.requires_grad = False

    def freeze_model(self):
        for param in self.model.parameters():
            param.requires_grad = False



class CrossFusionAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, query_feat, context_feat):
        """
        query_feat: [B, T1, C] - 来自一个尺度
        context_feat: [B, T2, C] - 来自另一个尺度
        """
        attn_output, _ = self.attn(query=query_feat, key=context_feat, value=context_feat)
        x = self.norm(query_feat + attn_output)
        x_ffn = self.ffn(x)
        return self.norm2(x + x_ffn)

class MultiScaleCrossFusion(nn.Module):
    def __init__(self, dim=128, num_heads=8):
        super().__init__()
        self.cross_12 = CrossFusionAttention(dim, num_heads)  # scale1 ← scale2
        self.cross_13 = CrossFusionAttention(dim, num_heads)  # scale1 ← scale3
        #self.cross_21 = CrossFusionAttention(dim, heads)  # scale2 ← scale1
        #self.cross_23 = CrossFusionAttention(dim, heads)  # scale2 ← scale3

    def forward(self, s1, s2, s3):
        # s1: 高分辨率（如原始），s2: 中等，s3: 低分辨率
        s1_fused = self.cross_12(s1, s2)
        s1_fused = self.cross_13(s1_fused, s3)

        #s2_fused = self.cross_21(s2, s1)
        #s2_fused = self.cross_23(s2_fused, s3)

        # s3 可选做类似操作，也可以直接保留
        return s1_fused

class MultiLayerFPN(nn.Module):
    def __init__(self, n_layers, dim=128, num_heads=8):
        super(MultiLayerFPN, self).__init__()
        self.fpn_blocks = nn.ModuleList([
            StridedSelfAttention(dim=dim, num_heads=num_heads) for _ in range(n_layers)
        ])

    def forward(self, features):
        """
        输入: features of shape (B, n_layers, T, C)
        输出: list of processed features, each of shape (B, T//2, C)
        """
        outputs = []
        for i, fpn in enumerate(self.fpn_blocks):
            x = features[:, i, :, :]          # (B, T, C)
            out = fpn(x)                      # (B, T//2, C)
            outputs.append(out)
        return torch.stack(outputs, dim=1)    # list of tensors

class CrossAttentionFusion(nn.Module):
    def __init__(self, dim=128, num_heads=4):
        super().__init__()
        self.norm_x = LayerNorm(dim)
        self.norm_cross = LayerNorm(dim)
        self.cross_attn = MultiHeadAttention(d_model=dim,n_head=num_heads)
        self.linear_proj = nn.Linear(dim, dim)  # optional projection
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, cross):
        """
        x: 本任务的特征 [B, T, C]
        cross: 另一任务的特征 [B, T, C]
        """
        x_norm = self.norm_x(x)
        cross_norm = self.norm_cross(cross)
        
        # Cross-Attention: x attends to cross
        attn_out = self.cross_attn(x_norm, cross_norm, cross_norm)
        
        # 可选线性映射 + 残差
        out = x + self.dropout(self.linear_proj(attn_out))
        return out
    
class CrossScaleAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.attn1 = MultiHeadAttention(d_model=dim,n_head=num_heads)
        self.attn2 = MultiHeadAttention(d_model=dim,n_head=num_heads)
        self.attn3 = MultiHeadAttention(d_model=dim,n_head=num_heads)
        self.attn4 = MultiHeadAttention(d_model=dim,n_head=num_heads)
        self.norm = LayerNorm(d_model=dim)

    def forward(self, f1, f2, f3, f4):
        # f1, f2, f3: [B, T, C]
        # 以 f1 为 Query，其他两个为 Key, Value
        o1 = self.attn1(f1, f2, f2)  # f1 attends to f2
        o2 = self.attn2(f2, f3, f3)  # f2 attends to f3
        o3 = self.attn3(f3, f4, f4)  # f3 attends to f4
        o4 = self.attn4(f4, f1, f1)  # f4 attends to f1

        # 加权融合 + 残差
        fused1 = self.norm(f1 + o1)
        fused2 = self.norm(f2 + o2)
        fused3 = self.norm(f3 + o3)
        fused4 = self.norm(f4 + o4)

        # 平均池化融合
        pooled = (fused1.mean(dim=1) + fused2.mean(dim=1) + fused3.mean(dim=1) + fused4.mean(dim=1)) / 4
        return pooled  # [B, C]
    
class StridedSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8, stride=2):
        super().__init__()
        self.stride = stride
        self.attn = MultiHeadAttention(d_model=dim,n_head=num_heads)

    def forward(self, x):
        # x: [B, T, C]
        x_q = x[:, ::self.stride, :]  # Query 使用下采样后的时间步
        x_kv = x                      # Key 和 Value 用完整序列
        out = self.attn(x_q, x_kv, x_kv)
        return out  # shape: [B, T/stride, C]

class DownsampleTransformer(nn.Module):
    def __init__(self, dim, num_heads=8, stride=2):
        super().__init__()
        self.stride = stride
        self.attn = MultiHeadAttention(d_model=dim,n_head=num_heads)
        self.tranformer = PerScaleTransformer(dim=128,n_encoder=2,transformer_hidden=4*128)

    def forward(self, x):
        # x: [B, T, C]
        x_q = x[:, ::self.stride, :]  # Query 使用下采样后的时间步
        x_kv = x                      # Key 和 Value 用完整序列
        out = self.attn(x_q, x_kv, x_kv)
        out = self.tranformer(out)
        return out  # shape: [B, T/stride, C]

class AudioFakeClassifier(nn.Module):
    def __init__(self, dim=128, num_classes=2):
        super().__init__()
        self.fusion = CrossScaleAttentionFusion(dim=dim)
        self.classifier = nn.Sequential(
            nn.Linear(dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, f1, f2, f3, f4):
        x = self.fusion(f1, f2, f3, f4)  # [B, C]
        return self.classifier(x)   # [B, num_classes]

class Model(nn.Module):
    """多任务主模型：同时输出 spoof 与 emotion 两个任务结果。"""
    
    def __init__(
        self,
        device='cuda',
        transformer_hidden=660,
        sample_rate: int = 16000,
        init_basis=None,
        ssl_checkpoint_path: str = None,
    ):
        super(Model, self).__init__()
        self.n_layers = 24
        self.overlapping_layers = 4
        self.ssl = SSLModel(self.n_layers, checkpoint_path=ssl_checkpoint_path)
        self.proj = nn.Linear(1024, 128)
        self.weight = nn.Parameter(torch.ones(self.n_layers // 2 + self.overlapping_layers))
        self.layer_norm_f0 = nn.BatchNorm2d(num_features=self.n_layers // 2 + self.overlapping_layers) 
        self.fpn_layer1 = DownsampleTransformer(dim=128,num_heads=8,stride=2)
        self.fpn_layer2 = DownsampleTransformer(dim=128,num_heads=8,stride=2)
        self.fpn_layer3 = DownsampleTransformer(dim=128,num_heads=8,stride=2)
        
        self.transformer_f0 = PerScaleTransformer(dim=128,n_encoder=2,transformer_hidden=4*128)

        self.fusion = AudioFakeClassifier(dim=128,num_classes=2) 

        self.proj_emo = nn.Linear(1024, 128)
        self.weight_emo = nn.Parameter(torch.ones(self.n_layers // 2 + self.overlapping_layers))
        self.layer_norm_f0_emo = nn.BatchNorm2d(num_features=self.n_layers // 2 + self.overlapping_layers) 
        self.fpn_layer1_emo = DownsampleTransformer(dim=128,num_heads=8,stride=2)
        self.fpn_layer2_emo = DownsampleTransformer(dim=128,num_heads=8,stride=2)
        self.fpn_layer3_emo = DownsampleTransformer(dim=128,num_heads=8,stride=2)
        
        self.transformer_f0_emo = PerScaleTransformer(dim=128,n_encoder=2,transformer_hidden=4*128)

        self.fusion_emo = AudioFakeClassifier(dim=128,num_classes=5) 

        self.cross_attn_fake_f2 = CrossAttentionFusion(dim=128, num_heads=4)
        self.cross_attn_emo_f2 = CrossAttentionFusion(dim=128, num_heads=4)

    def forward(self, x):  
        # Shared SSL features: [B, n_layers, T, 1024]
        x = self.ssl.extract_feat(x)
        mid = self.n_layers // 2
        # Split half-overlapped layers for spoof and emotion branches.
        front_half = x[:, :mid + self.overlapping_layers, :200, :]
        front_half = self.proj(front_half)
        back_half = x[:, mid - self.overlapping_layers:, :200, :]
        back_half = self.proj_emo(back_half)


        # spoof 分支：层加权 -> 多尺度建模 -> 交叉增强 -> 分类
        fake_f0 = self.layer_norm_f0(front_half)
        norm_weights_f0 = F.softmax(self.weight, dim=-1)
        fake_f0 = (fake_f0 * norm_weights_f0.view(-1, 1, 1)).sum(dim=1)
        fake_f0 = self.transformer_f0(fake_f0)

        fake_f1 = self.fpn_layer1(fake_f0)
        fake_f2 = self.fpn_layer2(fake_f1)
        fake_f3 = self.fpn_layer3(fake_f2)

    



        # emotion 分支：与 spoof 分支同构，但输出类别数不同
        emo_f0 = self.layer_norm_f0_emo(back_half)
        norm_weights_f0_emo = F.softmax(self.weight_emo, dim=-1)
        emo_f0 = (emo_f0 * norm_weights_f0_emo.view(-1, 1, 1)).sum(dim=1)
        emo_f0 = self.transformer_f0_emo(emo_f0)

        emo_f1 = self.fpn_layer1_emo(emo_f0)
        emo_f2 = self.fpn_layer2_emo(emo_f1)
        emo_f3 = self.fpn_layer3_emo(emo_f2)
        


        # 双向跨任务交互：利用另一分支高层语义增强当前分支特征
        fake_f3_enhanced = self.cross_attn_fake_f2(fake_f3, emo_f3)
        emo_f3_enhanced = self.cross_attn_emo_f2(emo_f3, fake_f3)

        # Multi-task heads:
        # - fake: spoof/bonafide logits
        # - emo: 5-class emotion logits
        fake = self.fusion(fake_f0, fake_f1, fake_f2, fake_f3_enhanced)
        emo = self.fusion_emo(emo_f0, emo_f1, emo_f2, emo_f3_enhanced)
        return fake, emo
                