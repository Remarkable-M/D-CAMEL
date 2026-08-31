"""MambaFormer backbone used by the teacher and student models."""

import torch
from mamba_ssm import Mamba
from torch import nn

from .layers.agent_attention import Cross_AgentAttention


class MambaFormerBlock(nn.Module):
    """Cross-agent attention followed by a residual Mamba block."""

    def __init__(self, dim: int, d_state: int = 32, d_conv: int = 4) -> None:
        super().__init__()
        self.cross_agentAttn = Cross_AgentAttention(dim=dim, num_patches=81)
        self.input_mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv)

    def forward(self, text_features: torch.Tensor, context_features: torch.Tensor) -> torch.Tensor:
        attended = self.cross_agentAttn(text_features, context_features, 9, 9)
        fused = attended + text_features
        return self.input_mamba(fused) + fused


class MambaFormer(nn.Module):
    """A stack of MambaFormer blocks for one cross-modal pair."""

    def __init__(
        self,
        dim: int,
        text_length: int = 81,
        context_length: int = 81,
        depth: int = 4,
        d_state: int = 32,
        d_conv: int = 4,
    ) -> None:
        super().__init__()
        self.norm = nn.BatchNorm1d(text_length)
        self.norm1 = nn.BatchNorm1d(context_length)
        self.layers = nn.ModuleList(
            MambaFormerBlock(dim=dim, d_state=d_state, d_conv=d_conv)
            for _ in range(depth)
        )
        self.outhead = nn.Sequential(
            nn.BatchNorm1d(text_length),
            nn.Linear(dim, dim),
            nn.Softmax(dim=-1),
        )

    def forward(self, text_input: torch.Tensor, context_input: torch.Tensor) -> torch.Tensor:
        text_features = self.norm(text_input)
        context_features = self.norm1(context_input)
        for layer in self.layers:
            text_features = layer(text_features, context_features)
        return self.outhead(text_features)


class UnimodalGatedFusion(nn.Module):
    """Use one modality to gate another modality element-wise."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.fc = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, values: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc(context)) * values


class FinalModel(nn.Module):
    """Fuse text-visual and text-audio representations."""

    def __init__(self, dim_text: int, dim_image: int, dim_audio: int, heads: int) -> None:
        super().__init__()
        if not (dim_text == dim_image == dim_audio):
            raise ValueError("FinalModel requires equal projected dimensions for all modalities")
        if dim_text % heads != 0:
            raise ValueError("The projected dimension must be divisible by the number of heads")

        self.model_tv = MambaFormer(dim=dim_text, depth=4)
        self.model_ta = MambaFormer(dim=dim_text, depth=6)
        self.t_v_gate = UnimodalGatedFusion(dim_text)
        self.t_a_gate = UnimodalGatedFusion(dim_text)
        self.Agent_fusion = Cross_AgentAttention(dim=dim_text, num_patches=81)

    def forward(
        self,
        text_input: torch.Tensor,
        image_input: torch.Tensor,
        audio_input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_tv = self.model_tv(text_input, image_input)
        out_ta = self.model_ta(text_input, audio_input)
        out_tv = self.t_v_gate(out_tv, text_input)
        out_ta = self.t_a_gate(out_ta, text_input)
        fused = self.Agent_fusion(out_ta, out_tv, 9, 9)
        return out_tv, out_ta, fused

