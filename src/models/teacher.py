"""Binary teacher network."""

import torch
from torch import nn

from .embedding import MultimodalEmbedding
from .mambaformer import FinalModel


class BaseNetwork(nn.Module):
    """Encode text, visual, and audio features with the shared backbone."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.embedding = MultimodalEmbedding(config)
        self.mambaformer = FinalModel(
            config["word_embedding_dim"],
            config["word_embedding_dim"],
            config["word_embedding_dim"],
            config["num_head"],
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        input_mask: torch.Tensor,
        my_mask: torch.Tensor,
        segment_ids: torch.Tensor,
        visual_embedding: torch.Tensor,
        audio_embedding: torch.Tensor,
    ) -> torch.Tensor:
        del my_mask  # Reserved for compatibility with the existing data interface.
        word_embedding, visual_embedding, audio_embedding = self.embedding(
            input_ids,
            input_mask,
            segment_ids,
            visual_embedding,
            audio_embedding,
        )
        out_tv, out_ta, fused = self.mambaformer(
            word_embedding,
            visual_embedding,
            audio_embedding,
        )
        return torch.cat((fused, out_tv, out_ta), dim=2)


class Lambda(nn.Module):
    """Wrap a tensor operation for use inside nn.Sequential."""

    def __init__(self, function) -> None:
        super().__init__()
        self.function = function

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.function(inputs)


class BinaryHead(nn.Module):
    """Pool the fused sequence and predict one binary logit."""

    def __init__(self, feature_dim: int, dropout: float) -> None:
        super().__init__()
        self.BinaryHead_Optimized_Pool = nn.Sequential(
            Lambda(lambda values: values.permute(0, 2, 1)),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(start_dim=1),
            nn.Linear(feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.BinaryHead_Optimized_Pool(inputs)) * 3.0


class Teacher_Binary(nn.Module):
    """Binary teacher used for training and student distillation."""

    def __init__(self, config: dict, dropout: float) -> None:
        super().__init__()
        self.BaseNetwork = BaseNetwork(config)
        self.BinaryHead = BinaryHead(config["hidden_size"] * 3, dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        input_mask: torch.Tensor,
        my_mask: torch.Tensor,
        segment_ids: torch.Tensor,
        visual_embedding: torch.Tensor,
        audio_embedding: torch.Tensor,
    ) -> torch.Tensor:
        features = self.BaseNetwork(
            input_ids,
            input_mask,
            my_mask,
            segment_ids,
            visual_embedding,
            audio_embedding,
        )
        return self.BinaryHead(features)

