"""Regression student network."""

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


class RegressionHead(nn.Module):
    """Map the fused multimodal sequence to a sentiment score in [-3, 3]."""

    def __init__(self, sequence_length: int, feature_dim: int, dropout: float) -> None:
        super().__init__()
        self.BinaryHead = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(sequence_length * feature_dim, 4096),
            nn.BatchNorm1d(4096),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(4096, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.BinaryHead(inputs)


class Student(nn.Module):
    """Regression student initialized from the teacher backbone."""

    def __init__(self, config: dict, dropout: float) -> None:
        super().__init__()
        self.BaseNetwork = BaseNetwork(config)
        self.regressionHead = RegressionHead(
            sequence_length=config["w_len"],
            feature_dim=config["hidden_size"] * 3,
            dropout=dropout,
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
        features = self.BaseNetwork(
            input_ids,
            input_mask,
            my_mask,
            segment_ids,
            visual_embedding,
            audio_embedding,
        )
        return self.regressionHead(features)

