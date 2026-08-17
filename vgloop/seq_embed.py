# -*- coding: utf-8 -*-
"""
seq_embed.py
============

Sequence embedding utilities for Hi-C graph nodes.

This module provides TWO clearly separated components:

1) SequenceEmbeddingCore
   - Pure DNA sequence -> embedding model
   - Used ONLY for OFFLINE precomputation
   - Reads no graphs, no FASTA slicing logic here

2) SequenceEmbedding (torch_geometric Transform)
   - Lightweight transform
   - ONLY loads precomputed embeddings from disk
   - Concatenates them to node features

Design goal:
------------
FASTA -> (ONCE) -> chr*.pt
chr*.pt -> (EVERY fold / run / epoch) -> graph.x

This avoids recomputation and guarantees reproducibility.
"""

import os
import torch
import torch.nn as nn
from torch_geometric.transforms import BaseTransform


# Public, versioned definition of the sequence-derived input.  Changing any
# value below creates a new feature version and requires regenerating the cache.
SEQUENCE_FEATURE_SPEC_VERSION = "vgloop-seq-v1"
BIN_SIZE_BP = 10_000
ONE_HOT_CHANNELS = ("A", "C", "G", "T")
UNKNOWN_BASE_POLICY = "all-zero"  # N and every non-ACGT character -> [0,0,0,0]
RIGHT_EDGE_PADDING = "right-pad-with-N-to-full-bin"


def sequence_feature_spec(embed_dim: int = 128) -> dict:
    """Return the machine-readable definition of the offline feature."""
    return {
        "spec_version": SEQUENCE_FEATURE_SPEC_VERSION,
        "coordinate_system": "zero-based-half-open",
        "bin_size_bp": BIN_SIZE_BP,
        "bin_origin_bp": 0,
        "bin_order": "increasing-genomic-coordinate",
        "right_edge_padding": RIGHT_EDGE_PADDING,
        "sequence_case": "uppercase",
        "one_hot_channels": list(ONE_HOT_CHANNELS),
        "one_hot_mapping": {
            "A": [1, 0, 0, 0],
            "C": [0, 1, 0, 0],
            "G": [0, 0, 1, 0],
            "T": [0, 0, 0, 1],
            "other": [0, 0, 0, 0],
        },
        "unknown_base_policy": UNKNOWN_BASE_POLICY,
        "reverse_complement_augmentation": False,
        "strand_reorientation": False,
        "input_dtype": "torch.float32",
        "encoder": {
            "training_status": "untrained-fixed-random-projection",
            "conv1": {"in": 4, "out": 32, "kernel": 7, "stride": 1,
                      "padding": 3, "dilation": 1, "bias": True},
            "activation1": "ReLU",
            "conv2": {"in": 32, "out": 64, "kernel": 7, "stride": 1,
                      "padding": 3, "dilation": 1, "bias": True},
            "activation2": "ReLU",
            "pool": "AdaptiveAvgPool1d(1)",
            "projection": {"in": 64, "out": int(embed_dim), "bias": True},
            "output_activation": None,
        },
        "embedding_dim": int(embed_dim),
    }


############################################
# One-hot encoding helper
############################################

def dna_one_hot(seq: str) -> torch.Tensor:
    """
    Convert DNA string into one-hot encoding.

    Args
    ----
    seq : str
        DNA sequence (A/C/G/T/N)

    Returns
    -------
    Tensor of shape [L, 4]
    """
    # Enforce the published rule here as well as in the FASTA preprocessor so
    # direct callers cannot silently encode lowercase bases as unknown.
    seq = seq.upper()
    mapping = {base: i for i, base in enumerate(ONE_HOT_CHANNELS)}

    L = len(seq)
    out = torch.zeros(L, 4, dtype=torch.float32)

    for i, base in enumerate(seq):
        if base in mapping:
            out[i, mapping[base]] = 1.0

    return out


############################################
# CNN encoder (used only offline)
############################################

class SeqCNNEncoder(nn.Module):
    """
    Simple 1D CNN encoder.

    Input:
        one-hot sequence [L, 4]

    Output:
        embedding vector [embed_dim]
    """

    def __init__(self, embed_dim: int = 128):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args
        ----
        x : Tensor, shape [L, 4]

        Returns
        -------
        Tensor, shape [embed_dim]
        """
        # [L, 4] -> [1, 4, L]
        x = x.transpose(0, 1).unsqueeze(0)
        h = self.conv(x)
        h = self.pool(h).squeeze(-1)
        h = self.fc(h)
        return h.squeeze(0)


############################################
# Core embedding model (OFFLINE ONLY)
############################################

class SequenceEmbeddingCore(nn.Module):
    def __init__(self, embed_dim=128, encoder_type="cnn", device=None):
        super().__init__()

        self.embed_dim = embed_dim
        self.encoder_type = encoder_type
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if encoder_type == "cnn":
            self.encoder = SeqCNNEncoder(embed_dim).to(self.device)
        else:
            self.encoder = None
    @torch.no_grad()
    def embed_sequence(self, seq: str) -> torch.Tensor:
        """
        Embed a single DNA sequence window.

        Args
        ----
        seq : str
            DNA sequence of length = resolution

        Returns
        -------
        Tensor of shape [embed_dim] on self.device
        """
        if self.encoder_type == "cnn":
            # one-hot on CPU -> move to device
            oh = dna_one_hot(seq).to(self.device)
            emb = self.encoder(oh)
            return emb
        else:
            raise NotImplementedError(
                "Only CNN encoder is supported in offline precomputation"
            )



############################################
# Graph Transform (LOAD ONLY)
############################################

class SequenceEmbedding(BaseTransform):
    """
    Torch-Geometric transform that attaches precomputed
    sequence embeddings to graph nodes.

    IMPORTANT:
    ----------
    - This class NEVER reads FASTA
    - This class NEVER runs CNN
    - It only loads .pt cache files

    Expected cache format:
    ----------------------
    seq_cache_dir/
        chr1.pt   -> [num_bins_chr1, embed_dim]
        chr2.pt
        ...
    """

    def __init__(
        self,
        seq_cache_dir: str,
        chroms,
        resolution: int = 10000,
        embed_dim: int = 128,
    ):
        super().__init__()

        self.seq_cache_dir = seq_cache_dir
        self.chroms = chroms
        self.resolution = resolution
        self.embed_dim = embed_dim

        self._cache = {}

    def _load_chrom_cache(self, chrom: str) -> torch.Tensor:
        if chrom not in self._cache:
            path = os.path.join(self.seq_cache_dir, f"{chrom}.pt")
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"[SequenceEmbedding] Missing cache file: {path}"
                )

            emb = torch.load(path, map_location="cpu")

            if emb.dim() != 2 or emb.size(1) != self.embed_dim:
                raise ValueError(
                    f"[SequenceEmbedding] Invalid shape for {chrom}: "
                    f"{tuple(emb.shape)}, expected (*, {self.embed_dim})"
                )

            self._cache[chrom] = emb

        return self._cache[chrom]

    def __call__(self, data):
        chrom = data.chrom_name
        num_nodes = data.num_nodes

        if num_nodes == 0:
            return data

        seq_emb_all = self._load_chrom_cache(chrom)

        if seq_emb_all.size(0) < num_nodes:
            raise RuntimeError(
                f"[SequenceEmbedding] Cache too short for {chrom}: "
                f"{seq_emb_all.size(0)} < {num_nodes}"
            )

        # EXACT bin alignment
        seq_feat = seq_emb_all[:num_nodes]

        if hasattr(data, "x") and data.x is not None:
            data.x = torch.cat([data.x, seq_feat], dim=1)
        else:
            data.x = seq_feat

        return data
