# -*- coding: utf-8 -*-
"""
precompute_seq_embedding.py
===========================

Precompute DNA sequence embeddings for Hi-C bins.

Output:
    seq_cache_dir/
        chr1.pt
        chr2.pt
        ...
        chr19.pt
"""

import os
import torch
from pyfaidx import Fasta
from seq_embed import SequenceEmbeddingCore

############################################
# CONFIG (你只需要改这里)
############################################

# FASTA_PATH = "/public/home/hpc254793002/data/mES/bulk_hic_fastq/mm10.fa"
FASTA_PATH = "/public/home/hpc254793002/data/HPFC/bulk_fastq/hg19.fa"
#SEQ_CACHE_DIR = "/public/home/hpc254793002/VGNAE_CNN_MES/data/mES/seq_embedding_cache"
SEQ_CACHE_DIR = "/public/home/hpc254793002/VGNAE_CNN_MES/data/hpfc/seq_embedding_cache"

CHROMS = [f"chr{i}" for i in range(1, 20)]
RESOLUTION = 10000

EMBED_DIM = 128
ENCODER_TYPE = "cnn"   # "cnn" or "onehot"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

############################################
# MAIN
############################################

def main():
    os.makedirs(SEQ_CACHE_DIR, exist_ok=True)

    print(f"[INFO] Loading genome FASTA: {FASTA_PATH}")
    genome = Fasta(FASTA_PATH)

    print(f"[INFO] Initializing sequence encoder ({ENCODER_TYPE})")
    encoder = SequenceEmbeddingCore(
        embed_dim=EMBED_DIM,
        encoder_type=ENCODER_TYPE,
    ).to(DEVICE)
    encoder.eval()

    for chrom in CHROMS:
        print(f"\n[INFO] Processing {chrom}")

        seq = genome[chrom][:].seq.upper()
        chr_len = len(seq)
        num_bins = (chr_len + RESOLUTION - 1) // RESOLUTION

        embeddings = []

        for i in range(num_bins):
            start = i * RESOLUTION
            end = min(start + RESOLUTION, chr_len)

            window = seq[start:end]
            if len(window) < RESOLUTION:
                window += "N" * (RESOLUTION - len(window))

            with torch.no_grad():
                emb = encoder.embed_sequence(window)
                embeddings.append(emb.cpu())

        emb_tensor = torch.stack(embeddings, dim=0)

        out_path = os.path.join(SEQ_CACHE_DIR, f"{chrom}.pt")
        torch.save(emb_tensor, out_path)

        print(
            f"[OK] {chrom}: saved {emb_tensor.shape} -> {out_path}"
        )

    print("\n[DONE] All sequence embeddings precomputed.")


if __name__ == "__main__":
    main()
