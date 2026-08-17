# Model architecture

VGLoop has two conceptual stages.

## Stage I: contact-map imputation

Stage I uses a graph autoencoder-style model to refine sparse contacts. In the active `mes_imputed` public workflow, the Stage-II loop caller consumes imputed 10-kb contacts. The hPFC raw workflow is retained only as an optional commented template; when reactivated, it skips Stage-I imputation and feeds raw 10-kb contacts into Stage II.

## Stage II: loop calling

Stage II builds chromatin graphs at 10-kb resolution and scores candidate loop edges using graph neural network encoders/decoders implemented in `vgloop/model.py` and `vgloop/loopcalling.py`.

## Feature modes

The active public profile defaults to `seq_kmer_motif`, which combines sequence embeddings, k-mer features, and motif features. Other historical ablations are retained in provenance but should be documented and tested before being advertised as public API.
