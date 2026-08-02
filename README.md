# HypLink: Text-conditioned Retrieval for Mention-free Biomedical Entity Linking

Anonymous code release for the paper submission. HypLink adapts the Hypencoder
architecture to mention-free biomedical entity linking: an input text generates a
small text-conditioned network (the q-net) that scores every concept in a
knowledge base directly, with no mention detection or span supervision.

## Layout
- `hypencoder_cb/` — model package (q-net / hyper-head, losses). Install with `pip install -e .`
- `src/` — training, evaluation, baselines, scoring. Run scripts from inside `src/` (flat imports).
- `data_prep/` — scripts to build datasets from their raw (licensed) sources.

## Setup
    pip install -r requirements.txt
    pip install -e .
    python -m spacy download en_core_sci_lg      # scispaCy baseline (optional)
    python -c "import nltk; nltk.download('punkt')"

## Data
We cannot redistribute UMLS / MedMentions / BC5CDR / AIDA / WikiMed. Obtain each
from its source (UMLS requires a UTS license), then build processed splits with
the `data_prep/` scripts (see each script's --help), e.g.:

    python data_prep/prepare_data.py --raw_medmentions data/raw/medmentions --raw_umls data/raw/umls --out_dir data/processed
    python data_prep/build_full_umls_entities.py    # 2.7M-concept inventory

## Reproduce

Train HypLink (Table 1):

    cd src
    python train_2.py --level sentence --model_name <pubmedbert_init> \
      --train_path ../data/processed/sentence/train.jsonl \
      --dev_path   ../data/processed/sentence/dev.jsonl \
      --entity_path ../data/processed/entities/canonical_enriched.jsonl \
      --output_dir ../outputs --experiment_name hyplink_sentence \
      --epochs 100 --batch_size 4 --no_wandb

`build_hypencoder_pubmedbert.py` constructs a PubMedBERT-initialised Hypencoder
checkpoint to pass as --model_name.

Evaluate (Table 1): `eval.py` (task inventory) and `eval_fullumls_resumable.py` (full UMLS, 2.7M).

Baselines (Table 1):
- Bi-encoder: `train_pubmedbert_biencoder.py`; eval via `eval_colbert_variants.py`
- ColBERT / single-vector: `train_colbert.py` / `train_colbert_singlevec.py`; eval `eval_colbert_variants.py`
- NER+SapBERT+cross-encoder: `run_ner.py` -> SapBERT candidates -> `train_crossencoder.py` / `rerank_crossencoder_ce.py`
- scispaCy: `run_scispacy.py`   ;   KRISSBERT: `run_krissbert.py`

GET (generative, Tables 1 & 3): trained/decoded with the GROOV repo (Du et al. 2022;
Simig et al. 2022); score its predictions here with `evaluate_get_sentence.py`.

XMC (PLM-ICD, Table 1): external PLM-ICD repo (Huang et al. 2022); convert MedMentions
to its format, train/infer there, then map predicted codes to CUIs for scoring.

Efficiency (Appendix): `benchmark_speed.py`.

## Notes
- Trained NER weights and model checkpoints are withheld for anonymity and will be released on acceptance.
- wandb logging is optional; pass --no_wandb.

## Attribution
The `hypencoder_cb/` package is adapted from the original Hypencoder
implementation (Killingback et al., 2025), available at
https://github.com/jfkback/hypencoder-paper, with modifications for
text-conditioned mention-free biomedical entity linking. Please refer to and
cite the original work; its license governs that portion of the code.
