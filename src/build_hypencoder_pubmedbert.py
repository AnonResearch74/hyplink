#!/usr/bin/env python3
"""
build_hypencoder_pubmedbert.py — Initialise a fresh Hypencoder with PubMedBERT weights.

The default Hypencoder (jfkback/hypencoder.6_layer) uses bert-base-uncased that
was further trained on MS MARCO for retrieval. This script builds a Hypencoder
that uses PubMedBERT (biomedical MLM pretraining) as the backbone instead.

The hypernet weights (query encoder converter layers) are randomly initialised
either way — this is standard for Hypencoder.

What gets transferred:
  - PubMedBERT encoder weights → BERT layers in Hypencoder
What stays random:
  - Hypernet converter layers (query→scoring function)

After this script, you have a fresh checkpoint ready to train on MedMentions
exactly like the default Hypencoder. No code changes needed — just use it as
a normal initial checkpoint with train_2.py.

Quick sanity test:
    python3 src/experiments/build_hypencoder_pubmedbert.py \\
        --output_dir outputs/models/hypencoder_pubmedbert_init \\
        --base_model microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext \\
        --test_inference

Run normal training afterwards:
    python3 src/train_2.py \\
        --level sentence \\
        --model_name outputs/models/hypencoder_pubmedbert_init \\
        --train_path  data/processed/sentence/train.jsonl \\
        --dev_path    data/processed/sentence/dev.jsonl \\
        --entity_path data/processed/entities/canonical_enriched.jsonl \\
        --output_dir  outputs/models/hypencoder_sentence_pubmedbert \\
        --experiment_name hypencoder_sentence_pubmedbert \\
        --epochs 100
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from hypencoder_cb.modeling.hypencoder import (
    HypencoderDualEncoder,
    HypencoderDualEncoderConfig,
)

# ============================================================
# CLI
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument("--output_dir", required=True,
                    help="Where to save the new Hypencoder checkpoint.")
parser.add_argument("--base_model",
                    default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
                    help="HuggingFace model name to use as backbone. "
                         "Default: PubMedBERT abstract+fulltext.")
parser.add_argument("--template_model",
                    default="jfkback/hypencoder.6_layer",
                    help="Template Hypencoder to copy architecture/config from.")
parser.add_argument("--test_inference", action="store_true",
                    help="Run a quick forward pass after building, to verify "
                         "the model works.")
args = parser.parse_args()

OUT_DIR = Path(args.output_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"\nBase model       : {args.base_model}")
print(f"Template model   : {args.template_model}")
print(f"Output           : {OUT_DIR}\n")

# ============================================================
# Build new config — same as Hypencoder template but with new backbone
# ============================================================
print("[1/4] Loading template Hypencoder config...")
config = HypencoderDualEncoderConfig.from_pretrained(args.template_model)

print(f"  Template uses: {config.passage_encoder_kwargs['model_name_or_path']}")

# Swap the backbone
config.passage_encoder_kwargs["model_name_or_path"] = args.base_model
config.query_encoder_kwargs["model_name_or_path"]   = args.base_model

print(f"  Swapped to:    {args.base_model}")

# ============================================================
# Initialise model — this will download PubMedBERT and use it
# as the BERT inside the Hypencoder architecture
# ============================================================
print("\n[2/4] Initialising Hypencoder with new backbone...")
print("  (This will download PubMedBERT if not cached)")

model = HypencoderDualEncoder(config)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Model initialised — {n_params:,} params")
print(f"  shared_encoder: {model.config.shared_encoder}")

# ============================================================
# Save the new Hypencoder checkpoint
# ============================================================
print(f"\n[3/4] Saving to {OUT_DIR}...")
model.save_pretrained(str(OUT_DIR))

# Save the matching tokenizer (must be PubMedBERT's tokenizer, not BERT's)
tokenizer = AutoTokenizer.from_pretrained(args.base_model)
tokenizer.save_pretrained(str(OUT_DIR))
print("  Saved model + tokenizer.")

# ============================================================
# Optional: run a quick forward pass to verify it works
# ============================================================
if args.test_inference:
    print("\n[4/4] Running inference test...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    test_query   = "the patient had cystic fibrosis with Pseudomonas infection"
    test_passage = "Cystic Fibrosis | A hereditary disorder affecting the lungs."

    q_inputs = tokenizer([test_query], return_tensors="pt", padding=True,
                          truncation=True, max_length=128)
    p_inputs = tokenizer([test_passage], return_tensors="pt", padding=True,
                          truncation=True, max_length=256)

    # Hypencoder only accepts input_ids + attention_mask
    q_inputs = {k: v.to(device) for k, v in q_inputs.items()
                if k in {"input_ids", "attention_mask"}}
    p_inputs = {k: v.to(device) for k, v in p_inputs.items()
                if k in {"input_ids", "attention_mask"}}

    with torch.no_grad():
        q_out = model.query_encoder(**q_inputs)
        p_out = model.passage_encoder(**p_inputs)

        # Hypencoder scoring: query produces a function, applied to passage embedding
        q_net  = q_out.representation
        p_emb  = p_out.representation
        score  = q_net(p_emb.unsqueeze(1)).squeeze(-1).squeeze(-1)

    print(f"  Test query:   '{test_query}'")
    print(f"  Test passage: '{test_passage}'")
    print(f"  Score:        {score.item():.4f}")
    print("  ✓ Forward pass successful!")

# ============================================================
# Print info file
# ============================================================
info = {
    "base_model":     args.base_model,
    "template_model": args.template_model,
    "n_params":       n_params,
    "note": "Hypencoder initialised with PubMedBERT backbone. "
            "Hypernet (query encoder converter) randomly initialised. "
            "Use as --model_name in train_2.py for full Hypencoder training."
}
with open(OUT_DIR / "init_info.json", "w") as f:
    json.dump(info, f, indent=2)

print(f"\n{'='*60}")
print(f"DONE — checkpoint ready at {OUT_DIR}")
print(f"{'='*60}")
print(f"\nNext step: train it like a normal Hypencoder by passing")
print(f"  --model_name {OUT_DIR}")
print(f"to train_2.py.\n")
