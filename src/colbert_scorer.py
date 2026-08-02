# colbert_scorer.py  — ColBERT-style late-interaction scorer, matched-backbone
import torch, torch.nn as nn, string
from transformers import AutoModel, AutoTokenizer

class ColBERTScorer(nn.Module):
    """
    Late-interaction (MaxSim) scorer, faithful to ColBERT SIGIR'20 §3.2-3.3.
    Same backbone as HypLink (default PubMedBERT) so the ladder isolates the SCORER.
    """
    def __init__(self, backbone="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
                 dim=128, query_maxlen=32, doc_maxlen=64,
                 mask_augment=True, similarity="cosine"):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(backbone)
        self.bert = AutoModel.from_pretrained(backbone)
        self.proj = nn.Linear(self.bert.config.hidden_size, dim, bias=False)  # → dim m
        self.query_maxlen = query_maxlen
        self.doc_maxlen = doc_maxlen
        self.mask_augment = mask_augment
        self.similarity = similarity

        # [Q] / [D] marker tokens (§3.2). Reuse [unused0]/[unused1] if present, else add.
        self.Q_marker_id = self.tok.convert_tokens_to_ids("[unused0]")
        self.D_marker_id = self.tok.convert_tokens_to_ids("[unused1]")
        if self.Q_marker_id == self.tok.unk_token_id:  # PubMedBERT has no [unused*]
            self.tok.add_special_tokens({"additional_special_tokens": ["[Q]", "[D]"]})
            self.bert.resize_token_embeddings(len(self.tok))
            self.Q_marker_id = self.tok.convert_tokens_to_ids("[Q]")
            self.D_marker_id = self.tok.convert_tokens_to_ids("[D]")

        # doc-side punctuation filtering (§3.2)
        self.punct_ids = {self.tok.convert_tokens_to_ids(c) for c in string.punctuation}
        self.punct_ids.discard(self.tok.unk_token_id)

    def _encode(self, texts, marker_id, maxlen, is_query):
        # prepend marker right after [CLS]: "[CLS] [Q]/[D] text ..."
        enc = self.tok(texts, padding="max_length" if (is_query and self.mask_augment) else True,
                       truncation=True, max_length=maxlen, return_tensors="pt")
        ids, mask = enc.input_ids.to(self.proj.weight.device), enc.attention_mask.to(self.proj.weight.device)
        ids[:, 1] = marker_id  # overwrite position 1 (after [CLS]) with the marker

        if is_query and self.mask_augment:
            # query augmentation: pad positions become [MASK], attended to (§3.2, ablation [C])
            padpos = mask == 0
            ids[padpos] = self.tok.mask_token_id
            mask[padpos] = 1

        out = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        emb = self.proj(out)                       # [B, L, dim]

        keep = mask.bool()
        if not is_query:                           # filter punctuation on the doc side
            punct = torch.zeros_like(ids, dtype=torch.bool)
            for pid in self.punct_ids:
                punct |= (ids == pid)
            keep &= ~punct

        emb = torch.nn.functional.normalize(emb, dim=-1)   # L2-norm → dot == cosine
        emb = emb * keep.unsqueeze(-1)             # zero-out non-kept tokens
        return emb, keep                            # [B, L, dim], [B, L]

    def encode_query(self, texts):  return self._encode(texts, self.Q_marker_id, self.query_maxlen, True)
    def encode_doc(self,   texts):  return self._encode(texts, self.D_marker_id, self.doc_maxlen,   False)

    @staticmethod
    def maxsim(Q, Qmask, D, Dmask):
        """
        Q: [nq, dim]  one query's token embeddings (kept tokens only, or masked)
        D: [C, ld, dim] candidate concept token embeddings ; Dmask: [C, ld]
        returns: [C] MaxSim scores.  Sum over query tokens of max over doc tokens.
        """
        # sim[c, i, j] = Q_i . D_c_j
        sim = torch.einsum("id,cjd->cij", Q, D)          # [C, nq, ld]
        sim = sim.masked_fill(~Dmask.bool().unsqueeze(1), -1e4)
        maxes = sim.max(dim=2).values                     # [C, nq]  best doc token per query token
        return maxes.sum(dim=1)                            # [C]      sum over query tokens