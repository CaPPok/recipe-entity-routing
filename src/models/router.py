"""One sentence-level selector shared by all four loss variants."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.data.io import TYPE_NAMES


class TypeRouter(nn.Module):
    def __init__(self, cfg, vocab_size, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cfg["embedding"], padding_idx=pad_id)
        self.gru = nn.GRU(cfg["embedding"], cfg["hidden"], batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(2 * cfg["hidden"], len(TYPE_NAMES)))

    def forward(self, batch):
        device = self.embedding.weight.device
        lengths = batch["attention_mask"].sum(1).cpu()
        token_vectors = self.embedding(batch["input_ids"].to(device))
        packed = pack_padded_sequence(token_vectors, lengths, batch_first=True, enforce_sorted=False)
        sequence, _ = self.gru(packed)
        states, _ = pad_packed_sequence(sequence, batch_first=True)
        keep = (batch["text_mask"] & batch["ownership_mask"]).to(device).unsqueeze(-1)
        # Aggregate once per sentence regardless of overlapping windows.
        owner = batch["window_to_sentence"].to(device)
        total = states.new_zeros(len(batch["sentence_id"]), states.size(-1))
        total.index_add_(0, owner, (states * keep).sum(1))
        counts = states.new_zeros(len(total), 1)
        counts.index_add_(0, owner, keep.sum(1).to(states.dtype))
        return self.head(total / counts.clamp_min(1))


def choose(probabilities, threshold):
    selected = probabilities >= threshold
    # argmax is already in every nonempty selection. Ties use the first index.
    return selected.scatter(1, probabilities.argmax(1, keepdim=True), True)


def objective(logits, targets, known, weights, cost):
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=weights, reduction="none")
    presence = (bce * known).sum() / known.sum().clamp_min(1)
    active = known.any(1)
    penalty = (logits.sigmoid().mean(1) * active).sum() / active.sum().clamp_min(1)
    return presence + cost * penalty
