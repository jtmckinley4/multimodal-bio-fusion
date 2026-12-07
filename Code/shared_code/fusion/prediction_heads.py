"""Prediction heads that can replace the TextCNN, to test whether it limits fusion.

Every BioLangFusion variant ends in the same TextCNN: convolutions over 3, 4 and 5 positions,
ReLU, a max over positions, and one linear layer (textcnn.py). The max keeps one value per
channel for the whole sequence, so a fused stream whose useful signal is spread over many
positions could be read poorly. The heads here change one part of that reading at a time,
following Mina Basirat's prediction-head plan of December 6, 2026:

    H0  TextCNN as published                         the reference
    H1  TextCNN with mean, mean + max, or attention  is max pooling the bottleneck?
        pooling in place of max
    H2  TextCNN with GELU in place of ReLU           does the activation matter?
    H4  mean over positions, then a small network    is the convolution needed at all?
    H5  a network per position, then K learned       distributed, complementary signal
        queries that each summarize the sequence
        (pooling by multihead attention), plus the
        plain mean of the input as a skip path

Each head takes the stream the TextCNN takes, (batch, positions, width) with a boolean mask
of real positions, and returns (batch, n_outputs). Padded positions never enter a pooled
value. A head's hidden size is the smallest that reaches the TextCNN's trainable parameter
count at the same input width and channel count, so a difference between heads is not a
difference in size. With a fused width of 600 and 100 channels the TextCNN holds 720,601
parameters, and the matched H5 has hidden size 224 at K = 4, which is the plan's own figure.

H5 is pooling by multihead attention from the Set Transformer (Lee et al., ICML 2019), with
a per-position network before it and the mean skip added by the plan. Its attention weights
describe the pooling and are not evidence of biological cause.

The shared trainer reaches a head through the model name: blf.build reads a name such as
'concat@attention_pooling' or 'unimodal:rna@mean_readout' and replaces the TextCNN of the
usual model with the named head. The fusion and the head are trained together, which is how
every existing TextCNN result was produced, so a new head's score is compared with the
existing TextCNN fit at the same seed. Training a head on a frozen, already trained fusion
(the plan's Stage A) is a different protocol and is not built here.
"""

from __future__ import annotations

import torch
from torch import nn

from .textcnn import DEFAULT_CHANNELS, DEFAULT_DROPOUT, KERNEL_SIZES, TextCNN

POOLINGS = ("max", "mean", "mean_max", "attention")
ACTIVATIONS = {"relu": torch.relu, "gelu": nn.functional.gelu}


def parameter_count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def masked_mean(x, mask):
    """Mean over the real positions of each row; x is (batch, positions, width)."""
    weights = mask.unsqueeze(-1).to(x.dtype)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)


class PooledTextCNN(nn.Module):
    """The TextCNN's convolutions with a chosen pooling over positions and activation.

    pooling="max" and activation="relu" is the published head. "mean" averages each
    channel over its real convolution outputs, "mean_max" concatenates the mean and the
    max, and "attention" weights the outputs of each kernel by a learned score, with a
    softmax over real positions.
    """

    def __init__(self, width, n_outputs, kernel_sizes=KERNEL_SIZES, channels=DEFAULT_CHANNELS,
                 dropout=DEFAULT_DROPOUT, pooling="max", activation="relu"):
        super().__init__()
        if pooling not in POOLINGS or activation not in ACTIVATIONS:
            raise ValueError(f"Choose pooling from {POOLINGS} and activation from "
                             f"{tuple(ACTIVATIONS)}; got {pooling!r}, {activation!r}.")
        self.kernel_sizes = tuple(kernel_sizes)
        self.pooling, self.activation = pooling, activation
        self.convs = nn.ModuleList(
            [nn.Conv1d(width, channels, kernel) for kernel in self.kernel_sizes])
        if pooling == "attention":
            self.scorers = nn.ModuleList([nn.Linear(channels, 1) for _ in self.kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        per_kernel = channels * (2 if pooling == "mean_max" else 1)
        self.output = nn.Linear(per_kernel * len(self.convs), n_outputs)

    def forward(self, x, mask):
        lengths = mask.sum(dim=1)
        widest = max(self.kernel_sizes)
        if x.shape[1] < widest:
            x = torch.cat([x, x.new_zeros(x.shape[0], widest - x.shape[1], x.shape[2])], dim=1)
        signal = x.transpose(1, 2)
        pooled = []
        for index, (kernel, conv) in enumerate(zip(self.kernel_sizes, self.convs)):
            activated = ACTIVATIONS[self.activation](conv(signal))
            # A row shorter than the kernel keeps its first output, as in the TextCNN.
            real = (lengths - kernel + 1).clamp(min=1)
            positions = torch.arange(activated.shape[2], device=x.device).unsqueeze(0)
            keep = (positions < real.unsqueeze(1)).unsqueeze(1)          # (batch, 1, positions)
            highest = activated.masked_fill(~keep, float("-inf")).max(dim=2).values
            average = (activated * keep).sum(dim=2) / real.unsqueeze(1).to(activated.dtype)
            if self.pooling == "max":
                pooled.append(highest)
            elif self.pooling == "mean":
                pooled.append(average)
            elif self.pooling == "mean_max":
                pooled.extend([average, highest])
            else:
                scores = self.scorers[index](activated.transpose(1, 2)).transpose(1, 2)
                weights = scores.masked_fill(~keep, float("-inf")).softmax(dim=2)
                pooled.append((activated * weights).sum(dim=2))
        return self.output(self.dropout(torch.cat(pooled, dim=1)))


class MeanReadout(nn.Module):
    """H4: the mean of the input over real positions, read by one hidden layer."""

    def __init__(self, width, n_outputs, hidden, dropout=DEFAULT_DROPOUT):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, n_outputs))

    def forward(self, x, mask):
        return self.network(masked_mean(x, mask))


def attention_heads_for(hidden, wanted=4):
    """The largest head count up to `wanted` that divides the hidden size."""
    return next(n for n in range(wanted, 0, -1) if hidden % n == 0)


class AttentionPoolingHead(nn.Module):
    """H5: a network per position, K learned queries that pool the sequence, and a mean skip.

    block=True is the Set Transformer's block (multihead attention, a residual, layer
    normalization and a feed-forward step); block=False is one plain softmax over real
    positions per query. mean_skip concatenates the mean of the input, which is the path
    that still carries the whole sequence if the queries settle on a few positions.

    competing=False replaces that softmax with an independent sigmoid per position, which is
    the plan's non-competing variant. The softmax is what makes positions compete for a fixed
    total weight, and competition is the mechanism that collapsed the project's gated head
    onto one modality, so this ablation asks whether the same thing happens over positions.
    Its weights do not sum to one, so each summary is their mean over real positions rather
    than their sum; without that a long sequence would be summarized by a larger vector than
    a short one for no reason but its length.
    """

    def __init__(self, width, n_outputs, hidden, queries=4, block=True, mean_skip=True,
                 competing=True):
        super().__init__()
        if queries < 1 or hidden < 1:
            raise ValueError("The head needs at least one query and a positive hidden size.")
        if block and not competing:
            raise ValueError("Independent weights replace the plain softmax, so the Set "
                             "Transformer block cannot be used with competing=False.")
        self.hidden, self.queries, self.block, self.mean_skip = hidden, queries, block, mean_skip
        self.competing = competing
        # The plan asks for the attention entropy per sequence beside the scores, because the
        # softmax over positions is the mechanism that collapsed the gated head. Off by
        # default: a fit never pays for the diagnostic, and a diagnostic pass turns it on.
        self.collect_attention = False
        self.last_attention = None
        self.per_position = nn.Sequential(nn.Linear(width, hidden), nn.GELU())
        self.seeds = nn.Parameter(torch.empty(1, queries, hidden))
        nn.init.xavier_uniform_(self.seeds)
        if block:
            self.attention = nn.MultiheadAttention(hidden, attention_heads_for(hidden),
                                                   batch_first=True)
            self.norm_attended, self.norm_output = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
            self.feed_forward = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU())
        read = queries * hidden + (width if mean_skip else 0)
        self.predict = nn.Sequential(nn.Linear(read, hidden), nn.GELU(),
                                     nn.Linear(hidden, n_outputs))

    def forward(self, x, mask):
        mask = mask.bool()
        if not mask.any(dim=1).all():
            raise ValueError("Every row needs at least one real position.")
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        tokens = self.per_position(x)
        seeds = self.seeds.expand(x.shape[0], -1, -1)
        weights = None
        if self.block:
            attended, weights = self.attention(
                seeds, tokens, tokens, key_padding_mask=~mask,
                need_weights=self.collect_attention, average_attn_weights=False)
            summaries = self.norm_attended(seeds + attended)
            summaries = self.norm_output(summaries + self.feed_forward(summaries))
        elif self.competing:
            scores = seeds @ tokens.transpose(1, 2) / self.hidden ** 0.5
            weights = scores.masked_fill(~mask.unsqueeze(1), float("-inf")).softmax(dim=-1)
            summaries = weights @ tokens
        else:
            # The plan's non-competing variant: one independent sigmoid per position instead
            # of a softmax across them, so a high weight on one position does not take weight
            # from the others. The weights no longer sum to one, so the summary is their mean
            # over real positions rather than their sum, which keeps its scale comparable
            # with the competing form.
            scores = seeds @ tokens.transpose(1, 2) / self.hidden ** 0.5
            weights = torch.sigmoid(scores).masked_fill(~mask.unsqueeze(1), 0.0)
            counts = mask.sum(dim=1).clamp(min=1).unsqueeze(1).unsqueeze(2)
            summaries = (weights @ tokens) / counts
        if self.collect_attention:
            if weights is None:
                raise RuntimeError("The attention returned no weights to summarize.")
            self.last_attention = attention_spread(weights, mask)
        read = summaries.flatten(1)
        if self.mean_skip:
            read = torch.cat([read, masked_mean(x, mask)], dim=-1)
        return self.predict(read)


def attention_spread(weights, mask):
    """How spread one sequence's attention is, per sequence, as the plan asks.

    ``weights`` holds one distribution over positions for each query, shaped (rows, queries,
    positions) for the plain softmax form or (rows, heads, queries, positions) for the Set
    Transformer block. Returns, per row, the entropy of those distributions divided by the
    entropy of the uniform one over that row's real positions, and the largest single weight.
    A normalized entropy of 1 is attention spread evenly over the sequence and 0 is all of it
    on one position, which is the collapse the mean skip exists to survive. A row with one
    real position has no spread to measure and is reported as 1.

    The distributions are read as the attention produced them, over real positions only.
    Padding carries no weight, so it is masked out and the sum over real positions is
    renormalized rather than assumed to be exactly one.
    """
    import torch

    weights = weights.detach().float()
    if weights.dim() == 4:
        weights = weights.mean(dim=1)            # average the heads before the entropy
    if weights.dim() != 3:
        raise ValueError("attention weights must be (rows, queries, positions)")
    real = mask.bool().unsqueeze(1)
    weights = weights.masked_fill(~real, 0.0)
    totals = weights.sum(dim=-1, keepdim=True).clamp(min=torch.finfo(weights.dtype).tiny)
    shares = weights / totals
    # 0 log 0 is 0, and a padded position contributes nothing either way.
    logs = torch.where(shares > 0, shares.log(), torch.zeros_like(shares))
    entropy = -(shares * logs).sum(dim=-1)
    lengths = mask.bool().sum(dim=1).clamp(min=1)
    uniform = lengths.float().log().unsqueeze(1)
    normalized = torch.where(uniform > 0, entropy / uniform.clamp(min=1e-12),
                             torch.ones_like(entropy))
    return {"normalized_entropy": normalized.mean(dim=1).cpu().numpy(),
            "per_query_normalized_entropy": normalized.cpu().numpy(),
            "top_weight": shares.max(dim=-1).values.mean(dim=1).cpu().numpy(),
            "real_positions": lengths.cpu().numpy()}


def matched_hidden(make, target, lowest=8, highest=4096):
    """The smallest hidden size whose head has at least `target` trainable parameters.

    `make(hidden)` builds the head. This is the plan's rule: its hidden sizes are the
    first that reach the TextCNN's count, so a replacement head is never the smaller one.
    """
    for hidden in range(lowest, highest + 1):
        if parameter_count(make(hidden)) >= target:
            return hidden
    raise ValueError(f"No hidden size up to {highest} reaches {target} parameters.")


def _textcnn(width, n_outputs, channels, **options):
    return PooledTextCNN(width, n_outputs, channels=channels, **options)


def _mean_readout(width, n_outputs, channels):
    target = parameter_count(TextCNN(width, n_outputs, channels=channels))
    return MeanReadout(width, n_outputs,
                       matched_hidden(lambda h: MeanReadout(width, n_outputs, h), target))


def _attention_pooling(width, n_outputs, channels, **options):
    target = parameter_count(TextCNN(width, n_outputs, channels=channels))
    make = lambda h: AttentionPoolingHead(width, n_outputs, h, **options)
    return make(matched_hidden(make, target))


# Name, the plan's label, and how the head is built from (width, n_outputs, channels).
HEADS = {
    "textcnn": ("H0", lambda w, n, c: TextCNN(w, n, channels=c)),
    "textcnn_mean": ("H1", lambda w, n, c: _textcnn(w, n, c, pooling="mean")),
    "textcnn_mean_max": ("H1", lambda w, n, c: _textcnn(w, n, c, pooling="mean_max")),
    "textcnn_attention": ("H1", lambda w, n, c: _textcnn(w, n, c, pooling="attention")),
    "textcnn_gelu": ("H2", lambda w, n, c: _textcnn(w, n, c, activation="gelu")),
    "mean_readout": ("H4", _mean_readout),
    "attention_pooling": ("H5", _attention_pooling),
    # The plan's ablations of H5: one query, no mean skip, and the plain softmax form.
    "attention_pooling_one_query": ("H5", lambda w, n, c: _attention_pooling(w, n, c, queries=1)),
    "attention_pooling_no_skip": ("H5", lambda w, n, c: _attention_pooling(w, n, c, mean_skip=False)),
    "attention_pooling_plain": ("H5", lambda w, n, c: _attention_pooling(w, n, c, block=False)),
    "attention_pooling_sigmoid": ("H5", lambda w, n, c: _attention_pooling(
        w, n, c, block=False, competing=False)),
}
# The plan's critical ablations of H5, each changing one thing against attention_pooling.
H5_ABLATIONS = ("attention_pooling_one_query", "attention_pooling_no_skip",
                "attention_pooling_plain", "attention_pooling_sigmoid")


def make_head(name, width, n_outputs, channels=DEFAULT_CHANNELS):
    if name not in HEADS:
        raise ValueError(f"head must be one of {sorted(HEADS)}, not {name!r}")
    return HEADS[name][1](width, n_outputs, channels)


def replace_head(model, name, channels=DEFAULT_CHANNELS):
    """Swap a model's TextCNN for the named head, reading its width and outputs from it."""
    current = getattr(model, "head", None)
    if not isinstance(current, TextCNN):
        raise ValueError("The model has no TextCNN prediction head to replace.")
    model.head = make_head(name, current.convs[0].in_channels, current.output.out_features,
                           channels=channels)
    model.prediction_head = name
    return model
