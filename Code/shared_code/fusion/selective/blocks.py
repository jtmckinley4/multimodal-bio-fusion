"""Half-open token spans for section 8. Coordinates start at zero."""

from bisect import bisect_left, bisect_right
from itertools import accumulate
from operator import index
from random import Random
from warnings import warn

from ..selective_routing_reference.section4_fusion import uniform


def partition(
    length,
    target=32,
    *,
    policy="P1",
    tokens=None,
    cds=None,
    motifs=None,
    shuffle_seed=None,
    unresolved=None,
):
    """Choose half-open token spans [start, end) for one encoder stream.

    P1 uses a fixed number of tokens. P2 and P3 keep the coding region
    separate from the untranslated regions. P2 also forbids cuts inside
    codons. P4 protects annotated motif intervals. Source coordinates count
    nucleotides or amino acids, while returned indices count embedding rows.
    Append unrepresentable source boundaries to unresolved, or warn if omitted.
    """
    length, target = index(length), index(target)
    if min(length, target) < 1 or policy not in ("P1", "P2", "P3", "P4"):
        raise ValueError("Invalid length, block size or policy")
    if policy == "P1" and shuffle_seed is None:
        return uniform(length, target)
    fixed, banned = set(), set()
    if policy != "P1":
        if not tokens or len(tokens) != length:
            raise ValueError("Biological boundaries need one source span per token")
        edges = [0]
        for a, b in tokens:
            if index(a) != edges[-1] or index(b) <= a:
                raise ValueError("Token spans must cover the sequence in order")
            edges.append(b)

        def locate(name, coordinate):
            cut = bisect_left(edges, coordinate)
            if edges[cut] == coordinate:
                return cut
            # A token crossing the annotation stays intact. Never shift the CDS frame.
            span = (edges[cut - 1], edges[cut])
            if unresolved is None:
                warn(f"{policy} unresolved {name} at {coordinate} inside token {cut - 1} {span}",
                     stacklevel=3)
            else:
                unresolved.append(dict(boundary=name, coordinate=coordinate, token=cut - 1, span=span))
            return None

        if policy in ("P2", "P3"):
            if cds is None or len(cds) != 2:
                raise ValueError("Expected CDS start and end")
            a, b = map(index, cds)
            if not 0 <= a < b <= edges[-1] or (b - a) % 3:
                raise ValueError("Expected complete codons")
            fixed.update({locate("CDS start", a), locate("CDS end", b)} - {None})
            if policy == "P2":
                banned.update(
                    i for i, x in enumerate(edges) if a < x < b and (x - a) % 3
                )
        else:
            if motifs is None:
                raise ValueError("P4 needs independent motif annotations")
            for a, b in motifs:
                if not 0 <= index(a) < index(b) <= edges[-1]:
                    raise ValueError("Motif outside the sequence")
                locate("motif start", a)
                locate("motif end", b)
                banned.update(range(bisect_right(edges, a), bisect_left(edges, b)))
    bounds = [0]
    for end in sorted((fixed | {length}) - {0}):
        while end - bounds[-1] > target:
            start = bounds[-1]
            wanted = start + target
            cut = wanted
            if cut in banned:
                legal = (x for x in range(start + 1, end) if x not in banned)
                cut = min(legal, key=lambda x: (abs(x - wanted), x), default=None)
                if cut is None:
                    break
            bounds.append(cut)
        bounds.append(end)
    if shuffle_seed is not None:
        # The randomized control keeps block lengths but moves boundaries.
        # Equal lengths can leave the partition unchanged.
        sizes = [b - a for a, b in zip(bounds, bounds[1:])]
        shuffled = sizes.copy()
        Random(shuffle_seed).shuffle(shuffled)
        if shuffled == sizes:
            shuffled = sizes[1:] + sizes[:1]
        bounds = [0, *accumulate(shuffled)]
    return list(zip(bounds, bounds[1:]))


def align(dna, rna, protein, rna_encoder):
    """Return one row per codon in each stream, preserving each feature width.

    Each complete NT v2 six-base token covers two codons. Repeating the
    vector assigns it to both positions without inventing finer DNA features.
    Remaining bases have individual tokens. Average three RNA-FM nucleotide
    vectors per codon. mRNA-FM already supplies one vector per codon.
    """
    size = 3 * len(protein)
    six, tail = divmod(size, 6)
    if len(dna) != six + tail or rna_encoder not in ("rnafm", "mrnafm"):
        raise ValueError("Unexpected NT v2 or RNA encoder input")
    import torch

    dna = torch.cat((dna[:six].repeat_interleave(6, 0), dna[six:]))
    if rna_encoder == "rnafm":
        if len(rna) != size:
            raise ValueError("RNA-FM requires one vector per nucleotide")
        rna = rna.reshape(-1, 3, rna.size(1)).mean(1)
    if len(rna) != len(protein):
        raise ValueError("RNA and protein codon counts differ")
    return {"D": dna.reshape(-1, 3, dna.size(1)).mean(1), "R": rna, "P": protein}
