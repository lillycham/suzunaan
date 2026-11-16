"""The views that look inside a model, over Backend.trace and Backend.unembed.

Each works on a window of the text, start to end, seen with the context before it,
up to the model's context. The page asks for a few dozen tokens: a whole logit lens
at 1,024 tokens would be layers x 1,024 x vocab probabilities.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .backend import Backend


def parse_heads(heads, backend: Backend):
    """[[layer, head], ...] from a request -> sorted [(layer, head)], checked."""
    out = []
    for pair in heads or []:
        layer, head = (int(v) for v in pair)
        if not (0 <= layer < backend.layers and 0 <= head < backend.heads):
            raise ValueError(f"No layer {layer} head {head} in this model")
        out.append((layer, head))
    if out and "ablate" not in backend.capabilities:
        raise ValueError("This model can't switch off heads")
    return sorted(set(out))


def need(backend: Backend, capability):
    if capability not in backend.capabilities:
        raise ValueError(f"This model has no {capability} view")


def view(backend: Backend, ids, start, end):
    """(first position the model sees, start, end), checked: the window must end in ids,
    and start no earlier than the context that ends at end."""
    if not (0 < end <= len(ids)) or start >= end:
        raise ValueError(f"No window {start}-{end} in {len(ids)} tokens")
    first = max(0, end - backend.context)
    return first, max(start, first), end


def r(xs, n=4):
    return [round(x, n) for x in xs]


@torch.no_grad()
def attention_from(backend: Backend, ids, t):
    """Where every head looked from position t: (offset, [layer][head][weights])."""
    need(backend, "attention")
    if not 0 <= t < len(ids):
        raise ValueError(f"Token {t} is outside the {len(ids)} tokens")
    start = max(0, t + 1 - backend.context)
    rows = {}

    def visit(kind, i, w):
        rows[i] = w[:, -1].float().cpu()                       # (H, T)

    backend.trace(ids[start:t + 1], {"attn"}, visit)
    return start, [[r(rows[i][h].tolist()) for h in range(rows[i].shape[0])] for i in sorted(rows)]


@torch.no_grad()
def logit_lens(backend: Backend, ids, start, end):
    """What each layer would predict after each position start..end-1: the residual
    stream there, through the final norm and output layer, as if the model stopped.

    Returns (start, rows): one row per stream (0 = the embeddings, i = after layer i - 1),
    each {"top": pieces, "p": their probabilities, "next": the probability of the token
    that really came next, or None at the last position}.
    """
    need(backend, "lens")
    first, start, end = view(backend, ids, start, end)
    streams = {}

    def visit(kind, i, x):
        streams[i] = x[start - first:].detach()

    backend.trace(ids[first:end], {"resid"}, visit)
    nxt = ids[start + 1:end + 1]
    rows = []
    for i in sorted(streams):
        p = F.softmax(backend.unembed(streams[i]).float(), dim=-1).cpu()
        top_p, top_i = p.max(dim=-1)
        rows.append({"top": [backend.piece(j) for j in top_i.tolist()], "p": r(top_p.tolist()),
                     "next": r([p[j, n].item() for j, n in enumerate(nxt)]) + [None] * (end - start - len(nxt))})
    return start, rows


@torch.no_grad()
def attention_matrix(backend: Backend, ids, layer, head, start, end):
    """One head's weights among positions start..end-1: (start, matrix, outside), with
    outside[r] the weight row r gives to tokens before the window."""
    need(backend, "attention")
    if not (0 <= layer < backend.layers and 0 <= head < backend.heads):
        raise ValueError(f"No layer {layer} head {head}")
    first, start, end = view(backend, ids, start, end)
    got = {}

    def visit(kind, i, w):
        if i == layer:
            got["w"] = w[head, start - first:].float().cpu()      # (W, T)

    backend.trace(ids[first:end], {"attn"}, visit)
    inside = got["w"][:, start - first:]
    return (start, [r(row) for row in inside.tolist()],
            r((1 - inside.sum(dim=-1)).clamp_min(0).tolist()))


@torch.no_grad()
def head_map(backend: Backend, ids, window=256):
    """Each head's typical behaviour on the last window tokens, as (layers, heads) grids:
    prev: mean attention to the token just before; first: to the first token in view
    (the attention sink); induction: from a repeated token to the token after its earlier
    copy (None if no token repeats). Returns (offset, grids, repeats)."""
    need(backend, "attention")
    offset = max(0, len(ids) - min(window, backend.context))
    x = ids[offset:]
    if len(x) < 2:
        raise ValueError("The head map needs at least 2 tokens")
    last, after = {}, []
    for t, token in enumerate(x):
        after.append(last[token] + 1 if token in last and last[token] + 1 < t else None)
        last[token] = t
    rep_t = [t for t, a in enumerate(after) if a is not None]
    grids = {"prev": {}, "first": {}, "induction": {}}

    def visit(kind, i, w):
        w = w.float()
        t = torch.arange(1, w.shape[-1], device=w.device)
        grids["prev"][i] = w[:, t, t - 1].mean(dim=-1).tolist()
        grids["first"][i] = w[:, t, 0].mean(dim=-1).tolist()
        if rep_t:
            rt = torch.tensor(rep_t, device=w.device)
            at = torch.tensor([after[j] for j in rep_t], device=w.device)
            grids["induction"][i] = w[:, rt, at].mean(dim=-1).tolist()
        else:
            grids["induction"][i] = [None] * w.shape[0]

    backend.trace(x, {"attn"}, visit)
    return offset, {k: [[None if v is None else round(v, 4) for v in g[i]] for i in sorted(g)]
                    for k, g in grids.items()}, len(rep_t)


@torch.no_grad()
def chunk_map(backend: Backend, ids):
    """Where the model splits the last `context` ids into chunks: (offset, p, starts),
    one value per token from offset. See Backend.chunks."""
    need(backend, "chunks")
    if not ids:
        raise ValueError("The chunk view needs at least 1 token")
    offset = max(0, len(ids) - backend.context)
    p, starts = backend.chunks(ids[offset:])
    p, starts = p.float().cpu(), starts.bool().cpu()
    if p.shape != (len(ids) - offset,) or starts.shape != p.shape:
        raise ValueError(f"chunks() gave shapes {tuple(p.shape)} and {tuple(starts.shape)} for {len(ids) - offset} tokens")
    return offset, r(p.tolist()), starts.tolist()


@torch.no_grad()
def neuron_map(backend: Backend, ids, layer, start, end, top=64, threshold=0.1):
    """The feed-forward neurons of one layer on positions start..end-1:
    (start, active, index, acts).

    active[i]: the share of layer i's neurons with |activation| above threshold, averaged
    over the window. Of the layer asked for, only the top neurons by peak |activation|
    are kept: index[k] is a neuron's number, acts[k][r] its activation at start + r.
    Activations can be negative (SwiGLU): the sign is kept.
    """
    need(backend, "neurons")
    if not 0 <= layer < backend.layers:
        raise ValueError(f"No layer {layer}")
    first, start, end = view(backend, ids, start, end)
    active, kept = {}, {}

    def visit(kind, i, a):
        a = a[start - first:].float()
        active[i] = (a.abs() > threshold).float().mean().item()
        if i == layer:
            kept["a"] = a.cpu()

    backend.trace(ids[first:end], {"mlp"}, visit)
    a = kept["a"]
    index = a.abs().max(dim=0).values.topk(min(top, a.shape[1])).indices
    acts = [r(row, 3) for row in a[:, index].t().tolist()]
    return start, r([active[i] for i in sorted(active)]), index.tolist(), acts
