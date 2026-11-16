"""Sampling, a token at a time, over any Backend."""
from __future__ import annotations

import codecs
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from .backend import Backend


def entropy(p: torch.Tensor) -> float:
    """-sum p log p, in nats: 0 when one token has all the probability."""
    return -(p * p.clamp_min(1e-12).log()).sum().item()


def choose(logits, ids, generator, temperature=0.8, top_k=0, top_p=1.0, repetition_penalty=1.0):
    """The next token from logits (vocab,): repetition penalty on the tokens so far
    (as in CTRL and Transformers), then temperature, top-k and top-p. Temperature 0
    takes the most likely token."""
    logits = logits.clone()
    if repetition_penalty != 1.0 and ids:
        seen = torch.tensor(sorted(set(ids)), dtype=torch.long)
        seen = seen[seen < logits.shape[0]]
        score = logits[seen]
        logits[seen] = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k > 0:
        kth = logits.topk(min(top_k, logits.shape[0])).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, order = logits.sort(descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        drop = probs.cumsum(-1) - probs > top_p          # always keeps the first
        logits[order[drop]] = float("-inf")
    return int(torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator))


def text_of(backend: Backend, ids, decoder=None):
    """[(piece, text)] for ids, the text made with one incremental UTF-8 decoder, so a
    character split over two tokens shows on the second. A special token's text is its
    name."""
    decoder = decoder or codecs.getincrementaldecoder("utf-8")(errors="replace")
    out = []
    for i in ids:
        piece = backend.piece(i)
        out.append((piece, piece if backend.is_special(i) else decoder.decode(backend.token_bytes(i))))
    return out


@torch.no_grad()
def sample(backend: Backend, prompt, n, temperature=0.8, seed=0, top_k=0, top_p=1.0,
           repetition_penalty=1.0, top=5, lock=None, ablate=(), after_step=None):
    """Yield one dict per new token, up to n, ending after a stop token.

    Each dict: id, piece, text (the new characters it completes: empty while a character
    is half made, and for a special token), p (the model's own probability of it, at
    temperature 1 and before any penalty, whatever was used to choose), H (the entropy
    of that distribution, nats) and top (the most likely alternatives).
    """
    lock = lock or nullcontext()
    g = torch.Generator().manual_seed(seed)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    ids = list(prompt.ids)
    # A cached decoder while the ids fit in the context. The ablation is fixed for the
    # whole generation and every step runs inside it, so the cache never goes stale.
    make_cached = getattr(backend, "decoder", None)
    cached = make_cached() if make_cached else None
    for _ in range(n):
        with lock, (backend.ablated(ablate) if ablate else nullcontext()):
            if cached and len(ids) <= backend.context:
                logits = cached.logits(ids).float().cpu()
            else:
                # Past the context, the last `context` ids from scratch, as without a
                # cache. (For a recurrent model this differs from streaming on.)
                cached = None
                logits = backend.logits(ids[-backend.context:]).float().cpu()
            if after_step:
                after_step()
        p = F.softmax(logits, dim=-1)
        # The penalty covers the prompt too, as in Transformers' generate.
        nxt = choose(logits, ids, g, temperature, top_k, top_p, repetition_penalty)
        top_p_, top_i = p.topk(top)
        special = backend.is_special(nxt)
        yield {"id": nxt, "piece": backend.piece(nxt),
               "text": "" if special else decoder.decode(backend.token_bytes(nxt)),
               "special": special, "p": p[nxt].item(), "H": entropy(p),
               "top": [[backend.piece(i), q] for i, q in zip(top_i.tolist(), top_p_.tolist())]}
        if nxt in prompt.stop:
            return
        ids.append(nxt)
