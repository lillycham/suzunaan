"""What a project gives suzunaan: a catalogue of models, and for each a Backend.

A Backend is like a type class instance for one loaded model. The required part
(prompt, piece, token_bytes, logits) is enough for the Write, Compare and Tokens
views. The optional part (trace, unembed, ablated) turns on the views that look
inside the model; `capabilities` says which of them this backend has.

    capability   needs                 views
    attention    trace(..., {"attn"})  click a token, attention matrix, head map
    lens         trace(..., {"resid"}) + unembed   logit lens
    neurons      trace(..., {"mlp"})   neurons
    ablate       ablated(heads)        "switch off heads"
    chunks       chunks(ids)           where the model splits the text into chunks

One more optional method makes generation fast: decoder() gives a Decoder, which
keeps a cache (keys and values, a recurrent state) between steps, so that each new
token costs one token's work and not the whole prefix. It is not a capability, as no
view needs it: sample() uses it when the backend has it, and logits() when not.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, Protocol, runtime_checkable

import torch

Kind = Literal["resid", "attn", "mlp"]
CAPABILITIES = frozenset({"attention", "lens", "neurons", "ablate", "chunks"})


@dataclass(frozen=True)
class Prompt:
    """The token ids to start from, and the ids that end the reply."""
    ids: list[int]
    stop: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Field:
    """One input of a mode, drawn by the page.

    type: "text" (one line), "textarea", "check" (a bool), or "checks" (a list of the
    chosen options).
    """
    name: str
    label: str
    type: Literal["text", "textarea", "check", "checks"] = "text"
    default: Any = ""
    options: tuple[str, ...] = ()
    hint: str = ""


@dataclass(frozen=True)
class Mode:
    """A kind of request: a tab on the page.

    kind "text": one request from `fields`. kind "chat": a conversation; `fields` are
    shown above it, `turn_fields` with each message (for example a context paragraph).
    show_request: show the prompt the model got above its reply (off for plain text,
    where the prompt is the user's own text).
    """
    id: str
    label: str
    kind: Literal["text", "chat"] = "text"
    fields: tuple[Field, ...] = ()
    turn_fields: tuple[Field, ...] = ()
    show_request: bool = True


TEXT = Mode("text", "Text", fields=(
    Field("text", "Text", "textarea", "Once upon a time,"),
    Field("after_eot", "Start after the end-of-text token, as documents did in training", "check", True),
), show_request=False)

CHAT = Mode("chat", "Chat", kind="chat", fields=(
    Field("system", "System prompt", "textarea", "", hint="Optional. Sent first, as a system message."),
    Field("remember", "Remember earlier turns", "check", True),
))


@dataclass
class Entry:
    """One model the page can pick. load(device) is called on first use only.

    id: unique, shown in the picker (a path is fine). group: the picker's section.
    modes: the ids of the modes this model can do, the one it was made for first. A tab
    starts on the first entry (in catalogue order) made for its mode, else the first that
    can do it, so put the best ones first.
    """
    id: str
    load: Callable[[torch.device], "Backend"]
    modes: tuple[str, ...] = ("text",)
    group: str = "models"


@dataclass
class Catalog:
    title: str
    entries: list[Entry]
    modes: list[Mode] = field(default_factory=lambda: [TEXT, CHAT])

    def mode(self, mode_id: str) -> Mode:
        for m in self.modes:
            if m.id == mode_id:
                return m
        raise ValueError(f"Unknown mode {mode_id!r}")


class Decoder(Protocol):
    """The state of one generation, from Backend.decoder(). Each call gives the ids so
    far, which extend the ids of the call before (the first call has the prompt), so
    the decoder runs only the new ones. Make a new decoder for each generation.

    sample() uses a decoder only while the ids fit in the backend's context. Past it,
    sample() calls logits() on the last `context` ids, the same as without a decoder.
    """

    def logits(self, ids: list[int]) -> torch.Tensor:
        """The same as Backend.logits(ids), shape (vocab,), with -inf for unused rows."""


@runtime_checkable
class Backend(Protocol):
    """One loaded model. Calls come one at a time (the server holds a lock).

    layers, heads: the grid of the attention views and of "switch off heads". For a
    model that runs a block more than once (a looped model), count each run of a block
    as its own layer, in the order they run.

    Optional, outside the protocol (so isinstance does not need it): decoder() ->
    Decoder, for cached generation; see Decoder. Set decoder = None to switch it off.
    A decoder's calls run inside the same ablated(heads) as the rest of its
    generation, so its cache must hold what the model computes with those heads off.
    """
    layers: int
    heads: int
    context: int                       # the most tokens one forward pass may see
    vocab: int                         # tokens the model can choose from
    params: int
    shape: str                         # a short description, for the card's header
    capabilities: frozenset[str]

    def prompt(self, mode: str, request: dict) -> Prompt:
        """Build the prompt for one request.

        request holds the mode's fields by name. A chat mode also gets "messages":
        [{"role": "user" | "assistant", "content": str, **turn fields}], and
        "max_tokens", so that it can drop old turns to leave room. Raise ValueError
        for a request the model can't take.
        """

    def piece(self, i: int) -> str:
        """The token as text, for the token view and the tooltips."""

    def token_bytes(self, i: int) -> bytes:
        """The bytes the token adds to the text. b"" for a special token."""

    def is_special(self, i: int) -> bool:
        """A control token (end of text, a chat role): shown by name, not as text."""

    def logits(self, ids: list[int]) -> torch.Tensor:
        """The next-token logits after ids, shape (vocab,). At most `context` ids. A token
        the model must never choose (an unused output row) gets -inf."""

    # ---- optional: see `capabilities` ----
    def trace(self, ids: list[int], want: set[Kind], visit: Callable[[Kind, int, torch.Tensor], None]) -> None:
        """One forward pass on ids (batch 1, at most `context` of them), calling visit as
        each layer runs, for each kind in want:

            visit("resid", i, (T, width))   i = 0 is the embeddings, i = 1..layers is
                                            the residual stream after layer i - 1
            visit("attn", i, (heads, T, T)) attention weights of layer i: row = query,
                                            column = key, 0 above the diagonal
            visit("mlp", i, (T, neurons))   the feed-forward neurons of layer i: the
                                            input of its output projection
        """

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        """A residual stream (T, width) through the final norm and output layer: (T, vocab)."""

    def ablated(self, heads: Iterable[tuple[int, int]]) -> AbstractContextManager:
        """While inside, the output of each (layer, head) is 0."""

    def chunks(self, ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """For a model that groups its tokens into chunks (such as an H-Net, whose router
        splits bytes into chunks for its main network): (p, starts), each of shape (T,),
        on ids (batch 1, at most `context` of them). p: the model's probability that each
        token starts a chunk. starts (bool): the model's decision. Token 0 starts one."""
