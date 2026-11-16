"""suzunaan: a browser playground for small language models, from any project.

A project writes a Catalog of its models, each loading to a Backend (see backend.py),
and calls serve(catalog). The page shows what the backend can do.
"""
from .backend import CHAT, TEXT, Backend, Catalog, Entry, Field, Mode, Prompt
from .server import make_server, serve

__all__ = ["Backend", "Catalog", "Entry", "Field", "Mode", "Prompt", "TEXT", "CHAT", "serve", "make_server",
           "choose_device"]


def choose_device(requested="auto"):
    """"auto": CUDA, then MPS, then CPU."""
    import torch
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
