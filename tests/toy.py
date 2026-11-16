"""A tiny random byte-level transformer with a full Backend, for the tests and as an
example of writing one."""
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from suzunaan import CHAT, TEXT, Catalog, Entry, Prompt
from suzunaan.hooks import hooks, zero_heads

EOT = 256


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.head_dim = heads, width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.o_proj = nn.Linear(width, width)

    def weights(self, x):
        B, T, C = x.shape
        q, k, _ = self.qkv(x).view(B, T, 3, self.heads, self.head_dim).unbind(2)
        s = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-2, -1) / self.head_dim ** 0.5
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        return F.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)          # (B, H, T, T)

    def forward(self, x):
        B, T, C = x.shape
        v = self.qkv(x).view(B, T, 3, self.heads, self.head_dim)[:, :, 2].transpose(1, 2)
        return self.o_proj((self.weights(x) @ v).transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = Attention(width, heads)
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class Toy(nn.Module):
    def __init__(self, width=32, heads=4, layers=2, context=64):
        super().__init__()
        self.context = context
        self.emb = nn.Embedding(257, width)
        self.pos = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, 257)

    def embed(self, ids):
        return self.emb(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))

    def forward(self, ids):
        x = self.embed(ids)
        for b in self.blocks:
            x = b(x)
        return self.out(self.ln(x))


class ToyBackend:
    capabilities = frozenset({"attention", "lens", "neurons", "ablate", "chunks"})

    def __init__(self, device="cpu", seed=0):
        torch.manual_seed(seed)
        self.model = Toy().to(device).eval()
        m = self.model
        self.device = device
        self.layers, self.heads, self.context, self.vocab = len(m.blocks), m.blocks[0].attn.heads, m.context, 257
        self.params = sum(p.numel() for p in m.parameters())
        self.shape = f"{self.layers} layers x {self.heads} heads, width 32"

    def prompt(self, mode, request):
        if mode == "text":
            ids = ([EOT] if request["after_eot"] else []) + list(request["text"].encode())
            return Prompt(ids, frozenset({EOT}))
        text = "".join(f"{m['role']}: {m['content']}\n" for m in request["messages"]) + "assistant: "
        return Prompt(list(text.encode()), frozenset({EOT, ord("\n")}))

    def piece(self, i):
        return "<eot>" if i == EOT else bytes([i]).decode("latin-1")

    def token_bytes(self, i):
        return b"" if i == EOT else bytes([i])

    def is_special(self, i):
        return i == EOT

    def logits(self, ids):
        return self.model(torch.tensor([ids], device=self.device))[0, -1]

    def decoder(self):
        return ToyDecoder(self.model, self.device)

    def trace(self, ids, want, visit):
        with hooks() as add:
            for i, b in enumerate(self.model.blocks):
                if "attn" in want:
                    add(b.attn.register_forward_hook(
                        lambda m, args, out, i=i: visit("attn", i, m.weights(args[0])[0])))
                if "mlp" in want:
                    add(b.down.register_forward_pre_hook(lambda m, args, i=i: visit("mlp", i, args[0][0])))
                if "resid" in want:
                    add(b.register_forward_hook(lambda m, args, out, i=i: visit("resid", i + 1, out[0])))
            x = torch.tensor([ids], device=self.device)
            if "resid" in want:
                visit("resid", 0, self.model.embed(x)[0])
            self.model(x)

    def unembed(self, h):
        return self.model.out(self.model.ln(h))

    def chunks(self, ids):
        # As an H-Net's router: a chunk starts where a token's state turns away from the
        # one before. Here the states are the embeddings, so this is only an example.
        x = F.normalize(self.model.embed(torch.tensor([ids], device=self.device))[0], dim=-1)
        p = torch.cat([x.new_ones(1), ((1 - (x[1:] * x[:-1]).sum(-1)) / 2).clamp(0, 1)])
        return p, p >= 0.5

    def ablated(self, heads):
        if not heads:
            return nullcontext()
        return zero_heads([b.attn.o_proj for b in self.model.blocks], heads, self.model.blocks[0].attn.head_dim)


class ToyDecoder:
    """Cached generation: each block keeps the keys and values of the ids so far, and
    each call runs only the new ids. The output projection runs as in Toy, so the
    ablation hooks work on it."""

    def __init__(self, model, device):
        self.model, self.device = model, device
        self.fed, self.kv = 0, [None] * len(model.blocks)

    def logits(self, ids):
        m, start = self.model, self.fed
        new = torch.tensor([ids[start:]], device=self.device)
        x = m.emb(new) + m.pos(torch.arange(start, len(ids), device=self.device))
        for i, b in enumerate(m.blocks):
            a = b.attn
            B, T, C = x.shape
            q, k, v = (t.transpose(1, 2) for t in a.qkv(b.ln1(x)).view(B, T, 3, a.heads, a.head_dim).unbind(2))
            if self.kv[i] is not None:
                k, v = torch.cat([self.kv[i][0], k], 2), torch.cat([self.kv[i][1], v], 2)
            self.kv[i] = k, v
            s = q @ k.transpose(-2, -1) / a.head_dim ** 0.5                     # (B, H, T, S)
            mask = torch.arange(k.shape[2], device=x.device) <= torch.arange(start, len(ids), device=x.device)[:, None]
            w = F.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
            x = x + a.o_proj((w @ v).transpose(1, 2).reshape(B, T, C))
            x = x + b.down(F.gelu(b.up(b.ln2(x))))
        self.fed = len(ids)
        return m.out(m.ln(x))[0, -1]


def catalog():
    return Catalog("toy", [Entry("toy-a", lambda d: ToyBackend(d, 0), ("text", "chat")),
                           Entry("toy-b", lambda d: ToyBackend(d, 1), ("text",), group="snapshots")],
                   [TEXT, CHAT])
