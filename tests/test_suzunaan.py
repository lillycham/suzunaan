import json
import math
import threading
import urllib.request

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from suzunaan import Backend, Prompt, make_server, views
from suzunaan.hooks import Counter, qk_attention, rope, zero_heads
from suzunaan.sample import choose, sample
from toy import EOT, ToyBackend, catalog


@pytest.fixture(scope="module")
def toy():
    return ToyBackend()


def test_toy_is_a_backend(toy):
    assert isinstance(toy, Backend)


def test_choose():
    logits = torch.tensor([0.0, 3.0, 1.0, 2.0])
    g = torch.Generator().manual_seed(0)
    assert choose(logits, [], g, temperature=0) == 1
    assert all(choose(logits, [], g, temperature=1, top_k=1) == 1 for _ in range(20))
    assert all(choose(logits, [], g, temperature=1, top_p=0.01) == 1 for _ in range(20))
    # A huge penalty on token 1 makes 3 the most likely.
    assert choose(logits, [1], g, temperature=0, repetition_penalty=100.0) == 3


def test_sample_is_seeded_and_stops(toy):
    prompt = Prompt(list(b"Once"), frozenset())
    a = [t["id"] for t in sample(toy, prompt, 20, seed=3)]
    b = [t["id"] for t in sample(toy, prompt, 20, seed=3)]
    assert a == b and len(a) == 20
    first = a[0]
    stopped = list(sample(toy, Prompt(list(b"Once"), frozenset({first})), 20, seed=3))
    assert len(stopped) == 1
    t = stopped[0]
    assert 0 <= t["p"] <= 1 and t["H"] >= 0 and len(t["top"]) == 5


def test_sample_slides_past_context(toy):
    tokens = list(sample(toy, Prompt([65] * 60), toy.context + 10, temperature=0))
    assert len(tokens) == toy.context + 10


class Uncached(ToyBackend):
    decoder = None


class Counted(ToyBackend):
    """Counts the uncached forward passes."""
    calls = 0

    def logits(self, ids):
        self.calls += 1
        return super().logits(ids)


def test_decoder_matches_logits(toy):
    ids = list(b"Once upon a time")
    d = toy.decoder()
    for n in (5, 6, 7, len(ids)):           # the prompt, then one, then several at once
        assert torch.allclose(d.logits(ids[:n]), toy.logits(ids[:n]), atol=1e-5)


@pytest.mark.parametrize("ablate", [(), ((0, 1), (1, 3))])
def test_cached_sample_is_the_uncached_sample(toy, ablate):
    # A 60-token prompt: cached up to the context of 64, then the sliding window.
    prompt, n = Prompt([65] * 60), toy.context + 10
    run = lambda b: [t["id"] for t in sample(b, prompt, n, seed=5, ablate=ablate)]
    counted = Counted()
    assert run(counted) == run(Uncached())
    assert counted.calls == n - (toy.context - 60 + 1)       # only past the context


def test_attention_rows_sum_to_one(toy):
    ids = list(b"abcabcabc")
    offset, w = views.attention_from(toy, ids, 5)
    assert offset == 0 and len(w) == toy.layers and len(w[0]) == toy.heads
    assert all(len(row) == 6 and math.isclose(sum(row), 1, abs_tol=1e-3) for layer in w for row in layer)


def test_lens_last_row_is_the_model(toy):
    ids = list(b"hello there")
    start, rows = views.logit_lens(toy, ids, 5, len(ids))
    assert start == 5 and len(rows) == toy.layers + 1
    p = F.softmax(toy.logits(ids), -1)
    assert rows[-1]["top"][-1] == toy.piece(int(p.argmax()))
    assert math.isclose(rows[-1]["p"][-1], p.max().item(), abs_tol=1e-3)
    assert rows[0]["next"][-1] is None and rows[0]["next"][0] is not None


def test_matrix_head_map_neurons(toy):
    ids = list(b"the cat the cat the cat")
    start, m, outside = views.attention_matrix(toy, ids, 1, 2, 10, len(ids))
    assert start == 10 and len(m) == len(ids) - 10 and all(o >= 0 for o in outside)
    offset, grids, repeats = views.head_map(toy, ids)
    assert repeats > 0 and len(grids["induction"]) == toy.layers and None not in grids["induction"][0]
    start, active, index, acts = views.neuron_map(toy, ids, 0, 0, len(ids), top=8)
    assert len(active) == toy.layers and len(index) == 8 and len(acts[0]) == len(ids)


def test_chunk_map(toy):
    ids = list(b"chunks of text") * 6                     # 84 tokens: more than the context
    offset, p, starts = views.chunk_map(toy, ids)
    assert offset == len(ids) - toy.context and len(p) == len(starts) == toy.context
    assert starts[0] and p[0] == 1 and all(0 <= v <= 1 for v in p)
    assert starts == [v >= 0.5 for v in p] and 1 < sum(starts) < len(starts)


def test_views_check_their_input(toy):
    with pytest.raises(ValueError):
        views.attention_matrix(toy, [1, 2, 3], 9, 0, 0, 3)
    with pytest.raises(ValueError):
        views.parse_heads([[0, 99]], toy)


def test_ablation_changes_output_and_undoes(toy):
    ids = list(b"abcdef")
    before = toy.logits(ids)
    with toy.ablated([(0, 0), (1, 3)]):
        during = toy.logits(ids)
    assert not torch.allclose(before, during)
    assert torch.allclose(before, toy.logits(ids))


def test_zero_heads_with_counter_numbers_each_call():
    lin = nn.Linear(4, 4, bias=False)
    nn.init.eye_(lin.weight)
    counter = Counter()
    x = torch.ones(1, 1, 4)
    with zero_heads([lin], [(1, 0)], head_dim=2, counter=counter):
        first, second = lin(x), lin(x)            # the same module, as layers 0 and 1
    assert first.sum() == 4 and second[..., :2].sum() == 0 and second[..., 2:].sum() == 2


def test_qk_attention_matches_sdpa():
    torch.manual_seed(0)

    class Attn(nn.Module):           # 4 query heads sharing 2 key/value heads, as in GQA
        head_dim = 8
        def __init__(self):
            super().__init__()
            self.q_proj, self.k_proj, self.v_proj = nn.Linear(16, 32), nn.Linear(16, 16), nn.Linear(16, 16)

    a, T = Attn(), 7
    h = torch.randn(1, T, 16)
    inv = 1 / (10000 ** (torch.arange(0, 8, 2) / 8))
    freqs = torch.outer(torch.arange(T).float(), inv)
    emb = torch.cat((freqs, freqs), -1)[None]
    cos, sin = emb.cos(), emb.sin()
    w = qk_attention(a, h, cos, sin)                                       # (H, T, T)
    q = rope(a.q_proj(h).view(1, T, 4, 8).transpose(1, 2), cos, sin)
    k = rope(a.k_proj(h).view(1, T, 2, 8).transpose(1, 2), cos, sin).repeat_interleave(2, 1)
    v = a.v_proj(h).view(1, T, 2, 8).transpose(1, 2).repeat_interleave(2, 1)
    want = F.scaled_dot_product_attention(q, k, v, is_causal=True)[0]
    assert torch.allclose(w @ v[0], want, atol=1e-5)
    windowed = qk_attention(a, h, cos, sin, window=2)
    assert (windowed[:, 5, :4] == 0).all() and windowed[:, 5, 4:6].sum(-1).allclose(torch.ones(4))


@pytest.fixture(scope="module")
def server():
    s = make_server(catalog(), "cpu", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def test_server_models_and_page(server):
    with urllib.request.urlopen(server + "/api/models", timeout=10) as r:
        info = json.load(r)
    assert info["title"] == "toy" and [m["id"] for m in info["models"]] == ["toy-a", "toy-b"]
    assert {m["id"] for m in info["modes"]} == {"text", "chat"}
    with urllib.request.urlopen(server + "/", timeout=10) as r:
        assert b"suzunaan" in r.read()


def test_server_generate_stream(server):
    lines = [json.loads(l) for l in post(server + "/api/generate", {
        "model": "toy-a", "mode": "text", "fields": {"text": "Hi", "after_eot": True},
        "max_tokens": 5, "temperature": 0.5, "top_k": 10, "ablate": [[0, 1]]}).splitlines()]
    assert lines[0]["type"] == "start" and lines[-1]["type"] == "end"
    assert [t["id"] for t in lines[0]["prompt_tokens"]] == [EOT, ord("H"), ord("i")]
    assert lines[0]["prompt_tokens"][0]["special"] and lines[0]["ablate"] == [[0, 1]]
    assert sum(l["type"] == "token" for l in lines) == lines[-1]["tokens"] <= 5


def test_server_chat_and_mode_check(server):
    lines = [json.loads(l) for l in post(server + "/api/generate", {
        "model": "toy-a", "mode": "chat", "messages": [{"role": "user", "content": "yo"}], "max_tokens": 3}).splitlines()]
    assert "".join(t["text"] for t in lines[0]["prompt_tokens"]) == "user: yo\nassistant: "
    with pytest.raises(urllib.error.HTTPError) as e:
        post(server + "/api/generate", {"model": "toy-b", "mode": "chat", "messages": []})
    assert e.value.code == 400


def test_server_views(server):
    ids = list(b"abcabc")
    lens = json.loads(post(server + "/api/lens", {"model": "toy-a", "ids": ids, "start": 0, "end": 6}))
    assert len(lens["rows"]) == 3
    hm = json.loads(post(server + "/api/headmap", {"model": "toy-a", "ids": ids, "ablate": [[1, 1]]}))
    assert hm["repeats"] == 3
    ch = json.loads(post(server + "/api/chunks", {"model": "toy-a", "ids": ids}))
    assert ch["offset"] == 0 and len(ch["p"]) == len(ch["starts"]) == 6 and ch["starts"][0]
