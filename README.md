# suzunaan

A browser playground for small language models. You can write and chat with a model, compare two models with one seed, see each token's probability, and look inside the model (attention, logit lens, head map, neurons, head ablation).

The package knows nothing about your models. A project gives it a **catalogue**: a list of models, each of which loads to a **Backend**.

```python
from suzunaan import TEXT, CHAT, Catalog, Entry, serve

def catalog(root="runs"):
    return Catalog("my-project", [Entry("run-1", lambda device: MyBackend("runs/run-1", device), ("text", "chat"))])

serve(catalog(), device="mps", port=8000)        # or: python -m suzunaan my_project.lab:catalog
```

## The Backend

A Backend is like a type class instance for one loaded model. `suzunaan/backend.py` documents each method.

| Part     | Methods                                                       | Gives                                     |
|----------|---------------------------------------------------------------|-------------------------------------------|
| Required | `prompt`, `piece`, `token_bytes`, `is_special`, `logits`      | Generation, Compare, token probabilities  |
| Optional | `trace` with `"attn"`                                         | Attention from a token, matrix, head map  |
| Optional | `trace` with `"resid"`, and `unembed`                         | Logit lens                                |
| Optional | `trace` with `"mlp"`                                          | Neurons                                   |
| Optional | `ablated`                                                     | "Switch off heads"                        |
| Optional | `chunks`                                                      | Chunks (for a model such as an H-Net)     |
| Optional | `decoder`                                                     | Fast generation (a cache between steps)   |

`capabilities` names the optional parts that the backend has. The page shows only those views.

`decoder()` is not a capability, because no view needs it. It returns a `Decoder` for one generation, which keeps a cache (keys and values, a recurrent state) and runs only the new ids at each step. `sample()` uses it while the ids fit in the context, and `logits()` on the last `context` ids after that. `tests/toy.py` has an example.

`trace(ids, want, visit)` runs one forward pass and calls `visit(kind, layer, tensor)` for each layer. The views in `suzunaan/views.py` compute everything else from these calls. A new architecture only has to say where its hook points are. `suzunaan/hooks.py` helps with this: it removes hooks safely, numbers the runs of a looped block, recomputes Llama/Qwen attention weights (RoPE, GQA, QK-norm, sliding window), and zeroes heads.

## Modes

A mode is a tab on the page. `TEXT` and `CHAT` are ready to use. A project can add its own modes with `Mode` and `Field`. The page draws the inputs from the fields.

## Development

```sh
nix develop
python -m pytest -q
PYTHONPATH=tests python -m suzunaan toy:catalog --device cpu --port 8777
```

`tests/toy.py` is a complete example backend.

A project can use the flake's overlay, which adds `ps.suzunaan` to every Python package set. To try local changes in a project, run `nix develop --override-input suzunaan path:/path/to/suzunaan`.
