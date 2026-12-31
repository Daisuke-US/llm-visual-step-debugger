"""Write reference values from Hugging Face transformers (PyTorch) for the TypeScript engine test.

Usage:
  python scripts/reference.py --random                      # random-weight GPT-2 (same architecture), no download needed
  python scripts/reference.py                               # real GPT-2 small from Hugging Face
  python scripts/reference.py --model smollm2 --random      # random-weight SmolLM2 (same architecture, fewer blocks)
  python scripts/reference.py --model smollm2               # real SmolLM2-135M-Instruct from Hugging Face

Writes tests/fixtures/<model>.safetensors (random mode only) and tests/fixtures/reference[-smollm2].json.
"""
import argparse, json, os
import torch
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["gpt2", "smollm2"], default="gpt2")
ap.add_argument("--random", action="store_true")
ap.add_argument("--layers", type=int, default=None, help="blocks of the random model (default: 12 for GPT-2, 4 for SmolLM2)")
args = ap.parse_args()

root = os.path.join(os.path.dirname(__file__), "..")
out_dir = os.path.join(root, "tests", "fixtures")
os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(0)

# The same pinned version of each Hugging Face repository as the app
with open(os.path.join(root, "src", "engine", "modelManifest.json")) as f:
    REVISION = json.load(f)["gpt2" if args.model == "gpt2" else "smollm2-135m-instruct"]["revision"]

# Strings whose token ids are checked against the Hugging Face tokenizer (SmolLM2 only)
TOKENIZER_CASES = [
    "The cat sat on the mat. It was",
    "Once upon a time, there was a",
    "In 2024, 1,234 people paid $56.78 each.",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)",
    "  two spaces, tabs\there, and a newline\n\nend",
    "Unicode: café, naïve, 日本語のテキスト, emoji 🙂, ½ ²",
    "<|endoftext|>Hello again<|endoftext|>",
    "<|im_start|>user\nHi there!<|im_end|>\n<|im_start|>assistant\n",
    "I'm sure they'll say we've done it'S fine",
]


# Questions whose chat prompt (token ids) and greedy answer are checked (SmolLM2-Instruct only)
CHAT_QUESTIONS = ["What is the capital of France?", "Write a haiku about the sea."]
CHAT_MAX_NEW = 128


def nontrivial(model, pred):
    """Make biases and norm gains non-trivial so they are really tested."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if pred(name):
                p.add_(torch.randn_like(p) * 0.1)


if args.model == "gpt2":
    from transformers import GPT2Config, GPT2LMHeadModel
    if args.random:
        cfg = GPT2Config(n_layer=args.layers or 12, n_embd=768, n_head=12, n_positions=1024, vocab_size=50257)
        cfg._attn_implementation = "eager"
        model = GPT2LMHeadModel(cfg).eval()
        nontrivial(model, lambda n: n.endswith("bias") or ".ln_" in n)
        sd = {k.replace("transformer.", ""): v.contiguous() for k, v in model.state_dict().items()
              if k.startswith("transformer.") and not k.endswith(".attn.bias") and not k.endswith("masked_bias")}
        save_file(sd, os.path.join(out_dir, "model.safetensors"))
        weights = "tests/fixtures/model.safetensors"
    else:
        model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", revision=REVISION, attn_implementation="eager").eval()
        weights = "public/models/gpt2/model.safetensors"
    tokens = [464, 3797, 3332, 319, 262, 2603, 13, 632, 373]  # "The cat sat on the mat. It was"
    extra = [257, 845]  # two more tokens appended one by one
    out_name = "reference.json"
    config = None
    tok_cases = []
    chat = None
else:
    from transformers import LlamaConfig, LlamaForCausalLM
    repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
    if args.random:
        cfg = LlamaConfig(hidden_size=576, intermediate_size=1536, num_hidden_layers=args.layers or 4,
                          num_attention_heads=9, num_key_value_heads=3, vocab_size=49152, max_position_embeddings=8192,
                          rope_theta=100000.0, rms_norm_eps=1e-5, tie_word_embeddings=True, hidden_act="silu")
        cfg._attn_implementation = "eager"
        model = LlamaForCausalLM(cfg).eval()
        nontrivial(model, lambda n: "norm" in n)
        sd = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
        save_file(sd, os.path.join(out_dir, "smollm2.safetensors"))
        weights = "tests/fixtures/smollm2.safetensors"
        config = "tests/fixtures/smollm2-config.json"
        with open(os.path.join(root, config), "w") as f:
            f.write(cfg.to_json_string())
        tokens = [504, 2644, 3290, 335, 260, 2489, 30, 657, 436]
        extra = [253, 1345]
        tok_cases = []
        chat = None
    else:
        from transformers import AutoTokenizer
        model = LlamaForCausalLM.from_pretrained(repo, revision=REVISION, attn_implementation="eager", dtype=torch.float32).eval()
        tok = AutoTokenizer.from_pretrained(repo, revision=REVISION)
        weights = "public/models/smollm2-135m-instruct/model.safetensors"
        config = "public/models/smollm2-135m-instruct/config.json"
        tokens = tok("The cat sat on the mat. It was")["input_ids"]
        extra = tok(" a very", add_special_tokens=False)["input_ids"][:2]
        # Compare with the tokenizers library reading the same tokenizer.json the app reads. (transformers 5 builds
        # its own GPT-2 style pipeline for this model, which differs for rare characters such as "½".)
        from tokenizers import Tokenizer
        raw = Tokenizer.from_file(os.path.join(root, "public/models/smollm2-135m-instruct/tokenizer.json"))
        tok_cases = [{"text": t, "ids": raw.encode(t, add_special_tokens=False).ids} for t in TOKENIZER_CASES]
        # Chat template: the official one (tokenizer_config.json), with its default system message, and greedy
        # answers that must end with <|im_end|>
        chat = []
        for q in CHAT_QUESTIONS:
            ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=True)
            if hasattr(ids, "keys"):  # some transformers versions return a BatchEncoding
                ids = ids["input_ids"]
            ids = [int(i) for i in ids]
            with torch.no_grad():
                out = model.generate(torch.tensor([ids]), max_new_tokens=CHAT_MAX_NEW, do_sample=False,
                                     eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"), pad_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
            chat.append({"user": q, "ids": ids, "answer": [int(i) for i in out[0, len(ids):]]})
    out_name = "reference-smollm2.json"

with torch.no_grad():
    o = model(torch.tensor([tokens + extra]), output_hidden_states=True, output_attentions=True)
hs = o.hidden_states  # embeddings, after each block (last one has the final norm applied)
ref = {
    "model": args.model,
    "weights": weights,
    "config": config,
    "tokens": tokens,
    "extra": extra,
    "nLayer": model.config.num_hidden_layers,
    # residual stream after embedding and after each block except the last (HF applies the final norm to the last one)
    "hidden": [h[0].tolist() for h in hs[:-1]],
    "final_ln": hs[-1][0].tolist(),
    "attn_l0_h0": o.attentions[0][0, 0].tolist(),
    "attn_l0_hlast": o.attentions[0][0, -1].tolist(),
    "logits_last": [o.logits[0, i, :].tolist() for i in range(len(tokens) - 1, len(tokens) + len(extra))],
    "tokenizer_cases": tok_cases,
    "chat": chat,
}


# ---- ablation: heads, a whole attention output and an MLP replaced by 0, with PyTorch hooks ----
def blocks_of(m):
    return m.transformer.h if args.model == "gpt2" else m.model.layers


def ablated_logits(m, toks, heads=(), attn=(), mlp=(), steer=None):
    """Logits for every position with the given parts changed, the way the app does it:
    a head's slice of the merged heads is multiplied before the output projection; a whole attention output or MLP
    output is multiplied. heads: (l, h) or (l, h, factor); attn and mlp: l or (l, factor); a missing factor is 0.
    steer: (layer, vector, scale) adds scale * vector to the residual stream entering that block, except at position 0."""
    hooks = []
    hd = m.config.hidden_size // m.config.num_attention_heads if args.model == "gpt2" else getattr(m.config, "head_dim", None) or m.config.hidden_size // m.config.num_attention_heads
    f = lambda e: (e, 0.0) if isinstance(e, int) else (e[0], float(e[1]))
    hf = lambda e: (e[0], e[1], float(e[2]) if len(e) > 2 else 0.0)
    attn = dict(f(e) for e in attn)
    mlp = dict(f(e) for e in mlp)
    heads = [hf(e) for e in heads]
    for i, blk in enumerate(blocks_of(m)):
        proj = blk.attn.c_proj if args.model == "gpt2" else blk.self_attn.o_proj
        down = blk.mlp.c_proj if args.model == "gpt2" else blk.mlp.down_proj
        hs = [(h, sc) for (l, h, sc) in heads if l == i]
        if hs:
            def pre(mod, inp, hs=hs):
                x = inp[0].clone()
                for h, sc in hs:
                    x[..., h * hd:(h + 1) * hd] *= sc
                return (x,) + tuple(inp[1:])
            hooks.append(proj.register_forward_pre_hook(pre))
        if i in attn:
            hooks.append(proj.register_forward_hook(lambda mod, inp, out, sc=attn[i]: out * sc))
        if i in mlp:
            hooks.append(down.register_forward_hook(lambda mod, inp, out, sc=mlp[i]: out * sc))
        if steer is not None and steer[0] == i:
            def add(mod, a, kw, v=steer[1], sc=steer[2]):
                x = (a[0] if a else kw["hidden_states"]).clone()
                x[:, 1:, :] += sc * v
                if a:
                    return (x,) + tuple(a[1:]), kw
                kw = dict(kw); kw["hidden_states"] = x
                return a, kw
            hooks.append(blk.register_forward_pre_hook(add, with_kwargs=True))
    try:
        with torch.no_grad():
            return m(torch.tensor([toks])).logits[0]
    finally:
        for h in hooks:
            h.remove()


def residual_mean(m, toks, layer):
    """Mean of the residual stream entering block `layer` over positions 1.. (position 0 is the start token)."""
    with torch.no_grad():
        hs = m(torch.tensor([toks]), output_hidden_states=True).hidden_states[layer][0]
    return hs[1:].mean(0), hs[1:].norm(dim=-1).mean()


def steering_vector(m, a, b, layer, start, pad):
    if not b:
        b = [pad] * len(a)
    ma, na = residual_mean(m, [start] + a, layer)
    mb, nb = residual_mean(m, [start] + b, layer)
    return ma - mb, float((na + nb) / 2)


L = model.config.num_hidden_layers
H = model.config.num_attention_heads
abl = {"heads": [[1, 0], [1, H - 1], [L - 1, 2]], "attn": [0], "mlp": [L - 2]}
lg = ablated_logits(model, tokens, [tuple(x) for x in abl["heads"]], abl["attn"], abl["mlp"])
abl["logits_last"] = lg[-1].tolist()
ref["ablation"] = abl
# factors other than 0 (weaken, strengthen, turn around)
sab = {"heads": [[1, 0, 0.5], [L - 1, 1, -1]], "attn": [[0, 2]], "mlp": [[L - 2, -0.5]]}
lg = ablated_logits(model, tokens, [tuple(x) for x in sab["heads"]], [tuple(x) for x in sab["attn"]], [tuple(x) for x in sab["mlp"]])
sab["logits_last"] = lg[-1].tolist()
ref["ablation_scaled"] = sab

# ---- steering: vector A - B at the residual stream entering block SL, added with a scale ----
if args.random:
    start, pad = (50256, 220) if args.model == "gpt2" else (0, 216)
    sa, sb = [100, 200, 300], [400, 500]
    stok = None
else:
    from transformers import AutoTokenizer
    stok = AutoTokenizer.from_pretrained("openai-community/gpt2" if args.model == "gpt2" else "HuggingFaceTB/SmolLM2-135M-Instruct", revision=REVISION)
    enc = lambda t: stok(t, add_special_tokens=False)["input_ids"]
    start, pad = stok.convert_tokens_to_ids("<|endoftext|>"), enc(" ")[0]
    sa, sb = enc("Love"), enc("Hate")
SL = min(6, L - 1)
vec, rnorm = steering_vector(model, sa, sb, SL, start, pad)
lg = ablated_logits(model, tokens, steer=(SL, vec, 4.0))
ref["steering"] = {"layer": SL, "a": sa, "b": sb, "start": start, "pad": pad, "scale": 4.0, "vector": vec.tolist(),
                   "resid_norm": rnorm, "logits_last": lg[-1].tolist()}
print("steering Love-Hate at block %d: |v| = %.2f, mean |residual| = %.2f" % (SL, float(vec.norm()), rnorm))

if stok is not None:
    # Printed only: greedy continuations with steering, for choosing the examples and defaults of the Experiment page
    def steer_text(prompt, layer, a, b, scale, n=20):
        v, _ = steering_vector(model, enc(a), enc(b) if b else [], layer, start, pad)
        ids = enc(prompt)
        for _ in range(n):
            nxt = int(ablated_logits(model, ids, steer=(layer, v, scale))[-1].argmax())
            ids.append(nxt)
        return stok.decode(ids[len(enc(prompt)):])
    W = stok.convert_ids_to_tokens
    # the examples of the steering tab (src/ui/SteerView.tsx), at the five strengths each one tries
    for (a, b, layer, mx, prompt) in [("Love", "Hate", 6, 1, "I think that you are"), ("Happy", "Sad", 4, 1, "Today I feel"),
                                      (" weddings", "", 4, 0.5, "I went up to my friend and said")]:
        layer = min(layer, L - 1)
        v, rn = steering_vector(model, enc(a), enc(b) if b else [], layer, start, pad)
        print("STEER %r-%r block %d |v| %.1f mean|x| %.1f, prompt %r" % (a, b, layer, float(v.norm()), rn, prompt))
        for scale in [-mx, -mx / 2, 0, mx / 2, mx]:
            print("   %+5.2f  %r" % (scale, steer_text(prompt, layer, a, b, scale)))

# Indirect-object example of the Experiment page (real GPT-2 only): p(" Mary") with and without the name mover heads
if args.model == "gpt2" and not args.random:
    ioi = [2215, 5335, 290, 1757, 1816, 284, 262, 3650, 11, 1757, 2921, 257, 4144, 284]
    p0 = torch.softmax(ablated_logits(model, ioi)[-1], -1)
    p1 = torch.softmax(ablated_logits(model, ioi, [(9, 6), (9, 9), (10, 0)])[-1], -1)
    ref["ioi"] = {"tokens": ioi, "mary": 5335, "john": 1757, "heads": [[9, 6], [9, 9], [10, 0]],
                  "p_mary": float(p0[5335]), "p_john": float(p0[1757]), "p_mary_ablated": float(p1[5335]), "p_john_ablated": float(p1[1757])}
    print("IOI p(Mary): %.4f -> %.4f with heads 9.6, 9.9 and 10.0 off" % (ref["ioi"]["p_mary"], ref["ioi"]["p_mary_ablated"]))
    # other parts, for choosing and describing the example (printed only)
    cases = {
        "name movers 9.6 9.9 10.0": dict(heads=[(9, 6), (9, 9), (10, 0)]),
        "S-inhibition 7.3 7.9 8.6 8.10": dict(heads=[(7, 3), (7, 9), (8, 6), (8, 10)]),
        "all heads of block 9": dict(heads=[(9, h) for h in range(12)]),
        "all heads of blocks 9 and 10": dict(heads=[(l, h) for l in (9, 10) for h in range(12)]),
        "attention of blocks 7-10": dict(attn=[7, 8, 9, 10]),
        "MLP 0": dict(mlp=[0]),
    }
    for name, c in cases.items():
        pr = torch.softmax(ablated_logits(model, ioi, c.get("heads", ()), c.get("attn", ()), c.get("mlp", ()))[-1], -1)
        top = torch.topk(pr, 3)
        print("IOI %-32s p(Mary) %.3f  p(John) %.3f  top %s" % (name, float(pr[5335]), float(pr[1757]), [(int(i), round(float(v), 3)) for v, i in zip(top.values, top.indices)]))

# ---- activation patching: the clean run's values put into the corrupted run, with PyTorch hooks ----
def patched_logits(m, toks, src_toks, site):
    """Last-position logits of `toks` with one place taken from the run of `src_toks` (same length), as the app does:
    ('resid', l, pos): residual stream entering block l (l = L: after the last block, before the final norm);
    ('head', l, h, pos|None): head h's slice before the output projection; ('attn'|'mlp', l, pos|None): block outputs."""
    hd = m.config.hidden_size // m.config.num_attention_heads
    blks = blocks_of(m)
    store = {}
    def proj_of(b): return b.attn.c_proj if args.model == "gpt2" else b.self_attn.o_proj
    def down_of(b): return b.mlp.c_proj if args.model == "gpt2" else b.mlp.down_proj
    kind, l = site[0], site[1]
    # 1. record the source values
    hooks = []
    if kind == "head":
        hooks.append(proj_of(blks[l]).register_forward_pre_hook(lambda mod, inp: store.__setitem__("v", inp[0].clone())))
    elif kind in ("attn", "mlp"):
        mod = proj_of(blks[l]) if kind == "attn" else down_of(blks[l])
        hooks.append(mod.register_forward_hook(lambda mod, inp, out: store.__setitem__("v", out.clone())))
    with torch.no_grad():
        o = m(torch.tensor([src_toks]), output_hidden_states=True)
    for h in hooks: h.remove()
    if kind == "resid":
        hsrc = o.hidden_states[l][0] if l < len(blks) else None
    # 2. run the target with the value put in
    hooks = []
    if kind == "resid" and l < len(blks):
        pos = site[2]
        def pre(mod, a, kw, v=hsrc[pos].clone()):
            x = (a[0] if a else kw["hidden_states"]).clone()
            x[0, pos] = v
            if a: return (x,) + tuple(a[1:]), kw
            kw = dict(kw); kw["hidden_states"] = x; return a, kw
        hooks.append(blks[l].register_forward_pre_hook(pre, with_kwargs=True))
    elif kind == "resid":
        # after the last block: replace the last block's output before the final norm
        pos = site[2]
        with torch.no_grad():
            src_hs = []
            hk = blks[-1].register_forward_hook(lambda mod, inp, out: src_hs.append((out[0] if isinstance(out, tuple) else out).clone()))
            m(torch.tensor([src_toks])); hk.remove()
        def post(mod, inp, out, v=src_hs[0][0, pos].clone()):
            x = (out[0] if isinstance(out, tuple) else out).clone(); x[0, pos] = v
            return (x,) + tuple(out[1:]) if isinstance(out, tuple) else x
        hooks.append(blks[-1].register_forward_hook(post))
    elif kind == "head":
        h, pos = site[2], site[3]
        def pre(mod, inp, v=store["v"]):
            x = inp[0].clone()
            sl = slice(None) if pos is None else pos
            x[0, sl, h * hd:(h + 1) * hd] = v[0, sl, h * hd:(h + 1) * hd]
            return (x,) + tuple(inp[1:])
        hooks.append(proj_of(blks[l]).register_forward_pre_hook(pre))
    else:
        pos = site[2]
        mod = proj_of(blks[l]) if kind == "attn" else down_of(blks[l])
        def post(mod, inp, out, v=store["v"]):
            x = out.clone(); sl = slice(None) if pos is None else pos
            x[0, sl] = v[0, sl]; return x
        hooks.append(mod.register_forward_hook(post))
    try:
        with torch.no_grad():
            return m(torch.tensor([toks])).logits[0, -1]
    finally:
        for h in hooks: h.remove()


if args.model == "gpt2" and not args.random:
    ioi = [2215, 5335, 290, 1757, 1816, 284, 262, 3650, 11, 1757, 2921, 257, 4144, 284]
    pclean, pcorr = ioi, ioi[:9] + [5335] + ioi[10:]
    a_clean, a_corr = 5335, 1757
    pdiff = 9  # the position where the two prompts differ
else:
    pclean, pcorr = tokens, tokens[:3] + [tokens[3] + 1] + tokens[4:]
    a_clean, a_corr = 11, 13
    pdiff = 3
with torch.no_grad():
    lc = model(torch.tensor([pclean])).logits[0, -1]
    lx = model(torch.tensor([pcorr])).logits[0, -1]
ld = lambda lg: float(lg[a_clean] - lg[a_corr])
sites = [("resid", L // 2, len(pclean) - 1), ("resid", 1, pdiff), ("head", L - 3, 1, None), ("head", L - 2, 0, len(pclean) - 1), ("attn", L - 2, None), ("mlp", 1, None), ("resid", L, len(pclean) - 1)]
ref["patching"] = {"clean": pclean, "corrupt": pcorr, "answers": [a_clean, a_corr], "ld_clean": ld(lc), "ld_corrupt": ld(lx),
                   "cases": [{"site": list(s_), "ld": ld(patched_logits(model, pcorr, pclean, s_))} for s_ in sites]}
print("patching: LD clean %.3f, corrupted %.3f" % (ld(lc), ld(lx)))
if args.model == "gpt2" and not args.random:
    # printed only: the full maps of the IOI example (share of the LD restored), for the design and the manual
    den = ld(lc) - ld(lx)
    print("PATCH resid (rows = block entered, cols = positions 9..13)")
    for l in range(L + 1):
        print("  %2d " % l + " ".join("%6.2f" % ((ld(patched_logits(model, pcorr, pclean, ("resid", l, p))) - ld(lx)) / den) for p in range(9, len(pclean))))
    print("PATCH heads, every position")
    for l in range(L):
        print("  %2d " % l + " ".join("%6.2f" % ((ld(patched_logits(model, pcorr, pclean, ("head", l, h, None))) - ld(lx)) / den) for h in range(H)))
    print("PATCH heads, last position")
    for l in range(L):
        print("  %2d " % l + " ".join("%6.2f" % ((ld(patched_logits(model, pcorr, pclean, ("head", l, h, len(pclean) - 1))) - ld(lx)) / den) for h in range(H)))
    print("PATCH attn / mlp, every position")
    for l in range(L):
        print("  %2d attn %6.2f  mlp %6.2f" % (l, (ld(patched_logits(model, pcorr, pclean, ("attn", l, None))) - ld(lx)) / den, (ld(patched_logits(model, pcorr, pclean, ("mlp", l, None))) - ld(lx)) / den))
    # the second example of the patching tab: both prompts must give their own city
    par, rom = enc(" Paris")[0], enc(" Rome")[0]
    for name, text in (("Eiffel", "The Eiffel Tower is in the city of"), ("Colosseum", "The Colosseum is in the city of")):
        lg = ablated_logits(model, enc(text))[-1]
        pr = torch.softmax(lg, -1)
        print("PATCH example %s (%d tokens): p(Paris) %.3f p(Rome) %.3f LD %.2f top %s" % (name, len(enc(text)), float(pr[par]), float(pr[rom]), float(lg[par] - lg[rom]), W(torch.topk(pr, 3).indices.tolist())))

# ---- logit attribution: each head's direct share of the logit difference, with PyTorch hooks ----
def attribution(m, toks, a, b):
    """Direct logit attribution at the last position: the final norm's scale is frozen at its actual value, so every
    head's output (its slice before the output projection times its rows of the projection) gets share = out · u."""
    blks = blocks_of(m)
    H = m.config.num_attention_heads
    hd = getattr(m.config, "head_dim", None) or m.config.hidden_size // H
    gpt = args.model == "gpt2"
    proj = [blk.attn.c_proj if gpt else blk.self_attn.o_proj for blk in blks]
    norm = m.transformer.ln_f if gpt else m.model.norm
    got = {}
    hooks = [p_.register_forward_pre_hook(lambda mod, inp, l=l: got.__setitem__(l, inp[0][0, -1].clone())) for l, p_ in enumerate(proj)]
    hooks.append(norm.register_forward_pre_hook(lambda mod, inp: got.__setitem__("x", inp[0][0, -1].clone())))
    try:
        with torch.no_grad():
            lg = m(torch.tensor([toks])).logits[0, -1]
            Wu = m.lm_head.weight
            D = Wu[a] - Wu[b]
            x = got["x"]
            if gpt:
                sigma = torch.sqrt(x.var(unbiased=False) + norm.eps)
                v = norm.weight * D
                u = (v - v.mean()) / sigma
            else:
                u = norm.weight * D * torch.rsqrt((x * x).mean() + norm.variance_epsilon)
            heads = []
            for l, p_ in enumerate(proj):
                z = got[l]
                row = []
                for h in range(H):
                    zs = z[h * hd:(h + 1) * hd]
                    out = zs @ p_.weight[h * hd:(h + 1) * hd] if gpt else zs @ p_.weight[:, h * hd:(h + 1) * hd].T
                    row.append(float(out @ u))
                heads.append(row)
        return heads, float(lg[a] - lg[b])
    finally:
        for h_ in hooks: h_.remove()


att_heads, att_ld = attribution(model, pclean, a_clean, a_corr)
ref["attribution"] = {"tokens": pclean, "answers": [a_clean, a_corr], "heads": att_heads, "ld": att_ld}
flat = sorted(((v, l, h) for l, r_ in enumerate(att_heads) for h, v in enumerate(r_)), key=lambda t: -abs(t[0]))[:6]
print("attribution: LD %.3f, largest heads %s" % (att_ld, ["%d.%d %+.2f" % (l, h, v) for v, l, h in flat]))

# ---- causal tracing (Factual recall tab): noise on the subject's embeddings, one place put back from the clean run ----
def trace_cells(ids, span, a_id, noise, sites, window):
    """Mean p(a_id) over the noise samples (noise: [samples, subject tokens, d], added to the embedding output) with one
    site restored from the clean run: (None, pos, l) = output of block l at pos; ('mlp' | 'attn', pos, l) = that output
    of blocks l - window//2 ... l + window//2 at pos. Returns p clean, p noised (no site) and one p per site."""
    s0, s1 = span
    emb = model.get_input_embeddings()
    blk = blocks_of(model)
    S = noise.shape[0]
    def part(b, kind):
        if kind == "mlp": return b.mlp
        if kind == "attn": return b.attn if args.model == "gpt2" else b.self_attn
        return b
    clean = {}
    hk = [part(b, k).register_forward_hook(lambda mod, inp, out, l=l, k=k: clean.__setitem__((k, l), (out[0] if isinstance(out, tuple) else out)[0].clone()))
          for l, b in enumerate(blk) for k in (None, "mlp", "attn")]
    with torch.no_grad():
        p_clean = float(torch.softmax(model(torch.tensor([ids])).logits[0, -1], -1)[a_id])
    for h_ in hk: h_.remove()
    def add_noise(mod, inp, out):
        out = out.clone()
        out[:, s0:s1] += noise.to(out.dtype)
        return out
    def run(site=None):
        hooks = [emb.register_forward_hook(add_noise)]
        if site is not None:
            kind, pos, l = site
            lo, hi = (max(0, l - window // 2), min(L - 1, l + window // 2)) if kind else (l, l)
            for j in range(lo, hi + 1):
                def put(mod, inp, out, j=j):
                    t = out[0] if isinstance(out, tuple) else out
                    t[:, pos] = clean[(kind, j)][pos]
                    return out
                hooks.append(part(blk[j], kind).register_forward_hook(put))
        try:
            with torch.no_grad():
                return float(torch.softmax(model(torch.tensor([ids] * S)).logits[:, -1], -1)[:, a_id].mean())
        finally:
            for h_ in hooks: h_.remove()
    return p_clean, run(), [run(x) for x in sites]


tr_span = (1, 3)
with torch.no_grad():
    tr_ans = int(model(torch.tensor([tokens])).logits[0, -1].argmax())
tr_noise = torch.randn(2, tr_span[1] - tr_span[0], model.config.hidden_size, generator=torch.Generator().manual_seed(3)) * 0.5
tr_sites = [(None, 2, L // 2), (None, len(tokens) - 1, L - 1), ("mlp", 2, 1), ("mlp", len(tokens) - 1, L - 1), ("attn", len(tokens) - 1, L - 2), ("attn", 2, 0)]
tr_clean, tr_corr, tr_p = trace_cells(tokens, tr_span, tr_ans, tr_noise, tr_sites, 3)
ref["trace"] = {"tokens": tokens, "subject": list(tr_span), "answer": tr_ans, "window": 3, "noise": tr_noise.tolist(),
                "p_clean": tr_clean, "p_noised": tr_corr, "cases": [{"site": [k or "resid", pos, l], "p": v} for (k, pos, l), v in zip(tr_sites, tr_p)]}
print("trace: p clean %.4f noised %.4f, cells %s" % (tr_clean, tr_corr, ["%.4f" % v for v in tr_p]))

# ---- printed only: factual recall (causal tracing, Meng et al. 2022) and word order, for choosing the examples ----
if stok is not None:
    FACTS = [
        ("The Eiffel Tower is located in the city of", "Eiffel Tower", " Paris"),
        ("The Colosseum is located in the city of", "Colosseum", " Rome"),
        ("Big Ben is located in the city of", "Big Ben", " London"),
        ("The Statue of Liberty is located in the city of", "Statue of Liberty", " New"),
        ("The capital of Japan is the city of", "Japan", " Tokyo"),
        ("Michael Jordan plays the sport of", "Michael Jordan", " basketball"),
        ("Lionel Messi plays the sport of", "Lionel Messi", " soccer"),
        ("Tiger Woods plays the sport of", "Tiger Woods", " golf"),
        ("Steve Jobs was the founder of", "Steve Jobs", " Apple"),
        ("Bill Gates was the founder of", "Bill Gates", " Microsoft"),
        ("The iPhone is made by", "iPhone", " Apple"),
        ("Toyota is a car company from the country of", "Toyota", " Japan"),
        ("The Great Wall is located in the country of", "Great Wall", " China"),
        ("The mother tongue of Vladimir Putin is", "Vladimir Putin", " Russian"),
        ("The Taj Mahal is located in the country of", "Taj Mahal", " India"),
        ("Mount Fuji is located in the country of", "Mount Fuji", " Japan"),
    ]

    def subject_span(ids, subj):
        """Token positions [a, b) whose decoded text covers the subject (first match)."""
        for a in range(len(ids)):
            for b in range(a + 1, len(ids) + 1):
                if subj in stok.decode(ids[a:b]):
                    while a < b - 1 and subj in stok.decode(ids[a + 1:b]):
                        a += 1
                    return a, b
        return None

    for text, subj, ans in FACTS:
        ids, a_id = enc(text), enc(ans)[0]
        with torch.no_grad():
            pr = torch.softmax(model(torch.tensor([ids])).logits[0, -1], -1)
        rank = int((pr > pr[a_id]).sum()) + 1
        print("FACT %r -> %r: p %.3f rank %d top %s subject %s" % (text, ans, float(pr[a_id]), rank, W(torch.topk(pr, 3).indices.tolist()), subject_span(ids, subj)))

    def trace(text, subj, ans, kinds=("mlp", None, "attn"), window=3, samples=5):
        """Printed map per kind: % of the answer's drop that comes back (see trace_cells)."""
        ids, a_id = enc(text), enc(ans)[0]
        s0, s1 = subject_span(ids, subj)
        emb = model.get_input_embeddings()
        g = torch.Generator().manual_seed(1)
        noise = torch.randn(samples, s1 - s0, emb.weight.shape[1], generator=g) * 3.0 * float(emb.weight.std())
        for kind in kinds:
            p_clean, p_corr, cells = trace_cells(ids, (s0, s1), a_id, noise, [(kind, pos, l) for pos in range(len(ids)) for l in range(L)], window)
            den = p_clean - p_corr
            print("TRACE %r kind %s window %d: p clean %.3f noised %.3f (subject tokens %d..%d); %% of the drop restored" % (text, kind or "resid", window, p_clean, p_corr, s0, s1 - 1))
            for pos in range(len(ids)):
                print("  %2d %-12r " % (pos, W([ids[pos]])[0]) + " ".join("%4d" % round(100 * (cells[pos * L + l] - p_corr) / den) for l in range(L)))

    for text, subj, ans in ([("Bill Gates was the founder of", "Bill Gates", " Microsoft"), ("Steve Jobs was the founder of", "Steve Jobs", " Apple"),
                             ("Tiger Woods plays the sport of", "Tiger Woods", " golf"), ("The Eiffel Tower is located in the city of", "Eiffel Tower", " Paris")]
                            if args.model == "gpt2" else
                            [("The Eiffel Tower is located in the city of", "Eiffel Tower", " Paris"), ("The capital of Japan is the city of", "Japan", " Tokyo")]):
        trace(text, subj, ans)

    # word order: the same words in another order, the top 5 next tokens of each
    for a_, b_ in [("The dog bit the man. The one who got hurt was the", "The man bit the dog. The one who got hurt was the"),
                   ("Mary gave John a book. The book now belongs to", "John gave Mary a book. The book now belongs to"),
                   ("The cat chased the mouse. The animal that ran away was the", "The mouse chased the cat. The animal that ran away was the")]:
        for t_ in (a_, b_):
            with torch.no_grad():
                pr = torch.softmax(model(torch.tensor([enc(t_)])).logits[0, -1], -1)
            top = torch.topk(pr, 5)
            print("ORDER %r: %s" % (t_, ", ".join("%s %.3f" % (W([int(i)])[0], float(v)) for v, i in zip(top.values, top.indices))))

with open(os.path.join(out_dir, out_name), "w") as f:
    json.dump(ref, f)
print("wrote", out_name, "for", weights)
