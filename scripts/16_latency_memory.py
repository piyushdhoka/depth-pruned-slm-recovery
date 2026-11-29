"""Stage 16: inference latency and memory of the unpruned and the pruned (main cut) model.

  python scripts/16_latency_memory.py --model llama        # -> results/llama/latency_memory.json
  python scripts/16_latency_memory.py --table              # -> results/analysis/latency_memory.{json,md,tex}

Healing does not change the architecture (LoRA adapters are merged; last-k trains existing blocks), so the pruned
numbers hold for every healed model of that family. Inputs are random token ids, so the numbers do not depend on any
dataset. Generation is greedy with a fixed number of new tokens (EOS is ignored) so every run decodes the same
length. Each measurement is the median of --repeats timed runs after --warmup untimed runs.

Reported per batch size:
  prefill_ms         one forward pass over the prompt (time to first token)
  decode_ms_per_tok  (generate time - prefill time) / new tokens
  decode_tok_s       batch * new tokens / decode time
  peak_mem_gb        peak allocated GPU memory during generate (weights + KV cache + activations)
"""
import _bootstrap  # noqa: F401
import argparse
import gc
import platform
import statistics
import time

import torch
import transformers

from rah.config import REPO, load_config, paths
from rah.modeling import get_blocks, load_model, prune_model
from rah.pipeline import prune_spec
from rah.utils import get_logger, read_json, write_json

log = get_logger()
MODELS = ["llama", "qwen", "smollm", "olmo"]
OUT = REPO / "results" / "analysis"


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _gb(nbytes):
    return None if nbytes is None else nbytes / 1024 ** 3


def _timed(fn, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        _sync()
        t0 = time.perf_counter()
        fn()
        _sync()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def _random_ids(model, batch: int, length: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    vocab = model.config.vocab_size
    # stay clear of the special tokens that most tokenizers put at the top or bottom of the vocabulary
    lo, hi = min(1000, vocab // 4), max(min(vocab - 1000, vocab), vocab // 2)
    ids = torch.randint(lo, hi, (batch, length), generator=g)
    return ids.to(model.device), torch.ones_like(ids).to(model.device)


@torch.inference_mode()
def measure(model, batch_sizes, prompt_len, new_tokens, warmup, repeats) -> dict:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    out = {
        "n_blocks": len(get_blocks(model)[0]),
        "params_b": sum(p.numel() for p in model.parameters()) / 1e9,
        "weights_gb": _gb(torch.cuda.memory_allocated()) if torch.cuda.is_available() else
        _gb(sum(p.numel() * p.element_size() for p in model.parameters())),
        "by_batch": {},
    }
    pad = model.generation_config.pad_token_id
    if pad is None:
        pad = model.generation_config.eos_token_id
        pad = pad[0] if isinstance(pad, (list, tuple)) else pad
    for b in batch_sizes:
        ids, mask = _random_ids(model, b, prompt_len)
        try:
            prefill = _timed(lambda: model(input_ids=ids, attention_mask=mask, use_cache=True, logits_to_keep=1),
                             warmup, repeats)

            def gen():
                return model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=new_tokens,
                                      min_new_tokens=new_tokens, do_sample=False, temperature=None, top_p=None,
                                      top_k=None, pad_token_id=pad)

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            total = _timed(gen, warmup, repeats)
            peak = _gb(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
            decode = max(total - prefill, 1e-9)
            out["by_batch"][str(b)] = {
                "prefill_ms": prefill * 1e3,
                "generate_s": total,
                "decode_ms_per_tok": decode / new_tokens * 1e3,
                "decode_tok_s": b * new_tokens / decode,
                "peak_mem_gb": peak,
            }
            log.info(f"  batch {b}: prefill {prefill * 1e3:.1f} ms, decode {b * new_tokens / decode:.1f} tok/s, "
                     f"peak {peak if peak is None else round(peak, 2)} GB")
        except torch.cuda.OutOfMemoryError:
            log.warning(f"  batch {b}: out of memory")
            out["by_batch"][str(b)] = None
            torch.cuda.empty_cache()
    return out


def run_model(name, args):
    cfg = load_config(name)
    p = paths(cfg)
    spec = prune_spec(p, "main")
    torch.manual_seed(0)
    log.info(f"{name}: loading {cfg['model_id']}")
    model = load_model(cfg["model_id"], args.dtype or cfg["dtype"])
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    settings = dict(batch_sizes=args.batch_sizes, prompt_len=args.prompt_len, new_tokens=args.new_tokens,
                    warmup=args.warmup, repeats=args.repeats)
    log.info(f"{name}: unpruned ({spec.n_layers} blocks)")
    unpruned = measure(model, **settings)
    model = prune_model(model, spec)
    log.info(f"{name}: pruned (removed {spec.removed})")
    pruned = measure(model, **settings)
    result = {
        "model": name, "model_id": cfg["model_id"], "dtype": dtype, "removed": spec.removed,
        "settings": settings,
        "env": {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "torch": torch.__version__, "transformers": transformers.__version__,
                "platform": platform.platform()},
        "unpruned": unpruned, "pruned": pruned,
    }
    write_json(p["results"] / "latency_memory.json", result)
    del model
    gc.collect()


def _pct(a, b):
    return None if a in (None, 0) or b is None else 100.0 * (b - a) / a


def table(batch_sizes):
    rows = []
    for name in MODELS:
        f = REPO / "results" / name / "latency_memory.json"
        if not f.exists():
            log.warning(f"missing {f.relative_to(REPO)}; run --model {name} first")
            continue
        r = read_json(f)
        u, q = r["unpruned"], r["pruned"]
        row = {"model": name, "gpu": r["env"]["gpu"], "blocks": f"{q['n_blocks']}/{u['n_blocks']}",
               "params_b": (u["params_b"], q["params_b"]), "weights_gb": (u["weights_gb"], q["weights_gb"])}
        for b in batch_sizes:
            ub, qb = u["by_batch"].get(str(b)), q["by_batch"].get(str(b))
            for key in ("prefill_ms", "decode_tok_s", "peak_mem_gb"):
                row[f"{key}@{b}"] = (ub and ub[key], qb and qb[key])
        rows.append(row)
    write_json(OUT / "latency_memory.json", rows)

    def cell(pair, fmt):
        a, b = pair
        if a is None or b is None:
            return "--"
        pct = _pct(a, b)
        return f"{a:{fmt}} → {b:{fmt}} ({pct:+.0f}%)"

    cols = [("Params (B)", "params_b", ".2f"), ("Weights (GB)", "weights_gb", ".2f")]
    for b in batch_sizes:
        cols += [(f"Prefill ms (b={b})", f"prefill_ms@{b}", ".1f"),
                 (f"Decode tok/s (b={b})", f"decode_tok_s@{b}", ".0f"),
                 (f"Peak GB (b={b})", f"peak_mem_gb@{b}", ".2f")]
    md = ["| Model | Blocks kept | " + " | ".join(c[0] for c in cols) + " |",
          "|---|---|" + "---|" * len(cols)]
    for r in rows:
        md.append(f"| {r['model']} | {r['blocks']} | " + " | ".join(cell(r[k], f) for _, k, f in cols) + " |")
    gpus = sorted({r["gpu"] for r in rows if r["gpu"]})
    md.append("")
    dts = sorted({read_json(REPO / "results" / r["model"] / "latency_memory.json")["dtype"] for r in rows})
    md.append(f"Measured on: {', '.join(gpus) or 'CPU'}, dtype {', '.join(dts)}. Unpruned → pruned (relative change).")
    (OUT / "latency_memory.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # LaTeX: the columns that matter most, at the smallest and the largest batch size
    lo, hi = min(batch_sizes), max(batch_sizes)
    tex_cols = [("Weights (GB)", "weights_gb", ".2f"),
                (f"Prefill (ms, $b{{=}}{lo}$)", f"prefill_ms@{lo}", ".1f"),
                (f"Decode (tok/s, $b{{=}}{lo}$)", f"decode_tok_s@{lo}", ".0f"),
                (f"Decode (tok/s, $b{{=}}{hi}$)", f"decode_tok_s@{hi}", ".0f"),
                (f"Peak mem.\\ (GB, $b{{=}}{hi}$)", f"peak_mem_gb@{hi}", ".2f")]
    nice = {"llama": "Llama-3.2-1B", "qwen": "Qwen2.5-1.5B", "smollm": "SmolLM2-1.7B", "olmo": "OLMo-2-1B"}
    tex = ["\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l c " + "c" * len(tex_cols) + "}", "\\toprule",
           "Model & Blocks & " + " & ".join(c[0] for c in tex_cols) + " \\\\", "\\midrule"]
    for r in rows:
        cells = []
        for _, k, f in tex_cols:
            a, b = r[k]
            cells.append("--" if a is None or b is None else
                         f"{a:{f}} $\\to$ {b:{f}} ({_pct(a, b):+.0f}\\%)")
        tex.append(f"{nice.get(r['model'], r['model'])} & {r['blocks']} & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}"]
    (OUT / "latency_memory.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=MODELS + ["smoke"], help="measure one model")
    ap.add_argument("--table", action="store_true", help="collect all models into results/analysis/")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default=None,
                    help="override the config dtype; use float16 on GPUs without bfloat16 (e.g. T4)")
    args = ap.parse_args()
    if not args.model and not args.table:
        ap.error("give --model NAME or --table")
    if args.model:
        run_model(args.model, args)
    if args.table:
        table(args.batch_sizes)


if __name__ == "__main__":
    main()
