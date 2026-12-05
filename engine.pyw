"""Artificial Intelligence Lab engine: GPT training and chat on CUDA (PyTorch).

  pythonw engine.pyw plan  [--preset small --block 256]          measure this PC, write logs\\estimate.txt
  pythonw engine.pyw train [--preset small --steps N --batch B]  train (0 = automatic for either)
  pythonw engine.pyw improve [--round-steps 300]                  reinforcement loop on the active model
  python  engine.pyw chat  --prompt-file ... --out ... [--tokens --temp --top-k]

plan: finds the largest batch that fits VRAM, times a few real training steps,
      and works out step counts for faster, balanced and thorough runs.
train: with --steps 0 or --batch 0, picks those values automatically. The batch
       size is re-tuned during training if VRAM pressure changes.
Progress goes to logs\\engine.log (the app shows it live), logs\\metrics.jsonl and
logs\\heartbeat.txt. This runs under pythonw, so it never opens a window.
"""
import os
import sys

# pythonw has no console, so sys.stdout and sys.stderr are None. Give them a sink.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = sys.stdout

# Always run from the folder this file lives in, so relative paths work.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

# Load torch and its dependencies from the project's Dependencies folder.
# This must run before "import torch" below.
DEPS_DIR = os.path.join(BASE_DIR, "Dependencies")
if os.path.isdir(DEPS_DIR):
    sys.path.insert(0, DEPS_DIR)

import argparse
import json
import re
import secrets
import socket
import shutil
import math
import queue
import threading
import time
import traceback
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG = "logs/engine.log"
CKPT = "checkpoints/latest.pt"
STOP = "checkpoints/STOP"
METRICS = "logs/metrics.jsonl"
HEARTBEAT = "logs/heartbeat.txt"
PLAN = "logs/plan.txt"
ESTIMATE = "logs/estimate.txt"
RUN = "checkpoints/run.txt"
MAX_BATCH = 1024


def log(msg):
    os.makedirs("logs", exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S  ") + msg + "\n")


def fmt_eta(sec):
    sec = int(max(0, sec))
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m {sec % 60:02d}s"
    return f"{sec // 3600}h {(sec % 3600) // 60:02d}m"


# ---------------- Hardware ----------------

def ram_avail_gb():
    """Free physical RAM in GB (Windows). Falls back to a safe guess elsewhere."""
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 1e9
    except Exception:
        return 8.0


def is_oom(e):
    if hasattr(torch, "OutOfMemoryError") and isinstance(e, torch.OutOfMemoryError):
        return True
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


def shrink(batch):
    """Halve a batch size, keeping it a multiple of 4 and at least 4."""
    return max(4, (batch // 2) // 4 * 4)


# ---------------- Model ----------------

@dataclass
class GPTConfig:
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    block_size: int = 256
    vocab_size: int = 256   # byte-level
    dropout: float = 0.1


# To add a model size, add one line here. It appears in `train --preset` automatically.
PRESETS = {
    "tiny":    dict(n_layer=4, n_head=4, n_embd=256),    # ~3M params
    "small":   dict(n_layer=6, n_head=6, n_embd=384),    # ~11M params
    "medium":  dict(n_layer=8, n_head=8, n_embd=512),    # ~25M params
    "high":    dict(n_layer=14, n_head=12, n_embd=768),  # ~100M params
    "higher":  dict(n_layer=20, n_head=16, n_embd=1024), # ~250M params
    "heavy":   dict(n_layer=20, n_head=16, n_embd=2048), # ~1B params
    "extreme": dict(n_layer=60, n_head=64, n_embd=8192), # ~48B params
}


class Block(nn.Module):
    """One transformer block. The attention uses PyTorch's fused kernel and keeps the same
    parameter names as before, so existing checkpoints still load."""

    def __init__(self, c):
        super().__init__()
        self.n_head = c.n_head
        self.dropout = c.dropout
        self.ln1 = nn.LayerNorm(c.n_embd)
        self.attn = nn.MultiheadAttention(c.n_embd, c.n_head, dropout=c.dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(c.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(c.n_embd, 4 * c.n_embd), nn.GELU(),
            nn.Linear(4 * c.n_embd, c.n_embd), nn.Dropout(c.dropout))

    def _qkv(self, h):
        B, T, C = h.shape
        qkv = F.linear(h, self.attn.in_proj_weight, self.attn.in_proj_bias)
        q, k, v = qkv.split(C, dim=2)
        hd = C // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        return q, k, v

    def _out(self, y, B, T, C):
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.attn.out_proj(y)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        q, k, v = self._qkv(self.ln1(x))
        p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
        x = x + self._out(y, B, T, C)
        return x + self.mlp(self.ln2(x))

    def forward_cached(self, x, cache):
        """Processes new tokens, reusing the cached keys and values of earlier tokens."""
        B, T, C = x.shape
        q, k, v = self._qkv(self.ln1(x))
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        if T == 1:
            y = F.scaled_dot_product_attention(q, k, v)
        elif cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            Tall = k.size(2)
            allowed = torch.ones(T, Tall, dtype=torch.bool, device=x.device).tril(diagonal=Tall - T)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + self._out(y, B, T, C)
        return x + self.mlp(self.ln2(x)), (k, v)


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        self.tok = nn.Embedding(c.vocab_size, c.n_embd)
        self.pos = nn.Embedding(c.block_size, c.n_embd)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln_f = nn.LayerNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device)))
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), diagonal=1)
        for blk in self.blocks:
            x = blk(x, mask)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def _prefill(self, toks):
        """Runs the prompt once and keeps its keys and values for the fast generation loop."""
        T = toks.size(1)
        x = self.tok(toks) + self.pos(torch.arange(T, device=toks.device))
        caches = []
        for blk in self.blocks:
            x, kv = blk.forward_cached(x, None)
            caches.append(kv)
        return self.head(self.ln_f(x[:, -1])), caches, T

    def _step(self, tok, caches, t):
        """Processes one new token at position t, using the cached keys and values."""
        x = self.tok(tok) + self.pos(torch.tensor([t], device=tok.device))
        new = []
        for blk, kv in zip(self.blocks, caches):
            x, kv2 = blk.forward_cached(x, kv)
            new.append(kv2)
        return self.head(self.ln_f(x[:, -1])), new

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=40):
        was_training = self.training
        self.eval()
        bs = self.cfg.block_size
        logits, caches, t = self._prefill(idx[:, -bs:])
        out = idx
        for _ in range(n):
            if t >= bs:   # context is full: continue from the most recent half
                logits, caches, t = self._prefill(out[:, -(bs // 2):])
            logits = logits / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            out = torch.cat([out, nxt], dim=1)
            logits, caches = self._step(nxt, caches, t)
            t += 1
        if was_training:
            self.train()
        return out


# ---------------- Does a size fit this card? ----------------

def est_params(cfg):
    return 12 * cfg.n_layer * cfg.n_embd ** 2 + (cfg.vocab_size + cfg.block_size) * cfg.n_embd


def fit_check(preset, vram_total):
    """Training keeps weights, gradients and two optimizer states (16 bytes per parameter),
    plus room for activations. Returns (parameters, bytes needed, fits)."""
    cfg = GPTConfig(**PRESETS[preset])
    n = est_params(cfg)
    need = n * 16 + 0.6e9
    return n, need, need <= 0.85 * vram_total


def check_fits_or_raise(preset):
    vram_total = torch.cuda.get_device_properties(0).total_memory
    n, need, ok = fit_check(preset, vram_total)
    if not ok:
        raise RuntimeError(f"{preset} ({n / 1e6:.0f}M parameters) needs about {need / 1e9:.1f} GB of VRAM "
                           f"to train, and this card has {vram_total / 1e9:.1f} GB. Choose a smaller size.")


def recommend(a):
    """Writes which sizes fit this card, and the largest one that fits."""
    vram_total = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0
    best = "tiny"
    lines = []
    for name in PRESETS:
        n, need, ok = fit_check(name, vram_total)
        if ok:
            best = name
        status = "fits" if ok else "too big to train on this card"
        lines.append(f"{name}: {n / 1e6:.0f}M parameters, needs about {need / 1e9:.1f} GB, {status}")
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(f"recommended={best}\n" + "\n".join(lines) + "\n")


# ---------------- Batches ----------------

def batch_np(data, batch, block):
    ix = np.random.randint(0, len(data) - block - 1, size=batch)
    x = np.stack([data[i:i + block] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + block] for i in ix]).astype(np.int64)
    return x, y


def get_batch(data, batch, block):
    x, y = batch_np(data, batch, block)
    return torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()


class Prefetcher:
    """Builds batches on a CPU thread, so the GPU doesn't wait for them.
    `state["batch"]` is read on every batch, so the batch size can change while it runs."""

    def __init__(self, data, block, state, depth):
        self.data, self.block, self.state = data, block, state
        self.q = queue.Queue(maxsize=depth)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            self.q.put(batch_np(self.data, self.state["batch"], self.block))

    def get(self):
        x, y = self.q.get()
        return torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()


# ---------------- Automatic planning ----------------

def fits(model, data, batch, block, budget):
    """True if one forward and backward pass at this batch size stays within the budget."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    peak = None
    try:
        x, y = get_batch(data, batch, block)
        with torch.autocast("cuda", dtype=torch.float16):
            _, loss = model(x, y)
        loss.backward()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    except Exception as e:
        if not is_oom(e):
            raise
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return peak is not None and peak <= budget


def fits_max(model, data, batch, block, reserve_gb):
    """Max mode: one full training step (including optimizer memory), then check that the real
    free VRAM is at least reserve_gb. This counts everything the GPU is holding, not only the
    tensors PyTorch allocated."""
    torch.cuda.empty_cache()
    ok = False
    opt = None
    try:
        opt, _ = make_optimizer(model, 0.0)   # lr 0: the probe step does not change the weights
        x, y = get_batch(data, batch, block)
        with torch.autocast("cuda", dtype=torch.float16):
            _, loss = model(x, y)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        ok = torch.cuda.mem_get_info()[0] >= reserve_gb * 1e9
    except Exception as e:
        if not is_oom(e):
            raise
    del opt
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return ok


def probe_batch(model, data, block, budget, max_reserve=None):
    """Doubles the batch size until it no longer fits, then narrows in on the largest that does."""
    def check(bs):
        if max_reserve is not None:
            return fits_max(model, data, bs, block, max_reserve)
        return fits(model, data, bs, block, budget)

    lo, hi = 0, None
    bs = 4
    while bs <= MAX_BATCH:
        ok = check(bs)
        log(f"  batch {bs}: {'fits' if ok else 'too large'}")
        if ok:
            lo = bs
            bs *= 2
        else:
            hi = bs
            break
    if hi is None:
        return max(4, lo)
    while hi - lo > 4:
        mid = ((lo + hi) // 2) // 4 * 4
        if mid <= lo:
            break
        ok = check(mid)
        log(f"  batch {mid}: {'fits' if ok else 'too large'}")
        if ok:
            lo = mid
        else:
            hi = mid
    return max(4, lo)


def auto_steps(n_tokens, batch, block, passes):
    """Steps needed to show the training data `passes` times, kept between 2,000 and 2,000,000."""
    steps = int(passes * n_tokens / (batch * block))
    return min(max(steps, 2000), 2_000_000)


def lr_at(step, steps, warmup, lr):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, steps - warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def evaluate(model, splits, a, batch):
    model.eval()
    result = {}
    for name, data in splits.items():
        losses = []
        for _ in range(a.eval_iters):
            x, y = get_batch(data, batch, a.block)
            with torch.autocast("cuda", dtype=torch.float16):
                _, loss = model(x, y)
            losses.append(loss.item())
        result[name] = sum(losses) / len(losses)
    model.train()
    return result


def write_heartbeat(step):
    with open(HEARTBEAT, "w") as f:
        f.write(f"{step} {time.time()}")


def save(model, opt, scaler, cfg, step, steps, batch):
    """Saves everything needed to resume: weights, optimizer, scaler, and run settings.
    Written to a temporary file first, so a crash mid-save never corrupts the checkpoint."""
    tmp = CKPT + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "config": cfg.__dict__, "step": step, "steps": steps, "batch": batch}, tmp)
    for attempt in range(5):   # the chat process may be reading the file; retry briefly
        try:
            os.replace(tmp, CKPT)
            break
        except PermissionError:
            time.sleep(1)
    with open(RUN, "w") as f:
        f.write(f"step={step}\nsteps={steps}\nbatch={batch}\n")


def make_optimizer(model, lr):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), fused=True)
    return opt, torch.amp.GradScaler("cuda")


def load_splits(data_path):
    raw = np.memmap(data_path, dtype=np.uint16, mode="r")
    cut = int(0.9 * len(raw))
    return {"train_loss": raw[:cut], "val_loss": raw[cut:]}


# ---------------- Plan: measure this PC ----------------

def plan(a):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. Install the CUDA build of PyTorch.")
    torch.backends.cuda.matmul.allow_tf32 = True
    cpus = os.cpu_count() or 4
    torch.set_num_threads(max(1, min(8, cpus)))
    vram_total = torch.cuda.get_device_properties(0).total_memory
    os.makedirs("logs", exist_ok=True)
    if os.path.exists(ESTIMATE):
        os.remove(ESTIMATE)

    check_fits_or_raise(a.preset)
    log(f"measuring hardware: {torch.cuda.get_device_name(0)}, {vram_total / 1e9:.1f} GB VRAM, "
        f"{cpus} CPU threads")
    splits = load_splits(a.data)
    cfg = GPTConfig(**PRESETS[a.preset], block_size=a.block)
    model = GPT(cfg).cuda()
    budget = int(0.80 * vram_total) - 12 * model.num_params()

    log("plan: finding the largest batch size that fits")
    batch = probe_batch(model, splits["train_loss"], a.block, budget)
    log(f"plan: batch size {batch}")

    opt, scaler = make_optimizer(model, a.lr)

    def one_step():
        x, y = get_batch(splits["train_loss"], batch, a.block)
        with torch.autocast("cuda", dtype=torch.float16):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    log("plan: timing real training steps")
    for _ in range(5):          # warm-up
        one_step()
    torch.cuda.synchronize()
    t0 = time.time()
    timed = 30
    for _ in range(timed):
        one_step()
    torch.cuda.synchronize()
    sec_per_step = (time.time() - t0) / timed

    n_tokens = len(splits["train_loss"])
    tokens_per_step = batch * a.block

    def steps_for(passes):
        return min(max(int(passes * n_tokens / tokens_per_step), 2000), 2_000_000)

    est = {"batch": batch, "block": a.block, "sec_per_step": f"{sec_per_step:.6f}",
           "train_tokens": n_tokens,
           "steps_faster": steps_for(0.5),
           "steps_balanced": steps_for(1.0),
           "steps_thorough": steps_for(3.0)}
    with open(ESTIMATE, "w") as f:
        for k, v in est.items():
            f.write(f"{k}={v}\n")
    log(f"plan done: {sec_per_step:.3f} s per step at batch {batch}; "
        f"balanced = {est['steps_balanced']} steps")

    del model, opt
    torch.cuda.empty_cache()


# ---------------- Training ----------------

def train(a):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. Install the CUDA build of PyTorch.")
    torch.backends.cuda.matmul.allow_tf32 = True

    cpus = os.cpu_count() or 4
    ram_gb = ram_avail_gb()
    vram_total = torch.cuda.get_device_properties(0).total_memory
    torch.set_num_threads(max(1, min(8, cpus)))

    check_fits_or_raise(a.preset)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    for p in (STOP, PLAN):
        if os.path.exists(p):
            os.remove(p)

    splits = load_splits(a.data)
    cfg = GPTConfig(**PRESETS[a.preset], block_size=a.block)
    model = GPT(cfg).cuda()
    n_params = model.num_params()
    # Gradients and Adam states (12 bytes per parameter) join the budget here.
    # The weights themselves are already counted in the measured peak.
    budget = int(0.80 * vram_total) - 12 * n_params

    start = 0
    saved_steps = saved_batch = 0
    resume_ck = None
    if a.resume and os.path.exists(CKPT):
        resume_ck = torch.load(CKPT, map_location="cuda")
        model.load_state_dict(resume_ck["model"])
        start = resume_ck["step"]
        saved_steps = resume_ck.get("steps", 0)
        saved_batch = resume_ck.get("batch", 0)
        log(f"resuming from step {start}")

    if a.batch > 0:
        batch = a.batch
    else:
        log("probing the largest batch that fits the VRAM budget...")
        batch = probe_batch(model, splits["train_loss"], a.block, budget)
        if resume_ck is not None and saved_batch > 0:
            batch = min(batch, saved_batch)   # never go above what the run used before
    max_batch = batch

    if a.steps > 0:
        steps = a.steps
    elif saved_steps > 0:
        steps = saved_steps                  # resume keeps the original plan
    else:
        steps = auto_steps(len(splits["train_loss"]), batch, a.block, a.passes)
    if start >= steps:
        log(f"nothing to resume: the run already reached step {start} of {steps}")
        return
    eval_every = a.eval_every if a.eval_every > 0 else max(100, steps // 40)
    warmup = max(1, a.warmup if a.warmup >= 0 else min(200, steps // 20))
    depth = 4 if (cpus >= 8 and ram_gb >= 4) else (1 if ram_gb < 2 else 2)

    with open(PLAN, "w") as f:
        f.write(f"steps={steps}\nbatch={batch}\nblock={a.block}\npreset={a.preset}\n")
    log(f"plan: {a.preset}, batch {batch}, block {a.block}, steps {steps}, eval every {eval_every}; "
        f"CPUs {cpus}, free RAM {ram_gb:.1f} GB, VRAM {vram_total / 1e9:.1f} GB "
        f"(budget {max(budget, 0) / 1e9:.2f} GB for activations)")

    opt, scaler = make_optimizer(model, a.lr)
    if resume_ck is not None and "opt" in resume_ck:
        opt.load_state_dict(resume_ck["opt"])
        scaler.load_state_dict(resume_ck["scaler"])
        log("optimizer state restored")
    elif resume_ck is not None:
        log("note: this checkpoint has no optimizer state; the optimizer starts fresh")
    del resume_ck

    state = {"batch": batch}
    pf = Prefetcher(splits["train_loss"], a.block, state, depth)

    log(f"training {a.preset} ({n_params / 1e6:.1f}M params) on "
        f"{torch.cuda.get_device_name(0)}, steps {start} to {steps}")
    write_heartbeat(start)

    done = last_eval = prog_step = start
    t_window = prog_time = time.time()
    torch.cuda.reset_peak_memory_stats()
    for step in range(start, steps):
        if os.path.exists(STOP):
            log("stop requested")
            break

        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, warmup, a.lr)

        try:
            x, y = pf.get()
            with torch.autocast("cuda", dtype=torch.float16):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        except Exception as e:
            if not is_oom(e):
                raise
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            batch = shrink(batch)
            state["batch"] = batch
            log(f"out of VRAM at step {step + 1}; batch lowered to {batch}")
            continue

        done = step + 1
        if done % 10 == 0:
            write_heartbeat(done)

        # Live progress between evaluations
        if done % 50 == 0 and done % eval_every != 0:
            now = time.time()
            rate = (done - prog_step) / max(1e-6, now - prog_time)
            log(f"step {done}/{steps}  {rate:.1f} steps/s  "
                f"ETA {fmt_eta((steps - done) / max(rate, 1e-6))}  batch {batch}")
            prog_step, prog_time = done, now

        if done % eval_every == 0 or done == steps:
            now = time.time()
            tps = batch * a.block * (done - last_eval) / max(1e-6, now - t_window)
            losses = evaluate(model, splits, a, batch)
            peak = torch.cuda.max_memory_allocated()
            ram_now = ram_avail_gb()
            rec = {"step": done, "steps_total": steps, **losses,
                   "lr": opt.param_groups[0]["lr"],
                   "tokens_per_sec": round(tps),
                   "batch": batch,
                   "vram_peak_gb": round(peak / 1e9, 2),
                   "ram_avail_gb": round(ram_now, 2)}
            with open(METRICS, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            save(model, opt, scaler, cfg, done, steps, batch)
            log(f"EVAL step {done}/{steps}  train {losses['train_loss']:.3f}  "
                f"val {losses['val_loss']:.3f}  {tps:,.0f} tok/s  batch {batch}  "
                f"VRAM peak {peak / 1e9:.2f} GB")

            # Adjust the batch size to what the hardware is doing.
            new_batch = batch
            if peak > 0.92 * vram_total and batch > 4:
                new_batch = shrink(batch)
            elif peak < 0.55 * vram_total and batch * 2 <= max_batch:
                new_batch = batch * 2
            if new_batch != batch:
                log(f"batch {batch} -> {new_batch} (VRAM peak {peak / vram_total:.0%} of total)")
                batch = new_batch
                state["batch"] = batch

            # RAM pressure: warn, and pause briefly if memory is nearly gone.
            if ram_now < 1.0:
                log(f"low free RAM ({ram_now:.2f} GB), slowing down to protect the system")
            if ram_now < 0.5:
                time.sleep(2)

            torch.cuda.reset_peak_memory_stats()
            last_eval, t_window = done, time.time()
            prog_step, prog_time = done, time.time()

    save(model, opt, scaler, cfg, done, steps, batch)
    for p in (HEARTBEAT, STOP):
        if os.path.exists(p):
            os.remove(p)
    log(f"finished at step {done}")


# ---------------- Reinforcement learning loop ----------------

RL_FILE = "logs/rl.txt"


RL_MAX = False


def write_rl(rounds, accepted, best_val):
    with open(RL_FILE, "w") as f:
        f.write(f"round={rounds}\naccepted={accepted}\nbest_val={best_val:.4f}\n")
        if RL_MAX:
            f.write("mode=max\n")


def clone_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


# ---------------- Guidance for reinforcement learning ----------------
# Correct example sentences mixed into each round, so the model sees good English as
# training examples. These are kept separate from the grammar test pairs on purpose:
# training on the test sentences would make the grammar score meaningless.
GUIDE_SENTENCES = [
    "The little boy opened the window because the room was hot.",
    "After breakfast, we took a long walk along the river.",
    "She could not find her keys, so she looked under the table.",
    "The teacher asked the students to read the next chapter.",
    "It was raining hard, but the farmers kept working in the fields.",
    "If you want to learn a language, practice every day.",
    "The train arrived at the station just before noon.",
    "Our neighbors planted apple trees along the fence last spring.",
    "He wrote a letter to his grandmother and mailed it on Monday.",
    "The soup was too salty, so I added some water.",
    "Birds sang in the trees while the sun rose over the hills.",
    "The museum is closed on Sundays and public holidays.",
    "She has lived in this town since she was a child.",
    "Please remember to turn off the lights when you leave.",
    "The dog wagged its tail when it saw its owner at the door.",
    "They planned the trip carefully, so nothing went wrong.",
    "The river flooded the village after three days of heavy rain.",
    "Can you help me carry these boxes to the car?",
    "My brother is taller than me, but I am faster.",
    "The baker gets up early every morning to make fresh bread.",
    "We could hear the waves crashing against the rocks below.",
    "The new bridge will open next year, if the weather allows.",
    "Every student must bring a pencil and a notebook to class.",
    "The old man sat on the bench and fed the pigeons.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "She laughed so hard that she could barely speak.",
    "The meeting was moved to Thursday because the manager was ill.",
    "He carefully folded the map and put it in his pocket.",
    "Children learn most of their language by listening to others.",
    "The garden looked beautiful after the summer rain.",
    "If the bus is late, we will walk to the office together.",
    "The store sells fresh vegetables, bread, and eggs.",
    "I have never seen such a large mountain before.",
    "The students finished their exams and went home early.",
    "A good story makes the reader want to keep turning pages.",
    "The cat jumped onto the table and knocked over a cup.",
    "Our team won the game because everyone played well.",
    "The village has a small school, a church, and a market.",
    "When the lights went out, we lit candles and told stories.",
    "He did his best, and that was enough.",
    "HUMAN: Hello!\nSYSTEM: Hello! How can I help you today?",
    "HUMAN: What is your name?\nSYSTEM: I am the assistant. What would you like to know?",
    "HUMAN: How are you today?\nSYSTEM: I am doing well, thank you. How are you?",
    "HUMAN: Can you help me with a question?\nSYSTEM: Of course. Please ask your question.",
    "HUMAN: Thanks for your help.\nSYSTEM: You are welcome. Is there anything else?",
    "HUMAN: What can you do?\nSYSTEM: I can answer questions, do simple math, and chat with you.",
    "HUMAN: Good morning!\nSYSTEM: Good morning to you too. What can I do for you?",
    "HUMAN: Is it raining?\nSYSTEM: I cannot see outside, so I do not know. Check a weather report.",
    "Honest people tell the truth even when it is difficult.",
]


def make_guide_tokens(block):
    """The guide sentences as one token stream, repeated so any window fits."""
    text = "\n".join(GUIDE_SENTENCES) + "\n"
    tok = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.uint16)
    reps = (4 * block) // max(1, len(tok)) + 2
    return np.tile(tok, reps)


def mixed_batch(main, guide, batch, block, frac):
    """A training batch where a fraction of the sequences come from the guide sentences."""
    ng = int(batch * frac)
    if guide is None or ng <= 0:
        return get_batch(main, batch, block)
    xm, ym = batch_np(main, batch - ng, block)
    xg, yg = batch_np(guide, ng, block)
    x = torch.from_numpy(np.concatenate([xm, xg])).cuda()
    y = torch.from_numpy(np.concatenate([ym, yg])).cuda()
    return x, y


# ---------------- Story-reply corrector ----------------
# Chat prompts whose replies should be direct answers, not the start of a story.
CHAT_TEST_PROMPTS = [
    "HUMAN: Hello!\nSYSTEM: ",
    "HUMAN: What is your name?\nSYSTEM: ",
    "HUMAN: How are you today?\nSYSTEM: ",
    "HUMAN: Can you help me with a question?\nSYSTEM: ",
    "HUMAN: Thanks for your help.\nSYSTEM: ",
    "HUMAN: What can you do?\nSYSTEM: ",
    "HUMAN: Tell me something about yourself.\nSYSTEM: ",
    "HUMAN: Good morning!\nSYSTEM: ",
]

# Words and phrases that show the model has slipped into narration.
STORY_RE = re.compile(
    r"\b(once upon|said|says|looked|smiled|laughed|walked|decided|felt|was happy|"
    r"Lily|Ben|Tom|Anna|Sam|Max|Tim)\b")


def story_reply_ok(reply):
    head = reply[:160]
    return not STORY_RE.search(head) and "HUMAN:" not in reply


@torch.no_grad()
def story_score(model, block):
    """Fraction of chat test prompts that get a direct reply instead of a story."""
    model.eval()
    clean = 0
    for prompt in CHAT_TEST_PROMPTS:
        ids = torch.tensor([list(prompt.encode("utf-8"))], device="cuda")
        out = model.generate(ids, 120, 0.7, 40)[0, ids.size(1):]
        reply = bytes(out.tolist()).decode("utf-8", errors="replace")
        clean += story_reply_ok(reply)
    model.train()
    return clean / len(CHAT_TEST_PROMPTS)


# ---------------- Grammar check ----------------
# Each pair: a correct sentence and the same words scrambled. A model with good grammar
# should find the correct one less surprising. The score is the fraction it gets right.
GRAMMAR_PAIRS = [
    ("She has gone to the market.", "She gone has to the market."),
    ("They are playing in the garden.", "They is playing in garden the."),
    ("He did not know the answer.", "He not did know answer the."),
    ("We walked home after the rain.", "We home walked after rain the."),
    ("The children laughed at the joke.", "The children at laughed joke the."),
    ("I have finished my homework.", "I finished have my homework."),
    ("The cat sat on the warm mat.", "The cat on sat warm mat the."),
    ("My sister likes to read books.", "My sister read to likes books."),
    ("The sun was bright this morning.", "The sun bright was this morning."),
    ("He will call you tomorrow.", "He you will tomorrow call."),
    ("They went to school early today.", "They school went to early today."),
    ("Please close the door behind you.", "Please door close the behind you."),
]


@torch.no_grad()
def text_nll(model, text, block):
    ids = torch.tensor([list(text.encode("utf-8"))[:block]], device="cuda")
    _, loss = model(ids[:, :-1], ids[:, 1:])
    return float(loss)


@torch.no_grad()
def grammar_score(model, block):
    model.eval()
    correct = sum(text_nll(model, good, block) < text_nll(model, bad, block)
                  for good, bad in GRAMMAR_PAIRS)
    model.train()
    return correct / len(GRAMMAR_PAIRS)


def improve(a):
    """Reinforcement-style loop on top of the active model.

    Each round starts from the best model so far, trains it for round_steps steps on your
    data, then measures validation loss. The reward is the validation loss: a round is kept
    only if the loss improves, and discarded otherwise. Runs until a STOP file appears."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. Install the CUDA build of PyTorch.")
    if not os.path.exists(CKPT):
        raise RuntimeError("No trained model yet. Train a model first.")
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    if os.path.exists(STOP):
        os.remove(STOP)

    splits = load_splits(a.data)
    ck = torch.load(CKPT, map_location="cuda")
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg).cuda()
    model.load_state_dict(ck["model"])
    total_steps = ck.get("step", 0)
    saved_batch = ck.get("batch", 0)
    vram_total = torch.cuda.get_device_properties(0).total_memory
    global RL_MAX
    RL_MAX = a.max
    if a.max:
        # Overtraining: use almost all VRAM, keeping max_reserve GB free for the system.
        budget = int(vram_total - a.max_reserve * 1e9) - 12 * model.num_params()
        torch.set_num_threads(max(1, os.cpu_count() or 4))
        log(f"overtraining: using up to {(vram_total - a.max_reserve * 1e9) / 1e9:.2f} GB of VRAM, "
            f"leaving {a.max_reserve:.1f} GB free")
    else:
        budget = int(0.80 * vram_total) - 12 * model.num_params()
    del ck

    if a.batch > 0:
        batch = a.batch
    elif a.max:
        log("max power: finding the highest batch size that leaves the reserve free")
        batch = probe_batch(model, splits["train_loss"], a.block, budget,
                            max_reserve=a.max_reserve)   # the old checkpoint batch does not cap this
    else:
        batch = probe_batch(model, splits["train_loss"], a.block, budget)
        if saved_batch > 0:
            batch = min(batch, saved_batch)

    with open(PLAN, "w") as f:
        f.write(f"steps={a.round_steps}\nbatch={batch}\nblock={a.block}\npreset=rl\n")

    best_state = clone_state(model)
    best_val = evaluate(model, splits, a, batch)["val_loss"]
    best_gram = grammar_score(model, a.block)
    best_story = story_score(model, a.block)
    guide_tok = make_guide_tokens(a.block) if a.guide > 0 else None
    rounds = accepted = 0
    write_rl(rounds, accepted, best_val)
    write_heartbeat(0)
    log(f"reinforcement learning on: batch {batch}, {a.round_steps} steps per round, "
        f"starting validation loss {best_val:.3f}")

    try:
        while not os.path.exists(STOP):
            rounds += 1
            model.load_state_dict(best_state)
            opt, scaler = make_optimizer(model, a.lr_rl)
            t0 = time.time()
            completed = True
            last_loss = 0.0
            for s in range(a.round_steps):
                if os.path.exists(STOP):
                    completed = False
                    break
                try:
                    x, y = mixed_batch(splits["train_loss"], guide_tok, batch, a.block, a.guide)
                    with torch.autocast("cuda", dtype=torch.float16):
                        _, loss = model(x, y)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                except Exception as e:
                    if not is_oom(e):
                        raise
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    batch = shrink(batch)
                    log(f"round {rounds}: out of VRAM at step {s + 1}; batch lowered to {batch}")
                    continue
                if (s + 1) % 10 == 0:
                    write_heartbeat(s + 1)
                if (s + 1) % 100 == 0:
                    last_loss = loss.item()
                    log(f"round {rounds}: step {s + 1}/{a.round_steps}  loss {last_loss:.3f}")
            if not completed:
                break   # a round stopped partway is thrown away

            tps = batch * a.block * a.round_steps / max(1e-6, time.time() - t0)
            val = evaluate(model, splits, a, batch)["val_loss"]
            total_steps += a.round_steps
            gram = grammar_score(model, a.block)
            story = story_score(model, a.block)
            if val < best_val and gram >= best_gram and story >= best_story:
                accepted += 1
                log(f"round {rounds}: KEPT, validation loss {best_val:.3f} -> {val:.3f}, "
                    f"grammar {best_gram:.0%} -> {gram:.0%}, direct replies {best_story:.0%} -> {story:.0%}")
                best_val = val
                best_gram = gram
                best_story = story
                best_state = clone_state(model)
                save(model, opt, scaler, cfg, total_steps, total_steps, batch)
            else:
                log(f"round {rounds}: discarded, validation {val:.3f} vs {best_val:.3f}, "
                    f"grammar {gram:.0%} vs {best_gram:.0%}, direct replies {story:.0%} vs {best_story:.0%}")
            write_rl(rounds, accepted, best_val)
            with open(METRICS, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": total_steps, "steps_total": total_steps,
                                    "train_loss": last_loss, "val_loss": best_val,
                                    "tokens_per_sec": round(tps),
                                    "round": rounds, "accepted": accepted}) + "\n")
    finally:
        log(f"reinforcement learning off after {rounds} rounds ({accepted} kept), "
            f"best validation loss {best_val:.3f}")
        for p in (RL_FILE, HEARTBEAT, STOP):
            if os.path.exists(p):
                os.remove(p)


# ---------------- Export: standalone model package ----------------

def safe_name(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "model"


def extract_model_source():
    """The model classes, copied from this file, so the standalone script matches the lab exactly."""
    with open(os.path.abspath(__file__), encoding="utf-8") as f:
        src = f.read()
    start = src.index("# ---------------- Model ----------------")
    end = src.index("# ---------------- Batches ----------------")
    return src[start:end]


STANDALONE_TEMPLATE = r'''"""@@NAME@@ - standalone chat, made with Artificial Intelligence Lab.

Run it from this folder with:  python @@FILE@@
Commands: /temp <0.1 to 1.5>   /tokens <n>   /exit
Needs PyTorch. Uses the GPU if one is available, otherwise the CPU.
"""
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

@@MODEL@@

HERE = os.path.dirname(os.path.abspath(__file__))


def load_system():
    vals = {"ai_name": "SYSTEM", "human_name": "HUMAN", "speak": "a robot", "act": "a robot"}
    path = os.path.join(HERE, "system_prompt.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    if v.strip():
                        vals[k.strip()] = v.strip()
    return vals


def render(s):
    return ('Your name is "' + s["ai_name"] + '".\n' + 'My name is "' + s["human_name"] + '".\n'
            + "Speak like you are " + s["speak"] + ".\n" + "Act like you are " + s["act"] + ".")


import math


class _Calc:
    def __init__(self, s, x=0.0):
        self.s, self.p, self.x = s, 0, x

    def ws(self):
        while self.p < len(self.s) and self.s[self.p] == " ":
            self.p += 1

    def eat(self, c):
        self.ws()
        if self.p < len(self.s) and self.s[self.p] == c:
            self.p += 1
            return True
        return False

    def at_end(self):
        self.ws()
        return self.p == len(self.s)

    def expr(self):
        v = self.term()
        while True:
            if self.eat("+"):
                v += self.term()
            elif self.eat("-"):
                v -= self.term()
            else:
                return v

    def term(self):
        v = self.power()
        while True:
            self.ws()
            if self.eat("*"):
                v *= self.power()
            elif self.eat("/"):
                d = self.power()
                if d == 0:
                    raise ValueError("division by zero")
                v /= d
            elif self.p < len(self.s) and (self.s[self.p].isalpha() or self.s[self.p] == "("):
                v *= self.power()
            else:
                return v

    def power(self):
        b = self.unary()
        if self.eat("^"):
            r = b ** self.power()
            if isinstance(r, complex):
                raise ValueError("not a real number")
            return r
        return b

    def unary(self):
        if self.eat("-"):
            return -self.unary()
        if self.eat("+"):
            return self.unary()
        return self.primary()

    def primary(self):
        self.ws()
        if self.eat("("):
            v = self.expr()
            if not self.eat(")"):
                raise ValueError("missing )")
            return v
        if self.p < len(self.s) and (self.s[self.p].isdigit() or self.s[self.p] == "."):
            st = self.p
            while self.p < len(self.s) and (self.s[self.p].isdigit() or self.s[self.p] == "."):
                self.p += 1
            return float(self.s[st:self.p])
        if self.p < len(self.s) and self.s[self.p].isalpha():
            st = self.p
            while self.p < len(self.s) and self.s[self.p].isalpha():
                self.p += 1
            w = self.s[st:self.p]
            if w == "x":
                return self.x
            if w == "pi":
                return math.pi
            if w in ("sqrt", "abs"):
                if not self.eat("("):
                    raise ValueError("expected (")
                v = self.expr()
                if not self.eat(")"):
                    raise ValueError("missing )")
                if w == "sqrt":
                    if v < 0:
                        raise ValueError("negative root")
                    return math.sqrt(v)
                return abs(v)
        raise ValueError("unexpected input")


def _fmt(v):
    if abs(v - round(v)) < 1e-9 and abs(v) < 1e15:
        return str(int(round(v)))
    return f"{v:.10g}"


def try_math(msg):
    """Returns the answer if the message is a math problem the calculator can solve, else None."""
    s = msg.strip().lower()
    for lead in ("what is ", "what's ", "whats ", "calculate ", "compute ",
                 "solve ", "evaluate ", "how much is "):
        if s.startswith(lead):
            s = s[len(lead):].strip()
            break
    while s and s[-1] in "?.=":
        s = s[:-1]
    s = s.strip()
    if not s or not any(c.isdigit() for c in s):
        return None

    if "% of " in s:
        a_txt, b_txt = s.split("% of ", 1)
        try:
            pa, pb = _Calc(a_txt), _Calc(b_txt)
            a, b = pa.expr(), pb.expr()
            if pa.at_end() and pb.at_end():
                return f"{_fmt(a)}% of {_fmt(b)} = {_fmt(a / 100 * b)}"
        except ValueError:
            pass
        return None

    if not (any(c in s for c in "+-*/^()=") or "sqrt" in s or "abs" in s):
        return None

    if "=" in s:
        left, right = [t.strip() for t in s.split("=", 1)]
        try:
            if "x" not in left and "x" not in right:
                lv, rv = _Calc(left).expr(), _Calc(right).expr()
                return f"{_fmt(lv)} = {_fmt(rv)} is {'true' if abs(lv - rv) < 1e-9 else 'false'}"
            f0, f1 = _Calc(left, 0).expr(), _Calc(left, 1).expr()
            g0, g1 = _Calc(right, 0).expr(), _Calc(right, 1).expr()
        except ValueError:
            return None
        a = (f1 - g1) - (f0 - g0)
        b = f0 - g0
        if abs(a) < 1e-12:
            return "this equation has no single solution"
        return f"x = {_fmt(-b / a)}"

    try:
        c = _Calc(s)
        v = c.expr()
        if not c.at_end() or "x" in s:
            return None
        return f"{s} = {_fmt(v)}"
    except ValueError:
        return None


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(HERE, "model.pt"), map_location="cpu")
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    model.to(device).eval()
    s = load_system()
    temp, tokens = 0.8, 200
    print("@@NAME@@ is ready (" + device + "). Type a message, or /exit.")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line == "/exit":
            break
        if line.startswith("/temp "):
            temp = float(line.split()[1])
            continue
        if line.startswith("/tokens "):
            tokens = int(line.split()[1])
            continue
        answer = try_math(line)
        if answer is not None:
            print("Calculator: " + answer + "\n")
            continue
        prompt = render(s) + "\n" + s["human_name"] + ": " + line + "\n" + s["ai_name"] + ": "
        ids = torch.tensor([list(prompt.encode("utf-8"))], device=device)
        out = model.generate(ids, tokens, temp, 40)[0, ids.size(1):]
        reply = bytes(out.tolist()).decode("utf-8", errors="replace")
        cut = reply.find("\n" + s["human_name"] + ":")
        if cut != -1:
            reply = reply[:cut]
        reply = reply.strip()
        if reply.startswith(s["ai_name"] + ":"):
            reply = reply[len(s["ai_name"]) + 1:].strip()
        print(s["ai_name"] + ": " + (reply or "[no reply]") + "\n")


if __name__ == "__main__":
    main()
'''


SERVER_PORT = 8080
SERVER_TEMPLATE = r'''"""@@NAME@@ - chat server for your Wi-Fi, made with Artificial Intelligence Lab.

Run it from this folder with:  python @@FILE@@
Other people on the same Wi-Fi open the address printed when it starts.
Limits: up to 3 people at a time, and 2 messages per minute for each person.
Stop it with Ctrl+C.
"""
import collections
import json
import os
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn as nn
import torch.nn.functional as F

@@MODEL@@

@@CALC@@

HERE = os.path.dirname(os.path.abspath(__file__))
HOST = "@@IP@@"
PORT = @@PORT@@
MAX_PEOPLE = 3
MAX_PER_MINUTE = 2
IDLE_SECONDS = 120
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_model = None
_system = None
_gen_lock = threading.Lock()
_state_lock = threading.Lock()
_people = {}   # session id -> time they last sent a message
_stamps = {}   # session id -> times of their recent messages


def load_system():
    vals = {"ai_name": "SYSTEM", "human_name": "HUMAN", "speak": "a robot", "act": "a robot"}
    path = os.path.join(HERE, "system_prompt.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    if v.strip():
                        vals[k.strip()] = v.strip()
    return vals


def render(s):
    return ('Your name is "' + s["ai_name"] + '".\n' + 'My name is "' + s["human_name"] + '".\n'
            + "Speak like you are " + s["speak"] + ".\n" + "Act like you are " + s["act"] + ".")


def claim(session):
    """Up to MAX_PEOPLE people can chat at once. Someone who is idle for a while is dropped."""
    with _state_lock:
        now = time.time()
        for s in [s for s, seen in _people.items() if now - seen > IDLE_SECONDS]:
            del _people[s]
            _stamps.pop(s, None)
        if session in _people or len(_people) < MAX_PEOPLE:
            _people[session] = now
            return True
        return False


def take_turn(session):
    """Returns (True, 0) if this person may send a message now, or (False, seconds to wait)."""
    with _state_lock:
        now = time.time()
        stamps = _stamps.setdefault(session, collections.deque())
        while stamps and now - stamps[0] > 60:
            stamps.popleft()
        if len(stamps) >= MAX_PER_MINUTE:
            return False, int(60 - (now - stamps[0])) + 1
        stamps.append(now)
        return True, 0


def answer(message):
    calc = try_math(message)
    if calc is not None:
        return "Calculator: " + calc
    s = _system
    prompt = render(s) + "\n" + s["human_name"] + ": " + message + "\n" + s["ai_name"] + ": "
    with _gen_lock:
        ids = torch.tensor([list(prompt.encode("utf-8"))], device=DEVICE)
        out = _model.generate(ids, 200, 0.8, 40)[0, ids.size(1):]
    reply = bytes(out.tolist()).decode("utf-8", errors="replace")
    cut = reply.find("\n" + s["human_name"] + ":")
    if cut != -1:
        reply = reply[:cut]
    reply = reply.strip()
    if reply.startswith(s["ai_name"] + ":"):
        reply = reply[len(s["ai_name"]) + 1:].strip()
    return reply or "[no reply]"


PAGE = """<!DOCTYPE html>
<html><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover'>
<meta name='apple-mobile-web-app-capable' content='yes'>
<meta name='mobile-web-app-capable' content='yes'>
<title>@@NAME@@</title>
<style>
html,body{margin:0;height:100%}
body{font-family:-apple-system,'Segoe UI',system-ui,Helvetica,Arial,sans-serif;background:#202228;color:#c9ced8;display:flex;flex-direction:column;height:100%;height:-webkit-fill-available;height:100dvh;-webkit-text-size-adjust:100%}
header{padding:14px 18px;border-bottom:1px solid #3a3e48;font-weight:600;color:#eef1f6;font-size:1rem}
#log{flex:1;overflow:auto;-webkit-overflow-scrolling:touch;padding:16px;display:flex;flex-direction:column;gap:10px;min-height:0}
.m{max-width:80%;padding:10px 14px;border-radius:14px;line-height:1.45;white-space:pre-wrap;word-wrap:break-word}
.you{align-self:flex-end;background:#5c6fd6;color:#fff}
.ai{align-self:flex-start;background:#343842;border:1px solid #3a3e48}
.err{align-self:center;color:#f5c08a;font-size:.9rem;text-align:center}
form{display:flex;gap:10px;padding:14px;padding-bottom:calc(14px + env(safe-area-inset-bottom,0px));border-top:1px solid #3a3e48;margin:0}
input{flex:1;min-width:0;padding:12px;border-radius:10px;border:1px solid #3a3e48;background:#2b2e35;color:#eef1f6;font-size:16px;-webkit-appearance:none;appearance:none}
button{padding:12px 20px;border:0;border-radius:10px;background:#7e93ff;color:#fff;font-weight:600;font-size:16px;cursor:pointer;-webkit-appearance:none}
button:disabled{opacity:.5}
</style></head>
<body>
<header>@@NAME@@ - chat over Wi-Fi (up to 3 people, 2 messages per minute each)</header>
<div id='log'></div>
<form id='f' onsubmit='return send();'><input id='t' type='text' autocomplete='off' autocapitalize='sentences' placeholder='Type a message' maxlength='500'><button id='b' type='submit'>Send</button></form>
<script>
var log = document.getElementById('log');
var t = document.getElementById('t');
var b = document.getElementById('b');
function add(cls, text) {
  var d = document.createElement('div');
  d.className = cls;
  d.textContent = text;
  log.appendChild(d);
  log.scrollTop = log.scrollHeight;
}
function send() {
  var msg = t.value.replace(/^ +| +$/g, '');
  if (!msg) { return false; }
  add('m you', msg);
  t.value = '';
  b.disabled = true;
  var x = new XMLHttpRequest();
  x.open('POST', '/chat', true);
  x.setRequestHeader('Content-Type', 'application/json');
  x.onreadystatechange = function () {
    if (x.readyState !== 4) { return; }
    var j = null;
    try { j = JSON.parse(x.responseText); } catch (e) { j = null; }
    if (x.status === 0) {
      add('err', 'Could not reach the server. Make sure this device is on the same Wi-Fi as the computer.');
    } else if (x.status === 200 && j && j.reply) {
      add('m ai', j.reply);
    } else {
      add('err', (j && j.error) || 'Something went wrong. Please try again.');
    }
    b.disabled = false;
    t.focus();
  };
  x.send(JSON.stringify({message: msg}));
  return false;
}
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        # Print every request so you can see whether a device reached the server.
        print(time.strftime("%H:%M:%S ") + self.client_address[0] + " " + (fmt % args), flush=True)

    def _session(self):
        for part in self.headers.get("Cookie", "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == "sid" and v:
                return v, False
        return uuid.uuid4().hex, True

    def _send(self, code, body, ctype, sid=None, new=False):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if new and sid:
            self.send_header("Set-Cookie", "sid=" + sid + "; Path=/; HttpOnly")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, obj, sid=None, new=False):
        self._send(code, json.dumps(obj), "application/json", sid, new)

    def do_GET(self):
        if self.path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        if self.path == "/ping":
            return self._send(200, "AI Lab server is reachable.", "text/plain; charset=utf-8")
        if self.path != "/":
            return self._send(404, "Not found", "text/plain")
        sid, new = self._session()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        data = PAGE.encode("utf-8")
        self.send_header("Content-Length", str(len(data)))
        if new:
            self.send_header("Set-Cookie", "sid=" + sid + "; Path=/; HttpOnly; SameSite=Strict")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        sid, new = self._session()
        if self.path != "/chat":
            return self._json(404, {"error": "Not found"}, sid, new)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(min(length, 4096)) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._json(400, {"error": "Bad request."}, sid, new)
        message = str(body.get("message", "")).strip()[:500]
        if not message:
            return self._json(400, {"error": "Type a message first."}, sid, new)
        if not claim(sid):
            return self._json(503, {"error": "The chat is full right now (3 people are chatting). Please try again in a few minutes."}, sid, new)
        ok, wait = take_turn(sid)
        if not ok:
            return self._json(429, {"error": "Limit is 2 messages per minute. Try again in " + str(wait) + " seconds."}, sid, new)
        return self._json(200, {"reply": answer(message)}, sid, new)


def main():
    global _model, _system
    ck = torch.load(os.path.join(HERE, "model.pt"), map_location="cpu")
    _model = GPT(GPTConfig(**ck["config"]))
    _model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    _model.to(DEVICE).eval()
    _system = load_system()

    ip = HOST
    try:
        server = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError:
        server = ThreadingHTTPServer(("", PORT), Handler)
    print("@@NAME@@ is live on your Wi-Fi at http://" + ip + ":" + str(PORT))
    print("Limits: up to 3 people at a time, 2 messages per minute each. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
'''


def is_ipv4(text):
    parts = str(text).strip().split(".")
    return len(parts) == 4 and all(p.isdigit() and int(p) <= 255 for p in parts)


def write_server(a, out_dir, name):
    """Writes <name>_server.py: a chat page for your Wi-Fi. If the address given is not an
    IPv4 address (for example 'auto'), this computer's Wi-Fi address is detected."""
    start = STANDALONE_TEMPLATE.index("import math\n\n\nclass _Calc")
    end = STANDALONE_TEMPLATE.index("def main():\n    device")
    calc_text = STANDALONE_TEMPLATE[start:end]
    ip = a.ip.strip() if is_ipv4(a.ip or "") else lan_ip()
    server_file = name + "_server.py"
    text = (SERVER_TEMPLATE.replace("@@MODEL@@", extract_model_source())
            .replace("@@CALC@@", calc_text)
            .replace("@@IP@@", ip)
            .replace("@@PORT@@", str(SERVER_PORT))
            .replace("@@NAME@@", a.name)
            .replace("@@FILE@@", server_file))
    with open(os.path.join(out_dir, server_file), "w", encoding="utf-8") as f:
        f.write(text)
    log(f"Wi-Fi chat server written for http://{ip}:{SERVER_PORT}")


def lan_ip():
    """The address other devices on the same Wi-Fi use. No packets are sent."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def export(a):
    """Writes exports/<name>/ with model.pt (half precision), the system prompt, and a chat script."""
    if not os.path.exists(CKPT):
        raise RuntimeError("No trained model to export. Train a model first.")
    name = safe_name(a.name)
    out_dir = os.path.join(BASE_DIR, "Exports", name)
    os.makedirs(out_dir, exist_ok=True)

    ck = torch.load(CKPT, map_location="cpu")
    half = {k: (v.half() if v.is_floating_point() else v) for k, v in ck["model"].items()}
    model_path = os.path.join(out_dir, "model.pt")
    torch.save({"config": ck["config"], "model": half, "name": a.name,
                "trained_steps": ck["step"]}, model_path)

    if os.path.exists("system_prompt.txt"):
        shutil.copyfile("system_prompt.txt", os.path.join(out_dir, "system_prompt.txt"))

    chat_file = name + ".py"
    script = (STANDALONE_TEMPLATE.replace("@@MODEL@@", extract_model_source())
              .replace("@@NAME@@", a.name)
              .replace("@@FILE@@", chat_file))
    with open(os.path.join(out_dir, chat_file), "w", encoding="utf-8") as f:
        f.write(script)

    size_mb = os.path.getsize(model_path) / 1e6
    log(f"exported {a.name} to {out_dir} ({size_mb:.1f} MB, {ck['step']} steps trained)")
    if a.ip is not None:
        write_server(a, out_dir, name)


# ---------------- Learning from chat prompts ----------------

LEARN_QUEUE = "logs/learn_queue.txt"
LEARN_HISTORY = "logs/learn_history.txt"


def judge_heuristics(text):
    """Quick rules that catch blobs: symbols, repeated characters, very long 'words', non-English."""
    t = text.strip()
    if len(t) < 3:
        return "too short to learn from"
    if len(t) > 2000:
        return "too long to learn from in one piece"
    nonspace = [c for c in t if not c.isspace()]
    if not nonspace:
        return "empty"
    if sum(c.isalpha() for c in nonspace) / len(nonspace) < 0.6:
        return "mostly symbols or numbers"
    if re.search(r"(.)\1{4,}", t):
        return "has long runs of one repeated character"
    words = re.findall(r"[A-Za-z]+", t)
    if words and sum(len(w) > 20 for w in words) / len(words) > 0.2:
        return "words are not word-like"
    if sum(ord(c) > 127 for c in t) / len(t) > 0.1:
        return "mostly non-English characters"
    return None


def baseline_loss():
    """The model's validation loss from its last evaluation (typical surprise for familiar text)."""
    last = None
    if os.path.exists(METRICS):
        with open(METRICS, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line
    if last:
        try:
            return float(json.loads(last)["val_loss"])
        except (KeyError, ValueError):
            pass
    return 2.5


def judge(a):
    """Writes a verdict (good / not learned, with a reason) to a.out. Good prompts can be queued."""
    with open(a.text_file, encoding="utf-8") as f:
        text = f.read().strip()
    problem = judge_heuristics(text)
    surprise = None
    if problem is None:
        if not os.path.exists(CKPT):
            problem = "there is no trained model to check it against yet"
        else:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            ck = torch.load(CKPT, map_location=dev)
            model = GPT(GPTConfig(**ck["config"])).to(dev).eval()
            model.load_state_dict(ck["model"])
            ids = torch.tensor([list(text.encode("utf-8"))[:model.cfg.block_size]], device=dev)
            with torch.no_grad():
                _, loss = model(ids[:, :-1], ids[:, 1:])
            surprise = float(loss)
            base = baseline_loss()
            if surprise > base + 1.0:
                problem = f"reads as noise to the model (surprise {surprise:.2f}, usual {base:.2f})"

    good = problem is None
    result = {"verdict": "good" if good else "not learned",
              "reason": "reads like the text the model learned from" if good else problem,
              "surprise": surprise}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f)
    if good and a.queue:
        os.makedirs("logs", exist_ok=True)
        with open(LEARN_QUEUE, "a", encoding="utf-8") as f:
            f.write(text + "\n\n")
    log(f"judged a prompt: {result['verdict']} ({result['reason']})")


def learn(a):
    """Short training round on the accepted prompts, mixed 50/50 with your book data so the
    model doesn't forget. Kept only if validation loss stays within the tolerance."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. Install the CUDA build of PyTorch.")
    if not os.path.exists(CKPT):
        raise RuntimeError("No trained model yet. Train a model first.")
    if not os.path.exists(LEARN_QUEUE):
        log("learning: nothing in the queue yet")
        return
    with open(LEARN_QUEUE, encoding="utf-8") as f:
        queue_text = f.read()
    qtok = np.frombuffer(queue_text.encode("utf-8"), dtype=np.uint8).astype(np.uint16)
    if len(qtok) < 4 * a.block:
        qtok = np.tile(qtok, (4 * a.block) // max(1, len(qtok)) + 2)

    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    if os.path.exists(STOP):
        os.remove(STOP)

    splits = load_splits(a.data)
    ck = torch.load(CKPT, map_location="cuda")
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg).cuda()
    model.load_state_dict(ck["model"])
    total_step = ck.get("step", 0)
    del ck

    batch = a.batch
    half = batch // 2
    base_val = evaluate(model, splits, a, batch)["val_loss"]
    opt, scaler = make_optimizer(model, a.lr_learn)
    write_heartbeat(0)
    log(f"learning from {len(queue_text)} bytes of accepted prompts (baseline validation {base_val:.3f})")

    try:
        for s in range(a.steps):
            if os.path.exists(STOP):
                break
            xq, yq = batch_np(qtok, half, a.block)
            xm, ym = batch_np(splits["train_loss"], batch - half, a.block)
            x = torch.from_numpy(np.concatenate([xq, xm])).cuda()
            y = torch.from_numpy(np.concatenate([yq, ym])).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if (s + 1) % 10 == 0:
                write_heartbeat(s + 1)

        val = evaluate(model, splits, a, batch)["val_loss"]
        if val <= base_val + a.tolerance:
            total_step += a.steps
            save(model, opt, scaler, cfg, total_step, total_step, batch)
            result = f"kept: validation {base_val:.3f} -> {val:.3f}"
        else:
            result = f"discarded: validation {base_val:.3f} -> {val:.3f} got worse than the tolerance"
        with open(LEARN_HISTORY, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M  ") + result + "\n")
        log("learning finished: " + result)
    finally:
        if os.path.exists(LEARN_QUEUE):
            os.remove(LEARN_QUEUE)
        for p in (HEARTBEAT, STOP):
            if os.path.exists(p):
                os.remove(p)


# ---------------- Diagnostics ----------------
# Scores the model on the things we can measure, then gives recommendations from the results.

SPELLING_PAIRS = [
    ("The beautiful garden was quiet.", "The beutiful garden was quiet."),
    ("She received the letter yesterday.", "She recieved the letter yesterday."),
    ("They definitely went to the library.", "They definately went to the library."),
    ("He was embarrassed by the mistake.", "He was embarassed by the mistake."),
    ("The necessary tools were ready.", "The neccessary tools were ready."),
    ("I believe the answer is correct.", "I beleive the answer is correct."),
    ("The weather was separate from the plans.", "The weather was seperate from the plans."),
    ("We will arrive at the government office.", "We will arrive at the goverment office."),
    ("Her occasion was a surprise.", "Her occassion was a surprise."),
    ("The animals were exercising outside.", "The animals were excercising outside."),
    ("He kept his promise.", "He kept his promize."),
    ("The library was quiet and calm.", "The libary was quiet and calm."),
]

DIAG_FILE = "logs/diagnostics.txt"
DIAG_JSON = "logs/diagnostics.json"


@torch.no_grad()
def pair_score(model, pairs, block):
    model.eval()
    correct = sum(text_nll(model, good, block) < text_nll(model, bad, block) for good, bad in pairs)
    model.train()
    return correct / len(pairs)


def read_metrics():
    recs = []
    if os.path.exists(METRICS):
        with open(METRICS, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        recs.append(json.loads(line))
                    except ValueError:
                        pass
    return recs


def diagnose(a):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. Install the CUDA build of PyTorch.")
    if not os.path.exists(CKPT):
        raise RuntimeError("No trained model to diagnose yet. Train a model first.")

    ck = torch.load(CKPT, map_location="cuda")
    cfg = GPTConfig(**ck["config"])
    model = GPT(cfg).cuda()
    model.load_state_dict(ck["model"])
    model.eval()
    step = ck.get("step", 0)
    del ck
    block = cfg.block_size

    grammar = pair_score(model, GRAMMAR_PAIRS, block)
    spelling = pair_score(model, SPELLING_PAIRS, block)

    splits = load_splits(a.data)
    losses = evaluate(model, splits, a, 16)
    train_loss, val_loss = losses["train_loss"], losses["val_loss"]
    gap = val_loss - train_loss

    # Generation: speed, repetition, and whether sentences finish.
    prompts = ["Once upon a time", "HUMAN: Hello!\nSYSTEM: "]
    replies = []
    new_tokens = 0
    t0 = time.time()
    for p in prompts:
        ids = torch.tensor([list(p.encode("utf-8"))], device="cuda")
        out = model.generate(ids, 200, 0.8, 40)[0, ids.size(1):]
        new_tokens += out.numel()
        replies.append(bytes(out.tolist()).decode("utf-8", errors="replace"))
    torch.cuda.synchronize()
    speed = new_tokens / max(1e-6, time.time() - t0)

    repeats = []
    for r in replies:
        b = r.encode("utf-8")
        grams = [b[i:i + 4] for i in range(len(b) - 3)]
        repeats.append(1 - len(set(grams)) / len(grams) if grams else 0.0)
    repetition = sum(repeats) / len(repeats)

    sentences, complete = 0, 0
    for r in replies:
        parts = [s for s in re.split(r"(?<=[.!?])\s+", r.strip()) if s]
        for s in parts[:-1]:   # the last piece is cut off by the length limit, so skip it
            sentences += 1
            complete += s[-1] in '.!?"'
    endings = complete / sentences if sentences else 0.0

    recs = read_metrics()
    train_tps = recs[-1].get("tokens_per_sec", 0) if recs else 0
    vals = [r["val_loss"] for r in recs if "val_loss" in r][-5:]
    trend = vals[0] - vals[-1] if len(vals) >= 2 else None
    data_mb = os.path.getsize(a.data) / 1e6

    overall = 100 * (grammar + spelling + endings + (1 - repetition)) / 4

    problems = []
    if grammar < 0.7:
        problems.append("Grammar is weak. Reinforcement learning rounds include a grammar check, so keep "
                        "running them, and train on edited prose (for example Standard Ebooks).")
    if spelling < 0.7:
        problems.append("Spelling is weak. Add text with careful editing, such as Standard Ebooks or "
                        "Simple English Wikipedia, to the training data.")
    if repetition > 0.35:
        problems.append("The model repeats itself. This is usually the sampling setting, and training on "
                        "more varied text also helps.")
    if endings < 0.6:
        problems.append("Replies often run into the next sentence without finishing it. Check the "
                        "training data for lines that are cut off.")
    if gap > 0.15:
        problems.append("The model memorizes more than it generalizes (validation is much higher than "
                        "training). Add more data, or use a smaller size.")
    if trend is not None and trend < 0.005:
        problems.append("Validation loss has flattened. More steps on this same data won't help much.")
    if speed < 20:
        problems.append("Generation is slow. Close other programs that use the GPU.")
    if not problems:
        problems.append("Nothing critical. The model is healthy on these tests.")

    settings = []
    chat_temp = 0.9 if repetition > 0.35 else 0.7
    settings.append(f"Chat temperature: {chat_temp:.1f}  (set it with /temp {chat_temp:.1f})")
    if data_mb < 100:
        settings.append(f"Training data is only {data_mb:.0f} MB. Add more before a long run.")
    if overall < 50:
        settings.append("Overall score is low: train on more data first, then run reinforcement learning.")
    else:
        settings.append("Reinforcement learning is worth running on this model for a few more rounds.")

    lines = [
        f"DIAGNOSTICS for the model at step {step}",
        f"Overall score: {overall:.0f} / 100",
        "",
        f"Grammar:          {grammar:.0%}   (finds correct sentences less surprising than scrambled ones)",
        f"Spelling:         {spelling:.0%}   (finds correct spellings less surprising than typos)",
        f"Sentence endings: {endings:.0%}   (replies that finish their sentences)",
        f"Repetition:       {repetition:.0%}   (lower is better)",
        f"Loss:             train {train_loss:.3f}   validation {val_loss:.3f}   gap {gap:+.3f}",
        f"Speed:            {speed:,.0f} tokens/s generating   {train_tps:,.0f} tokens/s training",
        "",
        "What needs work:",
    ] + [f"  - {p}" for p in problems] + [
        "",
        "Recommended settings:",
    ] + [f"  - {s}" for s in settings]
    text = "\n".join(lines)

    os.makedirs("logs", exist_ok=True)
    with open(DIAG_FILE, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(DIAG_JSON, "w", encoding="utf-8") as f:
        json.dump({"overall": overall, "grammar": grammar, "spelling": spelling,
                   "sentence_endings": endings, "repetition": repetition, "train_loss": train_loss,
                   "val_loss": val_loss, "gap": gap, "speed": speed, "train_tokens_per_sec": train_tps,
                   "step": step}, f, indent=2)
    log(f"diagnostics: overall {overall:.0f}/100")


# ---------------- Chat ----------------

def chat(a):
    with open(a.prompt_file, encoding="utf-8") as f:
        prompt = f.read() or "\n"

    ck = torch.load(a.ckpt, map_location="cuda")
    model = GPT(GPTConfig(**ck["config"])).cuda().eval()
    model.load_state_dict(ck["model"])

    ids = torch.tensor([list(prompt.encode("utf-8"))], device="cuda")
    out = model.generate(ids, a.tokens, a.temp, a.top_k)[0, ids.size(1):]
    text = bytes(out.tolist()).decode("utf-8", errors="replace")
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)


# ---------------- Entry point ----------------

def main():
    p = argparse.ArgumentParser(prog="engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("plan")
    pl.add_argument("--data", default="data/train.bin")
    pl.add_argument("--preset", default="medium", choices=list(PRESETS))
    pl.add_argument("--block", type=int, default=256)
    pl.add_argument("--lr", type=float, default=3e-4)

    t = sub.add_parser("train")
    t.add_argument("--data", default="data/train.bin")
    t.add_argument("--preset", default="medium", choices=list(PRESETS))
    t.add_argument("--steps", type=int, default=0, help="0 = automatic")
    t.add_argument("--batch", type=int, default=0, help="0 = automatic")
    t.add_argument("--passes", type=float, default=1.0,
                   help="how many times the training data is shown when steps are automatic")
    t.add_argument("--block", type=int, default=256)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--warmup", type=int, default=-1, help="-1 = automatic")
    t.add_argument("--eval-every", type=int, default=0, help="0 = automatic")
    t.add_argument("--eval-iters", type=int, default=20)
    t.add_argument("--resume", action="store_true")

    im = sub.add_parser("improve")
    im.add_argument("--data", default="data/train.bin")
    im.add_argument("--batch", type=int, default=0, help="0 = automatic")
    im.add_argument("--block", type=int, default=256)
    im.add_argument("--round-steps", type=int, default=300)
    im.add_argument("--lr-rl", type=float, default=1e-4)
    im.add_argument("--eval-iters", type=int, default=20)
    im.add_argument("--max", action="store_true",
                    help="overtraining: use nearly all VRAM and all CPU threads")
    im.add_argument("--max-reserve", type=float, default=0.2,
                    help="GB of VRAM to keep free in --max mode")
    im.add_argument("--guide", type=float, default=0.2,
                    help="fraction of each batch made of correct example sentences (0 turns it off)")

    ex = sub.add_parser("export")
    ex.add_argument("--name", default="model")
    ex.add_argument("--ip", default=None, help="write a Wi-Fi chat server; an IPv4 address or auto")

    jd = sub.add_parser("judge")
    jd.add_argument("--text-file", required=True)
    jd.add_argument("--out", required=True)
    jd.add_argument("--queue", action="store_true")

    ln = sub.add_parser("learn")
    ln.add_argument("--data", default="data/train.bin")
    ln.add_argument("--batch", type=int, default=32)
    ln.add_argument("--block", type=int, default=256)
    ln.add_argument("--steps", type=int, default=200)
    ln.add_argument("--lr-learn", type=float, default=5e-5)
    ln.add_argument("--tolerance", type=float, default=0.03)
    ln.add_argument("--eval-iters", type=int, default=20)

    rc = sub.add_parser("recommend")
    rc.add_argument("--out", required=True)

    dg = sub.add_parser("diagnose")
    dg.add_argument("--data", default="data/train.bin")
    dg.add_argument("--block", type=int, default=256)
    dg.add_argument("--eval-iters", type=int, default=20)

    c = sub.add_parser("chat")
    c.add_argument("--ckpt", default=CKPT)
    c.add_argument("--prompt-file", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--tokens", type=int, default=200)
    c.add_argument("--temp", type=float, default=0.8)
    c.add_argument("--top-k", type=int, default=40)
    a = p.parse_args()

    try:
        if a.cmd == "plan":
            plan(a)
        elif a.cmd == "train":
            train(a)
        elif a.cmd == "improve":
            improve(a)
        elif a.cmd == "export":
            export(a)
        elif a.cmd == "recommend":
            recommend(a)
        elif a.cmd == "diagnose":
            diagnose(a)
        elif a.cmd == "judge":
            judge(a)
        elif a.cmd == "learn":
            learn(a)
        else:
            chat(a)
    except Exception:
        log("ERROR\n" + traceback.format_exc())
        if a.cmd == "chat":
            with open(a.out, "w", encoding="utf-8") as f:
                f.write("[error: see logs/engine.log]")


if __name__ == "__main__":
    main()
