"""
tiny_slm.py: a minimal small language model, built step by step.

A character-level GPT trained on a few lines of student notes.
Every stage prints its tensor shape, so you can follow the dimensions.

Run:  python tiny_slm.py
Needs: torch  (pip install torch)
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(42)

# ---------------------------------------------------------------
# 0. Hyperparameters (kept tiny so every matrix is easy to picture)
# ---------------------------------------------------------------
batch_size = 4      # B: windows per training step
block_size = 8      # T: characters of context
n_embd     = 16     # C: numbers per character vector
n_head     = 2      # heads per block -> head_size = 16 / 2 = 8
n_layer    = 2      # transformer blocks
dropout    = 0.0    # no dropout: the dataset is tiny and we want clear pictures
max_iters  = 2000
eval_every = 250
lr         = 3e-3
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ---------------------------------------------------------------
# 1. Dataset: a few lines of student notes
# ---------------------------------------------------------------
with open('student_notes.txt', encoding='utf-8') as f:
    text = f.read()
print(f"[1] dataset: {len(text)} characters")

# ---------------------------------------------------------------
# 2. Tokenizer: one token per character
# ---------------------------------------------------------------
chars = sorted(set(text))
vocab_size = len(chars)                       # V
stoi = {ch: i for i, ch in enumerate(chars)}  # char -> id
itos = {i: ch for ch, i in stoi.items()}      # id -> char
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: ''.join(itos[i] for i in ids)
print(f"[2] vocab_size V = {vocab_size}: {''.join(chars)!r}")
print(f"    encode('exam') = {encode('exam')}")

data = torch.tensor(encode(text), dtype=torch.long)   # (N,)
print(f"    data shape: {tuple(data.shape)}")

# ---------------------------------------------------------------
# 3. Train / validation split (split BEFORE anything is repeated)
# ---------------------------------------------------------------
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"[3] train {len(train_data)} chars, val {len(val_data)} chars")

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])          # (B, T)
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])  # (B, T) shifted by one
    return x.to(device), y.to(device)

# ---------------------------------------------------------------
# 4. The model
# ---------------------------------------------------------------
class Head(nn.Module):
    """One attention head: every character looks back at earlier characters."""
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)   # (C -> hs)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):                                   # x: (B, T, C)
        B, T, C = x.shape
        k = self.key(x)                                     # (B, T, hs)
        q = self.query(x)                                   # (B, T, hs)
        v = self.value(x)                                   # (B, T, hs)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)                        # (B, T, T), rows sum to 1
        return wei @ v                                      # (B, T, hs)

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):                                   # (B, T, C)
        out = torch.cat([h(x) for h in self.heads], dim=-1) # (B, T, n_head*hs) = (B, T, C)
        return self.proj(out)                               # (B, T, C)

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # (B, T, C)  -> (B, T, 4C)
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),   # (B, T, 4C) -> (B, T, C)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = MultiHeadAttention(n_head, n_embd // n_head)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # residual 1: (B, T, C)
        x = x + self.ffwd(self.ln2(x))   # residual 2: (B, T, C)
        return x

class TinySLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)      # (V, C)
        self.position_embedding = nn.Embedding(block_size, n_embd)   # (T, C)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)                 # (C -> V)

    def forward(self, idx, targets=None, trace=False):
        B, T = idx.shape
        tok = self.token_embedding(idx)                                      # (B, T, C)
        pos = self.position_embedding(torch.arange(T, device=idx.device))   # (T, C)
        x = tok + pos                                                        # (B, T, C)
        if trace: print(f"    idx {tuple(idx.shape)} -> tok {tuple(tok.shape)} + pos {tuple(pos.shape)} = x {tuple(x.shape)}")
        for i, block in enumerate(self.blocks):
            x = block(x)
            if trace: print(f"    after block {i + 1}: {tuple(x.shape)}")
        x = self.ln_f(x)
        logits = self.lm_head(x)                                             # (B, T, V)
        if trace: print(f"    logits: {tuple(logits.shape)}")
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T)) # (B*T, V) vs (B*T,)
        if trace: print(f"    loss: scalar {loss.item():.3f}  (random guessing = ln V = {torch.log(torch.tensor(float(vocab_size))):.3f})")
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])          # (1, T, V)
            probs = F.softmax(logits[:, -1, :], dim=-1)     # (1, V)
            nxt = torch.multinomial(probs, num_samples=1)   # (1, 1)
            idx = torch.cat([idx, nxt], dim=1)              # (1, T+1)
        return idx

model = TinySLM().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"[4] model built: {n_params:,} trainable parameters")
for name, p in model.named_parameters():
    print(f"    {name:45s} {tuple(p.shape)}")

# One traced forward pass so you can see every shape
xb, yb = get_batch('train')
print(f"[5] one batch: x {tuple(xb.shape)}, y {tuple(yb.shape)}")
print(f"    x[0] = {decode(xb[0].tolist())!r}")
print(f"    y[0] = {decode(yb[0].tolist())!r}")
model(xb, yb, trace=True)

# ---------------------------------------------------------------
# 5. Training
# ---------------------------------------------------------------
@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ('train', 'val'):
        losses = torch.zeros(50)
        for k in range(50):
            X, Y = get_batch(split)
            losses[k] = model(X, Y)[1].item()
        out[split] = losses.mean().item()
    model.train()
    return out

optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
print("[6] training")
for step in range(max_iters + 1):
    if step % eval_every == 0:
        l = estimate_loss()
        print(f"    step {step:5d}: train {l['train']:.3f}  val {l['val']:.3f}")
    xb, yb = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# ---------------------------------------------------------------
# 6. Generation (inference)
# ---------------------------------------------------------------
model.eval()
prompt = "students "
ctx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
print("[7] generated:")
print(decode(model.generate(ctx, max_new_tokens=120)[0].tolist()))
