# What a GPT costs to run: parameter count, attention's quadratic cost, and the KV cache.
# Part of "LLM Architectures Explained: GPT (Part 9)". Run: python cost_and_kvcache.py
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(0)

# 1. Parameter count: each decoder block has about 12 * d^2 weights
#    (4 d^2 in attention: W_q, W_k, W_v, W_o; 8 d^2 in the MLP: d -> 4d -> d).
model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").eval()
tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
L, d, V, P = model.config.n_layer, model.config.n_embd, model.config.vocab_size, model.config.n_positions
estimate = 12 * L * d * d + V * d + P * d          # blocks + token embeddings + position embeddings
actual = sum(p.numel() for p in model.parameters())
print("1. Parameter count of GPT-2 small")
print(f"   12*L*d^2 + V*d + P*d = {estimate/1e6:.1f}M   actual = {actual/1e6:.1f}M   ({100*estimate/actual:.1f}% of actual; biases and LayerNorms make up the rest)")

# 2. Attention cost grows with the square of the sequence length n.
#    The score matrix Q K^T has n x n entries per head.
print("\n2. One attention head (d_head = 64): time and size of the n x n score matrix")
print("   n      scores (MB)   time (ms)")
prev = None
for n in [512, 1024, 2048, 4096]:
    q, k, v = (torch.randn(1, 1, n, 64) for _ in range(3))
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
    def naive():
        s = (q @ k.transpose(-2, -1)) / 8.0            # (n, n) scores, divided by sqrt(64)
        s = s.masked_fill(mask, float("-inf"))
        return torch.softmax(s, -1) @ v
    naive()                                             # warm-up
    t0 = time.perf_counter()
    for _ in range(5): naive()
    ms = (time.perf_counter() - t0) / 5 * 1000
    mb = n * n * 4 / 1e6                                # float32 scores
    print(f"   {n:<6} {mb:10.1f}   {ms:9.1f}" + (f"   (x{ms/prev:.1f} time for x2 length)" if prev else ""))
    prev = ms

# 3. KV-cache size = 2 (K and V) * layers * kv_heads * head_dim * tokens * bytes per number
def kv_bytes(layers, kv_heads, head_dim, tokens, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per
print("\n3. KV-cache memory for one sequence (bf16, 2 bytes per number)")
gpt2 = kv_bytes(12, 12, 64, 1024)
print(f"   GPT-2 small, 1,024 tokens:                         {gpt2/2**20:8.1f} MiB")
# gpt-oss-120b (config.json on Hugging Face): 36 layers, 64 query heads but only 8 KV heads (GQA), head_dim 64,
# and every other layer uses a 128-token sliding window, so only 18 layers keep the full context.
full = kv_bytes(18, 8, 64, 131072) + kv_bytes(18, 8, 64, 128)
mha = kv_bytes(36, 64, 64, 131072)
print(f"   gpt-oss-120b, 131,072 tokens (GQA + sliding window): {full/2**30:8.2f} GiB")
print(f"   same model if every layer were full MHA (64 KV heads): {mha/2**30:8.1f} GiB  ({mha/full:.0f}x more)")

# 4. The KV cache gives the same text, faster.
prompt = tok("The meaning of life is", return_tensors="pt")
outs, times = {}, {}
for use_cache in (True, False):
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**prompt, max_new_tokens=200, do_sample=False, use_cache=use_cache, pad_token_id=tok.eos_token_id)
    times[use_cache] = time.perf_counter() - t0
    outs[use_cache] = out[0].tolist()
print("\n4. GPT-2 small, greedy decoding of 200 new tokens")
print(f"   with KV cache: {times[True]:.2f} s   without: {times[False]:.2f} s   ({times[False]/times[True]:.1f}x slower without)")
print(f"   identical tokens: {outs[True] == outs[False]}")
