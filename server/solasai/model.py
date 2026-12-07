"""NumPy inference for SolasGPT.

A dependency-light re-implementation of ai/models/solas_gpt.py's forward pass
(pre-norm GPT, SwiGLU feed-forward, tied embeddings, learned positions) so the
model can run in a serverless function without PyTorch. Weights are produced by
ai/export.py.
"""

import json
import os

import numpy as np

LN_EPS = 1e-5


def _layer_norm(x, weight, bias):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + LN_EPS) * weight + bias


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class SolasGPT:
    def __init__(self, weights_path: str, vocab_path: str):
        with open(vocab_path, encoding='utf-8') as handle:
            meta = json.load(handle)
        self.config = meta['config']
        self.itos: list[str] = meta['chars']
        self.stoi = {c: i for i, c in enumerate(self.itos)}

        w = np.load(weights_path)
        self.tok_emb = w['token_embed']
        self.pos_emb = w['pos_embed']
        self.ln_f = (w['ln_final_w'], w['ln_final_b'])
        # Linear weights are stored (out, in); keep (in, out) copies so x @ W is contiguous.
        matrices = ('qkv', 'proj', 'w1', 'w2', 'w3')
        self.layers = [
            {name: np.ascontiguousarray(w[f'blocks.{i}.{name}'].T) if name in matrices else w[f'blocks.{i}.{name}']
             for name in ('ln1_w', 'ln1_b', 'qkv', 'proj', 'ln2_w', 'ln2_b', 'w1', 'w2', 'w3')}
            for i in range(self.config['num_layers'])
        ]
        self.head = np.ascontiguousarray(self.tok_emb.T)
        self.block_size = self.config['block_size']
        self.num_heads = self.config['num_heads']
        self.rng = np.random.default_rng()

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return ''.join(self.itos[i] for i in ids)

    # -- forward pass ---------------------------------------------------------

    def _attention(self, layer, x, cache, offset):
        """Causal self-attention over x (T, C); extends cache with new keys/values."""
        t, c = x.shape
        h, hd = self.num_heads, c // self.num_heads
        qkv = x @ layer['qkv']
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(t, h, hd).transpose(1, 0, 2)
        k = k.reshape(t, h, hd).transpose(1, 0, 2)
        v = v.reshape(t, h, hd).transpose(1, 0, 2)

        if cache['k'] is not None:
            k = np.concatenate([cache['k'], k], axis=1)
            v = np.concatenate([cache['v'], v], axis=1)
        cache['k'], cache['v'] = k, v

        scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(hd)
        total = k.shape[1]
        # query i sits at absolute position offset + i and may see keys <= that
        mask = np.arange(total)[None, :] > (offset + np.arange(t))[:, None]
        scores = np.where(mask[None], -np.inf, scores)
        out = _softmax(scores) @ v
        return out.transpose(1, 0, 2).reshape(t, c) @ layer['proj']

    def _forward(self, ids: list[int], caches: list[dict], offset: int):
        """Run ids through the network; returns logits for the last position."""
        x = self.tok_emb[ids] + self.pos_emb[offset:offset + len(ids)]
        for layer, cache in zip(self.layers, caches):
            x = x + self._attention(layer, _layer_norm(x, layer['ln1_w'], layer['ln1_b']), cache, offset)
            y = _layer_norm(x, layer['ln2_w'], layer['ln2_b'])
            x = x + (_silu(y @ layer['w1']) * (y @ layer['w2'])) @ layer['w3']
        last = _layer_norm(x[-1], *self.ln_f)
        return last @ self.head

    def _new_caches(self):
        return [{'k': None, 'v': None} for _ in self.layers]

    # -- generation -----------------------------------------------------------

    def _sample(self, logits, temperature: float, top_k: int | None) -> int:
        logits = logits / temperature
        if top_k and top_k > 0:
            kth = np.sort(logits)[-min(top_k, logits.size)]
            logits = np.where(logits < kth, -np.inf, logits)
        probs = _softmax(logits)
        return int(self.rng.choice(probs.size, p=probs))

    def generate(self, prompt: str, max_new_tokens: int = 120,
                 temperature: float = 0.8, top_k: int | None = 40) -> str:
        """Sample a continuation of prompt (characters outside the vocab are dropped).

        The prompt is trimmed from the left so prompt + continuation always fit in
        the context window. That keeps the key/value cache valid for every step,
        which is what makes CPU generation fast enough for a serverless function.
        """
        max_new_tokens = min(max_new_tokens, self.block_size - 1)
        seq = self.encode(prompt)[-(self.block_size - max_new_tokens):]
        if not seq:
            return ''
        prompt_len = len(seq)

        caches, cached_len = self._new_caches(), 0
        for _ in range(max_new_tokens):
            logits = self._forward(seq[cached_len:], caches, cached_len)
            cached_len = len(seq)
            seq.append(self._sample(logits, temperature, top_k))
        return self.decode(seq[prompt_len:])
