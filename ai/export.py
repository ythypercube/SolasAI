#!/usr/bin/env python3
"""Export the trained model and dataset knowledge into the Vercel server bundle.

Reads   ai/models/model_checkpoint.pt and ai/datasets/
Writes  server/solasai/data/{weights.npz, vocab.json, knowledge.jsonl.gz}

Run this after every training run or dataset change, then redeploy server/.
"""

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(HERE, '..', 'server')
sys.path.insert(0, SERVER)

from solasai import knowledge  # noqa: E402

CHECKPOINT = os.path.join(HERE, 'models', 'model_checkpoint.pt')
DATASETS = os.path.join(HERE, 'datasets')
OUT = os.path.join(SERVER, 'solasai', 'data')


def export_model() -> None:
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    state = {k: v.float().numpy() for k, v in ckpt['model_state'].items()}
    config = ckpt['config']

    assert np.array_equal(state['head.weight'], state['token_embed.weight']), 'embeddings are not tied'
    weights = {
        'token_embed': state['token_embed.weight'],
        'pos_embed': state['pos_embed.weight'],
        'ln_final_w': state['ln_final.weight'],
        'ln_final_b': state['ln_final.bias'],
    }
    for i in range(config['num_layers']):
        p = f'blocks.{i}.'
        weights.update({
            f'{p}ln1_w': state[p + 'ln1.weight'], f'{p}ln1_b': state[p + 'ln1.bias'],
            f'{p}qkv': state[p + 'attn.qkv.weight'], f'{p}proj': state[p + 'attn.proj.weight'],
            f'{p}ln2_w': state[p + 'ln2.weight'], f'{p}ln2_b': state[p + 'ln2.bias'],
            f'{p}w1': state[p + 'ff.w1.weight'], f'{p}w2': state[p + 'ff.w2.weight'],
            f'{p}w3': state[p + 'ff.w3.weight'],
        })
    np.savez_compressed(os.path.join(OUT, 'weights.npz'), **weights)

    chars = [ckpt['itos'][i] for i in range(config['vocab_size'])]
    with open(os.path.join(OUT, 'vocab.json'), 'w', encoding='utf-8') as handle:
        json.dump({'config': config, 'chars': chars}, handle, ensure_ascii=False)
    print(f'model: {sum(w.size for w in weights.values()):,} values, vocab {len(chars)}')


def export_knowledge() -> None:
    pairs = knowledge.load_dataset_pairs(DATASETS)
    knowledge.save_pairs(pairs, os.path.join(OUT, 'knowledge.jsonl.gz'))
    print(f'knowledge: {len(pairs):,} unique pairs')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    export_model()
    export_knowledge()
