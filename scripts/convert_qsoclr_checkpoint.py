#!/usr/bin/env python
"""Convert a checkpoint of the development code (qsoclr) to the RESPECT layout.

The released weights were trained with the development version of this code.
That version differs from RESPECT in two points of the state-dict layout, and
this script changes the layout without a change of the model function:

1. Transformer encoder. The development code had its own attention and
   feed-forward modules; RESPECT uses ``torch.nn.TransformerEncoderLayer``.
   The q/k/v projections are concatenated into ``in_proj_weight`` /
   ``in_proj_bias``; the other tensors are renamed.
2. Frame vectors. The development code added one learned vector to the CLS
   token (``restframe_cls_embed``, row 0) and one to every spectral token
   (``restframe_pos_embed``, row 0). They are folded into ``cls_token`` and
   into the bias of the patch embedding, respectively.

The optimizer and scheduler states are not converted, so training cannot
resume from the output file.

Usage:
    python scripts/convert_qsoclr_checkpoint.py OLD.pt NEW.pt
"""

import argparse

import torch


def convert_state_dict(old):
    old = dict(old)
    new = {
        'cls_token': old.pop('cls_token') + old.pop('restframe_cls_embed.weight')[0],
        'wavelength': old.pop('wavelength'),
        'tokenizer.patch_to_embedding.weight': old.pop('tokenizer.patch_to_embedding.weight'),
        'tokenizer.patch_to_embedding.bias': (old.pop('tokenizer.patch_to_embedding.bias')
                                              + old.pop('restframe_pos_embed.weight')[0]),
    }
    for key in [k for k in old if k.startswith(('pos_encoder.', 'projection_head.'))]:
        new[key] = old.pop(key)

    n_layers = 1 + max(int(k.split('.')[2]) for k in old if k.startswith('encoder.layers.'))
    for i in range(n_layers):
        p = f'encoder.layers.{i}.'
        for kind in ('weight', 'bias'):
            new[f'{p}self_attn.in_proj_{kind}'] = torch.cat(
                [old.pop(f'{p}self_attn.{n}_linear.{kind}') for n in 'qkv'])
            new[f'{p}self_attn.out_proj.{kind}'] = old.pop(f'{p}self_attn.out_linear.{kind}')
            for name in ('linear1', 'linear2'):
                new[f'{p}{name}.{kind}'] = old.pop(f'{p}feedforward.{name}.{kind}')
            for name in ('norm1', 'norm2'):
                new[f'{p}{name}.{kind}'] = old.pop(f'{p}{name}.{kind}')

    if old:
        raise ValueError(f'keys with no RESPECT counterpart: {sorted(old)}')
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('old', help='qsoclr checkpoint (.pt)')
    parser.add_argument('new', help='output RESPECT checkpoint (.pt)')
    args = parser.parse_args()

    ckpt = torch.load(args.old, map_location='cpu', weights_only=False)
    out = {
        'epoch': ckpt['epoch'],
        'global_step': ckpt.get('global_step'),
        'model_state_dict': convert_state_dict(ckpt['model_state_dict']),
        'epoch_losses': ckpt.get('epoch_losses', []),
    }
    torch.save(out, args.new)
    print(f'{args.old} (epoch {ckpt["epoch"]}) -> {args.new}')


if __name__ == '__main__':
    main()
