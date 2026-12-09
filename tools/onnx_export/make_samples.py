"""Pick the calibration and evaluation images at random (fixed seed) from a dataset root laid out as <set>/im, <set>/gt.

    python make_samples.py --root <dataset root> --calibration TR-COD10K=10 TR-CAMO=10 \
        --evaluation TE-CAMO=5 TE-COD10K=5 NC4K=5 CHAMELEON=5 --seed 0 --out samples.json

Only images with a ground-truth map of the same name are picked. 10 to 20 varied images per split are enough; the
released files of all four models were made and checked with the same COD images.
"""
import argparse
import json
import os
import random


def pick(root, plan, seed):
    rng = random.Random(seed)
    out = {'root': root, 'seed': seed}
    for split, sets in plan.items():
        picks = []
        for s, n in sets.items():
            ims = sorted(f for f in os.listdir(os.path.join(root, s, 'im')) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
            gts = set(os.path.splitext(f)[0] for f in os.listdir(os.path.join(root, s, 'gt')))
            ims = [f for f in ims if os.path.splitext(f)[0] in gts]
            picks += [{'set': s, 'image': f'{s}/im/{f}', 'gt': f'{s}/gt/{os.path.splitext(f)[0]}.png'}
                      for f in rng.sample(ims, n)]
        out[split] = picks
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--calibration', nargs='+', required=True, help='<set>=<number of images> ...')
    ap.add_argument('--evaluation', nargs='+', required=True, help='<set>=<number of images> ...')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    plan = {split: {s: int(n) for s, n in (item.split('=') for item in getattr(args, split))}
            for split in ('calibration', 'evaluation')}
    out = pick(args.root, plan, args.seed)
    for split in plan:
        for p in out[split]:
            assert os.path.isfile(os.path.join(args.root, p['gt'])), p
    json.dump(out, open(args.out, 'w'), indent=1)
    print(f'{args.out}: {len(out["calibration"])} calibration and {len(out["evaluation"])} evaluation images')


if __name__ == '__main__':
    main()
