"""Reproducible comparison to opt1 for three periodic serial flows."""
import argparse
import csv
import sys
import time

import numpy as np
import shear_wave_opt1 as opt1
from shear_wave_exact_reuse import ExactCollisionReuse


def initial(n, scene):
    x, y = np.mgrid[:n, :n]
    rho = np.ones((n, n), dtype=opt1.dtype)
    u = np.zeros_like(rho)
    v = np.zeros_like(rho)
    if scene == 'pulse':
        radius = max(4, n//24)
        r2 = (x-n//2)**2 + (y-n//2)**2
        amp = np.maximum(0.0, 1.0-r2/radius**2)**2
        u = -0.04*amp*(y-n//2)/radius
        v = 0.04*amp*(x-n//2)/radius
        rho += 0.002*amp
    elif scene == 'dense':
        a = 2*np.pi*x/n
        b = 2*np.pi*y/n
        u = 0.05*np.sin(a)*np.cos(b)
        v = -0.05*np.cos(a)*np.sin(b)
    return np.ascontiguousarray(opt1.equilibrium(rho, u, v))


def run(f, steps, reuse):
    f = f.copy()
    count = 0
    start = time.process_time()
    for _ in range(steps):
        opt1.stream(f)
        if reuse is None:
            opt1.collide(f, 1.75)
            count += f.shape[1]*f.shape[2]
        else:
            reuse.collide(f, 1.75)
    elapsed = time.process_time()-start
    if reuse is not None:
        count = reuse.evaluated_cells
    return f, elapsed, count


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=192)
    p.add_argument('--steps', type=int, default=48)
    p.add_argument('--tile', type=int, default=16)
    p.add_argument('--repeats', type=int, default=3)
    args = p.parse_args()
    # Match the published external experiment's precision, with both modes
    # using the same dtype and same opt1 kernel.
    opt1.dtype = np.float64
    opt1.w_0 = opt1.dtype(4/9)
    opt1.w_1234 = opt1.dtype(1/9)
    opt1.w_5678 = opt1.dtype(1/36)
    w = csv.writer(sys.stdout)
    w.writerow(('scene', 'trial', 'mode', 'cpu_seconds', 'evaluated_cells'))
    for scene in ('quiet', 'pulse', 'dense'):
        start = initial(args.n, scene)
        for i in range(args.repeats):
            # Rotate order to reduce warm-cache bias.
            modes = ('opt1', 'reuse') if i % 2 == 0 else ('reuse', 'opt1')
            results = {}
            for mode in modes:
                cache = None if mode == 'opt1' else ExactCollisionReuse(args.tile)
                result, elapsed, count = run(start, args.steps, cache)
                results[mode] = result
                w.writerow((scene, i, mode, elapsed, count))
            if results['opt1'].tobytes() != results['reuse'].tobytes():
                raise AssertionError('final distributions differ: '+scene)


if __name__ == '__main__':
    main()
