Lattice Boltzmann with Python
=============================

This repository contains demonstration codes of how to implement and optimize
an MPI parallel, two-dimensional (D2Q9) Lattice Boltzmann solver in Python.

The codes provided here come in three flavors:
- *opt0* is the bare implementation of the underlying mathematical formulation
in Python+numpy.
- *opt1* contains optimizations of this Python code.
- In *opt2*, part of the Python code has been moved to C++. 

A detailed description of this code has been published in the Proceedings of
the 5th bwHPC Symposium that can be found [here](https://10.15496/publikation-29062).

Build status
------------

The following badge should say _build passing_. This means that all automated tests completed successfully for the master branch.

[![Build Status](https://travis-ci.org/IMTEK-Simulation/LBWithPython.svg?branch=master)](https://travis-ci.org/IMTEK-Simulation/LBWithPython)

Requirements
------------

To run the codes here you need [numpy](https://www.numpy.org/), [pybind11](https://github.com/pybind/pybind11) and [Eigen](https://eigen.tuxfamily.org/). To run the pure C++ reference implementation you additional need [boost](https://www.boost.org/). 

Optional exact collision reuse (serial Python)
----------------------------------------------

The serial Python demonstration now also includes an optional reuse example
in `simulators/serial_shear_wave/Python/shear_wave_exact_reuse.py`.
It always performs streaming and only skips collision on a tile when all
nine populations are bit-identical to the previously evaluated input.
Changed tiles are evaluated with the existing opt1 collision function; the
macroscopic density and velocity outputs are reused under the same rule.
This is not an approximation, MPI optimization, or replacement for opt1.
It costs additional memory for previous population and macroscopic arrays
and is useful mainly when some parts of the domain are actually unchanged.

With NumPy installed, run the standalone tests and paired benchmark:

```sh
cd simulators/serial_shear_wave/Python
python -m unittest -v test_exact_reuse
python benchmark_exact_reuse.py --n 192 --steps 48 --tile 16 --repeats 3
```

In one Linux x86-64 run (Python 3.12, NumPy 2.3.5, float64, 192x192,
48 steps, three rotated trials), all terminal distributions were exactly
equal to opt1. Median process CPU times in seconds and evaluated cell counts:

| Flow | opt1 | Exact reuse | Cells evaluated (opt1 / reuse) |
| --- | ---: | ---: | ---: |
| Quiescent equilibrium | 0.565 | 0.226 | 1,769,472 / 73,728 |
| Localized pulse | 0.170 | 0.192 | 1,769,472 / 410,880 |
| Dense evolving field | 0.152 | 0.255 | 1,769,472 / 1,769,472 |

These are local measurements, not a performance promise. In particular
the comparison/copy overhead can dominate even when many collisions are
avoided, and a dense evolving field offers no collision reuse. The original
float32 shear-wave example can also exhibit no exact recurrence. See
[Karma Driven Architecture's reproducibility research](https://github.com/zmsws801/KDA-KarmaDrivenArchitecture)
for the source of the explicit adopted-input reuse experiment; ordinary
exact memoization can express the same numerical reuse.
