"""Optional exact reuse of the existing opt1 collision kernel.

Streaming is always performed. Each cell is collidable independently, but
all nine populations of every cell in a skipped tile must match exactly. An unchanged
cell can copy its previous output; a changed cell must collide before its
new snapshot becomes eligible. No approximation or hash collision is used.
"""

import numpy as np
import shear_wave_opt1 as opt1


class ExactCollisionReuse(object):
    """Reuse bit-identical collision inputs for one serial simulation.

    State is bounded by the grid size; tile_size controls obligation granularity. Reset the instance when the collision
    implementation changes. The opt1 arrays retain their configured dtype.
    The caller must not mutate the distribution during a collision.
    """
    def __init__(self, tile_size=16):
        if not isinstance(tile_size, int) or tile_size < 1:
            raise ValueError("tile_size must be a positive integer")
        self.tile_size = tile_size
        self._input = None
        self._output = None
        self._macros = None
        self._generation = None
        self._omega = None
        self.evaluated_cells = 0
        self.reused_cells = 0

    def collide(self, f, omega):
        if f.ndim != 3 or f.shape[0] != 9:
            raise ValueError("expected a nine-population 2-D distribution")
        if f.dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise TypeError("expected native float32 or float64")
        if not f.flags.c_contiguous or not f.flags.writeable:
            raise ValueError("collision requires a contiguous writable array")
        if not np.isscalar(omega):
            raise TypeError("expected scalar relaxation parameter")
        # The scalar type matters for floating-point promotion.
        omega_key = (type(omega), np.asarray(omega).dtype,
                     np.asarray(omega).tobytes())
        snapshot = f.copy()
        if (self._input is None or self._input.shape != f.shape or
                self._input.dtype != f.dtype or self._omega != omega_key):
            changed = np.ones(f.shape[1:], dtype=bool)
            generation = np.zeros(f.shape[1:], dtype=np.uint64)
        else:
            unsigned = np.uint32 if f.dtype.itemsize == 4 else np.uint64
            changed = np.any(snapshot.view(unsigned) !=
                             self._input.view(unsigned), axis=0)
            # Conservatively group dirty cells by tile. Extra work in a tile
            # is safe; exact equality is still required for a skipped tile.
            n, m = changed.shape
            t = self.tile_size
            if t > 1 and changed.any() and not changed.all():
                padded = np.zeros(((n+t-1)//t*t, (m+t-1)//t*t), dtype=bool)
                padded[:n, :m] = changed
                dirty_tiles = padded.reshape(padded.shape[0]//t, t,
                                             padded.shape[1]//t, t).any(axis=(1, 3))
                changed = dirty_tiles.repeat(t, axis=0).repeat(t, axis=1)[:n, :m]
            generation = self._generation.copy()

        count = int(np.count_nonzero(changed))
        if count == changed.size:
            macros = opt1.collide(f, omega)
        elif count == 0:
            f[:] = self._output
            macros = tuple(a.copy() for a in self._macros)
        else:
            selected = np.ascontiguousarray(snapshot[:, changed, None])
            computed = opt1.collide(selected, omega)
            f[:] = self._output
            f[:, changed] = selected[:, :, 0]
            macros = tuple(a.copy() for a in self._macros)
            for a, b in zip(macros, computed):
                a[changed] = b[:, 0]

        # Commit a new generation only after successful deterministic work.
        generation[changed] += 1
        self._input = snapshot
        self._output = f.copy() if count else self._output
        self._macros = tuple(a.copy() for a in macros) if count else self._macros
        self._generation = generation
        self._omega = omega_key
        self.evaluated_cells += count
        self.reused_cells += changed.size - count
        return macros


def main():
    x = np.arange(opt1.nx)
    uy = np.sin(2*np.pi*x/opt1.nx, dtype=opt1.dtype)
    f = opt1.equilibrium(np.ones((opt1.nx, opt1.ny), dtype=opt1.dtype),
                         np.zeros_like(uy).reshape((opt1.nx, 1)),
                         uy.reshape((opt1.nx, 1)))
    reuse = ExactCollisionReuse(tile_size=16)
    amplitudes = []
    for _ in range(opt1.nsteps):
        opt1.stream(f)
        _, _, u = reuse.collide(f, opt1.omega)
        amplitudes.append((u[:, opt1.ny//2]*uy).sum()*2/opt1.nx)
    np.savetxt('amplitudes_exact_reuse.out', amplitudes)
    print("Evaluated cells: {}, reused cells: {}".format(
        reuse.evaluated_cells, reuse.reused_cells))


if __name__ == "__main__":
    main()
