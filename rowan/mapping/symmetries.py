"""Quaternion representations of finite rotation groups in three dimensions."""

from itertools import combinations, permutations, product

import numpy as np
from numpy.typing import ArrayLike

from ..functions import _validate_unit, from_axis_angle, multiply, normalize, rotate


def generate_tetrahedral_group():
    """Generate the 24 quaternions of the tetrahedral rotation group."""
    # Eight signed coordinate axes and the sixteen vertices of a 4D cube.
    axes = [sign * axis for axis in np.eye(4) for sign in (1, -1)]
    return np.array([*axes, *product((-0.5, 0.5), repeat=4)])


def generate_octahedral_group():
    """Generate the 48 quaternions of the octahedral rotation group."""
    # Add all permutations of (±1, ±1, 0, 0) / sqrt(2).
    c = 1 / np.sqrt(2)
    extra = [
        a * u + b * v
        for u, v in combinations(np.eye(4), 2)
        for a, b in product((-c, c), repeat=2)
    ]
    return np.vstack((generate_tetrahedral_group(), extra))


def generate_icosahedral_group():
    """Generate the 120 quaternions of the icosahedral rotation group."""
    phi = (1 + np.sqrt(5)) / 2
    # Permute positions, since changing a sign must not change the parity.
    even = [
        p
        for p in permutations(range(4))
        if sum(i > j for i, j in combinations(p, 2)) % 2 == 0
    ]
    seeds = np.array(
        [(0, a, b / phi, c * phi) for a, b, c in product((-0.5, 0.5), repeat=3)]
    )
    extra = seeds[:, even].reshape(-1, 4)
    return np.vstack((generate_tetrahedral_group(), extra))


def _cyclic_rotations(n, axis):
    """Return one quaternion for each of the n rotations about an axis."""
    if n < 1:
        raise ValueError("The group index n must be a positive integer")
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return from_axis_angle(axis, angles)


def generate_cyclic_group(n: int, axis: ArrayLike = (0, 0, 1)):
    """Generate the 2n quaternions of the cyclic rotation group."""
    rotations = _cyclic_rotations(n, axis)
    return np.concatenate((rotations, -rotations))


def generate_dicyclic_group(n: int):
    """Generate the 4n quaternions of the dihedral rotation group."""
    cyclic = _cyclic_rotations(n, [0, 0, 1])
    # Composing with a half turn about x gives the n half turns about
    # axes spaced pi/n apart in the xy plane.
    half_turns = multiply(cyclic, [0, 1, 0, 0])
    return np.concatenate((cyclic, half_turns, -cyclic, -half_turns))


def _generate_group(group):
    """Select a rotation group by its Schönflies symbol."""
    if not isinstance(group, str):
        raise ValueError("The group must be a string in Schönflies notation")
    if group == "T":
        return generate_tetrahedral_group()
    if group == "O":
        return generate_octahedral_group()
    if group == "I":
        return generate_icosahedral_group()
    if group.startswith(("C", "D")) and group[1:].isdecimal():
        n = int(group[1:])
        if group[0] == "C":
            return generate_cyclic_group(n)
        return generate_dicyclic_group(n)
    raise ValueError(f"Expected 'T', 'O', 'I', 'Cn', or 'Dn', got {group!r}")


class SymmetricallyEquivalentQuaternions(np.ndarray):
    """Read-only array of quaternions representing a finite rotation group.

    Use :meth:`create_group` to construct the array. Each rotation appears
    twice because a unit quaternion and its negative represent the same
    rotation. Pass the array as ``equivalent_quaternions`` to
    :func:`rowan.mapping.procrustes` to account for symmetries of a point set.
    """

    # Only the complete group has a label.
    # Slices and NumPy calculations produce arrays that need not represent a group.
    _group = None

    def __new__(cls, data, group):
        """Store the group as a view of a read-only array."""
        data = np.array(data, dtype=float, copy=True)
        data.flags.writeable = False
        obj = data.view(cls)
        obj._group = group  # noqa: SLF001
        return obj

    @classmethod
    def create_group(cls, group: str, q: ArrayLike = (1, 0, 0, 0)):
        """Create the quaternions for a rotation group in Schönflies notation.

        The tetrahedral (``T``), octahedral (``O``), and icosahedral (``I``)
        groups contain 24, 48, and 120 quaternions, respectively. The cyclic
        group ``Cn`` contains 2n quaternions for rotations about the z axis.
        The dihedral group ``Dn`` contains 4n quaternions and includes half
        turns about n axes in the xy plane, starting with the x axis.

        Args:
            group (str): One of ``T``, ``O``, ``I``, ``Cn``, or ``Dn``, with n
                replaced by a positive integer.
            q ((4, ) array-like): A single unit quaternion that rotates all
                symmetry axes. The default is the identity.

        Returns:
            (N, 4) :class:`SymmetricallyEquivalentQuaternions`:
                Both quaternion signs for each of the N/2 rotations.

        Raises:
            ValueError: If the group is unknown or q is not a single unit
                quaternion.

        Example::

            >>> import numpy as np
            >>> import rowan
            >>> create_group = rowan.SymmetricallyEquivalentQuaternions.create_group
            >>> create_group("T").shape
            (24, 4)
            >>> # Orient the fourfold axis along x.
            >>> q = rowan.from_axis_angle([0, 1, 0], np.pi / 2)
            >>> cyclic = create_group("C4", q)
            >>> cyclic.shape
            (8, 4)
            >>> assert np.allclose(rowan.rotate(cyclic, [1, 0, 0]), [1, 0, 0])
        """
        q = np.asarray(q)
        if q.shape != (4,) or np.iscomplexobj(q):
            raise ValueError("Expected a single real quaternion q of shape (4,)")
        q = q.astype(float, copy=False)
        _validate_unit(q, "q must be a unit quaternion")

        data = _generate_group(group)
        if np.any(q[1:]):
            # Conjugation by q rotates each axis and preserves the angle.
            data[:, 1:] = rotate(normalize(q), data[:, 1:])
        return cls(data, group)

    def __str__(self):
        """Display the group name and order alongside the quaternions."""
        array = np.asarray(self)
        if self._group is None:
            return str(array)
        values = np.array2string(array, threshold=24, precision=9, suppress_small=True)
        return f"{type(self).__name__}[{self._group!r}] (order {len(self)}):\n{values}"

    __repr__ = __str__
