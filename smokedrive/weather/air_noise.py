"""Noise on two coordinates, for clouds and the patches in fog and dust."""

import torch


def lattice_random(i: torch.Tensor, j: torch.Tensor, seed: int) -> torch.Tensor:
    """Get a pseudo-random number between 0 and 1 for every point of a lattice."""
    h = (i * 374761393 + j * 668265263 + seed * 1442695041) & 0x7FFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF).float() / 65535.0


def value_noise_2d(x: torch.Tensor, y: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Get smooth noise between 0 and 1 with one bump per unit."""
    i, j = torch.floor(x), torch.floor(y)
    u, v = x - i, y - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    i, j = i.long(), j.long()
    low = lattice_random(i, j, seed) * (1 - u) + lattice_random(i + 1, j, seed) * u
    high = lattice_random(i, j + 1, seed) * (1 - u) + lattice_random(i + 1, j + 1, seed) * u
    return low * (1 - v) + high * v
