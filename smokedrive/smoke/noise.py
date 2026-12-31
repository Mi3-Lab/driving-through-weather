"""Smooth 3-D noise on the GPU, used for the texture and the ragged edges of the smoke."""

import torch


def _hash(ix: torch.Tensor, iy: torch.Tensor, iz: torch.Tensor, seed: int) -> torch.Tensor:
    """Get a pseudo-random number for every point of a lattice."""
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF).float() / 65535.0


def value_noise(points: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Get smooth noise by interpolating between random lattice values."""
    cell = torch.floor(points)
    frac = points - cell
    frac = frac * frac * (3 - 2 * frac)
    cell = cell.long()
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                weight = (
                    (frac[..., 0] if dx else 1 - frac[..., 0])
                    * (frac[..., 1] if dy else 1 - frac[..., 1])
                    * (frac[..., 2] if dz else 1 - frac[..., 2])
                )
                out = out + weight * _hash(cell[..., 0] + dx, cell[..., 1] + dy, cell[..., 2] + dz, seed)
    return out


def fbm(points: torch.Tensor, octaves: int = 3, seed: int = 0) -> torch.Tensor:
    """Add up several layers of noise, each twice as fine and half as strong as the one before."""
    total, amplitude, norm = 0.0, 1.0, 0.0
    for octave in range(octaves):
        total = total + amplitude * value_noise(points * (2**octave), seed + octave)
        norm += amplitude
        amplitude *= 0.5
    return total / norm


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    """Go smoothly from 0 to 1, for tensors."""
    x = torch.clamp(x, 0, 1)
    return x * x * (3 - 2 * x)
