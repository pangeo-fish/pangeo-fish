import pytest
import numpy as np
from pangeo_fish.hmm.prediction import build_diffusion_operator

OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
           (0, 1), (1, -1), (1, 0), (1, 1)]


def make_grid_neighbours(water):
    """
    water : tableau booléen (ny, nx), True = eau.
    Retourne (neighbours, ys, xs) :
      neighbours : (N, 8) indices dans les cellules d'eau, -1 si terre ou hors grille
      ys, xs     : coordonnées de chaque cellule d'eau
    """
    ny, nx = water.shape
    index = -np.ones((ny, nx), dtype=np.int64)
    ys, xs = np.nonzero(water)
    index[ys, xs] = np.arange(ys.size)

    nb = -np.ones((ys.size, 8), dtype=np.int64)
    for k, (dy, dx) in enumerate(OFFSETS):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < ny) & (x2 >= 0) & (x2 < nx)
        nb[ok, k] = index[y2[ok], x2[ok]]
    return nb, ys, xs


def test_masse_conservee():
    water = np.ones((30, 30), dtype=bool)
    nb, _, _ = make_grid_neighbours(water)
    op = build_diffusion_operator(nb, kappa=0.1)

    p = np.zeros(op.shape[0])
    p[p.size // 2] = 1.0
    for _ in range(50):
        p = op @ p

    assert p.sum() == pytest.approx(1.0, abs=1e-10)
    assert p.min() >= -1e-12


def test_symetrie():
    water = np.ones((20, 20), dtype=bool)
    water[5:10, 8] = False
    nb, _, _ = make_grid_neighbours(water)
    op = build_diffusion_operator(nb, kappa=0.05)

    assert abs(op - op.T).max() < 1e-12


def test_mur_fin_bloque():
    water = np.ones((21, 21), dtype=bool)
    water[:, 10] = False          # mur d'une cellule sur toute la hauteur
    nb, ys, xs = make_grid_neighbours(water)
    op = build_diffusion_operator(nb, kappa=0.1)

    src = np.where((ys == 10) & (xs == 5))[0][0]
    p = np.zeros(op.shape[0])
    p[src] = 1.0
    for _ in range(500):
        p = op @ p

    right = p[xs > 10].sum()
    left = p[xs < 10].sum()
    assert right < 1e-12
    assert left == pytest.approx(1.0, abs=1e-10)


def test_variance_domaine_ouvert():
    water = np.ones((61, 61), dtype=bool)
    nb, ys, xs = make_grid_neighbours(water)
    kappa, n = 0.02, 10
    op = build_diffusion_operator(nb, kappa=kappa)

    centre = np.where((ys == 30) & (xs == 30))[0][0]
    p = np.zeros(op.shape[0])
    p[centre] = 1.0
    for _ in range(n):
        p = op @ p

    var_x = np.sum(p * (xs - 30) ** 2)
    # sur grille carrée à 8 voisins : Σ dx² sur les voisins = 6, donc var = 6·κ·n
    assert var_x == pytest.approx(6 * kappa * n, rel=1e-6)
