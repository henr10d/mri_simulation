"""Pomocné funkce: fantomy, Fourierovy transformace, masky k-space."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import fft2, ifft2

# Gyromagnetický poměr protonu (¹H)
# f = (γ / 2π) * B  →  GAMMA_BAR * B0
GAMMA_BAR_HZ_T = 42.577478e6  # Hz / T  (= γ / 2π)
GAMMA_RAD_S_T = 2.6752218744e8  # rad / s / T  (= γ)


def fft2c(image: np.ndarray) -> np.ndarray:
    """Centrovaná 2D FFT: střed obrazu ↔ střed k-space (DC).

    Odpovídá MRI konvenci: kx = ky = 0 je uprostřed matice.
    """
    return np.fft.fftshift(fft2(np.fft.ifftshift(image)))


def ifft2c(kspace: np.ndarray) -> np.ndarray:
    """Inverzní centrovaná 2D FFT."""
    return np.fft.fftshift(ifft2(np.fft.ifftshift(kspace)))


def reconstruct_magnitude(kspace: np.ndarray) -> np.ndarray:
    """Obraz z k-space jako magnituda (typický MRI zobrazený výstup)."""
    return np.abs(ifft2c(kspace))


def k_coords(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Souřadnice ky, kx v cyklech na FOV, 0 uprostřed pole."""
    ky = np.arange(n) - n // 2
    kx = np.arange(n) - n // 2
    return ky, kx


def spatial_coords(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalizované souřadnice y, x v intervalu cca [-0.5, 0.5] (FOV = 1)."""
    y = (np.arange(n) - n // 2) / n
    x = (np.arange(n) - n // 2) / n
    return y, x


def add_complex_noise(kspace: np.ndarray, noise_level: float, seed: int = 0) -> np.ndarray:
    """Přidej komplexní Gaussovský šum do k-space.

    noise_level=0 nic nemění. Hodnota 0.05 je mírný šum, 0.2 už je hodně.
    Škálujeme vůči RMS magnitudy k-space, aby to bylo srovnatelné mezi fantomy.
    """
    if noise_level <= 0:
        return kspace
    rng = np.random.default_rng(seed)
    rms = np.sqrt(np.mean(np.abs(kspace) ** 2)) + 1e-12
    noise = rng.normal(size=kspace.shape) + 1j * rng.normal(size=kspace.shape)
    return kspace + noise_level * rms * noise / np.sqrt(2.0)


def circular_k_mask(n: int, radius_frac: float) -> np.ndarray:
    """Kruhová maska v k-space: True kde |k| / kmax <= radius_frac.

    radius_frac=1 pokrývá až do rohů spíš ne — kmax je N/2 podél osy,
    rohy mají |k| větší. radius_frac=1 tedy vyplní disk vepsaný do matice.
    """
    ky, kx = k_coords(n)
    ky2, kx2 = np.meshgrid(ky, kx, indexing="ij")
    radius = np.sqrt(kx2**2 + ky2**2)
    kmax = n / 2.0
    return radius <= (radius_frac * kmax + 1e-9)


def highpass_k_mask(n: int, inner_frac: float) -> np.ndarray:
    """Ponechá jen vyšší prostorové frekvence (díra ve středu k-space)."""
    return ~circular_k_mask(n, inner_frac)


def rectangular_k_mask(n: int, frac: float) -> np.ndarray:
    """Obdélníkové okno uprostřed k-space (odpovídá omezenému kx a ky rozsahu)."""
    frac = float(np.clip(frac, 0.0, 1.0))
    half = max(1, int(round((n * frac) / 2.0)))
    c = n // 2
    mask = np.zeros((n, n), dtype=bool)
    y0, y1 = max(0, c - half), min(n, c + half)
    x0, x1 = max(0, c - half), min(n, c + half)
    mask[y0:y1, x0:x1] = True
    return mask


def center_out_indices(n: int) -> list[int]:
    """Pořadí řádků k-space od středu ven: ky=0, +1, -1, +2, -2, ..."""
    center = n // 2
    order = [center]
    for d in range(1, n):
        up = center + d
        down = center - d
        if up < n:
            order.append(up)
        if down >= 0:
            order.append(down)
        if len(order) >= n:
            break
    return order[:n]


def central_band_indices(n: int, n_lines: int) -> list[int]:
    """Souvislý pruh řádků uprostřed k-space (nízké až střední ky)."""
    n_lines = int(np.clip(n_lines, 1, n))
    start = (n - n_lines) // 2
    return list(range(start, start + n_lines))


def _raster_disks(n: int, disks: Iterable[tuple[float, float, float, float]]) -> np.ndarray:
    """disks: (cy, cx, radius, value) v normalizovaných souřadnicích [-0.5, 0.5]."""
    img = np.zeros((n, n), dtype=np.float64)
    yy, xx = np.mgrid[0:n, 0:n]
    y = (yy - n / 2.0) / n
    x = (xx - n / 2.0) / n
    for cy, cx, radius, value in disks:
        img[(y - cy) ** 2 + (x - cx) ** 2 <= radius**2] = value
    return img


def _ellipse_mask(
    n: int,
    cy: float,
    cx: float,
    ry: float,
    rx: float,
    angle_deg: float,
) -> np.ndarray:
    """Elipsa v normalizovaných souřadnicích (střed 0, rozsah cca -1..1)."""
    yy, xx = np.mgrid[0:n, 0:n]
    # mapování pixelů do [-1, 1]
    y = (yy - (n - 1) / 2.0) / ((n - 1) / 2.0)
    x = (xx - (n - 1) / 2.0) / ((n - 1) / 2.0)
    ang = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(ang), np.sin(ang)
    x0, y0 = x - cx, y - cy
    xr = x0 * cos_a + y0 * sin_a
    yr = -x0 * sin_a + y0 * cos_a
    return (xr / rx) ** 2 + (yr / ry) ** 2 <= 1.0


def phantom_two_dots(n: int) -> np.ndarray:
    """Dva malé disky vedle sebe — v k-space interferenční pruhy."""
    r = 0.045 if n >= 48 else 0.06
    return _raster_disks(
        n,
        [
            (0.0, -0.18, r, 1.0),
            (0.0, 0.18, r, 1.0),
        ],
    )


def phantom_two_circles(n: int) -> np.ndarray:
    """Větší kruh a menší kruh — různé prostorové škály."""
    img = _raster_disks(n, [(0.02, -0.08, 0.28, 0.85)])
    small = _raster_disks(n, [(0.12, 0.22, 0.10, 1.0)])
    return np.clip(img + small, 0.0, 1.0)


def phantom_rectangle(n: int) -> np.ndarray:
    """Ostře ohraničený obdélník — hodně vysokých prostorových frekvencí."""
    img = np.zeros((n, n), dtype=np.float64)
    y0, y1 = int(n * 0.28), int(n * 0.72)
    x0, x1 = int(n * 0.22), int(n * 0.78)
    img[y0:y1, x0:x1] = 1.0
    return img


def phantom_letter_f(n: int) -> np.ndarray:
    """Písmeno F — ideální na ostrost vs. rozmazání (hrany a otvory)."""
    img = Image.new("L", (n, n), 0)
    draw = ImageDraw.Draw(img)
    m = max(2, n // 7)
    t = max(2, n // 7)
    # svislé rameno
    draw.rectangle([m, m, m + t, n - m], fill=255)
    # horní břevno
    draw.rectangle([m, m, n - m, m + t], fill=255)
    # střední břevno
    mid = n // 2 - t // 2
    draw.rectangle([m, mid, m + int(0.62 * (n - 2 * m)), mid + t], fill=255)
    return np.asarray(img, dtype=np.float64) / 255.0


def phantom_shepp_logan_like(n: int) -> np.ndarray:
    """Zjednodušený Shepp-Logan: několik elips, ne klinický phantom.

    Hodnoty jsou škálované do [0, 1] a záporné příspěvky ořezané —
    jde o výukovou analogii, ne o originální Shepp–Logan čísla CT.
    """
    # (cy, cx, ry, rx, úhel °, hodnota)
    ellipses = [
        (0.0, 0.0, 0.92, 0.69, 0, 1.00),
        (0.0184, 0.0, 0.874, 0.6624, 0, -0.80),
        (0.0, 0.22, 0.31, 0.11, 18, -0.20),
        (0.0, -0.22, 0.41, 0.16, -18, -0.20),
        (-0.35, 0.0, 0.25, 0.21, 0, 0.15),
        (-0.10, 0.0, 0.046, 0.046, 0, 0.15),
        (0.10, 0.0, 0.046, 0.046, 0, 0.15),
        (0.605, -0.08, 0.023, 0.046, 0, 0.15),
        (0.605, 0.0, 0.023, 0.023, 0, 0.15),
        (0.605, 0.06, 0.046, 0.023, 0, 0.15),
    ]
    img = np.zeros((n, n), dtype=np.float64)
    for cy, cx, ry, rx, ang, val in ellipses:
        img[ _ellipse_mask(n, cy, cx, ry, rx, ang) ] += val
    img = np.clip(img, 0.0, None)
    peak = img.max()
    if peak > 0:
        img = img / peak
    return img


PHANTOM_BUILDERS = {
    "2 body": phantom_two_dots,
    "Kruh + menší kruh": phantom_two_circles,
    "Písmeno F": phantom_letter_f,
    "Obdélník": phantom_rectangle,
    "Shepp-Logan (zjednodušený)": phantom_shepp_logan_like,
}

PHANTOM_HINTS = {
    "2 body": (
        "Dva body v prostoru dají v k-space interferenční pruhy. "
        "To je Fourierova transformace: poloha ↔ fázový posun / perioda v k-space."
    ),
    "Kruh + menší kruh": (
        "Velký kruh = hrubý tvar (nízké prostorové frekvence). "
        "Malý kruh a hrany potřebují i vyšší prostorové frekvence."
    ),
    "Písmeno F": (
        "Písmeno F má ostré hrany a otvory. Bez vysokých prostorových frekvencí "
        "přestane být čitelné — ideální na demonstraci ostrosti."
    ),
    "Obdélník": (
        "Ostře ohraničený obdélník má v k-space sinc-ovité laloky. "
        "Oříznutí vysokých |k| zaoblí hrany."
    ),
    "Shepp-Logan (zjednodušený)": (
        "Zjednodušený elipsový phantom s několika kontrastními oblastmi. "
        "Nízké |k| drží kontrast elips, vysoké |k| jejich ostré okraje."
    ),
}


def make_phantom(name: str, n: int) -> np.ndarray:
    """Vytvoř 2D mapu spin density ρ(x, y) v rozsahu [0, 1]."""
    builder = PHANTOM_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"Neznámý phantom: {name}")
    return builder(int(n))
