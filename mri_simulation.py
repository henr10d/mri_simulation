"""Pedagogická 2D MRI simulace (Cartesian gradient echo / zjednodušené spin echo).

Model záměrně NENÍ klinický Bloch solver. Signál a k-space počítáme jako
diskrétní Fourierovu transformaci mapy spin density ρ(x, y), protože
přesně to MRI v Cartesian akvizici měří:

    s(kx, ky) = Σ_{x,y} ρ(x, y) · exp(-i 2π (kx x + ky y))

kde ky nastaví krátký phase-encoding impuls Gy a kx probíhá v čase během
readoutu s gradientem Gx.

Zjednodušení jsou vypsaná v SIMPLIFICATIONS a v UI.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from utils import (
    GAMMA_BAR_HZ_T,
    add_complex_noise,
    central_band_indices,
    center_out_indices,
    circular_k_mask,
    fft2c,
    k_coords,
    make_phantom,
    rectangular_k_mask,
    spatial_coords,
)

# Pedagogické geometrické konstanty (nejsou klinicky kalibrované)
FOV_M = 0.20  # 20 cm zorné pole
GX_T_PER_M = 0.008  # 8 mT/m během readoutu
GY_BLIP_S = 0.0005  # 0.5 ms phase-encoding blip
T_READ_S = 0.004  # 4 ms readout okno
T2STAR_S = 0.008  # ilustrativní T2* pro GRE v „fyzikálnějším“ režimu

EVENTS_GRE: list[tuple[str, str]] = [
    ("pre_rf", "Před RF"),
    ("rf", "RF puls + Gz"),
    ("post_rf", "Po excitaci"),
    ("pe", "Phase encoding (Gy)"),
    ("readout", "Readout (Gx) + měření"),
    ("write", "Zápis do k-space"),
    ("recon", "Rekonstrukce (IFFT)"),
]

EVENTS_SE: list[tuple[str, str]] = [
    ("pre_rf", "Před RF"),
    ("rf", "RF 90° + Gz"),
    ("post_rf", "Po excitaci"),
    ("pe", "Phase encoding (Gy)"),
    ("rf180", "RF 180° (refokusace)"),
    ("readout", "Readout (Gx) + echo"),
    ("write", "Zápis do k-space"),
    ("recon", "Rekonstrukce (IFFT)"),
]

# Normovaný čas v TR (0–1) pro kreslení waveformů a svislého kurzoru
EVENT_TIME = {
    "pre_rf": 0.05,
    "rf": 0.13,
    "post_rf": 0.22,
    "pe": 0.34,
    "rf180": 0.46,
    "readout": 0.66,
    "write": 0.88,
    "recon": 0.96,
}

SIMPLIFICATIONS = [
    "2D model: objekt je jedna vrstva spin density. Gz (slice selection) je jen schematický.",
    "Žádný plný Bloch solver: 90° excitace je okamžitá, magnetizace se jen „překlopí“ do roviny xy.",
    "Ignorujeme T1. T2* je volitelná obálka echa v fyzikálnějším režimu, ne kompletní relaxace.",
    "Homogenní B0 i B1, ideální cívky (žádná sensitivity mapa, žádný coupling).",
    "Cartesian k-space = 2D DFT objektu. To je matematicky totéž, co měří zjednodušený GRE/SE model.",
    "Žádný chemical shift, susceptibilita, eddy currents, motion, parallel imaging ani undersampling artefakty.",
    "Receive cívka má jednotnou citlivost a měří součet všech pixelů (jeden komplexní vzorek v čase).",
]


@dataclass
class SimConfig:
    """Uživatelské parametry simulace."""

    matrix_size: int = 64
    phantom_name: str = "Písmeno F"
    noise: float = 0.0
    noise_seed: int = 0
    B0_t: float = 1.5
    gamma_bar_hz_t: float = GAMMA_BAR_HZ_T
    n_pe_lines: int = 64
    readout_samples: int = 64
    k_range: float = 1.0
    sequence: str = "Gradient echo"
    fill_order: str = "linear"  # linear | center_out
    physical_mode: bool = False
    apply_t2star: bool = False


@dataclass
class MRISimulation:
    """Stav pedagogického MRI experimentu pro jeden phantom a sadu parametrů."""

    cfg: SimConfig
    rho: np.ndarray = field(init=False)
    k_full: np.ndarray = field(init=False)
    setup_mask: np.ndarray = field(init=False)
    pe_order: list[int] = field(init=False)

    def __post_init__(self) -> None:
        n = int(self.cfg.matrix_size)
        self.rho = make_phantom(self.cfg.phantom_name, n)
        k = fft2c(self.rho)
        k = add_complex_noise(k, self.cfg.noise, seed=self.cfg.noise_seed)
        self.k_full = k
        self.setup_mask = self._build_setup_mask()
        self.pe_order = self._build_pe_order()

    @property
    def n(self) -> int:
        return int(self.cfg.matrix_size)

    @property
    def events(self) -> list[tuple[str, str]]:
        if self.cfg.sequence == "Spin echo":
            return EVENTS_SE
        return EVENTS_GRE

    @property
    def n_events(self) -> int:
        return len(self.events)

    @property
    def n_tr(self) -> int:
        return len(self.pe_order)

    @property
    def max_step(self) -> int:
        return max(0, self.n_tr * self.n_events - 1)

    @property
    def f0_hz(self) -> float:
        """Larmorova frekvence f0 = (γ / 2π) * B0 = γ * B0 / (2π)."""
        return self.cfg.gamma_bar_hz_t * self.cfg.B0_t

    @property
    def gamma_rad(self) -> float:
        return 2.0 * np.pi * self.cfg.gamma_bar_hz_t

    def _build_pe_order(self) -> list[int]:
        n = self.n
        n_pe = int(np.clip(self.cfg.n_pe_lines, 1, n))
        if self.cfg.fill_order == "center_out":
            return center_out_indices(n)[:n_pe]
        return central_band_indices(n, n_pe)

    def _build_setup_mask(self) -> np.ndarray:
        """Oblast k-space, kterou experiment vůbec může nasnímat.

        * k_range omezí maximální |kx|, |ky| (obdélníkové okno)
        * readout_samples omezí počet vzorků podél kx (střední pruh)
        * n_pe_lines se uplatní až ve fill order (řádky)
        """
        n = self.n
        mask = rectangular_k_mask(n, self.cfg.k_range)
        n_ro = int(np.clip(self.cfg.readout_samples, 1, n))
        if n_ro < n:
            half = n_ro // 2
            c = n // 2
            kx_ok = np.zeros(n, dtype=bool)
            kx_ok[max(0, c - half) : min(n, c - half + n_ro)] = True
            mask &= kx_ok[None, :]
        return mask

    def decode_step(self, step: int) -> tuple[int, int, str, str]:
        """step → (tr_index, event_index, event_id, event_label)."""
        step = int(np.clip(step, 0, self.max_step))
        tr_i, ev_i = divmod(step, self.n_events)
        ev_id, ev_label = self.events[ev_i]
        return tr_i, ev_i, ev_id, ev_label

    def ky_index(self, tr_i: int) -> int:
        """Index řádku v centrovaném k-space (0..N-1), ky=0 je N//2."""
        return self.pe_order[int(np.clip(tr_i, 0, self.n_tr - 1))]

    def ky_cycles(self, tr_i: int) -> int:
        """ky v cyklech na FOV (záporné / nula / kladné)."""
        return int(self.ky_index(tr_i) - self.n // 2)

    def gy_amplitude_norm(self, tr_i: int) -> float:
        """Normovaná amplituda Gy blipu v [-1, 1] podle ky."""
        denom = max(self.n // 2, 1)
        return float(np.clip(self.ky_cycles(tr_i) / denom, -1.0, 1.0))

    def lines_filled_after_step(self, step: int) -> int:
        """Kolik PE řádků je už zapsáno v k-space po daném kroku."""
        tr_i, ev_i, ev_id, _ = self.decode_step(step)
        event_ids = [e[0] for e in self.events]
        fill_from = event_ids.index("readout")
        extra = 1 if ev_i >= fill_from else 0
        return tr_i + extra

    def kspace_partial(self, n_lines: int, extra_mask: np.ndarray | None = None) -> np.ndarray:
        """k-space po nasnímání prvních n_lines řádků z pe_order."""
        k = np.zeros_like(self.k_full)
        n_lines = int(np.clip(n_lines, 0, self.n_tr))
        for idx in self.pe_order[:n_lines]:
            k[idx, :] = self.k_full[idx, :]
        k = np.where(self.setup_mask, k, 0)
        if extra_mask is not None:
            k = np.where(extra_mask, k, 0)
        if self.cfg.physical_mode and self.cfg.apply_t2star and self.cfg.sequence == "Gradient echo":
            k = k * self._t2star_kx_window()
        return k

    def kspace_lowpass(self, radius_frac: float) -> np.ndarray:
        """Celý (setup-maskovaný) k-space omezený na disk |k| <= radius."""
        k = np.where(self.setup_mask, self.k_full, 0)
        return np.where(circular_k_mask(self.n, radius_frac), k, 0)

    def kspace_highpass(self, inner_frac: float = 0.18) -> np.ndarray:
        k = np.where(self.setup_mask, self.k_full, 0)
        return np.where(~circular_k_mask(self.n, inner_frac), k, 0)

    def kspace_full_masked(self) -> np.ndarray:
        return np.where(self.setup_mask, self.k_full, 0)

    def _t2star_kx_window(self) -> np.ndarray:
        """Gaussovské okno podél kx: hrubá analogie T2* během GRE readoutu."""
        _, kx = k_coords(self.n)
        # střed k-space (echo) utlumený méně, okraje více
        sigma = 0.45 * (self.n / 2.0)
        w = np.exp(-0.5 * (kx / sigma) ** 2)
        return w[None, :]

    def echo_signal(self, tr_i: int) -> tuple[np.ndarray, np.ndarray]:
        """Komplexní echo (řádek k-space) vs. čas readoutu.

        Během readoutu kx běží od záporných k kladným; střed echa = kx=0.
        """
        row = self.ky_index(tr_i)
        sig = self.k_full[row, :].copy()
        sig = np.where(self.setup_mask[row, :], sig, 0)
        n = self.n
        t = np.linspace(-0.5 * T_READ_S, 0.5 * T_READ_S, n)
        if self.cfg.physical_mode and self.cfg.apply_t2star:
            if self.cfg.sequence == "Gradient echo":
                # T2* obálka — echo klesá od středu (ilustrace, ne plný model)
                sig = sig * np.exp(-np.abs(t) / T2STAR_S)
            # Spin echo: 180° do značné míry refokusuje T2*, obálka je plošší
        return t, sig

    def local_frequency_map_hz(self) -> np.ndarray:
        """Okamžitá odchylka od f0 během Gx readoutu: Δf(x) = (γ/2π) * Gx * x.

        Nemění se s y — frequency encoding je podél x.
        """
        n = self.n
        y, x = spatial_coords(n)
        x_m = x * FOV_M  # x v metrech, FOV podél osy
        df = self.cfg.gamma_bar_hz_t * GX_T_PER_M * x_m
        return np.broadcast_to(df[None, :], (n, n)).copy()

    def local_phase_map_rad(self, tr_i: int) -> np.ndarray:
        """Nahromaděná fáze po Gy blipu: φ(y) = 2π * ky * y_norm.

        Nemění se s x — phase encoding je podél y. Po vypnutí Gy zůstává uložená.
        """
        n = self.n
        y, x = spatial_coords(n)
        ky = self.ky_cycles(tr_i)
        # y je v jednotkách FOV, ky v cyklech / FOV → φ = 2π ky y
        phi_y = 2.0 * np.pi * ky * y
        return np.broadcast_to(phi_y[:, None], (n, n)).copy()

    def instantaneous_phase_during_readout(self, tr_i: int, sample_idx: int) -> np.ndarray:
        """Fáze v čase readoutu: φ(x,y) = 2π (kx(t) x + ky y)."""
        n = self.n
        y, x = spatial_coords(n)
        ky = self.ky_cycles(tr_i)
        kx = (sample_idx - n // 2)
        yy, xx = np.meshgrid(y, x, indexing="ij")
        return 2.0 * np.pi * (kx * xx + ky * yy)

    def magnetization_grid(self, event_id: str, tr_i: int, sample_idx: int | None = None):
        """Malá mřížka transverzální magnetizace (Mx, My) pro šipky.

        Před RF je Mxy ≈ 0 (vše je podél z, což tady nekreslíme).
        Po RF mají všechny spiny stejnou fázi, pak ji Gy a Gx prostorově zkroutí.
        """
        n = self.n
        n_grid = 5
        ys = np.linspace(0, n - 1, n_grid).astype(int)
        xs = np.linspace(0, n - 1, n_grid).astype(int)
        y_norm, x_norm = spatial_coords(n)
        ky = self.ky_cycles(tr_i)
        if sample_idx is None:
            sample_idx = n // 2
        kx = sample_idx - n // 2

        points = []
        for iy in ys:
            for ix in xs:
                rho = float(self.rho[iy, ix])
                if event_id == "pre_rf":
                    mx, my, mz = 0.0, 0.0, 1.0
                elif event_id in ("rf", "post_rf"):
                    mx, my, mz = 1.0, 0.0, 0.0
                elif event_id == "pe":
                    phi = 2.0 * np.pi * ky * y_norm[iy]
                    mx, my, mz = np.cos(-phi), np.sin(-phi), 0.0
                elif event_id == "rf180":
                    # 180° kolem x: My → -My (hrubá ilustrace refokusace)
                    phi = 2.0 * np.pi * ky * y_norm[iy]
                    mx, my, mz = np.cos(-phi), -np.sin(-phi), 0.0
                else:
                    # readout / write / recon: fáze závisí na x i y
                    phi = 2.0 * np.pi * (kx * x_norm[ix] + ky * y_norm[iy])
                    mx, my, mz = np.cos(-phi), np.sin(-phi), 0.0
                points.append(
                    {
                        "x": x_norm[ix],
                        "y": y_norm[iy],
                        "mx": float(mx),
                        "my": float(my),
                        "mz": float(mz),
                        "rho": rho,
                    }
                )
        return points

    def gy_blip_mt_per_m(self, tr_i: int) -> float:
        """Pedagogická velikost Gy: ky = (γ/2π) * Gy * δt  →  Gy = ky / ((γ/2π) δt FOV).

        ky_cycles / FOV = prostorová frekvence v 1/m.
        """
        ky_per_m = self.ky_cycles(tr_i) / FOV_M
        gy = ky_per_m / (self.cfg.gamma_bar_hz_t * GY_BLIP_S + 1e-30)
        return float(gy)  # T/m

    def larmor_formula_text(self) -> str:
        f_mhz = self.f0_hz / 1e6
        return (
            f"f₀ = γ·B₀ / (2π) = (γ/2π)·B₀ = {self.cfg.gamma_bar_hz_t/1e6:.3f} MHz/T "
            f"× {self.cfg.B0_t:.2f} T = **{f_mhz:.2f} MHz**"
        )


def coil_states(event_id: str, sequence: str) -> dict[str, dict]:
    """Které cívky jsou v daném kroku aktivní a co právě dělají."""
    b0 = {
        "name": "B0 (hlavní magnet)",
        "role": "Statické pole",
        "encodes": "Základní Larmorova frekvence všech protonů",
        "active": True,
        "doing": "Stále zapnuto. Bez B0 není precese ani MRI signál.",
    }
    rf_tx = {
        "name": "RF transmit",
        "role": "Excitace (ne obraz!)",
        "encodes": "Nic prostorového — jen sklopí magnetizaci",
        "active": event_id in ("rf", "rf180"),
        "doing": "Neaktivní.",
    }
    gz = {
        "name": "Gz",
        "role": "Slice selection",
        "encodes": "Která vrstva (z) je v rezonanci s RF pulsem",
        "active": event_id == "rf",
        "doing": "Neaktivní (v 2D simulaci jen schema).",
    }
    gy = {
        "name": "Gy",
        "role": "Phase encoding",
        "encodes": "Poloha y → nahromaděná fáze (ne trvalá frekvence)",
        "active": event_id == "pe",
        "doing": "Neaktivní.",
    }
    gx = {
        "name": "Gx",
        "role": "Frequency encoding / readout",
        "encodes": "Poloha x → okamžitá precesní frekvence během měření",
        "active": event_id == "readout",
        "doing": "Neaktivní.",
    }
    rx = {
        "name": "RF receive",
        "role": "Měření součtu signálů",
        "encodes": "Jeden komplexní vzorek v čase (echo) — ne pixely",
        "active": event_id == "readout",
        "doing": "Neměří.",
    }

    if event_id == "rf":
        rf_tx["doing"] = (
            "Vysílá puls na Larmorově frekvenci. 90° sklopí M do roviny xy. "
            "Obraz tím nevzniká."
        )
        gz["doing"] = (
            "Během RF zapnutý: Larmorova frekvence závisí na z, RF pásmo "
            "trefí jen jednu vrstvu."
        )
    elif event_id == "rf180":
        rf_tx["doing"] = (
            "180° refokusovací puls (spin echo). Otáčí transverzální "
            "magnetizaci a skládá dephasing (T2*)."
        )
        gz["doing"] = "Opět slice-select (schema), aby 180° platilo ve stejném řezu."
        gz["active"] = True
    elif event_id == "pe":
        gy["doing"] = (
            "Krátký blip. Spiny na různém y nabraly různou fázi. "
            "Po vypnutí Gy se tato fáze 'uloží' — při čtení už Gy není potřeba."
        )
    elif event_id == "readout":
        gx["doing"] = (
            "Zapnutý po celou dobu ADC. Spiny na různém x precesují na různé "
            "frekvenci. kx běží v čase, střed echa = střed k-space (kx = 0)."
        )
        rx["doing"] = (
            "Měří JEDEN souhrnný komplexní signál = součet všech excitovaných "
            "spinů. Nevidí body zvlášť."
        )
    elif event_id == "write":
        rx["doing"] = "Echo tohoto TR je jeden řádek k-space (jedno ky)."
    elif event_id == "recon":
        rx["doing"] = "Data jsou v k-space. Obraz = inverzní 2D Fourierova transformace."
    elif event_id == "post_rf":
        rf_tx["doing"] = "Puls skončil. Magnetizace je v transverzální rovině a precesuje."
        gz["doing"] = "Často přijde rewinder Gz (schema) — v 2D modelu ho jen naznačujeme."

    return {"B0": b0, "RF_TX": rf_tx, "Gz": gz, "Gy": gy, "Gx": gx, "RX": rx}


def sequence_waveforms(
    t: np.ndarray,
    gy_amp: float,
    sequence: str,
) -> dict[str, np.ndarray]:
    """Jednoduché obdélníkové / gaussovské průběhy jednoho TR (pedagogické, ne reálné laloky)."""

    def rect(t0: float, t1: float, amp: float = 1.0) -> np.ndarray:
        return np.where((t >= t0) & (t < t1), amp, 0.0)

    def gauss(t_c: float, sigma: float, amp: float = 1.0) -> np.ndarray:
        return amp * np.exp(-0.5 * ((t - t_c) / sigma) ** 2)

    rf = gauss(0.13, 0.018, 1.0)
    gz = rect(0.08, 0.18, 1.0) + rect(0.18, 0.24, -0.55)
    gy = rect(0.28, 0.40, gy_amp)
    gx = rect(0.40, 0.48, -0.7) + rect(0.52, 0.80, 1.0)
    adc = rect(0.52, 0.80, 0.85)
    rf180 = np.zeros_like(t)

    if sequence == "Spin echo":
        rf = gauss(0.13, 0.016, 1.0)
        rf180 = gauss(0.46, 0.014, 0.7)
        gz = rect(0.08, 0.18, 1.0) + rect(0.18, 0.24, -0.55) + rect(0.42, 0.50, 0.8)
        gx = rect(0.50, 0.56, -0.7) + rect(0.58, 0.84, 1.0)
        adc = rect(0.58, 0.84, 0.85)

    return {"rf": rf, "rf180": rf180, "gz": gz, "gy": gy, "gx": gx, "adc": adc}


def explanation_for_event(
    event_id: str,
    tr_i: int,
    n_tr: int,
    ky_cycles: int,
    sequence: str,
) -> str:
    """Krátký text 'co se právě děje' — hlavní výukový komentář."""
    tr_human = tr_i + 1
    ky_txt = f"ky = {ky_cycles} cyklů / FOV"
    common = f"TR {tr_human} / {n_tr}  ·  {ky_txt}"

    texts = {
        "pre_rf": (
            f"{common}\n\n"
            "Protony jsou v rovnováze podél **B0** (osa z). Precesují na Larmorově "
            "frekvenci, ale transverzální magnetizace je ≈ 0, takže receive cívka "
            "zatím nic užitečného neměří. Gradienty i RF jsou vypnuté."
        ),
        "rf": (
            f"{common}\n\n"
            "**RF vysílací cívka** vyšle puls laděný na Larmorovu frekvenci a sklopí "
            "magnetizaci do roviny xy (90°). Současně **Gz** rozliší řezy: různé z mají "
            "různou rezonanční frekvenci, RF pásmo trefí jen jednu vrstvu. "
            "RF cívka **nevytváří obraz** — jen excituje spiny."
        ),
        "post_rf": (
            f"{common}\n\n"
            "Excitace skončila. Máme transverzální magnetizaci, která precesuje. "
            "Bez dalších gradientů by všechny spiny v řezu měly skoro stejnou frekvenci "
            "a receive cívka by viděla jen jeden 'tón' — **bez informace o poloze**."
        ),
        "pe": (
            f"{common}\n\n"
            "**Gy (phase encoding)** je krátký impuls. Spiny na různém **y** se na chvíli "
            "točí různě rychle a nabraly různou **fázi**. Po vypnutí Gy už tento rozdíl "
            "frekvence mizí — zbývá uložená fáze. To **není** trvalá hudební frekvence, "
            "jen prostorový fázový 'pečetítko' pro tento řádek k-space."
        ),
        "rf180": (
            f"{common}\n\n"
            "**180° puls** (spin echo) otočí transverzální magnetizaci. Dephasing způsobený "
            "statickými nehomogenitami (T2*) se začne skládat zpět. Echo vznikne později "
            "během readoutu. V tomto zjednodušení je to hlavně konceptuální krok navíc "
            "oproti GRE."
        ),
        "readout": (
            f"{common}\n\n"
            "**Gx je zapnutý po celou dobu čtení.** Spiny na různém **x** precesují na různé "
            "frekvenci (frequency encoding). **Receive cívka měří součet všech těchto signálů** "
            "jako jedno komplexní echo v čase. Čas během echa = osa **kx**. Střed echa = "
            "kx = 0 = střed k-space (nízké prostorové frekvence podél x)."
        ),
        "write": (
            f"{common}\n\n"
            "Naměřené echo se zapíše jako **jeden vodorovný řádek k-space** (pevné ky, "
            "proměnné kx). k-space **není obrázek těla**. Každý bod je jedna prostorová "
            "frekvence celého řezu. Střed = hrubý kontrast a tvar, okraje = detaily a ostrost."
        ),
        "recon": (
            f"{common}\n\n"
            "**Inverzní 2D FFT** složí dosud nasnímané prostorové frekvence do obrazu. "
            "Když chybí okraje k-space, obraz je rozmazaný. Když chybí střed, zbývají "
            "hrany bez kontrastu. MRI 'nevidí pixely' — pixely vzniknou až touto rekonstrukcí."
        ),
    }
    return texts.get(event_id, common)


def freq_demo_explanation(radius_frac: float) -> str:
    pct = int(round(radius_frac * 100))
    if radius_frac < 0.12:
        extra = "Zatím jen úplný střed k-space: uvidíte rozmazanou skvrnu s hrubým jasem."
    elif radius_frac < 0.35:
        extra = "Přibývají nízké až střední prostorové frekvence: objekt dostává tvar, ale hrany jsou měkké."
    elif radius_frac < 0.7:
        extra = "Vyšší prostorové frekvence ostří hrany a drobné detaily. Kontrast už drží střed k-space."
    else:
        extra = "Skoro celý disk k-space: ostrost se blíží originálu (až na ořez rohů a zvolený rozsah)."
    return (
        f"**Režim nízké → vysoké prostorové frekvence**  ·  poloměr |k| ≈ {pct} % kmax\n\n"
        "Do rekonstrukce pouštíme kruhovou oblast kolem středu k-space a postupně ji zvětšujeme. "
        "To NENÍ totéž jako jeden TR v MRI (tam se snímá celý řádek včetně vysokého kx), "
        "ale přesně to ukazuje, **jaká informace kde v k-space bydlí**. "
        f"{extra}"
    )
