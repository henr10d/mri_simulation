"""Lokální výukový simulátor MRI snímání (Streamlit).

Spouštění:
    pip install -r requirements.txt
    streamlit run app.py
"""

from __future__ import annotations

import time

import numpy as np
import streamlit as st

from mri_simulation import (
    GAMMA_BAR_HZ_T,
    MRISimulation,
    SIMPLIFICATIONS,
    SimConfig,
    coil_states,
    explanation_for_event,
    freq_demo_explanation,
)
from ui_components import (
    PLOT_CFG,
    difference_figure,
    frequency_map_figure,
    gx_scale_caption,
    idle_map_figure,
    kspace_figure,
    magnetization_figure,
    phantom_figure,
    phase_map_figure,
    recon_figure,
    recon_triplet_figure,
    render_coil_cards,
    signal_figure,
    slice_select_figure,
    timeline_figure,
)
from utils import PHANTOM_BUILDERS, PHANTOM_HINTS, reconstruct_magnitude


def _inject_css() -> None:
    # st.html, ne odsazený markdown — jinak Streamlit ukáže HTML jako kódový blok
    st.html(
        "<style>.block-container{padding-top:1.2rem;max-width:1400px;}"
        ".stButton>button{font-weight:600;}</style>"
    )


def _init_state() -> None:
    defaults = {
        "step": 0,
        "playing": False,
        "advance_play": False,
        "cfg_key": None,
        "mode": "Akvizice po řádcích (TR)",
        "echo_frac": 0.5,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _plot(fig) -> None:
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)


def main() -> None:
    st.set_page_config(
        page_title="MRI simulátor",
        page_icon="🧲",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()
    _init_state()

    st.title("Interaktivní výukový simulátor MRI")
    st.caption(
        "Pedagogický 2D model Cartesian akvizice. Cíl není klinická přesnost, "
        "ale pochopit RF, gradienty, receive cívku, k-space a Fourierovu rekonstrukci."
    )

    with st.sidebar:
        st.header("Nastavení")
        mode = st.radio(
            "Režim demonstrace",
            (
                "Akvizice po řádcích (TR)",
                "Nízké → vysoké prostorové frekvence",
            ),
            help=(
                "Akvizice ukazuje, jak MRI opravdu plní k-space po řádcích (jedno ky na TR). "
                "Druhý režim zvětšuje kruh od středu k-space — to nejlépe ukáže rozmazání vs. ostrost."
            ),
        )
        if mode != st.session_state.mode:
            st.session_state.mode = mode
            st.session_state.step = 0
            st.session_state.playing = False

        phantom_name = st.selectbox("Phantom / objekt", list(PHANTOM_BUILDERS.keys()), index=2)
        matrix_size = st.select_slider("Velikost matice", options=[32, 48, 64, 96], value=64)
        noise = st.slider("Šum v k-space", 0.0, 0.35, 0.0, 0.01)

        st.subheader("Akvizice")
        n_pe_lines = st.slider("Počet phase-encoding řádků", 4, int(matrix_size), int(matrix_size), 1)
        readout_samples = st.slider("Readout vzorky (kx)", 8, int(matrix_size), int(matrix_size), 1)
        k_range = st.slider("Maximální k-space rozsah", 0.2, 1.0, 1.0, 0.05)
        fill_order = st.selectbox(
            "Pořadí řádků k-space",
            ("linear", "center_out"),
            format_func=lambda x: (
                "Lineárně středním pruhem (ky od −kmax do +kmax)"
                if x == "linear"
                else "Od středu ven (ky = 0, ±1, ±2…)"
            ),
        )
        sequence = st.selectbox("Sekvence", ("Gradient echo", "Spin echo"))

        st.subheader("Pole a režim")
        B0 = st.slider("B0 [T]", 0.5, 7.0, 1.5, 0.1)
        with st.expander("γ (pokročilé)"):
            gamma_mhz = st.number_input(
                "γ / 2π  [MHz/T]",
                min_value=30.0,
                max_value=50.0,
                value=GAMMA_BAR_HZ_T / 1e6,
                step=0.001,
                format="%.3f",
            )
        physical_mode = st.toggle("Fyzikálnější režim", value=False)
        apply_t2star = False
        if physical_mode:
            apply_t2star = st.checkbox("Ilustrativní T2* obálka echa (jen GRE)", value=True)
        show_phase = st.checkbox("Zobrazit fázové mapy / fázi signálu", value=True)
        show_vectors = st.checkbox("Vektory magnetizace Mxy", value=physical_mode)
        k_view = st.selectbox(
            "Zobrazení k-space",
            ("Log magnituda", "Magnituda", "Reálná část", "Imaginární část"),
        )
        sig_view_opts = ["Re / Im", "Magnituda"] + (["Fáze"] if show_phase else [])
        sig_view = st.selectbox("Zobrazení signálu", sig_view_opts)
        speed = st.slider("Rychlost přehrávání [s / krok]", 0.12, 1.5, 0.40, 0.02)

        st.markdown("---")
        st.markdown(
            f"**Larmor:** f₀ = γ B₀ / (2π)  \n"
            f"{gamma_mhz:.3f} MHz/T × {B0:.2f} T = **{gamma_mhz * B0:.2f} MHz**"
        )

    cfg = SimConfig(
        matrix_size=int(matrix_size),
        phantom_name=phantom_name,
        noise=float(noise),
        B0_t=float(B0),
        gamma_bar_hz_t=float(gamma_mhz) * 1e6,
        n_pe_lines=int(n_pe_lines),
        readout_samples=int(readout_samples),
        k_range=float(k_range),
        sequence=sequence,
        fill_order=fill_order,
        physical_mode=bool(physical_mode),
        apply_t2star=bool(apply_t2star and sequence == "Gradient echo"),
    )
    sim = MRISimulation(cfg)

    freq_mode = mode.startswith("Nízké")
    demo_steps = 28
    max_step = (demo_steps - 1) if freq_mode else sim.max_step

    structural_key = (
        phantom_name,
        matrix_size,
        n_pe_lines,
        readout_samples,
        k_range,
        sequence,
        fill_order,
        freq_mode,
    )
    if st.session_state.cfg_key != structural_key:
        if st.session_state.cfg_key is not None:
            st.session_state.step = 0
            st.session_state.playing = False
        st.session_state.cfg_key = structural_key

    if st.session_state.pop("advance_play", False):
        st.session_state.step = min(max_step, st.session_state.step + 1)
        if st.session_state.step >= max_step:
            st.session_state.playing = False

    if st.session_state.step > max_step:
        st.session_state.step = max_step

    # ----- ovládání času -----
    b1, b2, b3, b4, b5, b6, b7 = st.columns([1.05, 1.05, 1.05, 1.15, 1.05, 1.05, 1.0])
    if b1.button("Reset", width="stretch"):
        st.session_state.step = 0
        st.session_state.playing = False
        st.rerun()
    if b2.button("◀ TR", width="stretch", disabled=freq_mode):
        st.session_state.playing = False
        st.session_state.step = max(0, st.session_state.step - sim.n_events)
        st.rerun()
    if b3.button("◀ Krok", width="stretch"):
        st.session_state.playing = False
        st.session_state.step = max(0, st.session_state.step - 1)
        st.rerun()
    play_label = "Pause ⏸" if st.session_state.playing else "Play ▶"
    if b4.button(play_label, width="stretch", type="primary"):
        st.session_state.playing = not st.session_state.playing
        if st.session_state.playing and st.session_state.step >= max_step:
            st.session_state.step = 0
        st.rerun()
    if b5.button("Krok ▶", width="stretch"):
        st.session_state.playing = False
        st.session_state.step = min(max_step, st.session_state.step + 1)
        st.rerun()
    if b6.button("TR ▶", width="stretch", disabled=freq_mode):
        st.session_state.playing = False
        st.session_state.step = min(max_step, st.session_state.step + sim.n_events)
        st.rerun()
    if b7.button("Na konec", width="stretch"):
        st.session_state.playing = False
        st.session_state.step = max_step
        st.rerun()

    t1, t2 = st.columns([3, 2])
    with t1:
        st.slider("Čas / krok sekvence", 0, int(max_step), key="step")
    with t2:
        st.slider(
            "Pozice v echu (kx během readoutu)",
            0.0,
            1.0,
            key="echo_frac",
            help="0 = začátek readoutu (záporné kx), 0.5 = střed echa (kx = 0), 1 = konec (kladné kx).",
        )

    # ----- odvození stavu -----
    n = sim.n
    if freq_mode:
        radius = 0.05 + (st.session_state.step / max(max_step, 1)) * max(k_range - 0.05, 0.05)
        tr_i = min(sim.n_tr - 1, sim.n_tr // 2)
        event_id, event_label = "recon", "Přidávání prostorových frekvencí"
        n_lines = sim.n_tr
        k_now = sim.kspace_lowpass(radius)
        current_row = None
        explain = freq_demo_explanation(radius)
        states = coil_states("recon", sequence)
        for s in states.values():
            if s is states["B0"]:
                continue
            s["active"] = False
        states["B0"]["doing"] = (
            "B0 běží pořád. Tento režim nekrokuje pulsy, ale ukazuje, "
            "která část k-space (které prostorové frekvence) jde do obrazu."
        )
    else:
        radius = None
        tr_i, ev_i, event_id, event_label = sim.decode_step(st.session_state.step)
        n_lines = sim.lines_filled_after_step(st.session_state.step)
        k_now = sim.kspace_partial(n_lines)
        current_row = sim.ky_index(tr_i)
        explain = explanation_for_event(
            event_id, tr_i, sim.n_tr, sim.ky_cycles(tr_i), sequence
        )
        states = coil_states(event_id, sequence)

    echo_frac = float(st.session_state.echo_frac)
    sample_idx = int(np.clip(round(echo_frac * (n - 1)), 0, n - 1))
    img_now = reconstruct_magnitude(k_now)
    img_full = reconstruct_magnitude(sim.kspace_full_masked())
    img_low = reconstruct_magnitude(sim.kspace_lowpass(0.18))
    img_high = reconstruct_magnitude(sim.kspace_highpass(0.18))
    t_echo, sig = sim.echo_signal(tr_i)
    gy_amp = sim.gy_amplitude_norm(tr_i)
    readout_active = event_id == "readout"

    st.info(explain)

    meta1, meta2, meta3, meta4 = st.columns(4)
    meta1.metric("Krok sekvence", event_label)
    if freq_mode:
        meta2.metric("Co se přidává", "prostorové |k| od středu")
        meta3.metric("Poloměr okna", f"{radius:.0%}")
        look = "rozmazané" if radius < 0.3 else ("střední ostrost" if radius < 0.7 else "ostré")
        meta4.metric("Obraz", look)
    else:
        meta2.metric("TR / PE krok", f"{tr_i + 1} / {sim.n_tr}")
        meta3.metric("ky [cykly / FOV]", f"{sim.ky_cycles(tr_i)}")
        meta4.metric("Zapsané řádky", f"{n_lines} / {sim.n_tr}")

    st.markdown(sim.larmor_formula_text())
    if physical_mode:
        gy = sim.gy_blip_mt_per_m(tr_i)
        st.caption(
            f"Fyzikálnější náhled: Gy blip ≈ **{gy*1e3:.2f} mT/m** "
            f"(δt = 0.5 ms) aby vzniklo ky = {sim.ky_cycles(tr_i)}. "
            "Čísla jsou pedagogická, ne konzole konkrétního skeneru."
        )

    # ----- A + B -----
    col_a, col_b = st.columns(2)
    with col_a:
        _plot(phantom_figure(sim.rho))
        st.info(PHANTOM_HINTS[phantom_name])
        if noise > 0:
            st.caption("Šum se přidává do k-space jako komplexní Gauss (ne do ρ přímo).")
    with col_b:
        _plot(timeline_figure(gy_amp, event_id, sequence, echo_frac=echo_frac))
        st.caption(
            "Průběhy jsou schematické (obdélníky / gaussovka), ne reálné gradientové laloky. "
            "Amplituda Gy se mění s ky tohoto TR. ADC je okno, kdy receive cívka opravdu měří."
        )

    # ----- C cívky -----
    st.subheader("Panel C — Co právě dělají cívky")
    render_coil_cards(states)
    st.caption(
        "B0 je jediné pole, které je zapnuté pořád. RF transmit **excituje**. "
        "Gradienty **kódují polohu** (fáze vs. frekvence). Receive **měří součet**, ne pixely."
    )

    # ----- D + E -----
    col_d, col_e = st.columns(2)
    with col_d:
        if event_id == "rf":
            _plot(slice_select_figure(sim.f0_hz, sim.cfg.gamma_bar_hz_t))
            st.caption(
                "Bez Gz by RF trefilo všechny z najednou. S Gz rezonuje jen úzký pás z. "
                "Hlavní simulace je 2D — tohle je schema třetí osy."
            )
        elif event_id == "pe" and show_phase:
            _plot(phase_map_figure(sim.local_phase_map_rad(tr_i), "Nahromaděná fáze φ(y) po Gy"))
            st.caption(
                "Fáze se mění **jen s y**. Po vypnutí Gy tahle mapa zůstane uložená. "
                "To je rozdíl proti Gx, který během čtení drží různou **frekvenci**."
            )
        elif event_id == "readout":
            tabs = st.tabs(["Frekvence Δf(x)", "Fáze teď", "Vektory"] if show_vectors else ["Frekvence Δf(x)", "Fáze teď"])
            with tabs[0]:
                _plot(frequency_map_figure(sim.local_frequency_map_hz()))
                st.caption(gx_scale_caption(sim.cfg.gamma_bar_hz_t))
            with tabs[1]:
                if show_phase:
                    _plot(
                        phase_map_figure(
                            sim.instantaneous_phase_during_readout(tr_i, sample_idx),
                            "Okamžitá fáze 2π (kx(t)·x + ky·y) během readoutu",
                        )
                    )
                    st.caption("Fáze teď závisí na x i y. Frekvenční mapa výše je dφ/dt a závisí jen na x.")
                else:
                    st.info("Zapněte „Zobrazit fázové mapy“ v sidebaru.")
            if show_vectors:
                with tabs[2]:
                    _plot(magnetization_figure(sim.magnetization_grid(event_id, tr_i, sample_idx), event_id))
        elif show_vectors:
            _plot(magnetization_figure(sim.magnetization_grid(event_id, tr_i, sample_idx), event_id))
            if event_id == "pre_rf":
                st.caption("Mxy je skoro nula — receive by teď neměřila echo.")
        else:
            _plot(
                idle_map_figure(
                    "Gradient kódování teď neběží.\n"
                    "Gy ukáže fázi podle y, Gx frekvenci podle x,\n"
                    "RF+Gz ukáže výběr řezu."
                )
            )

    with col_e:
        _plot(signal_figure(t_echo, sig, sig_view, sample_idx, active=readout_active))
        st.caption(
            "Receive cívka **nevnímá každý bod zvlášť**. Dostane jeden komplexní časový průběh — "
            "součet precesí všech excitovaných spinů. Tenhle echo-průběh **je** právě snímaný řádek k-space."
        )
        if physical_mode:
            st.caption(
                "Signál s(t) = Σ ρ(x,y) exp(−i 2π [kx(t) x + ky y]). "
                "To je definice diskrétní Fourierovy transformace objektu. "
                "Počítáme ji FFT (rychle a přesně totéž)."
            )

    # ----- F + G -----
    col_f, col_g = st.columns(2)
    with col_f:
        _plot(kspace_figure(k_now, k_view, current_row))
        if not freq_mode:
            st.caption(
                f"Azurový pruh = aktuální ky řádek. "
                f"Gy amplituda tohoto TR nastavila ky = {sim.ky_cycles(tr_i)}. "
                "Celé echo se do tohoto řádku uloží od kx < 0 (začátek readoutu) přes 0 (střed echa) po kx > 0."
            )
        else:
            st.caption(
                "Bílé / prázdné = ještě nepovolené prostorové frekvence. "
                "Střed drží kontrast a hrubý tvar, okraj detaily."
            )

    with col_g:
        st.markdown("**Panel G — Rekonstrukce (inverzní 2D FFT)**")
        g1, g2 = st.columns(2)
        peak = float(max(np.max(sim.rho), np.max(img_now), 1e-9))
        with g1:
            _plot(recon_figure(img_now, "Průběžný obraz", zmax=peak))
        with g2:
            _plot(recon_figure(sim.rho, "Originál ρ", zmax=peak))
        with st.expander("Rozdíl obrazů"):
            _plot(difference_figure(img_now, sim.rho))
        st.caption(
            "Jen střed k-space → rozmazaný obraz (hrubý kontrast). "
            "Přidání vyšších prostorových frekvencí → ostřejší hrany a detaily. "
            "To **nejsou** vyšší RF nosné pulsy, ale vyšší |k| = rychlejší prostorové vlny v řezu."
        )

    st.markdown("---")
    _plot(recon_triplet_figure(img_low, img_high, img_full))
    st.caption(
        "Stejný objekt, tři filtry k-space. Vysoké |k| bez středu vypadají jako hrany / 'obrysy', "
        "protože jste zahodili pomalý kontrast. Plný k-space složí obojí."
    )

    # ----- edukace -----
    st.markdown("---")
    e1, e2 = st.columns(2)
    with e1:
        st.subheader("Co si odnést")
        st.markdown(
            """
- **Obraz nevzniká tak, že jedna cívka vidí body přímo.**
- **RF transmit** jen excituje spiny (sklopí magnetizaci).
- **Gradienty** kódují polohu: **Gy → fáze podle y**, **Gx → frekvence podle x**, **Gz → který řez**.
- **Receive** měří **jeden souhrnný komplexní signál** v čase (echo).
- Echo jednoho TR = **jeden řádek k-space**.
- Obraz = **inverzní 2D Fourierova transformace** k-space.
- **Nízké prostorové frekvence** (střed k-space) = tvar a kontrast.
- **Vysoké prostorové frekvence** (okraje k-space) = ostrost a detaily.
            """
        )
    with e2:
        st.subheader("Nejčastější omyl")
        st.warning(
            "**Gradientní cívky nevytvářejí hudební harmonické.** "
            "Vytvářejí prostorový spád B pole, takže precese je jinde rychlejší nebo nabere jinou fázi.\n\n"
            "**„Vysoké frekvence“ v k-space ≠ vyšší RF puls.** "
            "RF nosná je pořád kolem Larmorovy f₀. Vyšší |k| znamená rychlejší *prostorovou* vlnu v řezu.\n\n"
            "**RF vysílací cívka obraz netvoří.** Jen excituje. Obraz složí Fourierova rekonstrukce naměřených echa.\n\n"
            "**Receive cívka neměří pixely.** Měří součet. Pixely vzniknou až z k-space."
        )

    with st.expander("Fyzikální zjednodušení tohoto simulátoru", expanded=False):
        st.markdown("\n".join(f"- {item}" for item in SIMPLIFICATIONS))
        st.markdown(
            """
**Proč FFT místo Blochova solveru?**  
V Cartesian GRE/SE (ideální gradienty, žádná relaxace, homogenní cívka) je naměřený k-space
přímo 2D Fourierova transformace ρ(x, y). FFT je tedy nejen rychlejší, ale v tomto modelu
i **přesně to, co by fyzikální součet spinů dal**.

**Spin echo vs. gradient echo** se tady liší hlavně časovou osou (180° puls) a volitelnou
T2* obálkou. k-space téhož phantomu je v základním režimu stejný — záměrně, ať je vidět
kódování polohy, ne relaxační kontrast.
            """
        )

    with st.expander("Matematika, kterou simulátor používá"):
        st.latex(r"f_0 = \frac{\gamma B_0}{2\pi}")
        st.latex(r"s(t)=\iint \rho(x,y)\,e^{-i 2\pi \big(k_x(t)\,x + k_y\,y\big)}\,dx\,dy")
        st.latex(r"k_y \propto \gamma G_y \Delta t \qquad k_x(t)\propto \gamma G_x t")
        st.latex(r"\hat\rho = \mathcal{F}^{-1}\{s(k_x,k_y)\}")
        st.markdown(
            "Phase encoding nastaví **jedno ky na TR**. Frequency encoding během readoutu "
            "proběhne **celou osu kx**. Proto je k-space rastr řádek po řádku."
        )

    if st.session_state.playing:
        time.sleep(float(speed))
        st.session_state.advance_play = True
        st.rerun()


if __name__ == "__main__":
    main()
