"""Plotly figury a HTML karty pro výukový MRI simulátor."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from mri_simulation import EVENT_TIME, FOV_M, GX_T_PER_M, sequence_waveforms

PLOT_CFG = {
    "displayModeBar": False,
    "responsive": True,
}

COIL_COLORS = {
    "B0": "#ca8a04",
    "RF_TX": "#ea580c",
    "Gz": "#7c3aed",
    "Gy": "#2563eb",
    "Gx": "#059669",
    "RX": "#dc2626",
}

H_SM = 280
H_MD = 320
H_LG = 360


def _base_layout(fig: go.Figure, height: int, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14), x=0.02, xanchor="left"),
        height=height,
        margin=dict(l=50, r=16, t=42, b=48),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#f8fafc",
        font=dict(family="Source Sans Pro, Segoe UI, sans-serif", size=12, color="#0f172a"),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11)),
    )
    return fig


def _heatmap(
    z: np.ndarray,
    title: str,
    colorscale: str,
    x_title: str,
    y_title: str,
    zmin=None,
    zmax=None,
    height: int = H_MD,
    colorbar_title: str = "",
    reverse_y: bool = True,
) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            colorbar=dict(thickness=12, len=0.78, title=dict(text=colorbar_title, side="right")),
            hovertemplate="řádek %{y}<br>sloupec %{x}<br>hodnota %{z:.3g}<extra></extra>",
        )
    )
    fig.update_xaxes(title=x_title, constrain="domain")
    fig.update_yaxes(
        title=y_title,
        autorange="reversed" if reverse_y else True,
        scaleanchor="x",
        scaleratio=1,
    )
    return _base_layout(fig, height, title)


def phantom_figure(rho: np.ndarray) -> go.Figure:
    return _heatmap(
        rho,
        "Panel A — Phantom (spin density ρ)",
        "Gray",
        "x  →  frequency encode (Gx)",
        "y  →  phase encode (Gy)",
        zmin=0,
        zmax=1,
        height=H_MD,
        colorbar_title="ρ",
    )


def timeline_figure(
    gy_amp: float,
    event_id: str,
    sequence: str,
    echo_frac: float = 0.5,
) -> go.Figure:
    t = np.linspace(0.0, 1.0, 500)
    w = sequence_waveforms(t, gy_amp, sequence)
    t_now = EVENT_TIME.get(event_id, 0.5)
    if event_id == "readout":
        t0, t1 = (0.58, 0.84) if sequence == "Spin echo" else (0.52, 0.80)
        t_now = t0 + echo_frac * (t1 - t0)

    fig = go.Figure()
    traces = [
        ("RF Tx", w["rf"] + w["rf180"], COIL_COLORS["RF_TX"], "solid"),
        ("Gz", w["gz"] * 0.85 - 2.2, COIL_COLORS["Gz"], "solid"),
        ("Gy", w["gy"] * 0.85 - 4.4, COIL_COLORS["Gy"], "solid"),
        ("Gx", w["gx"] * 0.85 - 6.6, COIL_COLORS["Gx"], "solid"),
        ("ADC / receive", w["adc"] * 0.7 - 8.6, COIL_COLORS["RX"], "solid"),
    ]
    for name, y, color, dash in traces:
        fig.add_trace(
            go.Scatter(
                x=t,
                y=y,
                mode="lines",
                name=name,
                line=dict(color=color, width=2, dash=dash),
                hovertemplate=f"{name}<br>t=%{{x:.2f}} TR<extra></extra>",
            )
        )

    fig.add_vline(
        x=t_now,
        line_width=2,
        line_dash="dash",
        line_color="#0f172a",
        annotation_text="teď",
        annotation_position="top",
    )
    fig.update_xaxes(title="čas v jednom TR (zjednodušená osa, ne reálné ms)", range=[-0.02, 1.02])
    fig.update_yaxes(visible=False, range=[-9.6, 1.6])
    fig.update_layout(showlegend=True)
    return _base_layout(fig, H_MD, "Panel B — Časová osa jednoho TR")


def kspace_figure(
    kspace: np.ndarray,
    mode: str,
    current_row: int | None,
    title: str = "Panel F — k-space",
) -> go.Figure:
    eps = 1e-12
    if mode == "Magnituda":
        z = np.abs(kspace)
        cs, cbar = "Viridis", "|k|"
        zmin, zmax = 0, None
    elif mode == "Log magnituda":
        z = np.log10(np.abs(kspace) + eps)
        cs, cbar = "Viridis", "log₁₀|k|"
        zmin, zmax = None, None
    elif mode == "Reálná část":
        z = np.real(kspace)
        lim = np.percentile(np.abs(z), 99) + eps
        cs, cbar = "RdBu", "Re"
        zmin, zmax = -lim, lim
    else:
        z = np.imag(kspace)
        lim = np.percentile(np.abs(z), 99) + eps
        cs, cbar = "RdBu", "Im"
        zmin, zmax = -lim, lim

    n = kspace.shape[0]
    fig = _heatmap(
        z,
        title,
        cs,
        "kx  (nízké uprostřed, vysoké na okrajích)",
        "ky  (nízké uprostřed, vysoké na okrajích)",
        zmin=zmin,
        zmax=zmax,
        height=H_LG,
        colorbar_title=cbar,
    )
    # střed k-space
    c = n / 2 - 0.5
    fig.add_hline(y=c, line_width=1, line_dash="dot", line_color="rgba(255,255,255,0.45)")
    fig.add_vline(x=c, line_width=1, line_dash="dot", line_color="rgba(255,255,255,0.45)")
    if current_row is not None:
        fig.add_shape(
            type="rect",
            x0=-0.5,
            x1=n - 0.5,
            y0=current_row - 0.5,
            y1=current_row + 0.5,
            line=dict(color="#22d3ee", width=2),
            fillcolor="rgba(34,211,238,0.12)",
        )
    fig.add_annotation(
        x=c,
        y=2,
        text="nízké prostorové frekvence",
        showarrow=False,
        font=dict(size=11, color="#e2e8f0"),
        bgcolor="rgba(15,23,42,0.35)",
    )
    fig.add_annotation(
        x=n - 4,
        y=n - 3,
        text="vysoké",
        showarrow=False,
        font=dict(size=11, color="#e2e8f0"),
        bgcolor="rgba(15,23,42,0.35)",
    )
    return fig


def recon_figure(img: np.ndarray, title: str, zmax=None) -> go.Figure:
    peak = float(np.max(img)) if zmax is None else zmax
    if peak <= 0:
        peak = 1.0
    return _heatmap(
        img,
        title,
        "Gray",
        "x",
        "y",
        zmin=0,
        zmax=peak,
        height=H_LG,
        colorbar_title="|ρ̂|",
    )


def difference_figure(recon: np.ndarray, original: np.ndarray) -> go.Figure:
    d = recon - original
    lim = max(float(np.max(np.abs(d))), 1e-6)
    return _heatmap(
        d,
        "Rozdíl rekonstruovaný − originál",
        "RdBu",
        "x",
        "y",
        zmin=-lim,
        zmax=lim,
        height=H_LG,
        colorbar_title="Δ",
    )


def signal_figure(
    t: np.ndarray,
    sig: np.ndarray,
    view: str,
    marker_idx: int,
    active: bool,
) -> go.Figure:
    fig = go.Figure()
    t_ms = t * 1e3
    if view == "Re / Im":
        fig.add_trace(
            go.Scatter(
                x=t_ms, y=np.real(sig), name="reálná",
                line=dict(color="#2563eb", width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t_ms, y=np.imag(sig), name="imaginární",
                line=dict(color="#dc2626", width=2),
            )
        )
        ylab = "amplituda (lib. j.)"
    elif view == "Magnituda":
        fig.add_trace(
            go.Scatter(
                x=t_ms, y=np.abs(sig), name="|s(t)|",
                line=dict(color="#0f766e", width=2),
            )
        )
        ylab = "|s(t)|"
    else:
        fig.add_trace(
            go.Scatter(
                x=t_ms, y=np.angle(sig), name="fáze",
                line=dict(color="#7c3aed", width=2),
            )
        )
        ylab = "fáze [rad]"

    if 0 <= marker_idx < len(t_ms):
        yv = (
            np.abs(sig[marker_idx])
            if view == "Magnituda"
            else np.angle(sig[marker_idx])
            if view == "Fáze"
            else np.real(sig[marker_idx])
        )
        fig.add_trace(
            go.Scatter(
                x=[t_ms[marker_idx]],
                y=[yv],
                mode="markers",
                name="aktuální vzorek",
                marker=dict(size=12, color="#0f172a", symbol="diamond"),
            )
        )
        fig.add_vline(x=float(t_ms[marker_idx]), line_dash="dot", line_color="#64748b")

    fig.update_xaxes(title="čas readoutu [ms]  ·  t = 0 je střed echa = kx = 0")
    fig.update_yaxes(title=ylab)
    subtitle = "měří se teď" if active else "echo tohoto TR (mimo ADC jen náhled)"
    fig.update_layout(showlegend=True)
    return _base_layout(fig, H_MD, f"Panel E — Naměřený signál  ({subtitle})")


def frequency_map_figure(df_hz: np.ndarray) -> go.Figure:
    fig = _heatmap(
        df_hz / 1e3,
        "Lokální odchylka frekvence Δf(x) při Gx",
        "Turbo",
        "x (frequency encode)",
        "y",
        height=H_MD,
        colorbar_title="kHz",
    )
    fig.add_annotation(
        text="stejné y → stejná Δf  ·  mění se jen s x",
        xref="paper",
        yref="paper",
        x=0.5,
        y=1.02,
        showarrow=False,
        font=dict(size=11, color="#334155"),
    )
    return fig


def phase_map_figure(phi: np.ndarray, title: str) -> go.Figure:
    # wrap do [-π, π] kvůli cyklické mapě
    wrapped = (phi + np.pi) % (2 * np.pi) - np.pi
    fig = _heatmap(
        wrapped,
        title,
        [
            [0.0, "#5e4fa2"],
            [0.25, "#66c2a5"],
            [0.5, "#ffffbf"],
            [0.75, "#f46d43"],
            [1.0, "#5e4fa2"],
        ],
        "x",
        "y (phase encode)",
        zmin=-np.pi,
        zmax=np.pi,
        height=H_MD,
        colorbar_title="rad",
    )
    fig.add_annotation(
        text="stejné x → stejná fáze od Gy  ·  mění se jen s y",
        xref="paper",
        yref="paper",
        x=0.5,
        y=1.02,
        showarrow=False,
        font=dict(size=11, color="#334155"),
    )
    return fig


def idle_map_figure(message: str) -> go.Figure:
    z = np.zeros((8, 8))
    fig = _heatmap(z, "Panel D — Lokální frekvence / fáze", "Gray", "x", "y", 0, 1, H_MD)
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#334155"),
        align="center",
    )
    return fig


def slice_select_figure(f0_hz: float, gamma_bar: float) -> go.Figure:
    """Schematický Gz: f(z) = f0 + (γ/2π) Gz z, RF pásmo vybere řez."""
    z = np.linspace(-0.1, 0.1, 200)  # metry, ±10 cm
    gz = 0.010  # 10 mT/m pedagogicky
    f = f0_hz + gamma_bar * gz * z
    z_slice = 0.008  # tloušťka řezu 8 mm (schema)
    f_lo = f0_hz - gamma_bar * gz * z_slice
    f_hi = f0_hz + gamma_bar * gz * z_slice

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=f / 1e6,
            y=z * 100,
            mode="lines",
            name="f(z) = f₀ + (γ/2π) Gz z",
            line=dict(color=COIL_COLORS["Gz"], width=3),
        )
    )
    fig.add_hrect(
        y0=-z_slice * 100,
        y1=z_slice * 100,
        fillcolor="rgba(234,88,12,0.18)",
        line_width=0,
        annotation_text="excitovaný řez",
        annotation_position="top left",
    )
    fig.add_vline(x=f_lo / 1e6, line_dash="dot", line_color=COIL_COLORS["RF_TX"])
    fig.add_vline(x=f_hi / 1e6, line_dash="dot", line_color=COIL_COLORS["RF_TX"])
    fig.update_xaxes(title="Larmorova frekvence [MHz]")
    fig.update_yaxes(title="z [cm]")
    return _base_layout(
        fig,
        H_MD,
        "Gz + RF: slice selection (schema, 3. dimenze v 2D modelu)",
    )


def magnetization_figure(points: list[dict], event_id: str) -> go.Figure:
    fig = go.Figure()
    scale = 0.07
    for p in points:
        faded = p["rho"] < 0.08
        color = "#94a3b8" if faded else "#0f766e"
        width = 1 if faded else 3
        fig.add_trace(
            go.Scatter(
                x=[p["x"], p["x"] + scale * p["mx"]],
                y=[p["y"], p["y"] + scale * p["my"]],
                mode="lines+markers",
                line=dict(color=color, width=width),
                marker=dict(size=[5, 8], color=color),
                showlegend=False,
                hovertemplate=(
                    f"ρ={p['rho']:.2f}<br>Mx={p['mx']:.2f} My={p['my']:.2f}<extra></extra>"
                ),
            )
        )
    fig.update_xaxes(title="x", range=[-0.55, 0.55], zeroline=True)
    fig.update_yaxes(title="y", range=[-0.55, 0.55], zeroline=True, scaleanchor="x")
    cap = {
        "pre_rf": "Před RF: Mxy ≈ 0 (šipky zmizí). Magnetizace je podél z.",
        "rf": "Po 90°: všechny šipky v xy, zatím stejná fáze.",
        "post_rf": "Stejná fáze — bez gradientu není kód polohy.",
        "pe": "Gy: fáze se točí s y (svisle). V x je stejná.",
        "rf180": "180°: hrubá ilustrace otočení / refokusace.",
        "readout": "Gx: fáze se teď točí i s x. Různé x = různá rychlost.",
    }.get(event_id, "Transverzální magnetizace (Mxy). Slabá šipka = málo ρ.")
    fig.add_annotation(
        text=cap,
        xref="paper",
        yref="paper",
        x=0.5,
        y=1.08,
        showarrow=False,
        font=dict(size=11),
    )
    return _base_layout(fig, H_MD, "Vektory Mxy (mřížka, zjednodušené)")


def recon_triplet_figure(
    low: np.ndarray,
    high: np.ndarray,
    full: np.ndarray,
) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Jen nízké |k| (rozmazané)",
            "Jen vysoké |k| (hrany)",
            "Plný k-space",
        ),
        horizontal_spacing=0.06,
    )
    for i, img in enumerate([low, high, full], start=1):
        peak = float(np.max(img)) or 1.0
        fig.add_trace(
            go.Heatmap(
                z=img,
                colorscale="Gray",
                zmin=0,
                zmax=peak,
                showscale=False,
                hoverinfo="skip",
            ),
            row=1,
            col=i,
        )
        fig.update_xaxes(showticklabels=False, title="", row=1, col=i)
        fig.update_yaxes(
            showticklabels=False,
            title="",
            autorange="reversed",
            scaleanchor=f"x{i}" if i > 1 else "x",
            row=1,
            col=i,
        )
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=20))
    return _base_layout(fig, 280, "Prostorové frekvence vedle sebe (z celého k-space objektu)")


_COIL_TITLE_MD = {
    "B0": ":orange[**B0 (hlavní magnet)**]",
    "RF_TX": ":orange[**RF transmit**]",
    "Gz": ":violet[**Gz**]",
    "Gy": ":blue[**Gy**]",
    "Gx": ":green[**Gx**]",
    "RX": ":red[**RF receive**]",
}
_COIL_BADGE_COLOR = {
    "B0": "orange",
    "RF_TX": "orange",
    "Gz": "violet",
    "Gy": "blue",
    "Gx": "green",
    "RX": "red",
}


def render_coil_cards(states: dict) -> None:
    """Karty cívek nativními Streamlit komponentami (HTML v markdownu by se ukázalo jako kód)."""
    order = ["B0", "RF_TX", "Gz", "Gy", "Gx", "RX"]
    for row_keys in (order[:3], order[3:]):
        cols = st.columns(3, gap="small")
        for col, key in zip(cols, row_keys):
            s = states[key]
            with col:
                with st.container(border=True):
                    st.markdown(_COIL_TITLE_MD[key])
                    if s["active"]:
                        st.badge("ZAPNUTO", color=_COIL_BADGE_COLOR[key])
                    else:
                        st.badge("vypnuto", color="gray")
                    st.caption(f"Role: {s['role']}")
                    st.markdown(s["doing"])
                    st.caption(f"Kóduje: {s['encodes']}")


def gx_scale_caption(gamma_bar: float) -> str:
    df_edge = gamma_bar * GX_T_PER_M * (FOV_M / 2) / 1e3
    return (
        f"Pedagogické Gx ≈ {GX_T_PER_M*1e3:.0f} mT/m, FOV = {FOV_M*100:.0f} cm → "
        f"na okraji FOV je Δf ≈ ±{df_edge:.1f} kHz od f₀. "
        "To nejsou 'hudební alikvoty', ale prostorový spád Larmorovy frekvence."
    )
