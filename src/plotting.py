import numpy as np
import matplotlib.pyplot as plt

try:
    from .config import FIGURE_DPI, OUTPUT_DIR
except ImportError: # Allow running as a script: python src/main.py
    from config import FIGURE_DPI, OUTPUT_DIR


def plot_eigenvalues_complex_plane(eigenvalues_qr_sorted, eigenvalues_faddeev_sorted):
    EIGENVALUE_COLORS = ["#E63946", "#457B9D", "#2A9D8F"]
    EIGENVALUE_LABELS = [r"$\lambda_1$", r"$\lambda_2$", r"$\lambda_3$"]

    fig_complex, ax_complex = plt.subplots(figsize=(7.5, 7.5))

    theta_unit_circle = np.linspace(0, 2 * np.pi, 500)
    ax_complex.fill(
        np.cos(theta_unit_circle),
        np.sin(theta_unit_circle),
        alpha=0.04,
        color="#2A9D8F",
        label="Stability region $|\\lambda| < 1$",
    )
    ax_complex.plot(
        np.cos(theta_unit_circle),
        np.sin(theta_unit_circle),
        color="#6C757D",
        linewidth=1.5,
        linestyle="--",
        alpha=0.6,
    )

    annotation_offsets = [(18, 25), (18, -30), (18, 15)]

    for i, ev in enumerate(eigenvalues_qr_sorted):
        ax_complex.plot(
            np.real(ev),
            np.imag(ev),
            marker="o",
            markersize=13,
            color=EIGENVALUE_COLORS[i],
            markeredgecolor="white",
            markeredgewidth=2.0,
            zorder=5,
            label=f"{EIGENVALUE_LABELS[i]} = {ev:.6f}  (QR)",
        )
        ax_complex.plot(
            np.real(eigenvalues_faddeev_sorted[i]),
            np.imag(eigenvalues_faddeev_sorted[i]),
            marker="x",
            markersize=10,
            color=EIGENVALUE_COLORS[i],
            markeredgewidth=2.5,
            zorder=6,
            alpha=0.7,
        )
        ax_complex.annotate(
            f"{EIGENVALUE_LABELS[i]} = {ev:.5f}",
            xy=(np.real(ev), np.imag(ev)),
            xytext=annotation_offsets[i],
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            color=EIGENVALUE_COLORS[i],
            arrowprops=dict(arrowstyle="->", color=EIGENVALUE_COLORS[i], lw=1.3),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=EIGENVALUE_COLORS[i], alpha=0.85),
        )

    ax_complex.axhline(y=0, color="#ADB5BD", linewidth=0.6)
    ax_complex.axvline(x=0, color="#ADB5BD", linewidth=0.6)
    ax_complex.set_xlabel(r"$\mathrm{Re}(\lambda)$", fontsize=14)
    ax_complex.set_ylabel(r"$\mathrm{Im}(\lambda)$", fontsize=14)
    ax_complex.set_title(
        "Eigenvalues of Transition Matrix $A$ in the Complex Plane",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax_complex.legend(loc="upper left", fontsize=9.5, framealpha=0.92, edgecolor="#DEE2E6")
    ax_complex.set_aspect("equal")
    ax_complex.set_xlim(-1.35, 1.35)
    ax_complex.set_ylim(-1.35, 1.35)
    ax_complex.grid(True, alpha=0.25, linestyle=":")
    fig_complex.tight_layout()
    fig_complex.savefig(OUTPUT_DIR / "eigenvalues_complex_plane.png", dpi=FIGURE_DPI, facecolor="white")
    print(f"\n  Plot saved: {OUTPUT_DIR / 'eigenvalues_complex_plane.png'}")


def plot_time_series(
    time_minutes,
    experimental_temperatures,
    simulated_temperatures,
    reference_temperatures,
):
    SENSOR_DISPLAY_NAMES = [
        r"$T_{\mathrm{evap}}$ (Evaporator)",
        r"$T_{\mathrm{cam}}$ (Chamber)",
        r"$T_{\mathrm{ret}}$ (Return)",
    ]
    SENSOR_COLORS = ["#E63946", "#457B9D", "#2A9D8F"]

    fig_ts, axes_ts = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True)

    for idx, ax in enumerate(axes_ts):
        ax.scatter(
            time_minutes,
            experimental_temperatures[:, idx],
            color=SENSOR_COLORS[idx],
            s=38,
            zorder=5,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.6,
            label="Experimental",
        )
        ax.plot(
            time_minutes,
            simulated_temperatures[:, idx],
            color=SENSOR_COLORS[idx],
            linewidth=2.2,
            linestyle="-",
            alpha=0.9,
            label=f"Simulated ($z_{{k+1}} = Az_k$)",
        )
        ax.axhline(
            y=reference_temperatures[idx],
            color=SENSOR_COLORS[idx],
            linewidth=1.0,
            linestyle=":",
            alpha=0.45,
            label=f"$T^* = {reference_temperatures[idx]}$ °C",
        )
        ax.fill_between(
            time_minutes,
            experimental_temperatures[:, idx],
            simulated_temperatures[:, idx],
            color=SENSOR_COLORS[idx],
            alpha=0.08,
        )
        ax.set_ylabel(f"{SENSOR_DISPLAY_NAMES[idx]}\n(°C)", fontsize=11)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9, edgecolor="#DEE2E6")
        ax.grid(True, alpha=0.25, linestyle=":")
        ax.tick_params(axis="both", labelsize=10)

    axes_ts[-1].set_xlabel("Time (min)", fontsize=12)
    axes_ts[0].set_title(
        "Experimental vs. Simulated Refrigeration Temperatures",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )

    fig_ts.tight_layout(h_pad=0.8)
    fig_ts.savefig(OUTPUT_DIR / "time_series_comparison.png", dpi=FIGURE_DPI, facecolor="white")
    print(f"  Plot saved: {OUTPUT_DIR / 'time_series_comparison.png'}")
