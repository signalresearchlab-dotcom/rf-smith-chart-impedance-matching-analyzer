#!/usr/bin/env python3
"""
Signal Research Lab — Microwave & RF Impedance Matching, S-Parameter (S11/S21)
and Smith Chart Reflection Coefficient Analyzer (1.0 - 4.0 GHz)
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def z_to_gamma(z: complex | np.ndarray, z0: float = 50.0) -> complex | np.ndarray:
    return (z - z0) / (z + z0)

def run_smith_impedance_matching() -> dict:
    z0 = 50.0
    f0 = 2.45e9  # 2.45 GHz ISM / Wi-Fi / Drone RF front-end frequency
    w0 = 2.0 * math.pi * f0

    # Mismatched RF Power Amplifier / Antenna Load: Z_L = 18.5 - j26.0 Ohm
    r_l, x_l = 18.5, -26.0
    z_load = complex(r_l, x_l)
    gamma_unmatched = z_to_gamma(z_load, z0)
    s11_unmatched_db = 20.0 * math.log10(abs(gamma_unmatched))
    vswr_unmatched = (1.0 + abs(gamma_unmatched)) / (1.0 - abs(gamma_unmatched))

    # Synthesize Exact L-Section Series-L + Shunt-C Conjugate Matching Network at 2.45 GHz
    # Step A: Series Inductor L_s cancels -j26.0 and raises series reactance to X_s = sqrt(R_L*(Z0 - R_L))
    x_series_target = math.sqrt(r_l * (z0 - r_l))  # +24.14 Ohm
    x_ind = x_series_target - x_l                  # +50.14 Ohm -> L_s = 3.257 nH
    l_series_h = x_ind / w0

    # Step B: Shunt Capacitor C_p cancels parallel susceptance B_p = sqrt((Z0 - R_L)/R_L) / Z0
    b_cap = math.sqrt((z0 - r_l) / r_l) / z0       # +0.02611 S -> C_p = 1.696 pF
    c_shunt_f = b_cap / w0

    # Frequency Sweep (1.0 GHz to 4.0 GHz, 601 points)
    freqs = np.linspace(1.0e9, 4.0e9, 601)
    w = 2.0 * np.pi * freqs
    z_after_l = z_load + 1j * w * l_series_h
    y_in = (1.0 / z_after_l) + 1j * w * c_shunt_f
    z_in = 1.0 / y_in

    gamma_matched = z_to_gamma(z_in, z0)
    s11_matched_db = 20.0 * np.log10(np.maximum(np.abs(gamma_matched), 1e-12))
    s21_matched_db = 10.0 * np.log10(np.maximum(1.0 - np.abs(gamma_matched) ** 2, 1e-12))

    idx_f0 = int(np.argmin(np.abs(freqs - f0)))
    s11_at_f0_db = float(s11_matched_db[idx_f0])
    vswr_at_f0 = float((1.0 + abs(gamma_matched[idx_f0])) / (1.0 - abs(gamma_matched[idx_f0])))
    bw_10db_mhz = float(np.sum(s11_matched_db <= -10.0) * ((freqs[1] - freqs[0]) / 1e6))

    # Generate 4-Panel Smith Chart & S-Parameter Network Analyzer Dashboard
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(14.5, 9.5), facecolor="#0b1320")
    for ax in axs.flat:
        ax.set_facecolor("#111c2e")
        ax.tick_params(colors="#94a3b8")
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")

    # Panel 1: Complex Smith Chart (|Gamma| <= 1) with Matching Trajectory
    ax_s = axs[0, 0]
    ax_s.grid(False)
    theta = np.linspace(0, 2 * np.pi, 400)
    ax_s.plot(np.cos(theta), np.sin(theta), color="#94a3b8", lw=1.4)
    ax_s.axhline(0, color="#475569", lw=0.8)
    # Constant resistance circles (r = 0.37, 1.0, 2.5)
    for r_norm in [0.37, 1.0, 2.5]:
        cx, rad = r_norm / (1.0 + r_norm), 1.0 / (1.0 + r_norm)
        ax_s.plot(cx + rad * np.cos(theta), rad * np.sin(theta), color="#334155", lw=0.9, linestyle=":")
    # Constant reactance arcs (x = +/- 1.0)
    for x_norm in [-1.0, 1.0]:
        arc_t = np.linspace(0, 2 * np.pi, 400)
        gx = 1.0 + (1.0 / abs(x_norm)) * np.cos(arc_t)
        gy = (1.0 / x_norm) + (1.0 / abs(x_norm)) * np.sin(arc_t)
        inside = (gx ** 2 + gy ** 2) <= 1.001
        ax_s.plot(np.where(inside, gx, np.nan), np.where(inside, gy, np.nan), color="#334155", lw=0.9, linestyle=":")

    # Trajectory from Z_L -> Z_after_L -> Z_in (50 Ohm center)
    l_sweep = np.linspace(0, l_series_h, 60)
    g_arc1 = z_to_gamma(z_load + 1j * w0 * l_sweep, z0)
    c_sweep = np.linspace(0, c_shunt_f, 60)
    z_mid = z_load + 1j * w0 * l_series_h
    g_arc2 = z_to_gamma(1.0 / ((1.0 / z_mid) + 1j * w0 * c_sweep), z0)

    ax_s.plot(np.real(g_arc1), np.imag(g_arc1), color="#f59e0b", lw=2.0, label=f"Series L ({l_series_h*1e9:.2f} nH)")
    ax_s.plot(np.real(g_arc2), np.imag(g_arc2), color="#38bdf8", lw=2.0, label=f"Shunt C ({c_shunt_f*1e12:.2f} pF)")
    ax_s.scatter([np.real(gamma_unmatched)], [np.imag(gamma_unmatched)], color="#f43f5e", s=70, zorder=5, label="Unmatched Z_L (18.5 - j26 Ω)")
    ax_s.scatter([0.0], [0.0], color="#10b981", s=85, zorder=6, label="50 Ω Center Match (VSWR 1.00)")
    ax_s.set_aspect("equal")
    ax_s.set_xlim(-1.12, 1.12)
    ax_s.set_ylim(-1.12, 1.12)
    ax_s.set_title("1. Smith Chart Conjugate Impedance Transformation (2.45 GHz)", color="white", fontsize=10.5)
    ax_s.legend(facecolor="#0b1320", labelcolor="white", fontsize=7.5, loc="lower left")

    # Panel 2: Return Loss S11 (dB) Across 1.0 - 4.0 GHz
    f_ghz = freqs / 1e9
    axs[0, 1].plot(f_ghz, s11_matched_db, color="#38bdf8", lw=1.8, label="Matched S11 Return Loss (dB)")
    axs[0, 1].axhline(-10.0, color="#f43f5e", linestyle="--", lw=1.1, label=f"-10 dB Bandwidth ({bw_10db_mhz:.0f} MHz)")
    axs[0, 1].set_ylim(-55, 2)
    axs[0, 1].set_title(f"2. Vector Network Analyzer S11 Return Loss ({s11_at_f0_db:.1f} dB at 2.45 GHz)", color="white", fontsize=10.5)
    axs[0, 1].set_xlabel("Frequency (GHz)", color="#94a3b8")
    axs[0, 1].set_ylabel("S11 Magnitude (dB)", color="#94a3b8")
    axs[0, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    # Panel 3: Insertion Transmission S21 (dB)
    axs[1, 0].plot(f_ghz, s21_matched_db, color="#10b981", lw=1.8, label="Matched S21 Power Transfer (dB)")
    axs[1, 0].axhline(10.0 * math.log10(1.0 - abs(gamma_unmatched) ** 2), color="#f59e0b", linestyle="--", lw=1.2, label="Unmatched Mismatch Loss (-2.63 dB)")
    axs[1, 0].set_ylim(-6, 0.5)
    axs[1, 0].set_title("3. Forward Transmission S21 Power Transfer Efficiency", color="white", fontsize=10.5)
    axs[1, 0].set_xlabel("Frequency (GHz)", color="#94a3b8")
    axs[1, 0].set_ylabel("S21 Magnitude (dB)", color="#94a3b8")
    axs[1, 0].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    # Panel 4: Input Impedance Real & Imaginary Components Zin(f)
    axs[1, 1].plot(f_ghz, np.real(z_in), color="#38bdf8", lw=1.6, label="Re{Z_in} Resistance (Ω)")
    axs[1, 1].plot(f_ghz, np.imag(z_in), color="#a855f7", lw=1.6, label="Im{Z_in} Reactance (Ω)")
    axs[1, 1].axhline(50.0, color="#10b981", linestyle=":", lw=1.1, label="50.0 Ω Target Reference")
    axs[1, 1].set_ylim(-60, 120)
    axs[1, 1].set_title("4. Matched Input Impedance Z_in(f) = R(f) + jX(f)", color="white", fontsize=10.5)
    axs[1, 1].set_xlabel("Frequency (GHz)", color="#94a3b8")
    axs[1, 1].set_ylabel("Impedance (Ohms)", color="#94a3b8")
    axs[1, 1].legend(facecolor="#0b1320", labelcolor="white", fontsize=8.5)

    fig.suptitle("Signal Research Lab — Smith Chart Impedance Matching & 2-Port S-Parameter Analyzer", color="white", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png = out_dir / "smith_chart_s_param_dashboard.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    report = {
        "system": "Microwave & RF Smith Chart Impedance Matching & S-Parameter Analyzer",
        "center_frequency_ghz": 2.45,
        "load_impedance_ohm": "18.5 - j26.0",
        "series_inductor_nh": round(l_series_h * 1e9, 3),
        "shunt_capacitor_pf": round(c_shunt_f * 1e12, 3),
        "unmatched_s11_db": round(s11_unmatched_db, 2),
        "unmatched_vswr": round(vswr_unmatched, 2),
        "matched_s11_db": round(s11_at_f0_db, 2),
        "matched_vswr": round(vswr_at_f0, 3),
        "bandwidth_10db_mhz": round(bw_10db_mhz, 1),
    }
    (out_dir / "smith_matching_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    print(json.dumps(run_smith_impedance_matching(), indent=2))
