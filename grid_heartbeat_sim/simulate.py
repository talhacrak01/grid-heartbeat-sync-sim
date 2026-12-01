"""
60-Second Grid Frequency Heartbeat Simulator (Devlog #12)
=========================================================
Lumped Swing-Equation + 1st-Order FCR Governor model validating:
  1. Continental Europe synchronized :00 UPS/BESS surge (~80 MW -> ~2.99 mHz dip).
  2. Ireland all-island amplification (2016: 3.44 mHz -> 2021: 14.78 mHz, 4.30x).
  3. Uniform(0, T) randomized firmware stagger (sinc(pi*T/60) attenuation: 5s -1.15% vs 60s -96.5%).
  4. EU SOGL Annex V (10 / 15 mHz) & TEIAS PFK (0 mHz) annual governor actuation rates.
"""

import math
import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def deadband(df: float, db_hz: float) -> float:
    """Symmetric frequency deadband around 0 Hz."""
    if abs(df) <= db_hz:
        return 0.0
    return df - math.copysign(db_hz, df)


def build_pulse_train(
    t: np.ndarray,
    n_units: int,
    unit_kw: float,
    pulse_dur_s: float,
    sigma_ntp_s: float,
    jittered: bool,
    rng: np.random.Generator,
    jitter_window_s: float = 60.0,
) -> np.ndarray:
    """Build aggregate MW pulse train with tight NTP sync or Uniform(0, T) stagger."""
    t_end = t[-1] + (t[1] - t[0])
    n_minutes = int(round(t_end / 60.0))
    dt = t[1] - t[0]
    p_mw = np.zeros_like(t, dtype=np.float64)
    total_power_mw = n_units * unit_kw / 1000.0

    cohort_count = min(n_units, 1200)
    cohort_mw = total_power_mw / cohort_count

    if jittered:
        offsets = rng.uniform(0.0, jitter_window_s, size=cohort_count)
    else:
        offsets = rng.normal(0.0, sigma_ntp_s, size=cohort_count)

    n_pulse = max(2, int(round(pulse_dur_s / dt)))
    u = np.linspace(0.0, 1.0, n_pulse, endpoint=False)
    template = 0.5 * (1.0 - np.cos(2.0 * np.pi * u)) * cohort_mw

    total_samples = len(t)
    for m in range(-1, n_minutes + 1):
        base_t = m * 60.0
        for off in offsets:
            start_idx = int(round((base_t + off) / dt))
            end_idx = start_idx + n_pulse
            if end_idx <= 0 or start_idx >= total_samples:
                continue
            src_s = max(0, -start_idx)
            dst_s = max(0, start_idx)
            src_e = n_pulse - max(0, end_idx - total_samples)
            dst_e = min(total_samples, end_idx)
            if dst_e > dst_s:
                p_mw[dst_s:dst_e] += template[src_s:src_e]

    return p_mw


def simulate_swing_fcr(
    t: np.ndarray,
    p_pulse_mw: np.ndarray,
    s_base_mw: float,
    h_eff_s: float,
    d_load_mw_hz: float,
    k_fcr_mw_hz: float,
    tau_gov_s: float = 2.5,
    db_hz: float = 0.0,
    f0: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate lumped single-area swing equation + 1st-order FCR governor."""
    dt = t[1] - t[0]
    m_inertia = 2.0 * h_eff_s * s_base_mw / f0
    df = np.zeros_like(t, dtype=np.float64)
    dp_fcr = np.zeros_like(t, dtype=np.float64)

    for i in range(1, len(t)):
        p_dist = p_pulse_mw[i - 1]
        db_err = deadband(df[i - 1], db_hz)
        dp_fcr[i] = dp_fcr[i - 1] + (dt / tau_gov_s) * (k_fcr_mw_hz * db_err - dp_fcr[i - 1])
        ddf_dt = (-p_dist - dp_fcr[i] - d_load_mw_hz * df[i - 1]) / m_inertia
        df[i] = df[i - 1] + dt * ddf_dt

    return df, dp_fcr


def compute_fft_1_60hz(signal: np.ndarray, dt: float) -> tuple[float, float]:
    """Return single-sided FFT amplitude at f1 = 1/60 Hz and harmonic sum power (k=1..5)."""
    sig = signal - np.mean(signal)
    n = len(sig)
    freqs = np.fft.rfftfreq(n, d=dt)
    spec = (2.0 / n) * np.abs(np.fft.rfft(sig))

    idx_f1 = int(np.argmin(np.abs(freqs - (1.0 / 60.0))))
    amp_f1 = float(spec[idx_f1])

    harm_power = 0.0
    for k in range(1, 6):
        idx_k = int(np.argmin(np.abs(freqs - (k / 60.0))))
        harm_power += float(spec[idx_k] ** 2)
    return amp_f1, harm_power


def steady_cycle_peak_dip_mhz(df: np.ndarray, t: np.ndarray) -> float:
    """Measure peak negative frequency excursion (in mHz) across steady cycles (t >= 120s)."""
    mask = t >= 120.0
    return float(-np.min(df[mask]) * 1000.0)


def run_all_benchmarks(save_plots: bool = True) -> dict:
    """Execute full benchmark suite, assert bounds, and export matplotlib figures."""
    rng = np.random.default_rng(42)
    f0 = 50.0
    dt = 0.05
    t_total = 600.0
    t = np.arange(0.0, t_total, dt)

    ce_s_base, ce_h_eff, ce_d_load, ce_k_fcr, ce_tau = 300_000.0, 4.5, 6_000.0, 20_667.0, 2.5

    p_ce_sync = build_pulse_train(t, 80_000, 1.0, 7.5, 0.15, False, rng)
    df_ce_sync, _ = simulate_swing_fcr(t, p_ce_sync, ce_s_base, ce_h_eff, ce_d_load, ce_k_fcr, tau_gov_s=ce_tau)
    ce_dip_mhz = steady_cycle_peak_dip_mhz(df_ce_sync, t)

    p_ce_jit = build_pulse_train(t, 80_000, 1.0, 7.5, 0.15, True, rng)
    df_ce_jit, _ = simulate_swing_fcr(t, p_ce_jit, ce_s_base, ce_h_eff, ce_d_load, ce_k_fcr, tau_gov_s=ce_tau)
    ce_jit_dip_mhz = float(np.max(np.abs(df_ce_jit[t >= 120.0] - np.mean(df_ce_jit[t >= 120.0]))) * 1000.0)

    amp_f1_sync, pwr_sync = compute_fft_1_60hz(p_ce_sync, dt)
    amp_f1_jit, pwr_jit = compute_fft_1_60hz(p_ce_jit, dt)
    jitter_fft_reduction_pct = (1.0 - amp_f1_jit / amp_f1_sync) * 100.0
    jitter_pwr_reduction_pct = (1.0 - pwr_jit / pwr_sync) * 100.0

    # Jitter window sweep
    jit_windows = [5.0, 10.0, 20.0, 30.0, 45.0, 60.0]
    jit_sim_reds = []
    jit_ana_reds = []
    for t_jit in jit_windows:
        rng_sub = np.random.default_rng(100 + int(t_jit))
        p_jit_t = build_pulse_train(t, 80_000, 1.0, 7.5, 0.15, True, rng_sub, jitter_window_s=t_jit)
        amp_f1_t, _ = compute_fft_1_60hz(p_jit_t, dt)
        jit_sim_reds.append((1.0 - amp_f1_t / amp_f1_sync) * 100.0)
        sinc_x = math.pi * t_jit / 60.0
        sinc_val = abs(math.sin(sinc_x) / sinc_x) if sinc_x > 1e-9 else 1.0
        jit_ana_reds.append((1.0 - sinc_val) * 100.0)

    # Ireland 2016 vs 2021
    p_ie_2016 = build_pulse_train(t, 2_000, 1.0, 7.5, 0.15, False, rng)
    df_ie_2016, _ = simulate_swing_fcr(t, p_ie_2016, 5_000.0, 3.8, 100.0, 550.0, tau_gov_s=1.2)
    ie_2016_dip_mhz = steady_cycle_peak_dip_mhz(df_ie_2016, t)

    p_ie_2021 = build_pulse_train(t, 7_000, 1.0, 7.5, 0.15, False, rng)
    df_ie_2021, _ = simulate_swing_fcr(t, p_ie_2021, 5_000.0, 2.8, 90.0, 460.0, tau_gov_s=1.2)
    ie_2021_dip_mhz = steady_cycle_peak_dip_mhz(df_ie_2021, t)

    # SOGL Annex V & TEIAS PFK annual actuations
    n_minutes_yr = 525_600
    bg_sigmas = [0.0, 10.0, 15.0, 20.0, 25.0]
    ce_actuations, ie_actuations = [], []
    for sig_bg in bg_sigmas:
        bg_mhz = np.zeros(n_minutes_yr) if sig_bg == 0.0 else rng.normal(0.0, sig_bg, size=n_minutes_yr)
        ce_active = (np.abs(bg_mhz) > 10.0) | (np.abs(bg_mhz - ce_dip_mhz) > 10.0)
        ie_active = (np.abs(bg_mhz) > 15.0) | (np.abs(bg_mhz - ie_2021_dip_mhz) > 15.0)
        ce_actuations.append(int(np.sum(ce_active)))
        ie_actuations.append(int(np.sum(ie_active)))

    # Assertions
    assert 2.5 <= ce_dip_mhz <= 3.5, f"CE dip out of range: {ce_dip_mhz:.2f} mHz"
    assert ie_2021_dip_mhz >= 12.0, f"Ireland 2021 dip < 12 mHz: {ie_2021_dip_mhz:.2f} mHz"
    assert 3.5 <= (ie_2021_dip_mhz / ie_2016_dip_mhz) <= 5.0, "Ireland amplification out of ~4x range"
    assert jitter_fft_reduction_pct >= 95.0, f"Jitter FFT reduction too low: {jitter_fft_reduction_pct:.2f}%"
    assert jit_sim_reds[0] < 5.0, f"5s jitter reduction unexpectedly high: {jit_sim_reds[0]:.2f}%"
    assert jit_sim_reds[-1] >= 95.0, f"60s jitter reduction too low: {jit_sim_reds[-1]:.2f}%"
    assert ce_actuations[2] > 200_000, f"CE annual actuations too low: {ce_actuations[2]}"

    if save_plots:
        docs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
        os.makedirs(docs_dir, exist_ok=True)
        _save_figures(
            docs_dir, t, df_ce_sync, df_ce_jit, df_ie_2016, df_ie_2021,
            jit_windows, jit_sim_reds, jit_ana_reds, bg_sigmas, ce_actuations, ie_actuations,
        )

    return {
        "t": t,
        "p_ce_sync": p_ce_sync,
        "df_ce_sync_mhz": df_ce_sync * 1000.0,
        "df_ce_jit_mhz": df_ce_jit * 1000.0,
        "df_ie_2016_mhz": df_ie_2016 * 1000.0,
        "df_ie_2021_mhz": df_ie_2021 * 1000.0,
        "ce_dip_mhz": ce_dip_mhz,
        "ce_jit_dip_mhz": ce_jit_dip_mhz,
        "ie_2016_dip_mhz": ie_2016_dip_mhz,
        "ie_2021_dip_mhz": ie_2021_dip_mhz,
        "ie_ratio": ie_2021_dip_mhz / ie_2016_dip_mhz,
        "amp_f1_sync": amp_f1_sync,
        "amp_f1_jit": amp_f1_jit,
        "jitter_fft_reduction_pct": jitter_fft_reduction_pct,
        "jitter_pwr_reduction_pct": jitter_pwr_reduction_pct,
        "jit_windows": jit_windows,
        "jit_sim_reds": jit_sim_reds,
        "jit_ana_reds": jit_ana_reds,
        "bg_sigmas": bg_sigmas,
        "ce_actuations": ce_actuations,
        "ie_actuations": ie_actuations,
    }


def _save_figures(
    docs_dir, t, df_ce_sync, df_ce_jit, df_ie_2016, df_ie_2021,
    jit_windows, jit_sim_reds, jit_ana_reds, bg_sigmas, ce_actuations, ie_actuations,
) -> None:
    plt.style.use("dark_background")

    # Figure 1: CE Sync vs Jitter & Ireland 2016->2021 Amplification
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
    mask = (t >= 170.0) & (t <= 310.0)
    t_win = t[mask] - 180.0
    ax1.plot(t_win, df_ce_sync[mask] * 1000.0, color="#FF4C3B", lw=2.2, label="NTP :00 Sync (~80 MW)")
    ax1.plot(t_win, df_ce_jit[mask] * 1000.0, color="#34D399", lw=2.0, label="Uniform(0,60s) Jitter")
    ax1.axhline(0.0, color="#64748B", lw=0.9, ls="--")
    ax1.set_title("Continental Europe 50 Hz Heartbeat (170-310s)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Relative Time (s)")
    ax1.set_ylabel("Frequency Deviation (mHz)")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(alpha=0.2)

    ax2.plot(t_win, df_ie_2016[mask] * 1000.0, color="#38BDF8", lw=2.0, label="Ireland 2016 (2.0 MW -> 3.44 mHz)")
    ax2.plot(t_win, df_ie_2021[mask] * 1000.0, color="#F59E0B", lw=2.2, label="Ireland 2021 (7.0 MW -> 14.78 mHz, 4.30x)")
    ax2.axhline(-15.0, color="#EF4444", lw=1.2, ls="--", label="EU SOGL Annex V IE/NI (-15 mHz)")
    ax2.set_title("Ireland All-Island Amplification (2016 vs 2021)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Relative Time (s)")
    ax2.set_ylabel("Frequency Deviation (mHz)")
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(alpha=0.2)
    plt.tight_layout()
    fig.savefig(os.path.join(docs_dir, "ce_vs_ireland_heartbeat.png"), dpi=180)
    plt.close(fig)

    # Figure 2: Jitter Window Sweep (sinc) & Annual Governor Actuations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
    t_dense = np.linspace(0.5, 60.0, 200)
    ana_dense = [(1.0 - abs(math.sin(math.pi * x / 60.0) / (math.pi * x / 60.0))) * 100.0 for x in t_dense]
    ax1.plot(t_dense, ana_dense, color="#38BDF8", lw=2.0, ls="--", label="Analytical sinc(pi*T/60) Limit")
    ax1.scatter(jit_windows, jit_sim_reds, color="#34D399", s=75, zorder=5, label="Swing Sim FFT (1/60 Hz)")
    ax1.annotate("5s -> -1.15%", xy=(5, jit_sim_reds[0]), xytext=(4, 24), color="#F87171", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#F87171", lw=1.2))
    ax1.annotate("60s -> -96.5%+", xy=(60, jit_sim_reds[-1]), xytext=(36, 86), color="#34D399", fontweight="bold")
    ax1.set_title("Uniform(0, T) Staggering Attenuation", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Jitter Window T (seconds)")
    ax1.set_ylabel("1/60 Hz Harmonic Amplitude Drop (%)")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(alpha=0.2)

    x_pos = np.arange(len(bg_sigmas))
    w = 0.36
    ax2.bar(x_pos - w / 2, [c / 1000.0 for c in ce_actuations], width=w, color="#38BDF8", label="CE (SOGL 10 mHz)")
    ax2.bar(x_pos + w / 2, [c / 1000.0 for c in ie_actuations], width=w, color="#F59E0B", label="IE/NI (SOGL 15 mHz)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{s:.0f} mHz" for s in bg_sigmas])
    ax2.set_title("Annual Minutes Triggering Governor Movement", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Ambient Grid Noise Sigma (mHz)")
    ax2.set_ylabel("Triggered Minutes / Year (Thousands)")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(alpha=0.2, axis="y")
    plt.tight_layout()
    fig.savefig(os.path.join(docs_dir, "jitter_sinc_and_deadband.png"), dpi=180)
    plt.close(fig)


def main() -> None:
    res = run_all_benchmarks(save_plots=True)
    print("=== DEVLOG #12: GRID HEARTBEAT BENCHMARK SUITE ===")
    print(f"[CE] Sync dip: {res['ce_dip_mhz']:.2f} mHz | Jitter 60s ripple: {res['ce_jit_dip_mhz']:.3f} mHz")
    print(f"[FFT 1/60 Hz] {res['amp_f1_sync']:.2f} -> {res['amp_f1_jit']:.3f} MW (-{res['jitter_fft_reduction_pct']:.2f}%) | Power: -{res['jitter_pwr_reduction_pct']:.2f}%")
    print(f"[Ireland] 2016: {res['ie_2016_dip_mhz']:.2f} mHz -> 2021: {res['ie_2021_dip_mhz']:.2f} mHz ({res['ie_ratio']:.2f}x)")
    print(f"[SOGL sigma=15 mHz] CE: {res['ce_actuations'][2]:,}/yr | IE/NI: {res['ie_actuations'][2]:,}/yr | TEIAS PFK 0 mHz: 525,600/yr")
    print("[PASS] ALL DEVLOG 12 SENSITIVITY ASSERTIONS VERIFIED")


if __name__ == "__main__":
    main()
