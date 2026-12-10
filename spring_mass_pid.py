"""
Mass-spring-damper + PID test bench.

THE WHOLE SYSTEM IS ONE LINE OF PHYSICS:
    mass * acceleration = control_force + disturbance - spring_force - damper_force
    m * a = u + d - k*x - c*v

Run all tests on one page:     python spring_mass_pid.py
Run one test in detail:        python spring_mass_pid.py step
Test names: step, big_step, square, ramp, scurve, sine, chirp,
            dist_step, pulse, doublet, gusts
Requires: pip install matplotlib numpy
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

# ================= 1. THE SYSTEM (change to see how it behaves) =================
M = 1.0      # mass (kg)            heavier  -> slower, harder to stop
K = 4.0      # spring stiffness     stiffer  -> faster bounce, pulls back harder
C = 0.4      # damper (friction)    more     -> less bouncing
U_MAX = 30.0 # motor force limit (N): real actuators saturate

# ================= 2. THE CONTROLLER =================
CONTROLLER_ON = True   # False = open loop: just push with the input and watch the spring
KP, KI, KD = 20.0, 15.0, 5.0
ANTI_WINDUP = True
D_FILTER = 0.02        # derivative low-pass time constant (s)

# ================= 3. REAL-WORLD PROBLEMS =================
NOISE = 0.0            # sensor noise, e.g. 0.005 (m)
DELAY = 0.0            # sensor delay, e.g. 0.05 (s) - like a camera
MASS_FACTOR = 1.0      # robustness: simulate with a different mass than you tuned for

DT = 0.001             # physics step (s)
TS = 0.005             # controller sample time (s)


# ================= 4. TEST INPUTS =================
# Each test returns (setpoint function, disturbance function, duration)
def make_test(name):
    zero = lambda t: 0.0
    rng = np.random.default_rng(1)
    gust = np.repeat(rng.normal(0, 3, 400), 50)  # held random values = gusty wind
    tests = {
        # --- setpoint tests: how well does it FOLLOW? ---
        "step":       (lambda t: 1.0 if t >= 0.5 else 0.0, zero, 6),
        "big_step":   (lambda t: 3.0 if t >= 0.5 else 0.0, zero, 6),   # hits the force limit
        "square":     (lambda t: 1.0 if (t % 4) < 2 else 0.0, zero, 12),
        "ramp":       (lambda t: 0.3 * max(0.0, t - 0.5), zero, 8),
        "scurve":     (lambda t: 0.5 - 0.5 * np.cos(np.pi * min(max(t - 0.5, 0) / 2, 1)), zero, 6),
        "sine":       (lambda t: 0.5 * np.sin(2 * np.pi * 0.5 * t), zero, 8),
        "chirp":      (lambda t: 0.3 * np.sin(2 * np.pi * (0.1 * t + 0.5 * 0.25 * t * t)), zero, 20),
        # --- disturbance tests: how well does it RESIST? (setpoint held at 0) ---
        "dist_step":  (zero, lambda t: 10.0 if t >= 1 else 0.0, 6),
        "pulse":      (zero, lambda t: 40.0 if 1 <= t < 1.05 else 0.0, 6),
        "doublet":    (zero, lambda t: 10.0 if 1 <= t < 1.5 else (-10.0 if 1.5 <= t < 2 else 0.0), 6),
        "gusts":      (zero, lambda t: gust[min(int(t / 0.001), len(gust) - 1)], 20),
    }
    return tests[name]


# ================= 5. SIMULATION =================
def simulate(name):
    ref, dist, T = make_test(name)
    m = M * MASS_FACTOR
    n, every = int(T / DT), int(TS / DT)
    delay_buf = [0.0] * (int(DELAY / TS) + 1)
    rng = np.random.default_rng(0)

    x = v = 0.0
    integral = d_filt = 0.0
    prev_meas = None
    u = 0.0
    log = {"t": [], "r": [], "x": [], "u": [], "d": []}

    for i in range(n):
        t = i * DT
        r, d = ref(t), dist(t)

        if i % every == 0:  # controller runs at its own sample rate
            delay_buf.append(x + rng.normal(0, NOISE) if NOISE else x)
            meas = delay_buf.pop(0)  # oldest sample = delayed measurement
            if CONTROLLER_ON:
                e = r - meas
                if prev_meas is None:
                    prev_meas = meas
                # derivative on measurement (no kick on steps), low-pass filtered
                d_raw = (meas - prev_meas) / TS
                d_filt += (d_raw - d_filt) * TS / (D_FILTER + TS)
                prev_meas = meas
                u_raw = KP * e + KI * integral - KD * d_filt
                u = min(U_MAX, max(-U_MAX, u_raw))
                saturated_and_pushing = (u != u_raw) and (np.sign(e) == np.sign(u_raw))
                if not (ANTI_WINDUP and saturated_and_pushing):
                    integral += e * TS
            else:
                u = K * r  # open loop: apply the force that *should* hold the target

        # physics: m*a = u + d - k*x - c*v
        a = (u + d - K * x - C * v) / m
        v += a * DT
        x += v * DT

        for key, val in zip(log, (t, r, x, u, d)):
            log[key].append(val)
    return {k: np.array(val) for k, val in log.items()}


def step_metrics(L):
    t, x, r = L["t"], L["x"], L["r"]
    target = r[-1]
    if target == 0:
        return ""
    mask = t >= 0.5
    tt, xx = t[mask] - 0.5, x[mask]
    rise = next((a for a, b in zip(tt, xx) if b >= 0.9 * target), np.nan) - \
           next((a for a, b in zip(tt, xx) if b >= 0.1 * target), np.nan)
    over = max(0.0, (xx.max() - target) / target * 100)
    outside = tt[np.abs(xx - target) > 0.02 * abs(target)]
    settle = outside[-1] if len(outside) else 0.0
    sse = target - xx[-200:].mean()
    return f"rise {rise:.2f}s  overshoot {over:.0f}%  settle {settle:.2f}s  error {sse:.3f}"


# ================= 6. PLOTS =================
def plot_one(name):
    L = simulate(name)
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 7),
                           gridspec_kw={"height_ratios": [3, 1, 1]})
    ax[0].plot(L["t"], L["r"], "k--", label="setpoint")
    ax[0].plot(L["t"], L["x"], "r", lw=2, label="position")
    ax[0].set_ylabel("Position (m)")
    ax[0].legend()
    ax[0].set_title(f"{name}   Kp={KP} Ki={KI} Kd={KD}   {step_metrics(L)}")
    ax[1].plot(L["t"], L["u"], "k")
    ax[1].axhline(U_MAX, ls=":", c="r"); ax[1].axhline(-U_MAX, ls=":", c="r")
    ax[1].set_ylabel("Control (N)")
    ax[2].plot(L["t"], L["d"], "b")
    ax[2].set_ylabel("Disturb (N)"); ax[2].set_xlabel("Time (s)")
    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout()


def plot_all():
    names = ["step", "big_step", "square", "ramp", "scurve", "sine",
             "chirp", "dist_step", "pulse", "doublet", "gusts"]
    fig, axes = plt.subplots(4, 3, figsize=(14, 11))
    for ax, name in zip(axes.flat, names):
        L = simulate(name)
        ax.plot(L["t"], L["r"], "k--", lw=1)
        ax.plot(L["t"], L["x"], "r", lw=1.5)
        if L["d"].any():
            ax2 = ax.twinx()
            ax2.plot(L["t"], L["d"], "b", lw=0.8, alpha=0.4)
            ax2.set_yticks([])
        ax.set_title(name, fontsize=10)
        ax.grid(alpha=0.3)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, 0.5, f"Kp={KP}  Ki={KI}  Kd={KD}\nnoise={NOISE}  delay={DELAY}s\n"
                       f"mass x{MASS_FACTOR}\n\nblack dashed = setpoint\nred = position\n"
                       f"blue = disturbance", fontsize=11, va="center")
    plt.tight_layout()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        plot_one(sys.argv[1])
    else:
        plot_all()
    plt.show()
