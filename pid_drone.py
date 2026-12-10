"""
PID control of a hovering drone's height - step response.

The physics (all of it):
    force on drone = thrust - weight - air drag
    acceleration   = force / mass
Each tiny time step we update speed from acceleration, and height from speed.

Change KP, KI, KD below, run again, and compare the plots.
Requires: pip install matplotlib
"""
import matplotlib.pyplot as plt

# ---- Tuning knobs: change these ----
KP = 8.0     # push harder the further you are from the target
KI = 4.0     # push harder the longer you have been off target
KD = 4.0     # brake when you are closing in fast

TARGET = 5.0          # step input: go from 0 m to 5 m
SIM_TIME = 20.0       # seconds to simulate
DT = 0.01             # time step (s)

# ---- The drone ----
MASS = 1.0            # kg
GRAVITY = 9.81        # m/s^2
DRAG = 0.4            # air drag coefficient
MAX_THRUST = 25.0     # motors can't push harder than this (N)

height, speed = 0.0, 0.0
integral = 0.0
prev_error = TARGET - height

times, heights, thrusts = [], [], []

t = 0.0
while t <= SIM_TIME:
    # 1) Measure and compute the error
    error = TARGET - height

    # 2) PID: three terms added together
    integral += error * DT
    derivative = (error - prev_error) / DT
    prev_error = error
    thrust = KP * error + KI * integral + KD * derivative

    # 3) Real motors have limits
    if thrust > MAX_THRUST:
        thrust = MAX_THRUST
        integral -= error * DT      # simple anti-windup: stop integrating while saturated
    elif thrust < 0:
        thrust = 0.0
        integral -= error * DT

    # 4) Physics: move the drone forward one time step
    force = thrust - MASS * GRAVITY - DRAG * speed
    acceleration = force / MASS
    speed += acceleration * DT
    height += speed * DT
    if height < 0:                  # the ground
        height, speed = 0.0, max(speed, 0.0)

    times.append(t)
    heights.append(height)
    thrusts.append(thrust)
    t += DT

# ---- Simple numbers to judge the tuning ----
peak = max(heights)
overshoot = max(0.0, (peak - TARGET) / TARGET * 100)
final_error = TARGET - heights[-1]
outside = [tt for tt, h in zip(times, heights) if abs(h - TARGET) > 0.02 * TARGET]
settling = outside[-1] if outside else 0.0
print(f"Overshoot:      {overshoot:.1f} %")
print(f"Settling (2%):  {settling:.2f} s")
print(f"Final error:    {final_error:.3f} m")

# ---- Plot ----
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6),
                               gridspec_kw={"height_ratios": [3, 1]})
ax1.plot(times, [TARGET] * len(times), "k--", label="target")
ax1.plot(times, heights, "r", lw=2, label="height")
ax1.set_ylabel("Height (m)")
ax1.set_title(f"Drone step response  Kp={KP}  Ki={KI}  Kd={KD}")
ax1.legend()
ax1.grid(alpha=0.3)
ax2.plot(times, thrusts, "k")
ax2.axhline(MAX_THRUST, color="r", ls=":")
ax2.set_ylabel("Thrust (N)")
ax2.set_xlabel("Time (s)")
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.show()
