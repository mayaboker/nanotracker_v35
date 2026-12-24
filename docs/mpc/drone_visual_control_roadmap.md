# MPC learning roadmap: drone attitude and visual-reference stabilization

## 1. Scope and assumptions

This roadmap builds on PID knowledge and the existing 15-lesson MPC course. Its practical scope is simulation-based attitude stabilization, camera-reference stabilization and safe hovering/inspection, not autonomous pursuit, interception or collision with an observed object.

Initial measurements are attitude (roll, pitch, yaw), altitude and horizontal/vertical image error relative to the camera center. Visual-inertial odometry (VIO) is a later addition. The existing Acro flight controller retains responsibility for its inner angular-rate loop. Attitude and altitude alone do not establish a complete translational state, and image error alone does not establish metric depth or relative velocity. No additional sensors are assumed to be accessible initially.

The roadmap is a curriculum and validation plan, not a flight-ready controller. Exact airframe dynamics, camera calibration, telemetry timing, altitude reference, command interface and independent safety mechanisms are not specified or verified.

## 2. Course organization

| Part | Stages | Outcome |
|---|---|---|
| A | 1–5 | Derive linear MPC |
| B | 6–11 | Implement and evaluate MPC on a simple vehicle |
| C | 12–15 | Understand advanced MPC foundations |
| D | 16–19 | Understand attitude, frames and camera measurements |
| E | 20–24 | Understand visual feedback and partial observability |
| F | 25–31 | Understand nonlinear, real-time and constrained control |
| G | 32–33 | Validate fault handling in simulation |
| H | 34–35 | Understand later VIO integration |
| I | 36–41 | Optional advanced optimal-control methods |

Priority: **Core** means complete before the simulated integration project; **Later** means complete when adding VIO or pursuing advanced methods; **Optional** means useful specialization rather than a prerequisite.

## Part A — MPC mathematical foundations

### 01 — MPC fundamentals (Core)
Understand receding-horizon optimization, the distinction between a prediction model and the physical plant, state/input/output variables, and how MPC differs from PID. Use a one-dimensional vehicle as the teaching model.

**Completion check:** explain why MPC repeatedly optimizes instead of executing an entire planned sequence.

### 02 — Prediction mathematics (Core)
Derive discrete-time state-space models, repeated state propagation, stacked prediction vectors and prediction matrices. Understand sampling assumptions and matrix dimensions.

**Completion check:** compute three predicted states by hand and verify them with NumPy on a 1D vehicle.

### 03 — Unconstrained optimization (Core)
Study quadratic costs, state and input weighting, gradients, Hessians, convexity and the unconstrained optimum. Understand numerical conditioning and why linear solves are preferable to explicit matrix inversion.

**Completion check:** derive and solve a small quadratic optimization problem and verify its gradient at the optimum.

### 04 — Constrained quadratic programming (Core)
Study inequalities, feasible sets, active constraints, KKT conditions and solver termination. Compare constrained and unconstrained solutions on the same toy problem.

**Completion check:** explain why clipping an unconstrained solution does not generally solve a coupled QP.

### 05 — Receding horizon control (Core)
Study the measure–predict–optimize–apply-first-input loop. Distinguish planned trajectories from actual trajectories and understand the role of feedback after disturbances.

**Completion check:** reproduce three consecutive optimization steps for the 1D vehicle using a numerical solver.

## Part B — Practical MPC implementation

### 06 — Python implementation (Core)
Build a reusable linear MPC example using NumPy and a QP solver such as OSQP. Learn problem setup, solver status checking, matrix reuse, simulation and plotting.

**Completion check:** run a deterministic 1D simulation and verify that the numerical solution satisfies its stated constraints.

### 07 — PID versus MPC (Core)
Compare the two approaches using identical toy-plant models, initial conditions, disturbances and actuator limits. Study tracking error, overshoot, settling time and control effort.

**Completion check:** produce a fair comparison and identify cases where MPC adds little value over PID.

### 08 — MPC tuning (Core)
Understand the roles of Q, R, terminal weighting, prediction horizon, sample time and scaling. Investigate their trade-offs on the toy plant rather than copying tuning parameters between different systems.

**Completion check:** perform a parameter sweep and explain the resulting trade-offs.

### 09 — Disturbances and model uncertainty (Core)
Distinguish process disturbances, measurement noise, parameter errors and unmodeled dynamics. Study steady-state offsets and the concept of disturbance augmentation.

**Completion check:** explain why receding-horizon feedback alone does not guarantee zero offset or robustness.

### 10 — State estimation (Core)
Study Luenberger observers, discrete Kalman filtering, process and measurement covariance, innovation and estimation error. Use a position-only measured 1D vehicle.

**Completion check:** compare estimated and simulated true velocity under noisy position measurements.

### 11 — Reference trajectory tracking (Core)
Distinguish regulation from tracking and understand time-varying references, reference feasibility and preview. Use benign laboratory references such as a smoothly moving setpoint for a toy motor or vehicle.

**Completion check:** explain how a constant reference differs from a sequence of future reference values.

## Part C — Advanced MPC foundations

### 12 — Stability and feasibility (Core)
Understand Lyapunov stability, recursive feasibility, terminal costs, terminal sets and the assumptions behind stability guarantees. Recognize that a successful optimization at one time does not guarantee future feasibility.

**Completion check:** explain the distinction between numerical convergence, closed-loop stability and recursive feasibility.

### 13 — Nonlinear MPC (Core theory; advanced implementation later)
Study nonlinear state equations, numerical integration, nonlinear constraints, local minima and nonlinear programming. Use a pendulum or another non-flight teaching system.

**Completion check:** identify when a fixed linear approximation becomes inadequate.

### 14 — Real-time MPC (Core)
Study computational deadlines, warm starting, sparse versus dense formulations, numerical tolerances and solver failure. Learn to measure latency distributions rather than only average runtime.

**Completion check:** benchmark a toy MPC solver and report median, upper-percentile and maximum observed execution times.

### 15 — Multivariable MPC (Core)
Understand multiple inputs and outputs, cross-coupling, weighting matrices and coupled constraints. Use a two-axis laboratory gimbal or coupled mass-spring system.

**Completion check:** explain why independently optimized single-axis controllers may not reproduce a joint optimum.

## Part D — Attitude and measurement foundations

### 16 — Coordinate systems and reference frames (Core)
Study body, world and camera frames; active versus passive rotations; axis conventions; and camera extrinsics. A frame mismatch can reverse signs or invalidate interpretation of telemetry.

**Completion check:** verify coordinate transformations using synthetic points and rotations.

### 17 — Rotational kinematics and attitude representation (Core)
Understand Euler angles, rotation matrices, quaternions, composition, angular velocity and singularities. Distinguish attitude from angular rate and avoid assuming they are interchangeable.

**Completion check:** compare equivalent rotation representations and explain Euler-angle singularities.

### 18 — Cascaded control and Acro architecture (Core)
Understand inner and outer feedback loops, bandwidth separation, saturation and the difference between angular-rate and attitude commands. Acro is not itself an attitude-hold or altitude-hold mode; exact behavior depends on the flight-controller configuration.

**Completion check:** explain a generic cascaded architecture and identify which responsibilities remain with the existing low-level controller.

### 19 — Camera projection and calibration (Core)
Study the pinhole model, focal length, principal point, distortion, camera extrinsics and the distinction between pixels and angular measurements. The image center is not necessarily the calibrated principal point.

**Completion check:** demonstrate projection and calibration concepts with synthetic camera images.

## Part E — Visual feedback and partial observability

### 20 — Visual servoing fundamentals (Core)
Understand image-based versus position-based visual servoing, image feature errors, camera motion and depth ambiguity. Use a fixed-position camera gimbal observing a stationary reference as the practical learning environment.

**Completion check:** explain why an image displacement is not a metric 3D position measurement and demonstrate reference stabilization on a simulated gimbal.

### 21 — Observability and identifiability (Core)
Study the observability matrix for linear systems, the limits of local nonlinear observability, and how motion and sensor availability affect inference. Altitude is not generally equivalent to feature depth. Consecutive image errors do not automatically resolve scale or distinguish camera translation from feature motion.

**Completion check:** show an observable and an unobservable example in a simple linear system; list the ambiguities in the initial sensor set.

### 22 — Discrete-time system identification (Core)
Study model structures, training/validation splits for time series, excitation, residual analysis and model mismatch. Practice with simulated motor or gimbal logs, comparing predictions against held-out data.

**Completion check:** estimate a simple dynamic model and report validation prediction errors and model limitations.

### 23 — Output-feedback MPC (Core)
Study the distinction between measured outputs and estimated states. Understand observer-based feedback, model-based output prediction and the consequences of uncertainty in state estimates.

**Completion check:** adapt the earlier 1D vehicle exercise to use position-only measurements, and compare against a full-state controller in simulation.

### 24 — State estimation beyond the linear Kalman filter (Core)
Study extended Kalman filtering, linearization of measurement functions, covariance propagation, innovation consistency and limits imposed by observability. Understand why differentiating noisy measurements can amplify noise.

**Completion check:** demonstrate estimation on a nonlinear laboratory example and explain which states remain ambiguous despite filtering.

## Part F — Nonlinear, real-time and constrained control

### 25 — Nonlinear system linearization (Core)
Study first-order Taylor expansion, Jacobians, operating points, perturbation models and discretization. Validate analytical derivatives against numerical derivatives on a nonlinear teaching model.

**Completion check:** identify the range over which a local linear approximation is accurate.

### 26 — Linear time-varying MPC (Core theory)
Understand how time-varying local models differ from fixed linear models, and why changes in the operating point affect prediction quality. Compare fixed and time-varying models using a non-flight simulation.

**Completion check:** explain when a changing model improves predictions and when linearization error remains too large.

### 27 — Multirate and asynchronous systems (Core)
Study timestamps, sample-and-hold behavior, asynchronous observations, measurement age, interpolation and jitter. Sensor update rate is not the same as end-to-end latency.

**Completion check:** simulate two asynchronous measurement streams and quantify timestamp mismatch and stale samples.

### 28 — Time delays (Core)
Study measurement delay, computation delay, actuator response and the effect of delay on feedback stability. Examine delayed feedback using a toy plant or fixed camera gimbal.

**Completion check:** demonstrate that delayed measurements can degrade stability even when the underlying model is accurate.

### 29 — Input-rate constraints and actuator dynamics (Core)
Understand the difference between input magnitude limits and input change limits, saturation, actuator bandwidth and physical command feasibility. Use a motor model for numerical practice.

**Completion check:** distinguish a feasible command magnitude from a feasible command transition.

### 30 — Soft constraints and slack variables (Core)
Study hard versus soft constraints, slack penalties, trade-offs and infeasibility. Safety-critical constraints must not be casually relaxed to make an optimization succeed.

**Completion check:** demonstrate a toy QP where softening a noncritical constraint restores feasibility and explain why that is not a general safety guarantee.

### 31 — Robust MPC and uncertainty (Core theory)
Study bounded disturbances, model uncertainty, nominal versus robust feasibility and the limitations of nominal predictions. Understand the difference between empirical robustness and a formal guarantee.

**Completion check:** evaluate a toy controller over multiple parameter and disturbance scenarios, reporting failures as well as successes.

## Part G — Safety and validation

### 32 — Tracking confidence, measurement dropout and failure recovery (Core)
Study invalid observations, confidence calibration, stale measurements, false associations and loss of visual reference. The absence of a valid observation must not be mistaken for zero tracking error. For benign stabilization, loss of visual feedback requires a separately validated safe fallback; Acro alone must not be presumed to provide autonomous hovering.

**Completion check:** inject dropout, frozen measurements and incorrect observations into a simulated gimbal; verify that failures are detected and that the simulated system enters its defined safe state.

### 33 — Simulation and validation (Core)
Study software-in-the-loop testing, deterministic replay, ground truth, repeatability, regression tests and independent safety supervision. Validate attitude stabilization and visual-reference stabilization separately, with stationary references and no autonomous approach or contact behavior.

**Completion check:** produce a test report covering nominal behavior, disturbances, sensor loss, invalid timestamps, solver failure and recovery. Do not treat passing simulation as proof of physical-flight safety.

## Part H — Later VIO integration

### 34 — Visual-inertial odometry fundamentals (Later)
Understand visual feature tracking, IMU preintegration at a conceptual level, relative pose estimation, scale, coordinate frames, initialization and drift. VIO generally depends on access to synchronized camera and inertial measurements; it cannot be assumed available from attitude telemetry alone.

**Completion check:** evaluate an existing VIO implementation on a public recorded dataset and compare its estimated trajectory with available ground truth.

### 35 — VIO uncertainty and sensor fusion (Later)
Understand covariance, timestamp and frame alignment, estimation drift, resets, sensor degradation and correlated errors. Evaluate whether newly available measurements actually improve observability rather than assuming that VIO supplies perfect ground truth.

**Completion check:** document VIO failure modes and compare estimated versus ground-truth motion on recorded benign datasets.

## Part I — Optional advanced topics

### 36 — Moving Horizon Estimation (Optional)
Understand optimization over a window of past observations, arrival costs, constraints and computation trade-offs relative to Kalman filtering. Practice on a noisy 1D plant.

### 37 — Tube MPC (Optional)
Study nominal trajectories, bounded error sets and constraint tightening using generic linear systems. Understand the assumptions required for robust guarantees.

### 38 — Stochastic MPC and chance constraints (Optional)
Study probabilistic uncertainty, risk allocation and the distinction between bounded-error and probabilistic safety statements. A probability estimate is not a guarantee of safety.

### 39 — Sequential Quadratic Programming (Later for NMPC)
Study local quadratic subproblems, constraint linearization, convergence and globalization on generic nonlinear optimization problems.

### 40 — Numerical optimal-control transcriptions (Later for NMPC)
Compare single shooting, multiple shooting and direct collocation in terms of numerical conditioning, decision variables and constraint enforcement. Use a pendulum exercise.

### 41 — Real-time iteration and solver internals (Optional)
Study approximate real-time nonlinear optimization, ADMM, interior-point and active-set trade-offs. Benchmark generic optimization problems and understand the difference between a deadline and a convergence guarantee.

## 3. Measurement inventory and limitations

| Initially available | What it establishes | What it does not establish by itself |
|---|---|---|
| Roll, pitch, yaw | Orientation in the telemetry convention | Angular rate, translational velocity, position |
| Altitude | Vertical measurement relative to its sensor reference | Range to an arbitrary visual feature |
| Horizontal/vertical image error | Image-plane displacement of a tracked feature | Metric depth, relative 3D position, feature velocity |
| Later VIO | Estimated ego-motion, depending on implementation and initialization | Perfect global position, zero drift, arbitrary feature depth |

An estimator cannot manufacture unobservable information. Any modeling assumptions about stationary references, camera geometry and available telemetry must be explicitly documented and validated.

## 4. Practical milestones

| Milestone | Lessons | Deliverable |
|---|---|---|
| M1: Mathematical foundation | 1–5 | Hand calculations and independently checked 1D predictions |
| M2: Working generic MPC | 6–11 | Python simulation, PID comparison and observer exercise |
| M3: Advanced foundations | 12–15 | Feasibility analysis, nonlinear example and multivariable simulation |
| M4: Geometry and attitude | 16–19 | Frame tests, attitude representation tests and synthetic camera projection |
| M5: Visual-feedback foundations | 20–24 | Fixed-position simulated gimbal, observability report and toy output-feedback MPC |
| M6: Timing and robustness | 25–31 | Non-flight tests of delays, jitter, constraints and uncertainty |
| M7: Safety validation | 32–33 | Simulation fault-injection and regression report |
| M8: VIO study | 34–35 | Recorded-dataset evaluation and uncertainty report |
| M9: Optional specialization | 36–41 | Advanced estimation/optimization exercises |

## 5. Software and study resources

| Tool | Purpose |
|---|---|
| NumPy / SciPy | Linear algebra, simulation and numerical optimization |
| Matplotlib | Plotting errors, inputs and estimation results |
| OSQP / CVXPY | Convex optimization exercises |
| python-control | Classical control and state-space analysis |
| OpenCV | Camera calibration and image geometry exercises |
| CasADi | Automatic differentiation and nonlinear optimization exercises |
| acados | Optional study of numerical optimal-control methods |
| Robotics simulator | Benign attitude, hover and camera-gimbal experiments with ground truth |

Suggested texts: Rawlings, Mayne and Diehl, *Model Predictive Control: Theory, Computation, and Design*; Åström and Murray, *Feedback Systems*; Peter Corke, *Robotics, Vision and Control*; and Hutchinson, Hager and Corke, *A Tutorial on Visual Servo Control*. These are study references, not flight implementation specifications. Library versions and current compatibility have not been verified for this roadmap.

## 6. Recommended study order and definition of completion

Complete stages 1–15 before integrating the application-specific material. Stages 16–19 can be studied in parallel with the general MPC course. Prioritize observability and output feedback (21–24), then timing and safety (27–33). Add VIO only after the initial measurement limitations are understood. Stages 36–41 are not mandatory for the first simulated stabilization prototype.

For every lesson, write a short theory summary, complete one numerical or simulation exercise, document assumptions, record results and failures, and answer the completion check before moving on. For optional lessons, use a generic worked example to compare the method with the simpler alternative.

The final deliverable is a documented simulation learning project demonstrating benign attitude and stationary-reference stabilization, measurement limitations, and safe failure handling. Physical deployment, autonomous pursuit, interception and close-approach behavior are outside this curriculum. A separate professionally reviewed safety case is required before physical testing.
