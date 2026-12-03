import numpy as np

from od_model import (mu, r0, omega0, dt,
    nominal_state, tracking_stations, stacked_measurements,
    Q_true, Omega, R_stacked)

# INITIAL LKF PERTURBATION ESTIMATE (4x1)
delta_x0_hat_plus = np.zeros((4, 1))
# INITIAL LKF ESTIMATION ERROR COVARIANCE (4x4)
# position standard deviations = 1 km
# velocity standard deviations = 0.001 km/s (1 m/s)
P0_plus = np.diag([1.0**2, 0.001**2, 1.0**2, 0.001**2])

# FINAL SELECTED LKF PROCESS-NOISE COVARIANCE (2x2)
Q_KF_final = 1e4 * Q_true

# FUNCTION: DISCRETE-TIME LINEARIZED STATE-TRANSITION MATRIX (4x4)
def F_tilde(t):
    """
    computes the Eulerized DT state-transition matrix along
    the nominal spacecraft trajectory at time t
    returns F_k; 4x4
    """
    theta = omega0 * t
    c = np.cos(theta)
    s = np.sin(theta)

    # CT dynamics Jacobian evaluated along nominal orbit
    A_nom = np.array([
        [0, 1, 0, 0],
        [(mu/r0**3)*(3*c**2 - 1), 0,
         (3*mu/r0**3)*c*s, 0],
        [0, 0, 0, 1],
        [(3*mu/r0**3)*c*s, 0,
         (mu/r0**3)*(3*s**2 - 1), 0]])
    # forward Euler CT-to-DT approximation
    F_k = np.eye(4) + dt * A_nom
    return F_k

# FUNCTION: MEASUREMENT JACOBIAN FOR ONE STATION (3x4)
def C_nom_station(t, station_idx):
    """
    computes the nonlinear measurement Jacobian for station i,
    evaluated at the NOMINAL spacecraft state at time t
    returns C_nom_i; 3x4
    """
    # nominal spacecraft state
    X, Xdot, Y, Ydot = nominal_state(t).reshape(4)
    # station position and velocity
    station_pos, station_vel = tracking_stations(t)

    Xs, Ys = station_pos[:, station_idx]
    Xsdot, Ysdot = station_vel[:, station_idx]

    # relative position and velocity
    a = X - Xs
    b = Y - Ys
    a_dot = Xdot - Xsdot
    b_dot = Ydot - Ysdot

    # nominal range and range rate
    rho = np.sqrt(a**2 + b**2)
    rho_dot = (a*a_dot + b*b_dot) / rho

    # analytical measurement Jacobian from Part I
    C_nom_i = np.array([
        [a/rho, 0, b/rho, 0],
        [a_dot/rho - rho_dot*a/rho**2,
         a/rho,
         b_dot/rho - rho_dot*b/rho**2,
         b/rho],
        [-b/rho**2, 0, a/rho**2, 0]])

    return C_nom_i

# FUNCTION: STACK MEASUREMENT JACOBIANS FOR VISIBLE STATIONS
def H_tilde(t, visible_idx):
    """
    vertically stacks the nominal measurement Jacobians for
    the specified visible stations, in ascending index order
    returns H_k; 3*n_visible x 4
    """
    if len(visible_idx) == 0:
        return np.empty((0, 4))
    H_k = np.vstack([C_nom_station(t, i) for i in visible_idx])
    return H_k

# FUNCTION: RUN LKF FOR ONE NONLINEAR TRUTH SIMULATION
def run_LKF(y_truth, visible_history, t_sim, Q_KF):
    """
    runs the LKF using noisy nonlinear tracking-station measurements
    y_truth: list of noisy stacked measurements
    visible_history: list of obsereved station indices
    t_sim: time vector; N+1,
    Q_KF: assumed process-noise covariance; 2x2
    returns predicted and updated perturbation estimates,
    covariances, full state estimates, and innovation histories
    """
    N_run = len(t_sim) - 1

    # STORAGE: PREDICTED AND UPDATED PERTURBATION ESTIMATES
    delta_x_hat_minus = np.full((4, N_run+1), np.nan)
    delta_x_hat_plus = np.zeros((4, N_run+1))

    # STORAGE: PREDICTED AND UPDATED COVARIANCES
    P_minus = np.full((N_run+1, 4, 4), np.nan)
    P_plus = np.zeros((N_run+1, 4, 4))

    # STORAGE: INNOVATIONS AND INNOVATION COVARIANCES
    innovation_history = [None] * (N_run+1)
    S_history = [None] * (N_run+1)

    # INITIAL POSTERIOR ESTIMATE AND COVARIANCE AT k=0
    delta_x_hat_plus[:, [0]] = delta_x0_hat_plus
    P_plus[0, :, :] = P0_plus

    # LKF PREDICTION AND MEASUREMENT UPDATES
    # first measurement update occurs at k=1
    for k in range(1, N_run+1):

        # TIME UPDATE / PREDICTION
        # state-transition matrix at previous epoch
        F_km1 = F_tilde(t_sim[k-1])
        # predicted perturbation estimate (4x1)
        delta_x_hat_minus[:, [k]] = (F_km1 @ delta_x_hat_plus[:, [k-1]])
        # predicted covariance (4x4)
        P_minus[k, :, :] = (F_km1 @ P_plus[k-1, :, :] @ F_km1.T + Omega @ Q_KF @ Omega.T)

        # MEASUREMENT UPDATE / CORRECTION
        # observed stations at current epoch
        visible_idx = visible_history[k]
        if len(visible_idx) > 0:
            # measurement Jacobian and nominal measurements
            H_k = H_tilde(t_sim[k], visible_idx)
            y_nom_k = stacked_measurements(t_sim[k], nominal_state(t_sim[k]), visible_idx)

            # stacked measurement-noise covariance
            R_k = R_stacked(visible_idx)

            # full measurement innovation (3*n_visible x 1)
            nu_k = (y_truth[k] - y_nom_k - H_k @ delta_x_hat_minus[:, [k]])

            # wrap angle phi components of innovation
            nu_k[2::3, 0] = ((nu_k[2::3, 0] + np.pi) % (2*np.pi) - np.pi)

            # innovation covariance
            S_k = H_k @ P_minus[k, :, :] @ H_k.T + R_k

            # Kalman gain (4 x 3*n_visible)
            # equivalent to P_minus @ H.T @ inv(S), without inverse
            K_k = np.linalg.solve(S_k.T, (P_minus[k, :, :] @ H_k.T).T).T

            # updated perturbation estimate (4x1)
            delta_x_hat_plus[:, [k]] = (delta_x_hat_minus[:, [k]] + K_k @ nu_k)

            # updated covariance (4x4): Lecture 30 equation
            P_plus[k, :, :] = ((np.eye(4) - K_k @ H_k) @ P_minus[k, :, :])

            # correct small floating-point asymmetry
            P_plus[k, :, :] = 0.5 * (P_plus[k, :, :] + P_plus[k, :, :].T)

            # store innovation and covariance for NIS
            innovation_history[k] = nu_k
            S_history[k] = S_k

        else:
            # no observed stations: retain prediction
            delta_x_hat_plus[:, [k]] = delta_x_hat_minus[:, [k]]
            P_plus[k, :, :] = P_minus[k, :, :]

    # RECONSTRUCT FULL STATE ESTIMATES (4x(N+1))
    x_hat_plus = nominal_state(t_sim) + delta_x_hat_plus

    return (delta_x_hat_minus, delta_x_hat_plus,
            P_minus, P_plus, x_hat_plus,
            innovation_history, S_history)
