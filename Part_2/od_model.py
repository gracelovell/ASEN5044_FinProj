import numpy as np
from pathlib import Path

# setting path to orbit data
data_path = Path("/Users/katerodelli/Documents/CU_Boulder/Classes/Fall26/" \
"ASEN_5044/ASEN_5044_CODE/data/orb_determ_data_csv")

# gravitational and earth parameters
mu = 398600 # Earth's gravitational parameter; km^3/s^2
R_E = 6378 # Earth radius; km
altitude = 300 # nominal spacecraft altitude; km

# nom circular orbit
r0 = R_E + altitude # nominal orbital radius; km
omega0 = np.sqrt(mu / r0**3) # orbital angular velocity; rad/s
v0 = np.sqrt(mu / r0) # nominal orbital speed; km/s
T0 = 2 * np.pi / omega0 # orbital period; s

# earth rotation and tracking stations
omega_E = 2 * np.pi / 86400  # earth rotation rate; rad/s
n_stations = 12
theta_station_0 = np.arange(n_stations) * np.pi / 6

# DT sampling
dt = 10.0 # sampling interval; s

# nominal initial state: [X, Xdot, Y, Ydot]
x0_nom = np.array([r0, 0, 0, v0])

def nominal_state(t):
    """
    calculate the noise-free nominal circular orbit, with parameter t (seconds), 
    the fxn returns x_nom as an array; dims are always 4xN for N time points
    x_nom contains the nominal states!!
    IMPORTANT: each column represents the state at one time step!!
    """
    t = np.array(t, ndmin=1)
    theta = omega0 * t
    return np.stack([
        r0 * np.cos(theta),
        -r0 * omega0 * np.sin(theta),
        r0 * np.sin(theta),
        r0 * omega0 * np.cos(theta)], axis=0) # stack along first dimension

def nonlinear_dynamics(t, x, u=None):
    """
    compute CT NL  spacecraft dynamics!!
    parameters are t (time in sec), x (4x1 array; state vector), u (control inputs)
    returns x_dot as array, which is time deriviative of state vector; 4x1 
    """
    if u is None:
        u = np.zeros((2, 1))
    # extract state variables
    X, Xdot, Y, Ydot = np.asarray(x).reshape(4)
    u1, u2 = np.asarray(u).reshape(2)
    # distance from Earth's center (km)
    r = np.sqrt(X**2 + Y**2)
    # nonlinear equations of motion
    Xddot = -mu * X / r**3 + u1
    Yddot = -mu * Y / r**3 + u2
    return np.array([[Xdot], [Xddot], [Ydot], [Yddot]])

def tracking_stations(t):
    """
    computes positions and velocities of the 12 stations at time t 
    uses parameter t (time in sec)
    returns station position array; 2x12, [Xs, Ys]
    returns station velocity array; 2x12, [Xsdot, Ysdot]
    IMPORTANT: each column corresponds to one station (stations 1 through 12)!!
    """
    # angular position of each station at time t
    theta = omega_E * t + theta_station_0
    # station positions (km)
    Xs = R_E * np.cos(theta)
    Ys = R_E * np.sin(theta)
    # station velocities (km/s)
    Xsdot = -R_E * omega_E * np.sin(theta)
    Ysdot = R_E * omega_E * np.cos(theta)
    # stack into 2x12 arrays
    station_pos = np.vstack((Xs, Ys))
    station_vel = np.vstack((Xsdot, Ysdot))
    return station_pos, station_vel

def nonlinear_measurement(t, x, station_idx):
    """
    computes noise-free nonlinear measurements for ONE tracking station
    parameters are t (time in sec), state vector x (4x1), station_idx (station index, 0 -> 11)
    returns y as an array; 3x1 with units km, km/s, rad
    """
    # extract spacecraft states
    X, Xdot, Y, Ydot = np.asarray(x).reshape(4)
    # get tracking station position and velocity at time t
    station_pos, station_vel = tracking_stations(t)
    Xs, Ys = station_pos[:, station_idx]
    Xsdot, Ysdot = station_vel[:, station_idx]
    # relative position and velocity
    dX = X - Xs
    dY = Y - Ys
    dXdot = Xdot - Xsdot
    dYdot = Ydot - Ysdot
    
    # NL measurements
    rho = np.sqrt(dX**2 + dY**2)
    rho_dot = (dX * dXdot + dY * dYdot) / rho
    phi = np.arctan2(dY, dX)

    return np.array([[rho], [rho_dot], [phi]])

# 2.4.1 FUNCTION: determine visible tracking stations
def visible_stations(t, x):
    """
    determines which tracking stations can observe the spacecraft!
    uses parameters t (time in sec) and state vector x (4x1)
    returns array visible_idx, which contains indicies of visible stations (0 -> 11, ascending order)
    """
    # extract spacecraft position
    X, Xdot, Y, Ydot = np.asarray(x).reshape(4)

    # station positions at time t
    station_pos, station_vel = tracking_stations(t)

    # relative position from each station to spacecraft
    dX = X - station_pos[0, :]
    dY = Y - station_pos[1, :]

    # dot product of station position vector and relative position vector
    horizon_check = station_pos[0, :] * dX + station_pos[1, :] * dY

    # visible stations have a nonnegative dot product
    visible_idx = np.where(horizon_check >= 0)[0]

    return visible_idx

# 2.4.2 FUNCTION: stack noise-free measurements from visible stations
def stacked_measurements(t, x, visible_idx):
    """
    calculates and stacks noise-free measurements from visible stations!
    parameters are t (time in sec), state vector x (4x1), visible_idx
    returns h, a stacked measurement vector; 3N_visible x 1
    each visible station contributes [range, range rate, angle]
    """
    # if no stations are visible, return empty measurement vector
    if len(visible_idx) == 0:
        return np.empty((0, 1))
    # stack measurements vertically in ascending station order
    h = np.vstack([nonlinear_measurement(t, x, i) for i in visible_idx])
    return h

# LOADING TRUE PROCESS AND MEASUREMENT NOISE COVARIANCES
Q_true = np.loadtxt(data_path / "Qtrue.csv", delimiter=",")
R_true = np.loadtxt(data_path / "Rtrue.csv", delimiter=",")

# CONTINUOUS-TIME PROCESS-NOISE INPUT MATRIX (4x2)
Gamma = np.array([
    [0, 0],
    [1, 0],
    [0, 0],
    [0, 1]])

# EULERIZED DISCRETE-TIME PROCESS-NOISE INPUT MATRIX (4x2)
Omega = dt * Gamma

# FUNCTION: STACKED MEASUREMENT-NOISE COVARIANCE
def R_stacked(visible_idx):
    """
    constructs block-diagonal measurement-noise covariance
    with one R_true block per visible station
    returns R_k; 3*n_visible x 3*n_visible
    """
    n_visible = len(visible_idx)
    R_k = np.kron(np.eye(n_visible), R_true)
    return R_k
