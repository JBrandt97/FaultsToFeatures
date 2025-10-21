import pandas as pd
import numpy as np
import os
from typing import Tuple, Dict, Any
import matplotlib.pyplot as plt

# Define the vehicle 
def get_vehicle_parameters():
    return {
    'gear': 2,                       # Current gear
    'vehicle_mass': 2048,            # Vehicle mass in kg
    'inv_m': 0.00048828125,          # Inverse of vehicle mass (1/m)
    'inv_Iz': 0.00027210884353741496,# Inverse of yaw moment of inertia (1/Iz)
    'wr_I': 0.03333333333333333,     # Wheel rotational inertia
    'acoeff': 1.3457754,             # Distance from CG to front axle
    'bcoeff': 1.5222246,             # Distance from CG to rear axle
    'wheel_rad': 0.368,              # Wheel radius in meters
    'weight': 20090.88,              # Total vehicle weight in Newtons
    'Fzf': 10663.46993432636,        # Front axle normal force
    'Fzr': 9427.410065673641,        # Rear axle normal force
    'Cf': 156000.0,                  # Front cornering stiffness
    'mu': 0.97,                      # Front tire-road friction coefficient
    'Cf_rear': 422000.0,             # Rear cornering stiffness
    'mu_rear': 0.97,                 # Rear tire-road friction coefficient
    'mu_Fz': 9144.587763703432,      # Friction times normal force (possibly front or avg.)
    'gearRatios': [
        14.458851,
        9.260362,
        6.899013,
        5.518623,
        4.2938943,
        3.503841,
        2.937,
        2.326104,
        1.87968,
        1.756326
    ]
}

def extract_data(filename, vehicle_params):

    # Read the data
    bm_signals = pd.read_csv(filename)
    bm_signals.reset_index(drop=True, inplace=True)
    slice_start = 400
    slice_end = len(bm_signals) - 693
    bm_signals.head()

    # Extract relevant signals from experiment data
    t      =  bm_signals['timestamp'].iloc[slice_start:slice_end]
    r      =  bm_signals['yawRate'].iloc[slice_start:slice_end]
    v      =  bm_signals['Longitudinal Vel'].iloc[slice_start:slice_end]
    beta   =  bm_signals['Sideslip_gt'].iloc[slice_start:slice_end]
    wr     = (bm_signals['Wheel Speeds RL'].iloc[slice_start:slice_end] + \
            bm_signals['Wheel Speeds RR'].iloc[slice_start:slice_end]) / 2.0
    wr     = wr * vehicle_params["wheel_rad"] # Convert to m/s
    delta  =  bm_signals['Steer Angle FL'].iloc[slice_start:slice_end]
    torque =  bm_signals['Wheel Torque RL'].iloc[slice_start:slice_end]

    # Extract modified wheel speeds from the data
    wr_mod   = (bm_signals['Wheel Speeds RL_modified'].iloc[slice_start:slice_end] + \
                bm_signals['Wheel Speeds RR_modified'].iloc[slice_start:slice_end]) / 2.0
    wr_mod   = wr_mod * vehicle_params["wheel_rad"] # Convert to m/s

    # Define signals for easier visualization
    # signals = [t, r, v, beta, wr, delta, torque]
    # fig, axs = plt.subplots(1,6, figsize=(12, 6))  # optional figsize for better layout
    # for ii in range(6):
    #     axs[ii].plot(signals[0], signals[ii+1])

    # Write data in the state space form of the filter to simplify plotting
    K = len(t)
    X = np.zeros((4, K))
    U = np.zeros((2, K))
    Y = np.zeros((3, K))
    X[0,:] = r
    X[1,:] = v
    X[2,:] = beta
    X[3,:] = wr
    U[0,:] = delta
    U[1,:] = torque
    Y[0,:] = r # Measured r
    Y[1,:] = v       # Measured v
    Y[2,:] = wr_mod  # Measured and corrupted wr used int he experiments
    return t, K, X, U, Y, wr, wr_mod

# Fiala tire models
def fiala_slip_coupling(
    alpha: float, kappa: float, Cf: float, mu: float, Fz: float
) -> Tuple[float, float]:
    muFz = mu * Fz
    sigma_sl = np.arctan(3 * muFz / Cf)
    tan_alpha = np.tan(alpha)
    sum_squares_tanalpha_kappa = tan_alpha**2 + kappa**2
    sqrt_term = np.sqrt(sum_squares_tanalpha_kappa)
    sigma = np.maximum(sqrt_term, 1e-10)  # away from zero
    F_unsat = (
        Cf * sigma
        - Cf**2 / (3 * muFz) * sigma**2
        + Cf**3 / (27 * muFz**2) * sigma**3
    )
    F = np.where(np.abs(sigma) > sigma_sl, muFz, F_unsat)
    Fy = F * -tan_alpha / sigma
    Fx = F * kappa / sigma
    return Fy, Fx

def fiala_simple_coupling(
    alpha: float, Cf: float, mu: float, Fz: float, Fx: float = 0
) -> Tuple[float, float]:
    muFz = mu * Fz
    Fx_sat = np.sign(Fx) * np.minimum(np.abs(Fx), 0.999999 * muFz)
    Fx_sat = np.maximum(Fx_sat, -muFz * np.cos(alpha))
    eta = (muFz**2 - Fx_sat**2) ** 0.5 / muFz
    Fy_max = eta * muFz
    alpha_sl = np.arctan(3 * Fy_max / Cf)
    tan_alpha = np.tan(alpha)
    Fy = (
        -Cf * tan_alpha
        + Cf**2 / (3 * Fy_max) * tan_alpha * np.abs(tan_alpha)
        - Cf**3 / (27 * Fy_max**2) * tan_alpha**3
    )
    Fy_sat = -np.sign(alpha) * Fy_max
    Fy = np.where(np.abs(alpha) > alpha_sl, Fy_sat, Fy)
    return Fy, Fx_sat

# Tire forces
def get_forces(
    alphaf, alphar, kappar, Cf, mu, Fzf, Cf_rear, mu_rear, Fzr, Fxr=0
):
    # Fyf
    force_y_front, _ = fiala_simple_coupling(alphaf, Cf, mu, Fzf, Fx=0)
    # Fyr, Fxr
    force_y_rear, force_x_rear = fiala_slip_coupling(
        alphar, kappar, Cf_rear, mu_rear, Fzr
    )
    return force_y_front, force_x_rear, force_y_rear
    
# Continuous-time prediction model
def state_dot(
    state: np.array,
    control: np.array,
    params: Dict[str, Any],
) -> np.array:

    a = params["acoeff"]
    b = params["bcoeff"]
    inv_m = params["inv_m"]
    inv_Iz = params["inv_Iz"]
    inv_I = params["wr_I"]
    wheel_rad = params["wheel_rad"]
    gearRatios = params["gearRatios"]
    gear = params["gear"]

    r, v, beta, wr = state
    delta, torque_des = control
    v_min = np.array(1e-3)
    v = np.where(v > v_min, v, v_min)
    beta = np.where(v > v_min, beta, np.array(0.0))
    cos_beta, sin_beta = np.cos(beta), np.sin(beta)
    v_cos_beta = v * cos_beta
    v_sin_beta = v * sin_beta

    alphaf = np.arctan2(v_sin_beta + a * r, v_cos_beta) - delta
    alphar = np.arctan2(v_sin_beta - b * r, v_cos_beta)
    kappar = (wr - v_cos_beta) / v_cos_beta
    Fxr = torque_des / wheel_rad
    Fyf, Fxr, Fyr = get_forces(
        alphaf,
        alphar,
        kappar,
        params["Cf"],
        params["mu"],
        params["Fzf"],
        params["Cf_rear"],
        params["mu_rear"],
        params["Fzr"],
        Fxr,
    )
    gear_engine = gearRatios[gear - 1] * torque_des

    r_dot = (a * Fyf * np.cos(delta) - b * Fyr) * inv_Iz
    v_dot = (-np.sin(delta - beta) * Fyf + cos_beta * Fxr + sin_beta * Fyr) * inv_m
    beta_dot = -r + (np.cos(delta - beta) * Fyf - 
                    sin_beta * Fxr + cos_beta * Fyr) * inv_m / v
    wr_dot = wheel_rad * (gear_engine - wheel_rad * Fxr) * inv_I
    state_dot = np.array([r_dot, v_dot, beta_dot, wr_dot])
    return state_dot

# Define prediction model for the filter
def predict(x, u, h):
    return x  + h * state_dot(x, u, vehicle_params)

if __name__ == "__main__":

    save_path = "kf_baseline/sideslip_estimates.png"

    # Get the vehicle parameters
    vehicle_params = get_vehicle_parameters()

    # Extract the data from the experent file
    t, K, X, U, Y, wr, wr_mod = extract_data("bm_signals.csv", vehicle_params)

    # Process noise and initial conditions
    h = 1/62.5
    Q = np.diag(np.array([0.01, 0.1, 0.001, 0.1])**2)
    R = np.diag([0.01, 0.01, 0.01])**2
    m = np.zeros((4,    K))
    P = np.zeros((4, 4, K))

    # Measurement model
    C = np.zeros((3,4))
    C[0,0] = 1
    C[1,1] = 1
    C[2,3] = 1

    # Prior
    m[:,0]   = X[:,0]
    P[:,:,0] = 0.1* np.diag([1.0, 1.0, 0.01, 1.0])

    L = m.shape[0]

    for k in range(K):
        # Perform CKF prediction
        if (k > 0):
            mkm1    = m[  :,k-1]
            Pkm1    = P[:,:,k-1]
            Lkm1    = np.linalg.cholesky(Pkm1)
            Xcalkm1 = np.sqrt(L) * np.hstack((Lkm1, -Lkm1))
            Xcalk   = np.zeros_like(Xcalkm1)
            for ii in range(2*L):
                Xcalk[:,ii] = predict(mkm1 + Xcalkm1[:,ii], U[:,k-1], h)
            
            # Mean propagation
            m_pred = np.sum(Xcalk / (2*L), axis=1)
            X_pred = np.zeros_like(Xcalk)

            # Covariance propagation
            for ii in range(2*L):
                X_pred[:,ii] = Xcalk[:,ii] - m_pred
            m[:,k]   = m_pred
            P[:,:,k] = (X_pred @ X_pred.T) / (2*L) + Q
        
        # Perform a linear KF update in the measurements
        Sk  = C @ P[:,:,k] @ C.T + R
        err = Y[:,k] - C @ m[:,k]
        Kk  = P[:,:,k] @ C.T @ np.linalg.inv(Sk)
        Pnew = (np.eye(4) - Kk @ C) @ P[:,:,k]
        mnew = m[:,k] + Kk @ err

        # Externalize
        P[:,:,k] = (Pnew + Pnew.T)/2
        m[:,k]   = mnew
    
    # Copute error metrics
    err_kf = X[2, :] - m[2,:]
    print(f'Sideslip TARMSE (KF)    | {np.mean(np.abs(err_kf)):2.3f}')
    print(f'Sideslip MAXABSERR (KF) | {np.max(np.abs(err_kf)):2.3f}')
    
    # Visualize result
    fig, axs = plt.subplots(1, 2, figsize=(12, 6)) 
    axs[0].plot(t, wr, label='True', color='blue', linewidth=2)
    axs[0].plot(t, wr_mod, label='Disturbed', color='red', linewidth=2)
    axs[0].legend()
    axs[0].set_title("True and disturbed average read wheel speeds")
    axs[1].plot(t, X[2, :], label='GT', color='blue', linewidth=2)
    axs[1].plot(t, m[2, :], label='Estimate', color='red', linewidth=2)
    axs[1].legend()
    axs[1].set_title("Side slip angle reconstruction")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close(fig)
