clc
clear
close all

%% Given
measLabels = readmatrix("orb_determ_data_csv\measLabels.csv");
Qtrue = readmatrix("orb_determ_data_csv\Qtrue.csv");
Rtrue = readmatrix("orb_determ_data_csv\Rtrue.csv");
tvec = readmatrix("orb_determ_data_csv\tvec.csv");
load("orbitdeterm_finalproj_KFdata.mat")

mu = 398600; % [km^3/s^2]
r0 = 6678; % [km]
delT = 10; % [s]

%% Need to compare EKF and LKF to the same truth runs, get those from Kate

%% Step 1: Initialization
% EKF must be initialized with estimate of the total state and covariance

% ???? Use initial condition as initial state estimate?
xhat0_plus = [6678; 0; 0; r0*sqrt(mu/r0^3)];
% ???? How do I determine a good P_plus0?
P0_plus = eye(4);

%% Step 2: Set k=0
k = 0;

%% Step 3: Time update/prediction step for time k+1:

% Deterministic (no proc noise) nonlinear DT dyn fcn eval on xhatk_plus
% Approximate nonlinear DT fcn with Euler method
xhatkp1_min = xhatk_plus + delT * nonlin_dynam(mu,xhatk_plus);

% Update covariance
% Om = capital Omega, the DT Jacobian matrix for process noise
Om = [0 0; delT 0; 0 0; 0 delT]; % time invariant
Pkp1_min = Fk * Pk_plus * Fk' + Om;

%% Step 4: Measurement update/correction step for time k+1:

% Deterministic nonlinear FT measurement fcn eval on xhatk_plus
