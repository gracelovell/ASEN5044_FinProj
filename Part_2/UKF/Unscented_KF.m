clc
clear
close all

%% Given
measLabels = readmatrix("orb_determ_data_csv\measLabels.csv");
Qtrue = readmatrix("orb_determ_data_csv\Qtrue.csv");
Rtrue = readmatrix("orb_determ_data_csv\Rtrue.csv");
tvec = readmatrix("orb_determ_data_csv\tvec.csv");
load("orbitdeterm_finalproj_KFdata.mat")

mu = 398600; % [km^3/s^2] gravitational parameter for Earth
r0 = 6678; % [km] initial/nominal spacecraft distance to Earth's center
Re = 6378; % [km] radius of Earth
we = 2*pi/86400; % [rad/s] % rotation rate of Earth
delT = 10; % [s] % time step for filter

%% Initialize

% Use initial condition as initial state estimate
xhat0_plus = [6678; 0; 0; r0*sqrt(mu/r0^3)];
% Used same covariance as Kate for LKF
P0_plus = diag([1,1e-6,1,1e-6]);

% Initialize for loop
xhat_plus = xhat0_plus;
P_plus = P0_plus;
% xhat_plus = "x hat k plus"
% P_plus = "P k plus"

% Length of time vector
tlength = length(tvec)-1;

% Initialize history matrices
xhatHist = zeros(4, tlength);
PHist = zeros(4, 4, tlength);
xhatHist(:,1) = xhat_plus;
PHist(:,:,1) = P_plus;

% Time invariant matrices
% Define guess for Q_UKF, will tune later
% Try using Q_UKF = Qtrue
Q_UKF = Qtrue;

% Om = capital Omega, the DT Jacobian matrix for process noise
Om = [0 0; delT 0; 0 0; 0 delT]; % time invariant

% Set options for ode45
options = odeset('RelTol', 1e-10, 'AbsTol', 1e-12);

% Initialize matrix of sigma points
n = numel(xhat_plus); % number of states
num_sig = 2*n + 1;
chi_k = zeros(n,num_sig);
chi_kp1 = zeros(n,num_sig);

% Define parameters for other sigma points
alpha = 10;
kappa = 0;
lambda = alpha^2 * (n + kappa) - n;
beta = 2;

% Weights for sigma points in mean computation
w_m = zeros(num_sig,1);
w_m(1) = lambda/(n + lambda);
w_m(2:end) = 1/(2*(n + lambda));

% Weights for sigma points in covariance computation
w_c = w_m;
w_c(1) = w_m(1) + (1 - alpha^2 + beta);

%% UKF Loop

for k = 1:tlength
    t_k = tvec(k);
    t_kp1 = tvec(k+1);

    % Given "xhat_k plus" and "P_k plus", find S_k and generate 2n+1 sigma pts:
    S_k = chol(P_plus);
    
    % Center sigma point/mean = current best estimate
    chi0_k = xhat_plus;
    chi_k(:,1) = chi0_k;
    
    % Compute other sigma points
    for i = 1:n
        chi_k(:,i) = xhat_plus + sqrt(n+lambda) * S_k(i,:)';
        chi_k(:,i+n) = xhat_plus - sqrt(n+lambda) * S_k(i,:)';
    end

    % Time update/prediction step for time k+1:

    % Deterministic (no proc noise) nonlinear DT dyn fcn eval on each sigma
    % point. Use ode45 to propagate just 1 timestep forward
    
    % Define the single-step time span
    tspan = [t_k, t_kp1];

    % Propagate the nonlinear dynamics from chi_k
    [~, chi_out] = ode45(@(t, chi_column) nonlin_dynam_UKF(mu, chi_column, n, num_sig), tspan, chi_k(:), options);
    
    % Extract the final state and reshape back into n x num_sig matrix
    chi_bar_kp1 = reshape(chi_out(end, :).', n , num_sig);

    % Weighted sum of resultant sigma points to get predicted mean and
    % covariance
    % Intermediate value before sum:
    xhat_min = 0;
    % Sum:
    for i = 1:num_sig
        xhat_min = xhat_min + w_m(i) * chi_bar_kp1(:,i);
    end
    
    % Intermediate value before sum:
    P_min = Q_UKF;
    % Sum:
    for i = 1:num_sig
        P_min = P_min + w_c(i) * (chi_bar_kp1 - xhat_min) * (chi_bar_kp1 - xhat_min)';
    end

    % Measurement update step at time k+1

    % Given "xhat_k+1 minus" and "P_k+1 minus", find S_k+1 and generate new
    % 2n+1 sigma pts:
    
    S_kp1 = chol(P_min);

    % Center sigma point/mean = current best estimate
    chi0_kp1 = xhat_min;
    chi_kp1(:,1) = chi0_kp1;
    
    % Compute other sigma points
    for i = 1:n
        chi_kp1(:,i) = xhat_min + sqrt(n+lambda) * S_kp1(i,:)';
        chi_kp1(:,i+n) = xhat_min - sqrt(n+lambda) * S_kp1(i,:)';
    end

    

end