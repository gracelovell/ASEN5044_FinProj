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

%% Need to compare EKF and LKF to the same truth runs, get those from Kate

%% Initialization for Dynamics
% EKF must be initialized with estimate of the total state and covariance

% ???? Use initial condition as initial state estimate?
xhat0_plus = [6678; 0; 0; r0*sqrt(mu/r0^3)];
% ???? How do I determine a good P_plus0?
P0_plus = eye(4);

% Initialize for loop
xhat_plus = xhat0_plus;
P_plus = P0_plus;

% Length of time vector
tlength = length(tvec)-1;

% Initialize history matrices
xhatHist = zeros(4, tlength);
PHist = zeros(4, 4, tlength);

% Time invariant matrices
% Define guess for Q_EKF, will tune later
% Try using Q_EKF = Qtrue
Q_EKF = Qtrue;

% Om = capital Omega, the DT Jacobian matrix for process noise
Om = [0 0; delT 0; 0 0; 0 delT]; % time invariant

options = odeset('RelTol', 1e-10, 'AbsTol', 1e-12);

%% Initialization for Measurements

% Simulate observer positions and locations, known at all times
Obs_x_pos = zeros(12, length(tvec)); % vector to hold observer X positions
Obs_x_vel = zeros(12, length(tvec)); % vector to hold observer X velocities
Obs_y_pos = zeros(12, length(tvec)); % vector to hold observer Y positions
Obs_y_vel = zeros(12, length(tvec)); % vector to hold observer Y velocities

theta_0 = zeros(12, 1); % vector to hold initial theta for each observer
for i = 1:12
    theta_0(i) = (i - 1)*pi/6;
    Obs_x_pos(i, :) = Re*cos(theta_0(i) + we*tvec);
    Obs_y_pos(i, :) = Re*sin(theta_0(i) + we*tvec);
    Obs_x_vel(i, :) = -we* Obs_y_pos(i, :);
    Obs_y_vel(i, :) = we * Obs_x_pos(i, :);
end

%% Predict and Correct

for k = 1:tlength
    t_k = tvec(k);
    t_kp1 = tvec(k+1);

    % Time update/prediction step for time k+1:
    % Deterministic (no proc noise) nonlinear DT dyn fcn eval on xhat_plus
    % Use ode45 to propagate kust 1 timestep forward
    
    % Define the single-step time span
    tspan = [t_k, t_kp1];
    
    % Propagate the nonlinear dynamics from xhat_k_plus
    [~, x_out] = ode45(@(t, x) nonlin_dynam(mu, x), tspan, xhat_plus, options);
    
    % Extract the final state and transpose back to a column vector
    xhat_min = x_out(end, :)';
    
    % Update estimation error covariance
    
    % Compute current best guess for r
    r = sqrt(xhat_plus(1)^2 + xhat_plus(3)^2);
    
    % A_k = "A tilde k", evaluated at current best guess, not xnom
    A_k21 = -mu/r^3 + 3*mu*xhat_plus(1)^2/r^5;
    A_k23 = 3*mu*xhat_plus(1)*xhat_plus(3)/r^5;
    A_k43 = -mu/r^3 + 3*mu*xhat_plus(3)^2/r^5;
    A_k = [0 1 0 0;
             A_k21 0 A_k23 0;
             0 0 0 1;
             A_k23 0 A_k43 0];
    
    % F_k = "F tilde k"
    F_k = expm(delT * A_k);
    
    % Update covariance
    P_min = F_k * P_plus * F_k' + Om*Q_EKF*Om';
    
    % Measurement update/correction step for time k+1:
    
    y_curr = ydata{k+1}; % Extracts the 4x1 or 4x2 numeric matrix at step k
    
    % Check if any station is visible at this time step
    if isempty(y_curr) || all(isnan(y_curr(:)))
        xhat_plus = xhat_min;
        P_plus    = P_min;
    else
        % Start sequential update from the predicted prior
        xhat_temp = xhat_min;
        P_temp    = P_min;
        
        % Determine if 1 or 2 stations are visible
        num_vis = size(y_curr, 2);
        
        for m = 1:num_vis
            y_actual = y_curr(1:3, m); % [rho; rhodot; phi] for station m
            st_id  = y_curr(4, m);   % Determine station ID
            
            % Get observer position/velocity for the stations we know
            % are visible
            Obs_x_pos_k = Obs_x_pos(st_id, k+1);
            Obs_x_vel_k = Obs_x_vel(st_id, k+1);
            Obs_y_pos_k = Obs_y_pos(st_id, k+1);
            Obs_y_vel_k = Obs_y_vel(st_id, k+1);

            % Compute predicted measurement h(xhat_temp)
            [yhat_min, H_k] = nonlin_meas(Obs_x_pos_k,Obs_x_vel_k,Obs_y_pos_k,Obs_y_vel_k,xhat_temp);

            % Compute innovation with angle wrapping on phi
            e_y = y_actual - yhat_min;
            e_y(3) = atan2(sin(e_y(3)), cos(e_y(3)));

            % Update kalman gain
            K_k = (P_temp * H_k') / (H_k * P_temp * H_k' + Rtrue);
            % ???? Do we get to use Rtrue?
            
            % Update state estimate
            xhat_temp = xhat_temp + K_k * e_y;
            
            % Update covariance
            P_temp = (eye(4) - K_k*H_k)*P_temp;
        end
        
        xhat_plus = xhat_temp;
        P_plus    = P_temp;
    end

    % Store state estimate and covariance histories
    xhatHist(:, k) = xhat_plus;
    PHist(:, :, k) = P_plus;
end

%% Plot
figure
subplot(2,2,1)
plot(tvec(2:end),xhatHist(1,:))
title('Filtered X Position')
subplot(2,2,2)
plot(tvec(2:end),xhatHist(2,:))
title('Filtered X Velocity')
subplot(2,2,3)
plot(tvec(2:end),xhatHist(3,:))
title('Filtered Y Position')
subplot(2,2,4)
plot(tvec(2:end),xhatHist(4,:))
title('Filtered Y Velocity')

%% Next up: figure out how to initialize P, get simulated truth runs from Kate, do NEES and NIS, tune