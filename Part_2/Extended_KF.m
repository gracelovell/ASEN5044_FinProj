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
    % Function file nonlin_dynam is in this folder
    [~, x_out] = ode45(@(t, x) nonlin_dynam(mu, x), tspan, xhat_plus, options);
    
    % Extract the final state and transpose back to a column vector
    xhat_min = x_out(end, :)';
    % xhat_min = "x hat k+1 minus"
    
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
    F_k = eye(4) + delT * A_k;
    
    % Update covariance
    P_min = F_k * P_plus * F_k' + Om*Q_EKF*Om';
    % P_min = "P k+1 minus"
    
    % Measurement update/correction step for time k+1:
    
    y_curr = ydata{k+1}; % Extracts the 4x1 or 4x2 numeric matrix at step k
    
    % Check if any station is visible at this time step
    if isempty(y_curr) || all(isnan(y_curr(:)))
        xhat_plus = xhat_min;
        P_plus    = P_min;
    else
        
        num_vis = size(y_curr,2); % 1 or 2 visible stations
        m_k = 3 * num_vis; % 3 or 6 total measurement

        % Preallocate stacked vectors/matrices for this time step
        y_actual = zeros(m_k, 1);
        yhat_min = zeros(m_k, 1); % "y hat k+1 minus"
        H_kp1    = zeros(m_k, 4); % "H k+1"
        R_kp1    = kron(eye(num_vis), Rtrue); % 3x3 or 6x6 block-diagonal R
        
        for m = 1:num_vis
            idx = (3*(m-1) + 1):(3*m); % if m = 1 (1 stations visible), 
            % idx = 1:3. if m = 2 (2 visible), idx = 4:6
            y_actual(idx) = y_curr(1:3, m); % [rho; rhodot; phi] for station m
            st_id  = y_curr(4, m);   % Determine station ID
            
            % Get observer position/velocity for the stations we know
            % are visible
            Obs_x_pos_k = Obs_x_pos(st_id, k+1);
            Obs_x_vel_k = Obs_x_vel(st_id, k+1);
            Obs_y_pos_k = Obs_y_pos(st_id, k+1);
            Obs_y_vel_k = Obs_y_vel(st_id, k+1);

            % Compute predicted measurement and jacobian H
            % Function file nonin_meas is in this folder
            [yhat_min_m, H_m] = nonlin_meas(Obs_x_pos_k,Obs_x_vel_k,Obs_y_pos_k,Obs_y_vel_k,xhat_min);
            
            % Assign the predicted measurement for station m to 1:3 or 4:6
            % of yhat_min
            yhat_min(idx) = yhat_min_m;
            % Repeat for H
            H_kp1(idx,:) = H_m;
        end

        % Compute innovation
        e_y = y_actual - yhat_min;
        % Angle wrapping on phi, row 3 if 1 station, or rows 3 and 6 for 2 station cases
        for m = 1:num_vis
            phi_idx = 3*m; 
            e_y(phi_idx) = atan2(sin(e_y(phi_idx)), cos(e_y(phi_idx)));
        end

        % Innovation covariance at k+1
        S_kp1 = H_kp1 * P_min * H_kp1' + R_kp1;
        
        % Kalman gain at k+1
        K_kp1     = (P_min * H_kp1') / S_kp1;

        % Update estimate and covariance
        % "x hat k+1 plus"
        xhat_plus = xhat_min + K_kp1 * e_y;
        % "P k+1 plus"
        P_plus    = (eye(4) - K_kp1 * H_kp1) * P_min; 

    end
    % Store state estimate and covariance histories
    xhatHist(:, k+1) = xhat_plus;
    PHist(:, :, k+1) = P_plus;
end

%% Plot
figure
subplot(2,2,1)
plot(tvec,xhatHist(1,:))
title('Filtered X Position')
subplot(2,2,2)
plot(tvec,xhatHist(2,:))
title('Filtered X Velocity')
subplot(2,2,3)
plot(tvec,xhatHist(3,:))
title('Filtered Y Position')
subplot(2,2,4)
plot(tvec,xhatHist(4,:))
title('Filtered Y Velocity')

%% Next up: figure out how to initialize P, get simulated truth runs from Kate, do NEES and NIS, tune


% What has been done so far here:

% Initializing the EKF with an initial state estimate and state estimation
% error covariance. Use given initial state as initial estimate, and use
% Kate's error covariance.

% Computing the positions and velocities of the ground stations at all 
% times.

% The filter loop:
% Use ode45 to propagate the nonlinear dynamics just one time step forward
% from the initial estimate xhat0 (or from the latest estimate for the following 
% iterations, which is technically xhat k). I made a function file from 
% your nonlinear dyanmics function to call here. This gives us xhat_k+1.
% Then we have to use the current guess xhat k, instead of the
% nominal state, to compute the jacobian F tilde = I + delT*A tilde. 
% The distance to Earth r is a part of this, so we compute r and then 
% A tilde and F tilde. Then we can compute the new covariance P for time k+1 which
% is a function of F_tilde k, P k plus, Omega, and Q_EKF. Q_EKF is the
% filter process covariance which we will tune. For now I set it equal to
% Q_true, the real process covariance that we would not know if this was a
% real system. The ideal Q_EKF does not equal Q_true, but it might be a
% good place to start.
% Then the measurements must be simulated to compare to the real
% measurements, so we can compute the innovation. The current approach is
% to extract the visible stations from the real measurement, then simulate
% a measurement for those stations. Sometimes, there is one and sometimes
% there is 2, depending on the size of it, the size of yhat_min and H_kp1
% changes. This is handled by looping through the stations to build
% yhat_min and H_kp1. The innovation and Kalman gain are a different
% size depending on the number of visible stations. However, the matrix
% math works to ensure either size can be used to update P and xhat.

% In this code, I use the real data given by the prof to compare. In the
% monte carlo sims, I would use the truth data that kate simulated. The
% prof given data will not be used until the last part, Q6, after tuning.

% What does it mean to do 200 monte carlo runs? 
% Put filter loop in an outer loop from 1:200, and each time, generate a
% new set of "truth data" by running the  nonlinear dynamics and injecting
% new process noise. This is what Kate already did, so we will use her
% "truth data". Then simulate the measurement of this data, injecting
% sensor noise too. Kate did this. The measurements are what the filter 
% then accesses to
% compute the innovation. Then you collect the estimation errors and
% covariances at the end of each run. By estimation errors, I mean 
% e_x,k = truth state at k - estimated state at k = x_k - xhat k plus
% and
% e_y,k = actual measurement at k - filter's guess of measurement at k 
% = y_k - yhat k minus
% Then, the NEES and NIS tests are performed using these
% NEES: epsilon_x,k = e_x,k' * inv(P_k plus) * e_x,k
% NIS: epsilon_y,k = e_y,k' * inv(S_k) * e_y,k [FROM SLIDE 12, LEC 27]
% where S_k = H_k*P_k_minus*H_k' + R


%% Hadley notes
% need to make EKF into a function: run_EKF from 
% y_truth: noisy stacked measurements, 
% visible_history: list of observed station indices
% t_sim: time vector, N+1
% Q_KF: assumed process-noise covariance
% returns:
% delta_x_hat_minus
%delta_x_hat_plus
% P_minus
% P_plus
% x_hat_plus
% innovation_history
% S_history

% then:
% get truth data from kate: y_truth,visible_history, t_sim, and Q_KF
% then run EKF on data lof: y_data, vis_data, t_vec, Q_KF_final