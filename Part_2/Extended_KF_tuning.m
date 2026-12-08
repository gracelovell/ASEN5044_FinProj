clc
clear
close all

%% Given
%measLabels = readmatrix("orb_determ_data_csv\measLabels.csv");
Qtrue = readmatrix("orb_determ_data_csv\Qtrue.csv");
Rtrue = readmatrix("orb_determ_data_csv\Rtrue.csv");
tvec = readmatrix("orb_determ_data_csv\tvec.csv");

%load("q4_truth_runs_544.mat"); 
load("q4_truth_runs_1400.mat");

mu = 398600; % [km^3/s^2] gravitational parameter for Earth
r0 = 6678; % [km] initial/nominal spacecraft distance to Earth's center
Re = 6378; % [km] radius of Earth
we = 2*pi/86400; % [rad/s] % rotation rate of Earth


%% Initialization for Dynamics
% EKF must be initialized with estimate of the total state and covariance
x0 = [6678;0;0; r0*sqrt(mu/r0^3)];
perturb_x0 = [0; 0; 0; 0];
xhat0_plus = x0 + perturb_x0;
%Qtrue = 1e4*Qtrue; %Q_EKF

%% Evaluate with NEES/NIS 
[nees, nis, ~, nees_avg, nees_lower, nees_upper, nis_avg, nis_lower, nis_upper, nis_expected, M_k, d_k] = evaluate_MC_EKF(x_truth, tvec, Qtrue, 0.05, xhat0_plus, Rtrue, ydata);

%% Calculate Percent of time NEES exits Bounds
% Calculate the percentage of epochs outside the NEES confidence bounds
neesOutsideBounds = (nees_avg < nees_lower) | (nees_avg > nees_upper);
neesExitPercent = 100 * mean(neesOutsideBounds, 'omitnan');
fprintf('NEES outside bounds: %.2f%%\n', neesExitPercent);

%% Calculate Percent of time NIS exits Bounds
% Calculate the percentage of epochs outside the NIS confidence bounds
valid_epochs = ~isnan(nis_avg);
nisOutsideBounds = (nis_avg(valid_epochs) < nis_lower(valid_epochs)) | (nis_avg(valid_epochs) > nis_upper(valid_epochs));
nisExitPercent = 100 * mean(nisOutsideBounds);
fprintf('NIS outside bounds: %.2f%%\n', nisExitPercent);

%% Plots for a single typical simulation instance (run 139): Noisy ground truth with EKF estimate
% compute ekf for run 139
[xhatHist, P_min, P_plus, innovation, S_hist, innovation_val, P_hist, y_vis] = run_EKF(xhat0_plus, ydata(139, :), tvec, Qtrue, Rtrue);


% extract truth values
x_pos = squeeze(x_truth(139, 1, :));
x_vel = squeeze(x_truth(139, 2, :));
y_pos = squeeze(x_truth(139, 3, :));
y_vel = squeeze(x_truth(139, 4, :));

% define time vector in minutes
t_1400 = 0:10:14000;
t_min = t_1400 / 60;

% plot noisy simulated ground truth states with EKF estimate
figure(1)
title("Typical 1400-step run (run 139): true states and EKF estimates")

% plot noisy simulated ground truth with EKF estimate for x position
subplot(2, 2, 1)
plot(t_min, x_pos, linewidth = 1.5)
hold on
plot(t_min, xhatHist(1, :), "--")
ylabel("X(km)")
xlabel("Time (min)")
legend("Truth", "EKF estimate")

% plot noisy simulated ground truth with EKF estimate for x velocity
subplot(2, 2, 2)
plot(t_min, x_vel, linewidth = 1.5)
hold on
plot(t_min, xhatHist(2, :), "--")
ylabel("X dot (km/s)")
xlabel("Time (min)")
legend("Truth", "EKF estimate")

% plot noisy simulated ground truth with EKF estimate for y position
subplot(2, 2, 3)
plot(t_min, y_pos, linewidth = 1.5)
hold on
plot(t_min, xhatHist(3, :), "--")
ylabel("Y (km)")
xlabel("Time (min)")
legend("Truth", "EKF estimate")

% plot noisy simulated ground truth with EKF estimate for y velocity
subplot(2, 2, 4)
plot(t_min, y_vel, linewidth = 1.5)
hold on
plot(t_min, xhatHist(4, :), "--")
ylabel("Y dot (km/s)")
xlabel("Time (min)")
legend("Truth", "EKF estimate")

%% Plots for a single typical simulation instance (run 139): Noisy simulated measurements

% Extract measurements for station 1 and station 2 across time steps
rho_1 = squeeze(y_vis(1, 1, :));
rhodot_1 = squeeze(y_vis(2, 1, :));
phi_1 = squeeze(y_vis(3, 1, :));
id_1 = squeeze(y_vis(4, 1, :));

rho_2 = squeeze(y_vis(1, 2, :));
rhodot_2 = squeeze(y_vis(2, 2, :));
phi_2 = squeeze(y_vis(3, 2, :));
id_2 = squeeze(y_vis(4, 2, :));

% concentrate detections into a single vecor
t_all = [t_min(:); t_min(:)];
rho = [rho_1(:); rho_2(:)];
rhodot = [rhodot_1(:); rhodot_2(:)];
phi = [phi_1(:); phi_2(:)];
id = [id_1(:); id_2(:)];

% define plot colors for each station
colors = lines(12);

figure(2)
for i = 1:12
    idx = (id == i); % ignore nan vals
    
    % plot noisy rho measurements   
    subplot(3, 1, 1)
    hold on
    scatter(t_all(idx), rho(idx), 12, colors(i, :), 'DisplayName', sprintf('Station %d', i));

    % plot noisy rhodot measurements
    subplot(3, 1, 2)
    hold on
    scatter(t_all(idx), rhodot(idx), 12, colors(i, :), 'DisplayName', sprintf('Station %d', i));

    % plot noisy phi measurements
    subplot(3, 1, 3)
    hold on
    scatter(t_all(idx), phi(idx), 12, colors(i, :), 'DisplayName', sprintf('Station %d', i));
end

% Label plots
subplot(3, 1, 1)
ylabel("\rho (km)")
legend('NumColumns', 2)

subplot(3, 1, 2)
ylabel("\rho dot (km/s)")

subplot(3, 1, 3)
ylabel("\phi (rad)")
xlabel("Time (min)")

%% Plots for a single typical simulation instance (run 139): EKF state estimation errors with 2 sigma bounds
% calculate errors and sigma bounds
sigma = zeros(4, length(tvec));
% unpack error bounds from P_hist
for i = 1:length(tvec)
    sigma(:, i) = sqrt(diag(P_hist(:, :, i)));
end
%sigma = sqrt(diag(P_plus));
e_x = squeeze(x_truth(139, :, :)) - xhatHist; % position error for typical run

% errors for a typical run with 2sigma bounds
figure(3)

% plot ekf errors and bounds for x position
subplot(2,2,1)
plot(t_min,e_x(1, :))
hold on
plot(t_min, 2*sigma(1, :), "--", 'Color', 'r')
plot(t_min, -2*sigma(1, :), "--", 'Color', 'r')
xlabel("Time (min)")
ylabel("X error (km)")
title('X Position Error')

% plot ekf errors and bounds for x velocity
subplot(2,2,2)
plot(t_min, e_x(2, :))
hold on
plot(t_min, 2*sigma(2, :), "--", 'Color', 'r')
plot(t_min, -2*sigma(2, :), "--", 'Color', 'r')
xlabel("Time (min)")
ylabel("X dot error (km/s)")
title('X Velocity Error')

% plot ekf errors and bounds for y position
subplot(2,2,3)
plot(t_min, e_x(3, :))
hold on
plot(t_min, 2*sigma(3, :), "--", 'Color', 'r')
plot(t_min, -2*sigma(3, :), "--", 'Color', 'r')
xlabel("Time (min)")
ylabel("Y error (km)")
title('Y Position Error')

% plot ekf errors and bounds for y velocity
subplot(2,2,4)
plot(t_min, e_x(4, :))
hold on
plot(t_min, 2*sigma(4, :), "--", 'Color', 'r')
plot(t_min, -2*sigma(4, :), "--", 'Color', 'r')
xlabel("Time (min)")
ylabel("Y dot error (km/s)")
title('Y Velocity Error')

%% NESS Plots: Static points from all monte carlo simulations vs time compared to average NEES with bounds

figure(4)
T_mat = repmat(t_min, size(nees, 1), 1); % 200x 1401 time matrix
scatter(T_mat(:), nees(:))
hold on
plot(t_min, nees_avg)
yline(nees_upper)
yline(nees_lower)
xlabel("Time (min)")
ylabel("NEES (\epsilon_x)")
legend("Individual Runs", "Average NEES", "95% Bounds")
title("Monte Carlo NEES Consistency Test")

%% NIS Plots: Static points from all monte carlo simulations vs time compared to average NIS with bounds

figure(5)
T_mat = repmat(t_min, size(nis, 1), 1);
scatter(T_mat(:), nis(:))
hold on
plot(t_min, nis_avg')
plot(t_min, nis_lower')
plot(t_min, nis_upper')
legend("Individual Runs", "Average NIS", "95% Bounds")
xlabel("Time (min)")
ylabel("NIS (\epsilon_y)")
title("Monte Carlo NIS Consistency Test")


%% Question 6: Implement EKF to estimate state trajectory for observation data log on canvas
% Q_EKF, P0+, and perturb_x0 remain the same
% Load observation data
load("C:\Users\itsha\OneDrive\Documents\GitHub\ASEN5044_FinProj\Part_2\orbitdeterm_finalproj_KFdata.mat")
t_min = tvec/60;
[xhatHist, ~,P_plus, ~, ~, ~, P_hist] = run_EKF(xhat0_plus, ydata, tvec, Qtrue, Rtrue);


%% Plot Estimated States and 2 Sigma Bounds 
% plot EKF estimate with error bounds

sigma = zeros(4, length(tvec));
% unpack error bounds from P_hist
for i = 1:length(tvec)
    sigma(:, i) = sqrt(diag(P_hist(:, :, i)));
end

figure(6)
% plot EKF estimate for x position
subplot(1, 2, 1)
plot(t_min, xhatHist(1, :))
ylabel("X(km)")
xlabel("Time (min)")
title("EKF Estimate for X")

% plot error bounds for x position
subplot(1, 2, 2)
plot(t_min, 2*sigma(1, :),'r' )
hold on
plot(t_min, -2*sigma(1, :),'r' )
ylabel("+- 2 sigma bounds (km)")
xlabel("Time (min)")
title("Error Bounds for X")

figure(7)
% plot EKF estimate for x velocity
subplot(1, 2, 1)
plot(t_min, xhatHist(2, :))
ylabel("X dot (km/s)")
xlabel("Time (min)")
title("EKF Estimate for X dot ")

% plot error bounds for x position
subplot(1, 2, 2)
plot(t_min, 2*sigma(2, :),'r' )
hold on
plot(t_min, -2*sigma(2, :),'r' )
ylabel("+- 2 sigma bounds (km/s)")
xlabel("Time (min)")
title("Error Bounds for X Dot")

figure(8)
% plot EKF estimate for y position
subplot(1, 2, 1)
plot(t_min, xhatHist(3, :))
ylabel("Y (km)")
xlabel("Time (min)")
title("EKF Estimate for Y")

% plot error bounds for y position
subplot(1, 2, 2)
plot(t_min, 2*sigma(3, :),'r' )
hold on
plot(t_min, -2*sigma(3, :),'r' )
ylabel("+- 2 sigma bounds (km)")
xlabel("Time (min)")
title("Error Bounds for Y")

figure(9)
% plot EKF estimate for y velocity
subplot(1, 2, 1)
plot(t_min, xhatHist(4, :))
ylabel("Y dot (km/s)")
xlabel("Time (min)")
title("EKF Estimate for Y dot ")

% plot error bounds for x position
subplot(1, 2, 2)
plot(t_min, 2*sigma(4, :),'r' )
hold on
plot(t_min, -2*sigma(4, :),'r' )
ylabel("+- 2 sigma bounds (km/s)")
xlabel("Time (min)")
title("Error Bounds for Y Dot")

%% LOCAL FUNCTIONS
%% EKF
function[xhatHist, P_min, P_plus, innovation, S_hist, innovation_val, PHist, y_vis] = run_EKF(xhat0_plus, ydata, tvec, Qtrue, Rtrue)
    delT = 10; % [s] % time step for filter
    mu = 398600; % [km^3/s^2] gravitational parameter for Earth
    r0 = 6678; % [km] initial/nominal spacecraft distance to Earth's center
    Re = 6378; % [km] radius of Earth
    we = 2*pi/86400; % [rad/s] % rotation rate of Earth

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
    % store innovations and covariances
    innovation = zeros(length(tvec), 1); % array to indicate if innovation is computed
    S_hist = cell(length(innovation), 1);
    innovation_val = cell(length(innovation), 1);

    % store [rho; rhodot; phi; station id] 4 (rho, rhodot, phi, id) x 2
    % (max vis stations) x lengtht
    y_vis = nan(4, 2, length(tvec));

    for k = 1:tlength
        t_k = tvec(k);
        t_kp1 = tvec(k+1);
    
        % Time update/prediction step for time k+1:
        % Deterministic (no proc noise) nonlinear DT dyn fcn eval on xhat_plus
        % Use ode45 to propagate just 1 timestep forward
        
        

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
    
        y_curr = ydata{k+1}; % Extracts the 4x1 or 4x2 numeric matrix at step k %%%%%%%%%%%%%%%%%%%%%% changed from k+1 to k %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        
        % Check if any station is visible at this time step
        if isempty(y_curr) || all(isnan(y_curr(:)))
            xhat_plus = xhat_min;
            P_plus    = P_min;
        %    innovation(k) = 0;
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
                
                y_vis(:, m, k+1) = [y_actual(idx); st_id];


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
            

            % Store innovation for NIS
            innovation(k+1) = 1;
            innovation_val{k+1, :} = e_y;
            S_hist{k+1, :} = S_kp1;
        end
        
        % Store state estimate and covariance histories
        xhatHist(:, k+1) = xhat_plus;
        PHist(:, :, k+1) = P_plus;
    end
end

%% Monte Carlo NEES/NIS Evaluation
function[nees, nis, measurement_dims, nees_avg, nees_lower, nees_upper, nis_avg, nis_lower, nis_upper, nis_expected, M_k, d_k] = evaluate_MC_EKF(x_truth, t_mc, Qtrue, alpha, xhat0_plus, Rtrue, ydata)

M_run = size(ydata, 1);
N_mc = length(t_mc) - 1;

% Allocate storage for NEES and NIS
nees = nan(M_run, N_mc+1);
nis = nan(size(nees));

% number of measurement components per realization
measurement_dims = zeros(M_run, N_mc +1);

for j = 1:M_run
    % run EKF for jth realization
    [xhatHist, P_min, P_plus, innovation, S_hist, innovation_val, P_hist] = run_EKF(xhat0_plus, ydata(j, :), t_mc, Qtrue, Rtrue);

    % calculate error
    x_truth_j = squeeze(x_truth(j, :, :)); % extract x_truth for time j
    e_j = x_truth_j - xhatHist;

    for k = 1:N_mc+1
        e_jk = e_j(:, k);
        P_k = P_hist(:, :, k);
        nees(j, k) = e_jk' *(P_k\e_jk);
    end


    % NIS: Only use Epochs where station is observable
    for k = 1:N_mc+1
        if innovation(k) == 1
            nu_k = innovation_val{k, :};
            S_k = S_hist{k, :};
            nis(j, k) = nu_k' * inv(S_k) * nu_k;
            measurement_dims(j, k) = length(nu_k);

        end
    end 

end

% Average NEES and Confidence Bounds
nees_avg = mean(nees, 1);
nees_lower = chi2inv(alpha/2, M_run*4)./M_run;
nees_upper = chi2inv(1 - alpha/2, M_run*4)./ M_run;

% Average NIS and Time-Varying Confidence Bounds
M_k = sum(~isnan(nis), 1); % number of runs with valid measurements
d_k = sum(measurement_dims, 1);

nis_avg = nan(N_mc+1, 1);
nis_lower = nan(N_mc+1, 1);
nis_upper = nan(N_mc+1, 1);
nis_expected = nan(N_mc+1, 1);

    for i = 1:N_mc + 1
        if M_k(i) > 0
            nis_avg(i) = mean(nis(:, i), 'omitnan');
            nis_lower(i) = chi2inv(alpha/2, d_k(i)) / M_k(i);
            nis_upper(i) = chi2inv(1 - alpha/2, d_k(i)) / M_k(i);
            nis_expected(i) = d_k(i) / M_k(i);
        end
    end

end
