clc
clear
close all

%% Given
measLabels = readmatrix("orb_determ_data_csv\measLabels.csv");
Qtrue = readmatrix("orb_determ_data_csv\Qtrue.csv");
Rtrue = readmatrix("orb_determ_data_csv\Rtrue.csv");
load("q4_truth_runs_1400.mat")

mu = 398600; % [km^3/s^2] gravitational parameter for Earth
r0 = 6678; % [km] initial/nominal spacecraft distance to Earth's center
Re = 6378; % [km] radius of Earth
we = 2*pi/86400; % [rad/s] % rotation rate of Earth
delT = 10; % [s] % time step for filter

% Time invariant matrices

% Define guess for Q_UKF
Q_UKF = Qtrue;

% Om = capital Omega, the DT Jacobian matrix for process noise
Om = [0 0; delT 0; 0 0; 0 delT]; % time invariant

% Set number of runs to 50 for tuning
M = 200;

%% Initialize

% Use initial condition as initial state estimate
xhat0_plus = [6678; 0; 0; r0*sqrt(mu/r0^3)];
% Used same covariance as Kate for LKF
P0_plus = diag([1,1e-6,1,1e-6]);
xhat_plus = xhat0_plus; % "x hat k plus"
P_plus = P0_plus; % "P k plus"

% Length of time vector
tlength = length(tvec)-1;

% Initialize history matrices
xhatHist = zeros(M,4, length(tvec));
PHist = zeros(M,4, 4, length(tvec));
% 2 Sigma bounds
twoSigma = zeros(M,4, length(tvec));
% Number of measurements
mHist = zeros(M,length(tvec));

% Set options for ode45
options = odeset('RelTol', 1e-10, 'AbsTol', 1e-12);

% Initialize error and NEES and NIS quantities
e_x_j = zeros(4, length(tvec));
nees = NaN(4, length(tvec));
e_x = zeros(M,4,length(tvec));
nis = NaN(M,length(tvec)); 
nis_per_dim = NaN(M,length(tvec)); % normalized by number of measurements

%% Sigma Point Initialization

n = numel(xhat_plus); % number of states
num_sig = 2*n + 1;
chi_k = zeros(n,num_sig);
chi_kp1 = zeros(n,num_sig);

% Define parameters for other sigma points
alpha = 1;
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

%% Compute station positions and velocities

% Observer positions and velocities, known at all times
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

%% UKF Loop

for j = 1:M
    % Reset values to initial guess
    xhat_plus = xhat0_plus; % "x hat k plus"
    P_plus = P0_plus; % "P k plus"

    xhatHist(j, :, 1)    = xhat0_plus;
    PHist(j, :, :, 1)    = P0_plus;

    
    % Compute initial error and NEES for run j
    e_x_j(:,1) = squeeze(x_truth(j,:,1))' - xhat_plus;
    nees(j,1)  = (e_x_j(:,1)' / P_plus) * e_x_j(:,1);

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
            chi_k(:,i+1) = xhat_plus + sqrt(n+lambda) * S_k(i,:)';
            chi_k(:,i+n+1) = xhat_plus - sqrt(n+lambda) * S_k(i,:)';
        end
    
        % Time update/prediction step for time k+1:
    
        % Deterministic (no proc noise) nonlinear DT dyn fcn eval on each sigma
        % point. Use ode45 to propagate just 1 timestep forward
        
        % Define the single-step time span
        tspan = [t_k, t_kp1];
    
        % Propagate the nonlinear dynamics from chi_k
        [~, chi_out] = ode45(@(t, chi_column) nonlin_dynam_UKF(mu, ...
            chi_column, n, num_sig), tspan, chi_k(:), options);
        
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
        P_min = Om * Q_UKF * Om';
        % Sum:
        for i = 1:num_sig
            P_min = P_min + w_c(i) * (chi_bar_kp1(:,i) - xhat_min) * ...
                (chi_bar_kp1(:,i) - xhat_min)';
        end
    
        % Measurement update step at time k+1
    
        % Given "xhat_k+1 minus" and "P_k+1 minus", find S_k+1 and generate
        % new 2n+1 sigma pts:
        
        S_kp1 = chol(P_min);
    
        % Center sigma point/mean = current best estimate
        chi0_kp1 = xhat_min;
        chi_kp1(:,1) = chi0_kp1;
        
        % Compute other sigma points
        for i = 1:n
            chi_kp1(:,i+1) = xhat_min + sqrt(n+lambda) * S_kp1(i,:)';
            chi_kp1(:,i+n+1) = xhat_min - sqrt(n+lambda) * S_kp1(i,:)';
        end
    
        y_curr = ydata{j,k+1}; % Extracts the 4x1 or 4x2 numeric matrix at step k
    
        % Check if any station is visible at this time step
        if isempty(y_curr) || all(isnan(y_curr(:)))
            xhat_plus = xhat_min;
            P_plus    = P_min;
        else
            
            % Determine number of visible stations
            num_vis = size(y_curr,2); % 1 or 2 visible stations
            m_kp1 = 3 * num_vis; % 3 or 6 total measurements
            mHist(j,k+1) = m_kp1;
    
            % Preallocate stacked vectors/matrices for this time step
            y_actual = zeros(m_kp1, 1); % Extract actual measurement
            yhat_min = zeros(m_kp1, 1); % "y hat k+1 minus"
            gamma_kp1 = zeros(m_kp1, num_sig); % "gamma k+1", which holds the 
            % measurement predictions of the sigma points
            R_kp1    = kron(eye(num_vis), Rtrue); % "R k+1", 3x3 or 6x6 
            % block-diagonal R
            
            for m = 1:num_vis
                idx = (3*(m-1) + 1):(3*m); % if m = 1 (1 stations visible), 
                % idx = 1:3. if m = 2 (2 visible), idx = 4:6
                y_actual(idx) = y_curr(1:3, m); % [rho; rhodot; phi] for station m
                st_id  = y_curr(4, m);   % Determine station ID
                
                % Get observer position/velocity for the stations we know
                % are visible
                Obs_x_pos_kp1 = Obs_x_pos(st_id, k+1);
                Obs_x_vel_kp1 = Obs_x_vel(st_id, k+1);
                Obs_y_pos_kp1 = Obs_y_pos(st_id, k+1);
                Obs_y_vel_kp1 = Obs_y_vel(st_id, k+1);
    
                % Compute predicted measurement from sigma points "gamma k+1"
                gamma_kp1_m = nonlin_meas_UKF(Obs_x_pos_kp1,Obs_x_vel_kp1,Obs_y_pos_kp1,Obs_y_vel_kp1,chi_kp1);
                
                % Weighted sum of gammas to compute measurement prediction
                yhat_min_m = gamma_kp1_m * w_m;
                % Angle wrapping on phi
                yhat_min_m(3) = atan2(sin(gamma_kp1_m(3,:)) * w_m, cos(gamma_kp1_m(3,:)) * w_m);
    
                % Assign the predicted measurement for station m to 1:3 or 4:6
                % of yhat_min
                yhat_min(idx) = yhat_min_m;
                gamma_kp1(idx,:) = gamma_kp1_m;
            end
    
            % Weighted sums of diff_y to find "innovation" covariance at k+1
            % and find state-measurement cross-covariance
            Pyy_kp1 = R_kp1;
            Pxy_kp1 = zeros(n,m_kp1);
            for i = 1:num_sig
                diff_y = gamma_kp1(:,i) - yhat_min;
                % Angle wrapping on phi, row 3 if 1 station, or rows 3 and 6 for 2 station cases
                for m = 1:num_vis
                    phi_idx = 3*m; 
                    diff_y(phi_idx) = atan2(sin(diff_y(phi_idx)), cos(diff_y(phi_idx)));
                end
    
                % Innovation covariance
                Pyy_kp1 = Pyy_kp1 + w_c(i)*(diff_y*diff_y');
    
                % State-measurement cross-covariance
                Pxy_kp1 = Pxy_kp1 + w_c(i) * ((chi_kp1(:,i) - xhat_min)*(diff_y)');
            end
            
            % Kalman gain at k+1
            K_kp1 = Pxy_kp1 / Pyy_kp1;
    
            % Compute actual measurement innovation
            e_y = y_actual - yhat_min;
            % Angle wrapping on phi, row 3 if 1 station, or rows 3 and 6 for 2 station cases
            for m = 1:num_vis
                phi_idx = 3*m; 
                e_y(phi_idx) = atan2(sin(e_y(phi_idx)), cos(e_y(phi_idx)));
            end

            % Compute NIS normalized by measurement dimension
            nis_per_dim(j,k+1) = ((e_y' / Pyy_kp1) * e_y)/m_kp1;
            nis(j,k+1) = (e_y' / Pyy_kp1) * e_y;
    
            % Update estimate and covariance
            % "x hat k+1 plus"
            xhat_plus = xhat_min + K_kp1 * e_y;
            % "P k+1 plus"
            P_plus = P_min - K_kp1 * Pyy_kp1 * K_kp1'; 
    
        end

        % Estimation error for run j at time k+1
        e_x_j(:,k+1) = squeeze(x_truth(j,:,k+1))' - xhat_plus;
        
        % NEES for run j at time k+1
        nees(j,k+1) = (e_x_j(:,k+1)' / (P_plus)) * e_x_j(:,k+1);

        % Store state estimate and covariance histories
        xhatHist(j,:, k+1) = xhat_plus;
        PHist(j,:, :, k+1) = P_plus;
        twoSigma(j,:,k+1) = 2*sqrt(diag(P_plus));
    end

    % Store estimation error for run j
    e_x(j,:,:) = reshape(e_x_j, 1, n, length(tvec));

end

nis(:,1) = [];

%% NEES and NIS Tests

% Set bounds
N = M;
err_rate = 0.05; % usually called alpha
r1 = chi2inv(err_rate/2,N*n)./N;
r2 = chi2inv(1 - err_rate/2,N*n)./N;
r1 = repmat(r1,1,length(tvec));
r2 = repmat(r2,1,length(tvec));
expv_nees = repmat(4,1,length(tvec));

% Average NEES
nees_avg = mean(nees,1);

% Plot with individual runs to match LKF plots
figure; set(gcf,'DefaultAxesFontSize', 13,'DefaultTextFontSize', 13);
subplot(2,1,1)
p1 = plot(tvec,nees, 'o', 'Color', [0.5 0.5 0.5], 'MarkerFaceColor', [0.5 0.5 0.5], 'MarkerSize', 0.1);
hold on
p2 = plot(tvec, nees_avg,'Color','blue','LineWidth',1.5);
p3 = plot(tvec,expv_nees,':k','LineWidth',1.5);
p4 = plot(tvec,r1,'--r','LineWidth',1.5);
plot(tvec,r2,'--r','LineWidth',1.5)
title('NEES Values Across 200 Runs')
ylabel('NEES')
xlabel('Time (s)')
legend([p1(1), p2, p3, p4],{'Individual Runs NEES','Average NEES','Expected Value','95% Bounds'})

subplot(2,1,2)
p2 = plot(tvec, nees_avg,'Color','blue','LineWidth',1.5);
hold on
p3 = plot(tvec,expv_nees,':k','LineWidth',1.5);
p4 = plot(tvec,r1,'--r','LineWidth',1.5);
plot(tvec,r2,'--r','LineWidth',1.5)
title('Average NEES Value Across 200 Runs')
ylabel('NEES')
xlabel('Time (s)')
legend([p2, p3, p4],{'Average NEES','Expected Value','95% Bounds'})

% NIS Test

% Determine how many stations were visible at a given time step
dof = sum(mHist,1);
dof(1) = [];
% Set bounds
r1_nis = chi2inv(err_rate/2,dof)./N;
r2_nis = chi2inv(1 - err_rate/2,dof)./N;
expv_nis = mHist(1,2:end);

% Average NIS
nis_avg = mean(nis,1);

% Plot with individual runs to match LKF plots
figure; set(gcf,'DefaultAxesFontSize', 13,'DefaultTextFontSize', 13);
subplot(3,1,1)
p1 = plot(tvec(2:end),nis, 'o', 'Color', [0.5 0.5 0.5], 'MarkerFaceColor', [0.5 0.5 0.5], 'MarkerSize', 0.1);
hold on
p2 = plot(tvec(2:end), nis_avg,'Color','blue','LineWidth',1.5);
p3 = plot(tvec(2:end),expv_nis,':k','LineWidth',1.5);
p4 = plot(tvec(2:end),r1_nis,'--r');
plot(tvec(2:end),r2_nis,'--r')
title('NIS Values Across 200 Runs')
ylabel('NIS')
xlabel('Time (s)')
legend([p1(1), p2, p3, p4],{'Individual Runs NIS','Average NIS','Expected Value','95% Bounds'})

subplot(3,1,2)
plot(tvec(2:end), nis_avg,'Color','blue','LineWidth',1.5)
hold on
plot(tvec(2:end),expv_nis,':k')
plot(tvec(2:end),r1_nis,'--r','LineWidth',1.5)
plot(tvec(2:end),r2_nis,'--r','LineWidth',1.5)
title('Average NIS Value Across 200 Runs')
ylabel('NIS')
xlabel('Time (s)')
legend('Average NIS','Expected Value','95% Bounds')

subplot(3,1,3)
plot(tvec(2:end), nis_avg,'Color','blue','LineWidth',1.5)
hold on
plot(tvec(2:end),expv_nis,':k','LineWidth',1.5)
plot(tvec(2:end),r1_nis,'--r','LineWidth',1.5)
plot(tvec(2:end),r2_nis,'--r','LineWidth',1.5)
xlim([0 2000])
title('Zoomed in: Average NIS Value Per Timestep Across 200 Runs')
ylabel('NIS')
xlabel('Time (s)')
legend('Average NIS','Expected Value','95% Bounds')

%% Need to determine percent of the time that that NIS and NEES exceed their bounds

nees_above = nees_avg > r2;
nees_above_frac = sum(nees_above)/length(nees_avg)*100;
fprintf('Percent of NEES Averages Above Bounds:')
disp(nees_above_frac)
nees_below = nees_avg < r1;
nees_below_frac = sum(nees_below)/length(nees_avg)*100;
fprintf('Percent of NEES Averages Below Bounds:')
disp(nees_below_frac)
fprintf('Percent of NEES Averages Outside Bounds:')
disp(nees_above_frac + nees_below_frac)
nis_above = nis_avg > r2_nis;
nis_above_frac = sum(nis_above)/length(nis_avg)*100;
fprintf('Percent of NIS Averages Above Bounds:')
disp(nis_above_frac)
nis_below = nis_avg < r1_nis;
nis_below_frac = sum(nis_below)/length(nis_avg)*100;
fprintf('Percent of NIS Averages Below Bounds:')
disp(nis_below_frac)
fprintf('Percent of NIS Averages Outside Bounds:')
disp(nis_above_frac + nis_below_frac)

mean_nees_avg = mean(nees_avg);
fprintf('Overall NEES Average')
disp(mean_nees_avg)
mean_nis_avg = mean(nis_avg);
fprintf('Overall NIS Average')
disp(mean_nis_avg)
%% Explanation

% With an error rate of 0.05, or 5%, ~5% of the values should fall outside 
% of the bounds for NEES and NIS for the filter to be dynamically consistent. 
% 6.4% of NEES averages fell outside of the bounds, and 4.9% of the NIS averages
% fell outside of the bounds. Additionally, the  so the filter passed both the NEES and NIS tests.
% Since the data was simulated with these exact nonlinear dynamics
% equations, with noise generated using Q_{true}, and sensed with noise
% generated using R_{true}, using Q_{true} for Q_{UKF} works very well, and
% it did not have to be tuned beyond this initial guess for the filter to
% pass the NEES and NIS tests. If the data were taken from a real system not perfectly
% modeled by the nonlinear dynamic equations and AWGN, then Q_{true} would
% not be the ideal Q_{UKF} and further tuning would be required after
% seeing results of the NEES and NIS tests.

%% Typical Run Plots

% Determine which run is a good "typical run"
nees_avg_perrun = mean(nees,2);
med_nees_avg_perrun = median(nees_avg_perrun);
[~, typical_run] = min(abs(nees_avg_perrun - med_nees_avg_perrun));

% Extract a certain truth run
x_truth1 = squeeze(x_truth(94,:,:));
xhatHist94 = squeeze(xhatHist(94,:,:));

% Plot against first truth run
figure; set(gcf,'DefaultAxesFontSize', 13,'DefaultTextFontSize', 13);
sgtitle('Typical 1400-step Run (Run 94): True States and UKF Estimates')
subplot(2,2,1)
plot(tvec,x_truth1(1,:),'LineWidth',1.5)
hold on
plot(tvec,xhatHist94(1,:),'--','LineWidth',1.5)
legend('Truth','UKF Estimate')
xlabel('Time (s)')
ylabel('X Position (km)')
xlim([0 14000])
subplot(2,2,2)
plot(tvec,x_truth1(2,:),'LineWidth',1.5)
hold on
plot(tvec,xhatHist94(2,:),'--','LineWidth',1.5)
legend('Truth','UKF Estimate')
xlabel('Time (s)')
ylabel('X Velocity (km/s)')
xlim([0 14000])
subplot(2,2,3)
plot(tvec,x_truth1(3,:),'LineWidth',1.5)
hold on
plot(tvec,xhatHist94(3,:),'--','LineWidth',1.5)
legend('Truth','UKF Estimate')
xlabel('Time (s)')
ylabel('Y Position (km)')
xlim([0 14000])
subplot(2,2,4)
plot(tvec,x_truth1(4,:),'LineWidth',1.5)
hold on
plot(tvec,xhatHist94(4,:),'--','LineWidth',1.5)
legend('Truth','UKF Estimate')
xlabel('Time (s)')
ylabel('Y Velocity (km)')
xlim([0 14000])

% Estimation error and 2 sigma bounds
e_x94 = squeeze(e_x(94,:,:));
twoSigma94 = squeeze(twoSigma(94,:,:));

figure; set(gcf,'DefaultAxesFontSize', 13,'DefaultTextFontSize', 13);
sgtitle('Typical 1400-step Run (Run 94): UKF Estimation Errors')
subplot(2,2,1)
plot(tvec,e_x94(1,:),'LineWidth',1.5)
hold on
plot(tvec,twoSigma94(1,:), '--r','LineWidth',1.5)
plot(tvec,- twoSigma94(1,:), '--r','LineWidth',1.5)
legend('Estimation Error','\pm2\sigma')
xlabel('Time (s)')
ylabel('X Position Error (km)')
xlim([0 14000])
ylim([-0.5 0.5])
subplot(2,2,2)
plot(tvec,e_x94(2,:),'LineWidth',1.5)
hold on
plot(tvec,twoSigma94(2,:), '--r','LineWidth',1.5)
plot(tvec,- twoSigma94(2,:), '--r','LineWidth',1.5)
legend('Estimation Error','\pm2\sigma')
xlabel('Time (s)')
ylabel('X Velocity Error (km/s)')
xlim([0 14000])
subplot(2,2,3)
plot(tvec,e_x94(3,:),'LineWidth',1.5)
hold on
plot(tvec,twoSigma94(3,:), '--r','LineWidth',1.5)
plot(tvec,- twoSigma94(3,:), '--r','LineWidth',1.5)
legend('Estimation Error','\pm2\sigma')
xlabel('Time (s)')
ylabel('Y Position Error (km)')
xlim([0 14000])
ylim([-0.5 0.5])
subplot(2,2,4)
plot(tvec,e_x94(4,:),'LineWidth',1.5)
hold on
plot(tvec, twoSigma94(4,:), '--r','LineWidth',1.5)
plot(tvec,- twoSigma94(4,:), '--r','LineWidth',1.5)
legend('Estimation Error','\pm2\sigma')
xlabel('Time (s)')
ylabel('Y Velocity Error (km/s)')
xlim([0 14000])

%% Plot noisy measurements for that typical run


