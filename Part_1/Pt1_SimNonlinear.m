clc
clear
close all
%% Simulating Nonlinear Dynamics
% givens
mu = 398600; %km^3/s
r0 = sqrt(6678^2 + 0^2);

x0 = [6678; 0; 0; r0*sqrt(mu/r0^3)];

perturb_x0 = [0; 0.075; 0;-0.021];

x0 = x0 + perturb_x0;

% simulate nonlinear dynamics
tspan = [0 14000];
options = odeset('RelTol', 1e-10, 'AbsTol', 1e-12);
[t, x_vec] = ode45(@(t, x) nonlin_dynam(mu, x), tspan, x0, options);

% plot results
figure(1)

% X coordinate
subplot(4, 1, 1)
plot(t, x_vec(:, 1), LineWidth=1.5)
xlabel("Time (secs)")
ylabel("X (km)")

% Xdot coordinate
subplot(4, 1, 2)
plot(t, x_vec(:, 2), LineWidth=1.5)
xlabel("Time (secs)")
ylabel("Xdot (km/s)")

subplot(4, 1, 3)
plot(t, x_vec(:, 3), LineWidth=1.5)
xlabel("Time (secs)")
ylabel("Y (km)")

subplot(4, 1, 4)
plot(t, x_vec(:, 4), LineWidth=1.5)
xlabel("Time (secs)")
ylabel("Ydot (km/s)")

%% Simulating Nonlinear Measurements
% givens
Re = 6378; %km
we = 2*pi/86400; % rad/s

% Simulate observer locations
Obs_x_pos = zeros(12, length(t)); % vector to hold observer X positions
Obs_x_vel = zeros(12, length(t)); % vector to hold observer X velocities
Obs_y_pos = zeros(12, length(t)); % vector to hold observer Y positions
Obs_y_vel = zeros(12, length(t)); % vector to hold observer Y velocities

theta_0 = zeros(12, 1); % vector to hold initial theta for each observer
for i = 1:12
    theta_0(i) = (i - 1)*pi/6;
    Obs_x_pos(i, :) = Re*cos(theta_0(i) + we*t);
    Obs_y_pos(i, :) = Re*sin(theta_0(i) + we*t);
    Obs_x_vel(i, :) = -we* Obs_y_pos(i, :);
    Obs_y_vel(i, :) = we * Obs_x_pos(i, :);
end

% simulate measurement data
rho = zeros(12, length(t)); % vector to store rho measurements
rho_dot = zeros(12, length(t)); % vector to store rho dot measurements
phi = zeros(12, length(t)); % vector to store phi dot measurements
theta = zeros(12, length(t)); % vector to store theta
vis_ID = zeros(12, length(t)); % vector to store visible station IDS

for i = 1:12
    for j = 1:length(t)
        theta(i, j) = atan2(Obs_y_pos(i, j), Obs_x_pos(i, j));
        phi(i, j) = atan2(x_vec(j, 3)' - Obs_y_pos(i, j), x_vec(j, 1)' - Obs_x_pos(i, j));
        
        angle_diff = atan2(sin(phi(i, j) - theta(i, j)), cos(phi(i, j) - theta(i, j)));

        if angle_diff < -pi/2 || angle_diff > pi/2
            rho(i, j) = NaN;
            rho_dot(i, j) = NaN;
            phi(i, j) = NaN; 
            vis_ID(i, j) = NaN;
      
        else
            rho(i, j) = sqrt((x_vec(j, 1)' - Obs_x_pos(i, j))^2 + (x_vec(j, 3)' - Obs_y_pos(i, j))^2);
            rho_dot(i, j) = ((x_vec(j, 1)' - Obs_x_pos(i, j))*(x_vec(j, 2)' - Obs_x_vel(i, j)) + (x_vec(j, 3)' - Obs_y_pos(i, j))* (x_vec(j, 4)' - Obs_y_vel(i, j)) )/rho(i,j);
            vis_ID(i, j) = i;
        end
    end
            
end

% plot nonlinear measurements
figure(2)


subplot(4, 1, 1)
scatter(t, rho)
xlabel("Time (secs)")
ylabel("rho(i) (km)")

subplot(4, 1, 2)
scatter(t, rho_dot)
xlabel("Time (secs)")
ylabel("rhodot(i) (km/s)")

subplot(4, 1, 3)
scatter(t, phi)
xlabel("Time (secs)")
ylabel("phi(i) (rads)")

subplot(4, 1, 4)
scatter(t, vis_ID)
xlabel("Time (secs)")
ylabel("Visible Station ID")

 %% Functions
% function for ode45 to integrate
function[x_dot] = nonlin_dynam(mu, x)

x_dot = [x(2)
    -mu*x(1)/((sqrt(x(1)^2 + x(3)^2))^3)
    x(4)
    -mu*x(3)/((sqrt(x(1)^2 + x(3)^2))^3)];

end
