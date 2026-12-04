function[chi_dot] = nonlin_dynam_UKF(mu, chi_column, n, num_sig)

% INPUTS
% mu: scalar gravitational parameter
% chi_column: single column stack of sigma points to propagate through
% dynamics, size n*num_sig
% n: scalar, number of states
% num_sig: scalar, number of sigma points

% Reshape chi_column into matrix
chi_mat = reshape(chi_column, n, num_sig);

% Compute r^3, distance from spacecraft to Earth's center cubed
r3 = (chi_mat(1,:).^2 + chi_mat(3,:).^2).^1.5;

% Compute state derivative
chi_dot = [chi_mat(2,:)
    -mu*chi_mat(1,:)./r3
    chi_mat(4,:)
    -mu*chi_mat(3,:)./r3];

% Reshape back into column for ode45
chi_dot = chi_dot(:);

end