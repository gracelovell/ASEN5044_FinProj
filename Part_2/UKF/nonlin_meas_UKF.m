function gamma_mat = nonlin_meas_UKF(xs,vxs,ys,vys,chi_mat)

% INPUTS
% chi_mat = matrix of sigma points, n x num_sig

% OUTPUT
% gamma_mat = matrix of predicted measurements from sigma points, p x num_sig
% where p is number of elements per measurement, p = 3

[~,num_sig] = size(chi_mat);
gamma_mat = zeros(3,num_sig);

for i = 1:num_sig
    phi = atan2(chi_mat(3,i) - ys, chi_mat(1,i) - xs);
    rho = sqrt((chi_mat(1,i) - xs)^2 + (chi_mat(3,i) - ys)^2);
    rhodot = ((chi_mat(1,i) - xs)*(chi_mat(2,i) - vxs) + (chi_mat(3,i) - ys)*(chi_mat(4,i) - vys))/rho;
    
    gamma = [rho; rhodot; phi];
    
    gamma_mat(:,i) = gamma;
end



