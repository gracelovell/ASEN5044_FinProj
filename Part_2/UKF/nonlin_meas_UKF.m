function [meas, H] = nonlin_meas_UKF(xs,vxs,ys,vys,xhat)

phi = atan2(xhat(3) - ys, xhat(1) - xs);
rho = sqrt((xhat(1) - xs)^2 + (xhat(3) - ys)^2);
rhodot = ((xhat(1) - xs)*(xhat(2) - vxs) + (xhat(3) - ys)*(xhat(4) - vys))/rho;

meas = [rho; rhodot; phi];

H11 = (xhat(1) - xs)/rho;
H13 = (xhat(3) - ys)/rho;
H21 = (xhat(2) - vxs)/rho - (rhodot*(xhat(1) - xs))/rho^2;
H22 = (xhat(1) - xs)/rho;
H23 = (xhat(4) - vys)/rho - (rhodot*(xhat(3) - ys))/rho^2;
H31 = -(xhat(3) - ys)/rho^2;
H33 = (xhat(1) - xs)/rho^3;

H = [H11 0 H13 0;
     H21 H22 H23 H13;
     H31 0 H33 0];

