function[x_dot] = nonlin_dynam(mu, x)

x_dot = [x(2)
    -mu*x(1)/((sqrt(x(1)^2 + x(3)^2))^3)
    x(4)
    -mu*x(3)/((sqrt(x(1)^2 + x(3)^2))^3)];

end