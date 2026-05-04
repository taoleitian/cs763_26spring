import math

# Given values
B0_val = 7.7
p_val = 0.26
Lr_val = 1.0
C_val = 0.35
d_val = 4096
delta_val = 0.05

# Compute C1
C1_val = d_val + math.log(1 / delta_val)

# Compute alpha
alpha_val = (B0_val * Lr_val) / (C_val * (C1_val ** 0.5))

# Compute N0
N0_val = (1 / alpha_val) ** (1 / (0.5 - p_val))
print(N0_val)
