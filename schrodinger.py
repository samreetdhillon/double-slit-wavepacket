import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, ifft2

# --- Physical Constants ---
hbar = 1.0
m = 1.0
dt = 0.02
steps = 1000  # More steps to see the pattern fully develop

# --- Grid Setup ---
N = 256
L = 24.0
x = np.linspace(-L/2, L/2, N)
y = np.linspace(-L/2, L/2, N)
X, Y = np.meshgrid(x, y)
dx = x[1] - x[0]

# --- Initial Wavefunction ---
x0, y0 = -8.0, 0.0
sigma = 1.2
k0x, k0y = 6.0, 0.0
psi = np.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * sigma**2)) * np.exp(1j * (k0x * X + k0y * Y))
psi /= np.sqrt(np.sum(np.abs(psi)**2) * dx**2)

# --- Potential 1: The Double Slit ---
barrier_v = 600.0
wall_w, slit_w, slit_s = 0.6, 0.8, 2.5
V = np.zeros((N, N))
mask_wall = (X > -wall_w/2) & (X < wall_w/2)
mask_slits = (np.abs(Y - slit_s) < slit_w/2) | (np.abs(Y + slit_s) < slit_w/2)
V[mask_wall] = barrier_v
V[mask_wall & mask_slits] = 0

# --- Potential 2: The Absorbing "Sponge" ---
absorb_thickness = 1.5
absorb_strength = 25.0
dist_from_edge = np.maximum(0, np.abs(X) - (L/2 - absorb_thickness)) + \
                 np.maximum(0, np.abs(Y) - (L/2 - absorb_thickness))
V_absorb = absorb_strength * (dist_from_edge**2)

# --- Momentum Space Setup ---
kx = 2 * np.pi * np.fft.fftfreq(N, d=dx)
ky = 2 * np.pi * np.fft.fftfreq(N, d=dx)
KX, KY = np.meshgrid(kx, ky)
K2 = KX**2 + KY**2

# --- Pre-calculate Propagators ---
V_total = V - 1j * V_absorb
V_prop_half = np.exp(-1j * (V_total * dt) / (2 * hbar))
K_prop = np.exp(-1j * (hbar * K2 * dt) / (2 * m))

# --- Visualization Setup ---
plt.style.use('dark_background')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={'width_ratios': [2, 1]})

# Main 2D Plot
ax1.contour(X, Y, V, levels=[1], colors='cyan', alpha=0.3)
img = ax1.imshow(np.abs(psi)**2, extent=[-L/2, L/2, -L/2, L/2], cmap='magma', origin='lower')
ax1.set_title("Wave Packet Propagation")

# 1D Screen Plot (at x = 8.0)
screen_idx = np.argmin(np.abs(x - 8.0))
line, = ax2.plot(np.abs(psi[screen_idx, :])**2, y, color='lime')
ax2.set_xlim(0, 0.2)
ax2.set_ylim(-L/2, L/2)
ax2.set_title("Intensity at Screen (x=8.0)")
ax2.set_xlabel("Probability Density")

# --- Time Evolution ---
psi *= V_prop_half
for i in range(1, steps + 1):
    psi_k = fft2(psi)
    psi_k *= K_prop
    psi = ifft2(psi_k)
    
    if i < steps:
        psi *= (V_prop_half * V_prop_half) 
    else:
        psi *= V_prop_half

    if i % 20 == 0:
        density = np.abs(psi)**2
        # Update 2D view
        img.set_data(density)
        img.set_clim(vmin=0, vmax=np.max(density) * 0.7)
        
        # Update 1D screen view
        line.set_xdata(density[:, screen_idx])
        ax2.set_xlim(0, np.max(density[:, screen_idx]) * 1.1 + 1e-10)
        
        plt.pause(0.001)

plt.show()