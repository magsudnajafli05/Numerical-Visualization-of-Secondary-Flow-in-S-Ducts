import numpy as np
import matplotlib.pyplot as plt

# --- 1. CONFIGURATION ---
R = 1.0           # Pipe Radius
N = 400           # Grid Resolution 
Gamma = 1.5       # Vortex Strength
Core_Radius = 0.15 # Smoothing core (to prevent singularity at center)

# --- 2. MESH GENERATION ---
x = np.linspace(-R, R, N)
y = np.linspace(-R, R, N)
X, Y = np.meshgrid(x, y)
Mask = X**2 + Y**2 <= R**2 # Interior of the pipe

# --- 3. SOLVER (Potential Flow Theory) ---
# Vortex centers
x1, y1 = -0.45, 0.0  # Left Vortex
x2, y2 = 0.45, 0.0   # Right Vortex

def get_induced_velocity(x, y, vx, vy, gamma, core):
    # Modified Biot-Savart with Rankine Vortex Core (prevents infinite velocity)
    rx = x - vx
    ry = y - vy
    r2 = rx**2 + ry**2
    
    # Velocity inducing factor
    factor = gamma / (2 * np.pi) * (1 - np.exp(-r2 / core**2)) / (r2 + 1e-9)
    
    u = -factor * ry
    v = factor * rx
    return u, v

# Compute Vector Fields
u1, v1 = get_induced_velocity(X, Y, x1, y1, -Gamma, Core_Radius) 
u2, v2 = get_induced_velocity(X, Y, x2, y2, Gamma, Core_Radius)  

# Superposition
U_total = u1 + u2
V_total = v1 + v2
Vel_Mag = np.sqrt(U_total**2 + V_total**2)

# Masking external data for clean plot
U_total[~Mask] = np.nan
V_total[~Mask] = np.nan
Vel_Mag[~Mask] = np.nan

# --- 4. POST-PROCESSING (Rendering) ---
fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')

# A. Contour Plot 
levels = np.linspace(0, np.nanmax(Vel_Mag)*0.8, 50) 
contour = ax.contourf(X, Y, Vel_Mag, levels=levels, cmap='turbo', extend='max')

# B. Streamlines (The Flow Path)
ax.streamplot(X, Y, U_total, V_total, color='white', linewidth=0.8, 
              density=1.2, arrowsize=1.0, arrowstyle='->')

# C. Boundary
circle = plt.Circle((0, 0), R, color='black', fill=False, linewidth=3)
ax.add_artist(circle)

# D. Formatting
cbar = plt.colorbar(contour, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label('Velocity Magnitude [Normalized]', rotation=270, labelpad=15, fontsize=10)

ax.set_title("Cross-Stream Velocity Magnitude & Streamlines\n(Dean Vortex Pair)", fontsize=14, fontweight='bold', pad=15)
ax.set_aspect('equal')
ax.set_xticks([])
ax.set_yticks([])
ax.axis('off')

# Final Polish
plt.tight_layout()
plt.show()