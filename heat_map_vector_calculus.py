# =============================================================================
# VECTOR CALCULUS PROJECT
# Topic     : Heat Map Visualization using Double Integration
# Student   : Bhavya Bagadia
# Subject   : Vector Calculus
# =============================================================================
#
# PROBLEM STATEMENT:
#   Simulate temperature distribution over a 2D area (e.g., a processor chip
#   or a room). Use double integration to compute the total heat energy over
#   the domain and visualize the scalar temperature field as a heat map.
#
# MATHEMATICAL MODEL:
#   - Temperature field  : T(x, y) — a scalar field over a 2D region R
#   - Total Heat Energy  : Q = ∬_R T(x, y) dA
#                              = ∫[y1 to y2] ∫[x1 to x2] T(x,y) dx dy
#   - Gradient of T      : ∇T = (∂T/∂x) î + (∂T/∂y) ĵ  (heat flow direction)
#   - Heat Flux Magnitude: |∇T(x, y)|
#
# VECTOR CALCULUS CONCEPTS USED:
#   1. Scalar Field Representation  — T(x, y)
#   2. Double Integration           — total heat over a domain
#   3. Gradient Vector Field        — ∇T shows direction of maximum temperature rise
#   4. Surface/contour analysis     — visualized via heat maps and contours
#
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import integrate

# =============================================================================
# SECTION 1 — DEFINE THE TEMPERATURE SCALAR FIELD
# =============================================================================
# We model a processor chip (10cm x 10cm) with three heat sources:
#   - CPU core  : center, highest heat
#   - GPU unit  : top-right, medium heat
#   - Memory    : bottom-left, low heat
#
# Each source modeled as a 2D Gaussian:
#   T_i(x,y) = A_i * exp( -((x - x_i)^2 / (2*sx_i^2) + (y - y_i)^2 / (2*sy_i^2)) )
#
# Total field: T(x,y) = T_cpu + T_gpu + T_mem + T_ambient

T_AMBIENT = 25.0  # Ambient temperature in °C

# Heat source parameters: (amplitude °C, center_x, center_y, sigma_x, sigma_y)
HEAT_SOURCES = [
    (75.0, 5.0, 5.0, 1.2, 1.2),   # CPU core  — center
    (45.0, 7.5, 7.5, 1.0, 0.8),   # GPU unit  — top-right
    (30.0, 2.5, 2.5, 0.8, 1.0),   # Memory    — bottom-left
]

def temperature(x, y):
    """
    Scalar temperature field T(x, y) over the chip domain.
    Returns temperature in °C at point (x, y).
    """
    T = T_AMBIENT
    for (A, cx, cy, sx, sy) in HEAT_SOURCES:
        T += A * np.exp(-(((x - cx)**2) / (2 * sx**2) + ((y - cy)**2) / (2 * sy**2)))
    return T


# =============================================================================
# SECTION 2 — NUMERICAL DOUBLE INTEGRATION  ∬ T(x,y) dA
# =============================================================================
# Domain: x ∈ [0, 10], y ∈ [0, 10]  (chip dimensions in cm)

X_MIN, X_MAX = 0.0, 10.0
Y_MIN, Y_MAX = 0.0, 10.0
DOMAIN_AREA  = (X_MAX - X_MIN) * (Y_MAX - Y_MIN)   # 100 cm²

def compute_total_heat():
    """
    Compute Q = ∬ T(x,y) dA using scipy.integrate.dblquad.
    Returns total heat (°C·cm²) and numerical error estimate.
    """
    Q, error = integrate.dblquad(
        temperature,
        Y_MIN, Y_MAX,               # outer integral limits (y)
        lambda y: X_MIN,            # inner lower limit (x)
        lambda y: X_MAX,            # inner upper limit (x)
        epsabs=1e-4, epsrel=1e-4
    )
    return Q, error

def compute_average_temperature(Q):
    """
    Average temperature over the domain:
        T_avg = (1 / Area) * ∬ T(x,y) dA = Q / Area
    """
    return Q / DOMAIN_AREA


# =============================================================================
# SECTION 3 — GRADIENT VECTOR FIELD  ∇T = (∂T/∂x, ∂T/∂y)
# =============================================================================

def gradient_T(x, y):
    """
    Compute the gradient of T at (x, y) analytically:
        ∂T/∂x = Σ A_i * (-(x - cx_i)/sx_i²) * exp(...)
        ∂T/∂y = Σ A_i * (-(y - cy_i)/sy_i²) * exp(...)
    """
    dTdx = 0.0
    dTdy = 0.0
    for (A, cx, cy, sx, sy) in HEAT_SOURCES:
        exponent = np.exp(-(((x - cx)**2) / (2 * sx**2) + ((y - cy)**2) / (2 * sy**2)))
        dTdx += A * (-(x - cx) / (sx**2)) * exponent
        dTdy += A * (-(y - cy) / (sy**2)) * exponent
    return dTdx, dTdy


# =============================================================================
# SECTION 4 — BUILD GRID DATA
# =============================================================================

GRID_N = 300   # resolution for heat map
ARROW_N = 20   # resolution for gradient arrows

x_fine  = np.linspace(X_MIN, X_MAX, GRID_N)
y_fine  = np.linspace(Y_MIN, Y_MAX, GRID_N)
X_grid, Y_grid = np.meshgrid(x_fine, y_fine)
T_grid  = temperature(X_grid, Y_grid)

x_coarse = np.linspace(X_MIN, X_MAX, ARROW_N)
y_coarse = np.linspace(Y_MIN, Y_MAX, ARROW_N)
Xc, Yc   = np.meshgrid(x_coarse, y_coarse)
dTdx_grid, dTdy_grid = gradient_T(Xc, Yc)
magnitude = np.sqrt(dTdx_grid**2 + dTdy_grid**2)
# Normalize arrows for uniform display
mag_safe  = np.where(magnitude == 0, 1, magnitude)
U_norm    = dTdx_grid / mag_safe
V_norm    = dTdy_grid / mag_safe


# =============================================================================
# SECTION 5 — COMPUTE AND PRINT RESULTS
# =============================================================================

Q, Q_error   = compute_total_heat()
T_avg        = compute_average_temperature(Q)
T_max        = np.max(T_grid)
T_min        = np.min(T_grid)
hot_idx      = np.unravel_index(np.argmax(T_grid), T_grid.shape)
hot_x        = x_fine[hot_idx[1]]
hot_y        = y_fine[hot_idx[0]]

print("=" * 60)
print("  HEAT MAP — DOUBLE INTEGRATION RESULTS")
print("=" * 60)
print(f"  Domain                : x ∈ [0,10] cm,  y ∈ [0,10] cm")
print(f"  Domain Area           : {DOMAIN_AREA:.1f} cm²")
print(f"")
print(f"  Total Heat  Q         : {Q:,.2f}  °C·cm²")
print(f"  Integration Error     : ±{Q_error:.4f}")
print(f"  Average Temp T_avg    : {T_avg:.2f} °C")
print(f"  Maximum Temp T_max    : {T_max:.2f} °C  at ({hot_x:.1f}, {hot_y:.1f})")
print(f"  Minimum Temp T_min    : {T_min:.2f} °C")
print(f"  Ambient Temperature   : {T_AMBIENT:.1f} °C")
print("=" * 60)


# =============================================================================
# SECTION 6 — VISUALIZATIONS
# =============================================================================

fig = plt.figure(figsize=(18, 12))
fig.suptitle("Heat Map Visualization using Double Integration\nVector Calculus Project",
             fontsize=15, fontweight='bold', y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── Plot 1: Main Heat Map ──────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
hm  = ax1.contourf(X_grid, Y_grid, T_grid, levels=60, cmap='hot')
cbar1 = fig.colorbar(hm, ax=ax1)
cbar1.set_label("Temperature (°C)", fontsize=10)
ax1.contour(X_grid, Y_grid, T_grid, levels=15, colors='white', linewidths=0.5, alpha=0.4)
# Mark heat source centers
labels = ['CPU Core', 'GPU Unit', 'Memory']
for i, (A, cx, cy, sx, sy) in enumerate(HEAT_SOURCES):
    ax1.plot(cx, cy, 'c*', markersize=14)
    ax1.annotate(labels[i], (cx, cy), textcoords="offset points",
                 xytext=(8, 6), color='cyan', fontsize=8, fontweight='bold')
ax1.set_title("Temperature Scalar Field  T(x, y)", fontsize=12, fontweight='bold')
ax1.set_xlabel("x (cm)")
ax1.set_ylabel("y (cm)")

# ── Plot 2: Gradient Vector Field ─────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
bg  = ax2.contourf(X_grid, Y_grid, T_grid, levels=40, cmap='coolwarm', alpha=0.7)
fig.colorbar(bg, ax=ax2).set_label("T (°C)", fontsize=8)
ax2.quiver(Xc, Yc, U_norm, V_norm, magnitude, cmap='plasma',
           scale=25, width=0.004, alpha=0.85)
ax2.set_title("Gradient Field  ∇T(x, y)\n(Heat Flow Direction)", fontsize=10, fontweight='bold')
ax2.set_xlabel("x (cm)")
ax2.set_ylabel("y (cm)")

# ── Plot 3: Temperature Cross-Section at y = 5 (CPU row) ──────────────────
ax3 = fig.add_subplot(gs[1, 0])
T_cross_y5 = temperature(x_fine, 5.0)
T_cross_y25 = temperature(x_fine, 2.5)
T_cross_y75 = temperature(x_fine, 7.5)
ax3.plot(x_fine, T_cross_y5,  'r-',  linewidth=2, label='y = 5.0 cm (CPU row)')
ax3.plot(x_fine, T_cross_y75, 'b--', linewidth=2, label='y = 7.5 cm (GPU row)')
ax3.plot(x_fine, T_cross_y25, 'g:',  linewidth=2, label='y = 2.5 cm (Mem row)')
ax3.axhline(T_avg, color='orange', linewidth=1.5, linestyle='-.', label=f'T_avg = {T_avg:.1f}°C')
ax3.fill_between(x_fine, T_AMBIENT, T_cross_y5, alpha=0.15, color='red')
ax3.set_title("Temperature Cross-Sections\n∫ T(x, y₀) dx", fontsize=10, fontweight='bold')
ax3.set_xlabel("x (cm)")
ax3.set_ylabel("Temperature (°C)")
ax3.legend(fontsize=7)
ax3.grid(True, alpha=0.3)

# ── Plot 4: Gradient Magnitude (Heat Flux) ────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
mag_grid_x, mag_grid_y = gradient_T(X_grid, Y_grid)
mag_full = np.sqrt(mag_grid_x**2 + mag_grid_y**2)
gm = ax4.contourf(X_grid, Y_grid, mag_full, levels=50, cmap='YlOrRd')
fig.colorbar(gm, ax=ax4).set_label("|∇T| (°C/cm)", fontsize=8)
ax4.contour(X_grid, Y_grid, mag_full, levels=10, colors='black', linewidths=0.4, alpha=0.5)
ax4.set_title("Heat Flux Magnitude  |∇T(x,y)|\n(Steep = high gradient)", fontsize=10, fontweight='bold')
ax4.set_xlabel("x (cm)")
ax4.set_ylabel("y (cm)")

# ── Plot 5: Integration Summary Bar Chart ─────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
source_temps = []
source_names = ['CPU Core', 'GPU Unit', 'Memory', 'Ambient\n(background)']
source_colors = ['#e74c3c', '#e67e22', '#3498db', '#95a5a6']

# Approximate contribution per source via separate integration
for (A, cx, cy, sx, sy) in HEAT_SOURCES:
    Q_s, _ = integrate.dblquad(
        lambda x, y: A * np.exp(-(((x-cx)**2)/(2*sx**2) + ((y-cy)**2)/(2*sy**2))),
        Y_MIN, Y_MAX, lambda y: X_MIN, lambda y: X_MAX
    )
    source_temps.append(Q_s)
source_temps.append(T_AMBIENT * DOMAIN_AREA)

bars = ax5.bar(source_names, source_temps, color=source_colors, edgecolor='black', linewidth=0.8)
ax5.set_title(f"Heat Contribution per Source\nTotal Q = {Q:,.0f} °C·cm²", fontsize=10, fontweight='bold')
ax5.set_ylabel("∬ T_source dA  (°C·cm²)")
ax5.set_xticklabels(source_names, fontsize=8)
ax5.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, source_temps):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
             f"{val:,.0f}", ha='center', va='bottom', fontsize=8, fontweight='bold')

# ── Annotation box with key results ───────────────────────────────────────
results_text = (
    f"Q  = ∬T dA = {Q:,.1f} °C·cm²\n"
    f"T_avg = Q/A = {T_avg:.2f} °C\n"
    f"T_max = {T_max:.2f} °C\n"
    f"T_min = {T_min:.2f} °C"
)
fig.text(0.5, 0.01, results_text, ha='center', va='bottom',
         fontsize=10, style='italic',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', edgecolor='gray', alpha=0.9))

plt.savefig("C:/Users/Bhavya Bagadia/Desktop/heat_map_output.png",
            dpi=150, bbox_inches='tight')
print("\n  Visualization saved → Desktop/heat_map_output.png")
plt.show()
print("  Done.")