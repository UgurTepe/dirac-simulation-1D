import os
import numpy as np

# ============================================================================
# FILENAME AND RUN TAG UTILITIES
# ============================================================================

def formating_values(value):
    return f"{value:.6g}".replace("-", "m").replace(".", "p")

def build_run_tag(method, dt, t_steps, mass, sigma, k0, n_grids):
    return (
        f"{method}_dt{formating_values(dt)}"
        f"_steps{t_steps}"
        f"_m{formating_values(mass)}"
        f"_sigma{formating_values(sigma)}"
        f"_k0{formating_values(k0)}"
        f"_n{n_grids}"
    )


# ============================================================================
# SAVING
# ============================================================================

def save_spinor_history(output_dir, run_tag, history, x, dt, save_stride):
    """Save spinor component histories to compressed NPZ file."""
    phi_history = np.array([phi for phi, _ in history], dtype=np.complex128)
    chi_history = np.array([chi for _, chi in history], dtype=np.complex128)
    history_path = os.path.join(output_dir, f"spinor_history_{run_tag}.npz")
    np.savez_compressed(
        history_path,
        phi_history=phi_history,
        chi_history=chi_history,
        x=x,
        dt=dt,
        save_stride=save_stride,
    )
    return history_path


# ============================================================================
# SPINOR UTILITY FUNCTIONS
# ============================================================================

def normalise_spinor(phi, chi, dx):
    norm = np.sum(np.abs(phi) ** 2 + np.abs(chi) ** 2) * dx
    scale = 1.0 / np.sqrt(norm)
    return phi * scale, chi * scale

def gaussian_wavepacket(x, x0, sigma, k0):
    norm = 1.0 / (sigma * np.sqrt(2 * np.pi))
    return norm * np.exp(-0.5 * ((x - x0) / sigma) ** 2) * np.exp(1j * k0 * x)

def mixed_energy_wavepacket(
    x,
    x0,
    sigma,
    k0,
    mass,
    mix_coeff=0.3,
):
    # Positive energy component
    phi_pos = gaussian_wavepacket(x, x0, sigma, k0)
    E_pos = np.sqrt(k0**2 + mass**2)
    chi_pos = (k0 / (E_pos + mass)) * phi_pos
    
    # Negative energy component (opposite momentum)
    phi_neg = gaussian_wavepacket(x, x0, sigma, -k0)
    E_neg = np.sqrt(k0**2 + mass**2)
    chi_neg = (k0 / (E_neg + mass)) * phi_neg
    
    # Superpose with coefficients
    phi = np.sqrt(1 - mix_coeff) * phi_pos + np.sqrt(mix_coeff) * phi_neg
    chi = np.sqrt(1 - mix_coeff) * chi_pos - np.sqrt(mix_coeff) * chi_neg
    
    return phi, chi

# ============================================================================
# Potential functions
# ============================================================================

def step_barrier(x, x_center=0.0, width=2.0, height=0.5):
    x_left = x_center - width / 2.0
    x_right = x_center + width / 2.0
    return height * ((x >= x_left) & (x < x_right)).astype(float)

# ============================================================================
# ANALYSIS UTILITIES
# ============================================================================

def calculate_expected_position(
    history,
    x,
    dx,
):
    expected_positions = []
    for phi, chi in history:
        density = np.abs(phi) ** 2 + np.abs(chi) ** 2
        expected_positions.append(np.sum(x * density) * dx)
    return np.array(expected_positions)


def periodic_central_derivative(field, dx):
    return (np.roll(field, -1) - np.roll(field, 1)) / (2.0 * dx)

# Calculates the total energy at a time t
def calculate_energy(
    phi,
    chi,
    dx,
    mass,
    potential=None,
):
    d_phi_dx = periodic_central_derivative(phi, dx)
    d_chi_dx = periodic_central_derivative(chi, dx)

    kinetic = np.sum(np.conj(phi) * (-1j * d_chi_dx) +
                     np.conj(chi) * (-1j * d_phi_dx)) * dx
    mass_term = mass * np.sum(np.conj(phi) * phi - np.conj(chi) * chi) * dx
    
    potential_term = 0.0
    if potential is not None:
        density = np.abs(phi) ** 2 + np.abs(chi) ** 2
        potential_term = np.sum(potential * density) * dx
    
    return (kinetic + mass_term + potential_term).real 


# ============================================================================
# CENTRAL DIFFERENCE METHOD
# ============================================================================

def simulate_dirac_central(
    x,
    dx,
    t_steps,
    dt,
    mass,
    x0,
    sigma,
    k0,
    potential_fn=None,
    save_stride=1,
    use_mixed_energy=False,
    mix_coeff=0.3,
):
    # Initialize spinor
    if use_mixed_energy:
        phi, chi = mixed_energy_wavepacket(x, x0, sigma, k0, mass, mix_coeff)
        phi, chi = normalise_spinor(phi, chi, dx)
    else:
        phi = gaussian_wavepacket(x, x0, sigma, k0)
        e_pos = np.sqrt(k0**2 + mass**2)
        chi = (k0 / (e_pos + mass)) * phi
        phi, chi = normalise_spinor(phi, chi, dx)

    # Validate normalization
    norm_check = np.sqrt(np.sum(np.abs(phi)**2) * dx + np.sum(np.abs(chi)**2) * dx)
    if not np.isclose(norm_check, 1.0):
        print(f"Warning: Initial norm = {norm_check:.6f}, not exactly 1.0")
    else:
        print("Initial wavefunction properly normalized")

    # Compute potential
    if potential_fn is not None:
        V = potential_fn(x)
    else:
        V = np.zeros_like(x)

    # Time progress loop
    history = []
    for n in range(t_steps):
        if n % max(1, t_steps // 100) == 0 or n == t_steps - 1:
            progress = (n + 1) / t_steps * 100
            print(f"Progress: {progress:5.1f}%", end='\r')

        if n % save_stride == 0:
            history.append((phi.copy(), chi.copy()))

        # Compute spatial derivatives with periodic boundaries
        d_phi_dx = np.zeros_like(phi)
        d_chi_dx = np.zeros_like(chi)

        # Interior points (central difference)
        d_phi_dx[1:-1] = (phi[2:] - phi[:-2]) / (2 * dx)
        d_chi_dx[1:-1] = (chi[2:] - chi[:-2]) / (2 * dx)

        # Boundary points (periodic)
        d_phi_dx[0] = (phi[1] - phi[-1]) / (2 * dx)
        d_chi_dx[0] = (chi[1] - chi[-1]) / (2 * dx)
        d_phi_dx[-1] = (phi[0] - phi[-2]) / (2 * dx)
        d_chi_dx[-1] = (chi[0] - chi[-2]) / (2 * dx)

        # Update spinor components
        phi_new = phi - 2j * dt * (mass + V) * phi + 2 * dt * d_chi_dx
        chi_new = chi + 2j * dt * (mass + V) * chi + 2 * dt * d_phi_dx

        phi = phi_new
        chi = chi_new

    print("Progress: 100.0%")
    return history


# ============================================================================
# LEAPFROG METHOD
# ============================================================================

def dirac_rhs(
    phi,
    chi,
    dx,
    mass,
    potential,
):
    """
    d(phi)/dt = -i(m + V)phi + dchi/dx
    d(chi)/dt = +i(m - V)chi + dphi/dx
    """
    d_phi_dx = periodic_central_derivative(phi, dx)
    d_chi_dx = periodic_central_derivative(chi, dx)

    d_phi_dt = -1j * (mass + potential) * phi + d_chi_dx
    d_chi_dt = +1j * (mass - potential) * chi + d_phi_dx
    return d_phi_dt, d_chi_dt


def simulate_dirac_leapfrog(
    x,
    dx,
    t_steps,
    dt,
    mass,
    x0,
    sigma,
    k0,
    potential_fn=None,
    save_stride=1,
    use_mixed_energy=False,
    mix_coeff=0.3,
):
    # Initialize spinor
    if use_mixed_energy:
        phi_prev, chi_prev = mixed_energy_wavepacket(x, x0, sigma, k0, mass, mix_coeff)
        phi_prev, chi_prev = normalise_spinor(phi_prev, chi_prev, dx)
    else:
        phi_prev = gaussian_wavepacket(x, x0, sigma, k0)
        energy = np.sqrt(k0 ** 2 + mass ** 2)
        chi_prev = (k0 / (energy + mass)) * phi_prev
        phi_prev, chi_prev = normalise_spinor(phi_prev, chi_prev, dx)

    # Compute potential
    if potential_fn is None:
        potential = np.zeros_like(x)
    else:
        potential = potential_fn(x)

    history = [(phi_prev.copy(), chi_prev.copy())]

    if t_steps <= 0:
        return history

    # Bootstrap with lower order step
    d_phi_dt_0, d_chi_dt_0 = dirac_rhs(phi_prev, chi_prev, dx, mass, potential)
    phi_mid = phi_prev + 0.5 * dt * d_phi_dt_0
    chi_mid = chi_prev + 0.5 * dt * d_chi_dt_0
    d_phi_dt_mid, d_chi_dt_mid = dirac_rhs(phi_mid, chi_mid, dx, mass, potential)
    phi_curr = phi_prev + dt * d_phi_dt_mid
    chi_curr = chi_prev + dt * d_chi_dt_mid

    if 1 % save_stride == 0:
        history.append((phi_curr.copy(), chi_curr.copy()))

    # Main leapfrog loop
    print(f"Leapfrog: t_max={t_steps * dt:.2f}, dt={dt:.4f}, steps={t_steps}")
    for step in range(1, t_steps):
        if step % max(1, t_steps // 100) == 0 or step == t_steps - 1:
            progress = (step + 1) / t_steps * 100.0
            print(f"Progress: {progress:5.1f}%", end="\r")

        d_phi_dt, d_chi_dt = dirac_rhs(phi_curr, chi_curr, dx, mass, potential)
        phi_next = phi_prev + 2.0 * dt * d_phi_dt
        chi_next = chi_prev + 2.0 * dt * d_chi_dt

        phi_prev, chi_prev = phi_curr, chi_curr
        phi_curr, chi_curr = phi_next, chi_next

        step_number = step + 1
        if step_number % save_stride == 0:
            history.append((phi_curr.copy(), chi_curr.copy()))

    print("Progress: 100.0%")
    return history


# ============================================================================
# STAGGERED GRID LEAPFROG METHOD
# ============================================================================

def staggered_derivative_chi(chi, dx):
    """
    Staggered spatial derivative of chi evaluated at phi (integer) grid points.
    dchi/dx|_{x_j} = (chi[j] - chi[j-1]) / dx
    """
    return (chi - np.roll(chi, 1)) / dx


def staggered_derivative_phi(phi, dx):
    """
    Staggered spatial derivative of phi evaluated at chi (half-integer) grid points.
    dphi/dx|_{x_{j+1/2}} = (phi[j+1] - phi[j]) / dx
    """
    return (np.roll(phi, -1) - phi) / dx


def interpolate_chi_to_phi_grid(chi):
    """
    Interpolate chi from half-integer to integer grid points.
    chi_interp[j] = 0.5 * (chi[j-1] + chi[j])
    """
    return 0.5 * (np.roll(chi, 1) + chi)


def dirac_rhs_staggered(
    phi,
    chi,
    dx,
    mass,
    potential_phi,
    potential_chi,
):
    d_chi_dx = staggered_derivative_chi(chi, dx)
    d_phi_dx = staggered_derivative_phi(phi, dx)

    d_phi_dt = -1j * (mass + potential_phi) * phi + d_chi_dx
    d_chi_dt = +1j * (mass - potential_chi) * chi + d_phi_dx
    return d_phi_dt, d_chi_dt


def simulate_dirac_staggered_grid_leapfrog(
    x_phi,
    x_chi,
    dx,
    t_steps,
    dt,
    mass,
    x0,
    sigma,
    k0,
    potential_fn=None,
    save_stride=1,
    use_mixed_energy=False,
    mix_coeff=0.3,
):
    # Initialize spinor on staggered grids
    if use_mixed_energy:
        phi_prev, chi_prev = mixed_energy_wavepacket(
            x_phi, x0, sigma, k0, mass, mix_coeff)
        # Note: for staggered grid, we should also initialize chi on its grid
        # but mixed_energy_wavepacket works on a single grid, so we use x_phi
        phi_prev, chi_prev = normalise_spinor(phi_prev, chi_prev, dx)
    else:
        phi_prev = gaussian_wavepacket(x_phi, x0, sigma, k0)
        energy = np.sqrt(k0 ** 2 + mass ** 2)
        chi_prev = (k0 / (energy + mass)) * gaussian_wavepacket(x_chi, x0, sigma, k0)
        phi_prev, chi_prev = normalise_spinor(phi_prev, chi_prev, dx)

    # Compute potential on each sub-grid
    if potential_fn is None:
        potential_phi = np.zeros_like(x_phi)
        potential_chi = np.zeros_like(x_chi)
    else:
        potential_phi = potential_fn(x_phi)
        potential_chi = potential_fn(x_chi)

    # Initialize history (interpolate chi to phi grid)
    chi_interp = interpolate_chi_to_phi_grid(chi_prev)
    history = [(phi_prev.copy(), chi_interp.copy())]

    if t_steps <= 0:
        return history

    # Bootstrap with second-order midpoint step
    d_phi_0, d_chi_0 = dirac_rhs_staggered(
        phi_prev, chi_prev, dx, mass, potential_phi, potential_chi)
    phi_mid = phi_prev + 0.5 * dt * d_phi_0
    chi_mid = chi_prev + 0.5 * dt * d_chi_0
    d_phi_mid, d_chi_mid = dirac_rhs_staggered(
        phi_mid, chi_mid, dx, mass, potential_phi, potential_chi)
    phi_curr = phi_prev + dt * d_phi_mid
    chi_curr = chi_prev + dt * d_chi_mid

    if 1 % save_stride == 0:
        chi_interp = interpolate_chi_to_phi_grid(chi_curr)
        history.append((phi_curr.copy(), chi_interp.copy()))

    # Main leapfrog loop
    print(f"Staggered-grid leapfrog: t_max={t_steps * dt:.2f}, dt={dt:.4f}, steps={t_steps}")
    for step in range(1, t_steps):
        if step % max(1, t_steps // 100) == 0 or step == t_steps - 1:
            progress = (step + 1) / t_steps * 100.0
            print(f"Progress: {progress:5.1f}%", end="\r")

        d_phi_dt, d_chi_dt = dirac_rhs_staggered(
            phi_curr, chi_curr, dx, mass, potential_phi, potential_chi)
        phi_next = phi_prev + 2.0 * dt * d_phi_dt
        chi_next = chi_prev + 2.0 * dt * d_chi_dt

        phi_prev, chi_prev = phi_curr, chi_curr
        phi_curr, chi_curr = phi_next, chi_next

        step_number = step + 1
        if step_number % save_stride == 0:
            chi_interp = interpolate_chi_to_phi_grid(chi_curr)
            history.append((phi_curr.copy(), chi_interp.copy()))

    print("Progress: 100.0%")
    return history
