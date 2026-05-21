import numpy as np
import matplotlib.ticker as ticker

try:
    from .config import configure_plot_style
    from .data import SAMPLING_INTERVAL_MIN, EXPERIMENTAL_TEMPERATURES, REFERENCE_TEMPERATURES
    from .methods import householder_qr_factorization, qr_algorithm_eigenvalues, leverrier_faddeev_polynomial
    from .analysis import build_state_matrices, identify_transition_matrix, stability_mode_analysis, simulation_metrics
    from .plotting import plot_eigenvalues_complex_plane, plot_time_series
except ImportError:  # Allow running as a script: python src/main.py
    from config import configure_plot_style
    from data import SAMPLING_INTERVAL_MIN, EXPERIMENTAL_TEMPERATURES, REFERENCE_TEMPERATURES
    from methods import householder_qr_factorization, qr_algorithm_eigenvalues, leverrier_faddeev_polynomial
    from analysis import build_state_matrices, identify_transition_matrix, stability_mode_analysis, simulation_metrics
    from plotting import plot_eigenvalues_complex_plane, plot_time_series


def main():
    configure_plot_style()

    NUM_SAMPLES = EXPERIMENTAL_TEMPERATURES.shape[0]
    TIME_STEPS = np.arange(NUM_SAMPLES)
    TIME_MINUTES = TIME_STEPS * SAMPLING_INTERVAL_MIN

    # STATE MATRIX CONSTRUCTION
    print("=" * 78)
    print("  STEP 1: STATE MATRIX CONSTRUCTION")
    print("=" * 78)

    deviation_vectors, state_matrix_X, state_matrix_Y = build_state_matrices(
        EXPERIMENTAL_TEMPERATURES, REFERENCE_TEMPERATURES
    )

    print(f"  Deviation z_k = x_k - x*  where  x* = {REFERENCE_TEMPERATURES}")
    print(f"  X matrix shape: {state_matrix_X.shape}  (columns z_0 ... z_24)")
    print(f"  Y matrix shape: {state_matrix_Y.shape}  (columns z_1 ... z_25)")
    print(f"\n  X[:, :5] =\n{state_matrix_X[:, :5]}")
    print(f"\n  Y[:, :5] =\n{state_matrix_Y[:, :5]}")

    # LEAST-SQUARES SYSTEM IDENTIFICATION
    print(f"\n{'=' * 78}")
    print("  STEP 2: LEAST-SQUARES IDENTIFICATION   min_A ||AX - Y||_F^2")
    print("=" * 78)

    transition_matrix_A, normal_equations_A, normal_vs_pinv_diff, frobenius_residual = (
        identify_transition_matrix(state_matrix_X, state_matrix_Y)
    )

    print(f"\n  Transition Matrix A (via pseudoinverse):")
    for row_idx in range(3):
        formatted_row = "  ".join(f"{v:+.10f}" for v in transition_matrix_A[row_idx])
        print(f"    [ {formatted_row} ]")

    print(f"\n  ||A_pinv - A_normal_eq||_F     = {normal_vs_pinv_diff:.4e}")
    print(f"  ||AX - Y||_F  (residual)       = {frobenius_residual:.6e}")
    print(f"  ||AX - Y||_F / ||Y||_F (rel.)  = {frobenius_residual / np.linalg.norm(state_matrix_Y, 'fro'):.6e}")

    # QR METHOD — HOUSEHOLDER + QR ALGORITHM
    print(f"\n{'=' * 78}")
    print("  STEP 3: QR FACTORIZATION (HOUSEHOLDER REFLECTIONS) & QR ALGORITHM")
    print("=" * 78)

    Q_householder, R_householder = householder_qr_factorization(transition_matrix_A)

    orthogonality_error = np.linalg.norm(Q_householder.T @ Q_householder - np.eye(3), "fro")
    reconstruction_error = np.linalg.norm(
        Q_householder @ R_householder - transition_matrix_A, "fro"
    )
    determinant_Q = np.linalg.det(Q_householder)

    print(f"\n  Q (orthogonal factor):")
    for row_idx in range(3):
        formatted_row = "  ".join(f"{v:+.10f}" for v in Q_householder[row_idx])
        print(f"    [ {formatted_row} ]")

    print(f"\n  R (upper-triangular factor):")
    for row_idx in range(3):
        formatted_row = "  ".join(f"{v:+.10f}" for v in R_householder[row_idx])
        print(f"    [ {formatted_row} ]")

    print(f"\n  ||Q^T Q - I||_F  (orthogonality)  = {orthogonality_error:.4e}")
    print(f"  ||QR - A||_F     (reconstruction) = {reconstruction_error:.4e}")
    print(f"  det(Q)                             = {determinant_Q:.10f}")

    eigenvalues_qr, qr_iterations, qr_converged = qr_algorithm_eigenvalues(
        transition_matrix_A
    )
    eigenvalues_qr_sorted = np.sort(np.real(eigenvalues_qr))[::-1]

    print(f"\n  QR Algorithm: {'CONVERGED' if qr_converged else 'DID NOT CONVERGE'} in {qr_iterations} iterations")
    print(f"  Eigenvalues (QR):")
    for i, ev in enumerate(eigenvalues_qr_sorted):
        print(f"    lambda_{i+1} = {ev:.14f}   |lambda_{i+1}| = {abs(ev):.14f}")

    # LEVERRIER-FADDEEV METHOD
    print(f"\n{'=' * 78}")
    print("  STEP 4: LEVERRIER-FADDEEV — CHARACTERISTIC POLYNOMIAL")
    print("=" * 78)

    characteristic_poly_coeffs = leverrier_faddeev_polynomial(transition_matrix_A)

    print(f"\n  Characteristic polynomial  p(lambda) = det(lambda I - A):")
    print(f"  Coefficients (descending degree):")
    for i, coeff in enumerate(characteristic_poly_coeffs):
        degree = len(characteristic_poly_coeffs) - 1 - i
        print(f"    c_{i} (lambda^{degree}):  {coeff:+.14f}")

    poly_string_parts = []
    for i, coeff in enumerate(characteristic_poly_coeffs):
        degree = len(characteristic_poly_coeffs) - 1 - i
        if degree == 3:
            poly_string_parts.append("lambda^3")
        elif degree == 1:
            poly_string_parts.append(f"({coeff:+.8f}) lambda")
        elif degree == 0:
            poly_string_parts.append(f"({coeff:+.8f})")
        else:
            poly_string_parts.append(f"({coeff:+.8f}) lambda^{degree}")
    print(f"\n  p(lambda) = {' + '.join(poly_string_parts)}")

    eigenvalues_faddeev_raw = np.roots(characteristic_poly_coeffs)
    imaginary_magnitudes = np.abs(np.imag(eigenvalues_faddeev_raw))

    if np.all(imaginary_magnitudes < 1e-10):
        eigenvalues_faddeev = np.real(eigenvalues_faddeev_raw)
        print(f"\n  All roots are real (max |Im| = {np.max(imaginary_magnitudes):.2e})")
    else:
        eigenvalues_faddeev = eigenvalues_faddeev_raw
        print(f"\n  Complex roots detected (max |Im| = {np.max(imaginary_magnitudes):.2e})")

    eigenvalues_faddeev_sorted = np.sort(np.real(eigenvalues_faddeev))[::-1]

    print(f"  Eigenvalues (Faddeev):")
    for i, ev in enumerate(eigenvalues_faddeev_sorted):
        print(f"    lambda_{i+1} = {ev:.14f}   |lambda_{i+1}| = {abs(ev):.14f}")

    poly_verification_residuals = np.array(
        [np.polyval(characteristic_poly_coeffs, ev) for ev in eigenvalues_faddeev_sorted]
    )
    print(f"\n  Polynomial verification p(lambda_i):")
    for i, res in enumerate(poly_verification_residuals):
        print(f"    p(lambda_{i+1}) = {res:.4e}")

    # COMPARATIVE ERROR ANALYSIS
    print(f"\n{'=' * 78}")
    print("  STEP 5: COMPARATIVE ERROR ANALYSIS")
    print("=" * 78)

    eigenvalues_numpy = np.sort(np.real(np.linalg.eigvals(transition_matrix_A)))[::-1]

    header = (
        f"  {'Eigenvalue':<12}"
        f"{'QR Method':<22}"
        f"{'Faddeev':<22}"
        f"{'NumPy (ref)':<22}"
        f"{'|QR-Fad|':<14}"
        f"{'|QR-NP|':<14}"
        f"{'|Fad-NP|':<14}"
    )
    print(f"\n{header}")
    print(f"  {'-' * (len(header) - 2)}")

    for i in range(3):
        qr_val = eigenvalues_qr_sorted[i]
        fad_val = eigenvalues_faddeev_sorted[i]
        np_val = eigenvalues_numpy[i]
        print(
            f"  lambda_{i+1:<5}"
            f"{qr_val:<22.14f}"
            f"{fad_val:<22.14f}"
            f"{np_val:<22.14f}"
            f"{abs(qr_val - fad_val):<14.4e}"
            f"{abs(qr_val - np_val):<14.4e}"
            f"{abs(fad_val - np_val):<14.4e}"
        )

    spectral_radius = np.max(np.abs(eigenvalues_qr_sorted))
    print(f"\n  Spectral radius rho(A) = {spectral_radius:.14f}")
    print(f"  rho(A) < 1: {spectral_radius < 1.0}")

    # STABILITY & PHYSICAL ANALYSIS
    print(f"\n{'=' * 78}")
    print("  STEP 6: STABILITY & PHYSICAL INTERPRETATION")
    print("=" * 78)

    sensor_labels = ["T_evap", "T_cam", "T_ret"]

    stability_rows = stability_mode_analysis(
        transition_matrix_A, SAMPLING_INTERVAL_MIN, sensor_labels
    )

    for row in stability_rows:
        ev = row["eigenvalue"]
        magnitude = row["magnitude"]
        print(f"\n  --- Eigenvalue lambda_{row['index'] + 1} = {ev:.10f} ---")
        print(
            f"  |lambda_{row['index'] + 1}|           = {magnitude:.10f}  "
            f"{'< 1 => STABLE' if row['is_stable'] else '>= 1 => UNSTABLE'}"
        )
        print(f"  Time constant tau        = {row['time_constant']:.2f} min")
        print(f"  Half-life t_1/2          = {row['half_life']:.2f} min")
        print(f"  Decay per step           = {row['decay_per_step_pct']:.2f}%")
        print(f"  Classification           : {row['mode_type']}")
        print(f"  Eigenvector              = [{', '.join(f'{v:+.6f}' for v in row['eigenvector'])}]")
        print(f"  Dominant component       : {row['dominant_component']}")

    # SIMULATION: RECURSIVE APPLICATION OF z_{k+1} = A z_k
    print(f"\n{'=' * 78}")
    print("  SIMULATION & MODEL QUALITY")
    print("=" * 78)

    metrics = simulation_metrics(
        transition_matrix_A,
        deviation_vectors[0],
        NUM_SAMPLES,
        REFERENCE_TEMPERATURES,
        EXPERIMENTAL_TEMPERATURES,
    )

    print(f"\n  {'Sensor':<10} {'RMSE (C)':<12} {'R^2':<12} {'Max |e| (C)':<14}")
    print(f"  {'-' * 48}")
    for i, label in enumerate(sensor_labels):
        print(
            f"  {label:<10} {metrics['rmse_per_sensor'][i]:<12.6f} "
            f"{metrics['r_squared_per_sensor'][i]:<12.8f} "
            f"{metrics['max_abs_error_per_sensor'][i]:<14.6f}"
        )
    print(
        f"  {'Overall':<10} {metrics['overall_rmse']:<12.6f} "
        f"{metrics['overall_r_squared']:<12.8f} {np.max(np.abs(metrics['residuals'])):<14.6f}"
    )

    print(f"\n  Time-step comparison (first 10 steps):")
    print(f"  {'k':<4} {'t(min)':<8}", end="")
    for label in sensor_labels:
        print(f"  {label+'_exp':<10} {label+'_sim':<10} {'err':<9}", end="")
    print()
    print(f"  {'-' * 100}")
    for k in range(min(10, NUM_SAMPLES)):
        print(f"  {k:<4} {TIME_MINUTES[k]:<8}", end="")
        for j in range(3):
            exp_val = EXPERIMENTAL_TEMPERATURES[k, j]
            sim_val = metrics['simulated_temperatures'][k, j]
            err_val = exp_val - sim_val
            print(f"  {exp_val:<10.4f} {sim_val:<10.4f} {err_val:<+9.4f}", end="")
        print()

    # PLOT 1: EIGENVALUES IN THE COMPLEX PLANE
    plot_eigenvalues_complex_plane(eigenvalues_qr_sorted, eigenvalues_faddeev_sorted)

    # PLOT 2: EXPERIMENTAL vs SIMULATED TIME SERIES
    plot_time_series(
        TIME_MINUTES,
        EXPERIMENTAL_TEMPERATURES,
        metrics['simulated_temperatures'],
        REFERENCE_TEMPERATURES,
    )

    print(f"\n{'=' * 78}")
    print("  PIPELINE COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    main()
