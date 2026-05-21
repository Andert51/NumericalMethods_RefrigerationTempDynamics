import numpy as np

try:
    from .methods import simulate_discrete_system
except ImportError:  
    from methods import simulate_discrete_system


def build_state_matrices(experimental_temperatures, reference_temperatures):
    deviation_vectors = experimental_temperatures - reference_temperatures
    state_matrix_X = deviation_vectors[:-1].T
    state_matrix_Y = deviation_vectors[1:].T
    return deviation_vectors, state_matrix_X, state_matrix_Y


def identify_transition_matrix(state_matrix_X, state_matrix_Y):
    transition_matrix_A = state_matrix_Y @ np.linalg.pinv(state_matrix_X)

    normal_equations_A = state_matrix_Y @ state_matrix_X.T @ np.linalg.inv(
        state_matrix_X @ state_matrix_X.T
    )
    normal_vs_pinv_diff = np.linalg.norm(transition_matrix_A - normal_equations_A, "fro")

    frobenius_residual = np.linalg.norm(
        transition_matrix_A @ state_matrix_X - state_matrix_Y, "fro"
    )

    return transition_matrix_A, normal_equations_A, normal_vs_pinv_diff, frobenius_residual


def stability_mode_analysis(transition_matrix_A, sampling_interval_min, sensor_labels):
    eigenvalues_full, eigenvectors_full = np.linalg.eig(transition_matrix_A)
    sorted_indices = np.argsort(np.abs(eigenvalues_full))[::-1]
    eigenvalues_full = eigenvalues_full[sorted_indices]
    eigenvectors_full = eigenvectors_full[:, sorted_indices]

    analysis_rows = []
    for i in range(3):
        ev = np.real(eigenvalues_full[i])
        magnitude = abs(ev)
        is_stable = magnitude < 1.0
        time_constant = -sampling_interval_min / np.log(magnitude) if 0 < magnitude < 1 else float("inf")
        half_life = time_constant * np.log(2)
        decay_per_step_pct = (1.0 - magnitude) * 100

        eigvec = np.real(eigenvectors_full[:, i])
        dominant_component_idx = np.argmax(np.abs(eigvec))

        if magnitude > 0.88:
            mode_type = "SLOW MODE (high thermal inertia)"
        elif magnitude < 0.55:
            mode_type = "FAST MODE (rapid response)"
        else:
            mode_type = "INTERMEDIATE MODE"

        analysis_rows.append({
            "index": i,
            "eigenvalue": ev,
            "magnitude": magnitude,
            "is_stable": is_stable,
            "time_constant": time_constant,
            "half_life": half_life,
            "decay_per_step_pct": decay_per_step_pct,
            "mode_type": mode_type,
            "eigenvector": eigvec,
            "dominant_component": sensor_labels[dominant_component_idx],
        })

    return analysis_rows


def simulation_metrics(
    transition_matrix_A,
    initial_deviation,
    num_samples,
    reference_temperatures,
    experimental_temperatures,
):
    simulated_deviations = simulate_discrete_system(
        transition_matrix_A, initial_deviation, num_samples - 1
    )
    simulated_temperatures = simulated_deviations + reference_temperatures

    residuals = experimental_temperatures - simulated_temperatures
    rmse_per_sensor = np.sqrt(np.mean(residuals ** 2, axis=0))
    overall_rmse = np.sqrt(np.mean(residuals ** 2))

    ss_res = np.sum(residuals ** 2, axis=0)
    ss_tot = np.sum(
        (experimental_temperatures - np.mean(experimental_temperatures, axis=0)) ** 2,
        axis=0,
    )
    r_squared_per_sensor = 1.0 - ss_res / ss_tot
    overall_r_squared = 1.0 - np.sum(ss_res) / np.sum(ss_tot)

    max_abs_error_per_sensor = np.max(np.abs(residuals), axis=0)

    return {
        "simulated_deviations": simulated_deviations,
        "simulated_temperatures": simulated_temperatures,
        "residuals": residuals,
        "rmse_per_sensor": rmse_per_sensor,
        "overall_rmse": overall_rmse,
        "r_squared_per_sensor": r_squared_per_sensor,
        "overall_r_squared": overall_r_squared,
        "max_abs_error_per_sensor": max_abs_error_per_sensor,
    }
