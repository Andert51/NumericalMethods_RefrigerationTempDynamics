import numpy as np


def householder_qr_factorization(matrix):
    m, n = matrix.shape
    R = matrix.astype(np.float64).copy()
    Q = np.eye(m, dtype=np.float64)

    for j in range(min(m - 1, n)):
        target_column = R[j:, j].copy()
        column_norm = np.linalg.norm(target_column)

        if column_norm < 1e-15:
            continue

        sign_factor = np.sign(target_column[0]) if target_column[0] != 0.0 else 1.0
        reflection_vector = target_column.copy()
        reflection_vector[0] += sign_factor * column_norm
        reflection_vector /= np.linalg.norm(reflection_vector)

        R[j:, j:] -= 2.0 * np.outer(reflection_vector, reflection_vector @ R[j:, j:])
        Q[:, j:] -= 2.0 * np.outer(Q[:, j:] @ reflection_vector, reflection_vector)

    return Q, R


def wilkinson_shift(submatrix_2x2):
    a, b = submatrix_2x2[0, 0], submatrix_2x2[0, 1]
    c, d = submatrix_2x2[1, 0], submatrix_2x2[1, 1]
    trace_val = a + d
    determinant = a * d - b * c
    discriminant = trace_val ** 2 - 4.0 * determinant

    if discriminant >= 0:
        sqrt_disc = np.sqrt(discriminant)
        mu_1 = (trace_val + sqrt_disc) / 2.0
        mu_2 = (trace_val - sqrt_disc) / 2.0
    else:
        mu_1 = trace_val / 2.0
        mu_2 = trace_val / 2.0

    return mu_1 if abs(mu_1 - d) <= abs(mu_2 - d) else mu_2


def qr_algorithm_eigenvalues(matrix, max_iterations=50000, tolerance=1e-14):
    schur_matrix = matrix.astype(np.float64).copy()
    n = schur_matrix.shape[0]
    eigenvalues = np.zeros(n)
    total_iterations = 0
    active_size = n

    while active_size > 1:
        for iteration in range(max_iterations):
            total_iterations += 1
            active_block = schur_matrix[:active_size, :active_size]

            shift = wilkinson_shift(active_block[-2:, -2:])
            shifted_block = active_block - shift * np.eye(active_size)

            Q_iter, R_iter = householder_qr_factorization(shifted_block)
            active_block = R_iter @ Q_iter + shift * np.eye(active_size)
            schur_matrix[:active_size, :active_size] = active_block

            subdiag_magnitude = abs(active_block[active_size - 1, active_size - 2])
            if subdiag_magnitude < tolerance:
                eigenvalues[active_size - 1] = active_block[active_size - 1, active_size - 1]
                active_size -= 1
                break
        else:
            eigenvalues[active_size - 1] = schur_matrix[active_size - 1, active_size - 1]
            active_size -= 1

    eigenvalues[0] = schur_matrix[0, 0]
    converged = total_iterations < max_iterations * n
    return eigenvalues, total_iterations, converged


def leverrier_faddeev_polynomial(matrix):
    n = matrix.shape[0]
    coefficients = np.zeros(n + 1)
    coefficients[0] = 1.0

    M = matrix.astype(np.float64).copy()
    coefficients[1] = -np.trace(M)

    for k in range(2, n + 1):
        M = matrix @ (M + coefficients[k - 1] * np.eye(n))
        coefficients[k] = -np.trace(M) / k

    return coefficients


def simulate_discrete_system(transition_matrix, initial_deviation, num_steps):
    trajectory = np.zeros((num_steps + 1, transition_matrix.shape[0]))
    trajectory[0] = initial_deviation
    for k in range(num_steps):
        trajectory[k + 1] = transition_matrix @ trajectory[k]
    return trajectory
