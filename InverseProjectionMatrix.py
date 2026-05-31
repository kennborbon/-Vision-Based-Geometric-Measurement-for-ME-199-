import numpy as np


def compute_projection_matrix(K, R, t):
    K = np.asarray(K, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(-1)

    if K.shape != (3, 3):
        raise ValueError(f"K must be 3x3, but got shape {K.shape}")

    if R.shape != (3, 3):
        raise ValueError(f"R must be 3x3, but got shape {R.shape}")

    if t.shape != (3,):
        raise ValueError(f"t must have 3 elements, but got shape {t.shape}")

    t = t.reshape(3, 1)

    r1 = R[:, 0].reshape(3, 1)
    r2 = R[:, 1].reshape(3, 1)

    p = K @ np.hstack((r1, r2, t))
    p_inv = np.linalg.inv(p)

    return p, p_inv


def print_matrix(name, M):
    print(f"{name} =")
    for row in M:
        print("  ".join(f"{val:.15f}" for val in row))
    print()



if __name__ == "__main__":
    # ============================================================
    # CAMERA INTRINSIC, ROTATION MATRIX, AND TRANSLATION VECTOR
    # ============================================================

    K = [
        [1530.28801788549, 0, 961.555352498397],
        [0, 1527.35743462994, 556.565976956028],
        [0, 0, 1]
    ]

    R = [
        [-0.00426470033343 ,  -0.999470628903291,  -0.032253283409999],
        [0.995826866221017,  -0.00718508683149988,  0.0909792670868017],
        [-0.091162847934308,  -0.0317306868328373,  0.99533034650292]
    ]

    t = [49.398362954113,  -101.444084594791, 547.105640246329]

    # ============================================================
    # COMPUTE PROJECTION MATRIX
    # ============================================================

    try:
        p, p_inv = compute_projection_matrix(K, R, t)
    except Exception as e:
        print(f"Error: {e}")
        raise

    print_matrix("Projection matrix p", p)
    print_matrix("Inverse projection matrix p_inv", p_inv)