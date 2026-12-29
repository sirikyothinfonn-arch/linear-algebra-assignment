import sys  # Check the active Python version
import numpy as np  # Matrix operations and tolerance checking
import pandas as pd  # Read the CSV and arrange the table
import sympy as sp  # Exact ratio arithmetic and RREF

print(f"Python: {sys.version.split()[0]} | NumPy: {np.__version__} | pandas: {pd.__version__} | SymPy: {sp.__version__}")  # Print package version

df = pd.read_csv("auto_mpg_selected.csv")  # Read data directly from the CSV without a second copy
A_np = df[["u", "v", "w"]].to_numpy(dtype=float)  # Matrix A (4x3), row_id excluded
b_np = df["y"].to_numpy(dtype=float).reshape(-1, 1)  # Vector b (4x1)

A_sp = sp.Matrix([[sp.Rational(str(val)) for val in row] for row in A_np])  # Exact fraction for A
b_sp = sp.Matrix([[sp.Rational(str(val[0]))] for val in b_np])  # Exact fraction for b

N_sp = A_sp.T * A_sp  # Normal matrix N = A^T A (3x3)
c_sp = A_sp.T * b_sp  # Vector c = A^T b (3x1)
aug_Nc = N_sp.row_join(c_sp)  # Matrix plus [N | c] (3x4)

rref_Nc, pivot_cols = aug_Nc.rref()  # RREF dan lajur pangsi
x_rref_sp = rref_Nc[:, -1]  # Exact solution x_hat
x_rref = np.array(x_rref_sp.evalf(30), dtype=float).reshape(-1, 1)  # Switch to NumPy

b_hat_rref = A_np @ x_rref  # Corresponding value b_hat
r_rref = b_np - b_hat_rref  # Residual r = b - b_hat
sse_rref = float((r_rref.T @ r_rref)[0, 0])  # Sum of squares of remainders
AT_r = A_np.T @ r_rref  # Orthogonality check of A^T r
max_abs_AT_r = float(np.max(np.abs(AT_r)))  # Magnitud maksimum A^T r

print("\nLajur pivot:", pivot_cols)  # Full rank confirmed (0, 1, 2)
print("x_hat (RREF):", x_rref.flatten())  # Display coefficient
print(f"SSE (RREF) = {sse_rref:.6f} | max |A^T r| = {max_abs_AT_r:.3e}")  # Show SSE and review
