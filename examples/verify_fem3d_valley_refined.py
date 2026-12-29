"""Nested mesh sensitivity for RS3 3D 1."""

from examples.verify_fem3d_valley import refined

if __name__ == "__main__":
    print("level,mode,cells,lower,upper,geo,reference,difference_pct,residual")
    for row in refined():
        print(*row, sep=",", flush=True)
