"""Rerun the complete inventory and the diagnostic studies."""

from examples.audit_fem3d_diagnostics import ROOT, audit
from examples.run_fem3d_repeat import main

if __name__ == "__main__":
    main(ROOT, audit)
