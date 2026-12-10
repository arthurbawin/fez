"""Check the enhanced mass-averaged flux through the transient solver."""
import argparse
from pathlib import Path

import validate_quasi_incompressible as qi


def correction(frozen=False, scaled=False):
    return f"""
subsection Cahn Hilliard
  subsection profile correction
    set enable profile correction = true
    set frozen normal = {str(frozen).lower()}
    subsection strain scaling
      set enable = {str(scaled).lower()}
      set safety factor = 8
    end
  end
end
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    args = parser.parse_args()
    fixtures = Path(__file__).parent
    base = (fixtures / "interface_quasi_incompressible.prm").read_text()
    base = base.replace("8, 8 :", "4, 4 :").replace(
        "set Function expression = 0; 0", "set Function expression = 2*sin(2*pi*x)*sin(pi*y); 0")
    base = base.replace("set compare jacobian matrix with finite differences = false",
                        "set compare jacobian matrix with finite differences = true")
    norms = {}
    for frozen, scaled in ((False, False), (True, False), (True, True)):
        directory = args.workdir / f"frozen_{frozen}_scaled_{scaled}"
        case = base + correction(frozen, scaled)
        qi.check_jacobian(qi.run(args.solver, directory, case))
        qi.check_energy(directory, require_decay=False)
        norms[frozen, scaled] = qi.diagnostics(directory)[1]["profile_correction_flux_l2"]
    assert min(norms.values()) > 0.
    assert abs(norms[True, True] - norms[True, False]) > 1e-6, norms

    # A quadratic phase exercises the Hessian terms in div(r F) and its
    # derivative, including the frozen normal and the spatially varying ratio.
    strong = qi.with_stabilization(qi.set_degrees(base, 2, 1, 2, 2))
    qi.check_jacobian(qi.run(args.solver, args.workdir / "strong_frozen",
                             strong + correction(True, True)))
    mms = (fixtures / "mms_quasi_incompressible_2d.prm").read_text()
    qi.check_jacobian(qi.run(args.solver, args.workdir / "strong_mms",
                             qi.with_stabilization(mms) + correction()))


if __name__ == "__main__":
    main()
