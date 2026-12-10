"""Check the enhanced profile correction applied in the phase row only.

With `in continuity = false`, the correction flux C leaves the continuity row:
the mass flux becomes rho v - rho'(phi) C and the momentum gets the skew
relative convection by -rho'(phi) C. The cases check the assembled Jacobian
against finite differences, the conservation of the phase and of the affine
mass, and the closure of the BDF1 energy identity with the work
(C, grad mu - rho'(phi) g), with and without gravity.
"""
import argparse
from pathlib import Path

import validate_quasi_incompressible as qi


def correction(in_continuity, frozen=True, scaled=False):
    return f"""
subsection Cahn Hilliard
  subsection profile correction
    set enable profile correction = true
    set frozen normal = {str(frozen).lower()}
    set in continuity = {str(in_continuity).lower()}
    subsection strain scaling
      set enable = {str(scaled).lower()}
      set safety factor = 8
    end
  end
end
"""


def with_gravity(text):
    assert text.count("set body force = 0, 0") == 1
    return text.replace("set body force = 0, 0", "set body force = 0, -1")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    args = parser.parse_args()
    fixtures = Path(__file__).parent
    base = (fixtures / "interface_quasi_incompressible.prm").read_text()
    base = base.replace("8, 8 :", "4, 4 :").replace(
        "set Function expression = 0; 0",
        "set Function expression = 2*sin(2*pi*x)*sin(pi*y); 0")
    base = base.replace(
        "set compare jacobian matrix with finite differences = false",
        "set compare jacobian matrix with finite differences = true")

    rows = {}
    for name, case in (
            ("phase_only", base + correction(False)),
            ("phase_only_scaled", base + correction(False, scaled=True)),
            ("phase_only_gravity", with_gravity(base) + correction(False)),
            ("shared_gravity", with_gravity(base) + correction(True))):
        directory = args.workdir / name
        qi.check_jacobian(qi.run(args.solver, directory, case))
        qi.check_energy(directory, require_decay=False)
        rows[name] = qi.diagnostics(directory)
        assert rows[name][1]["profile_correction_flux_l2"] > 0.

    # The two placements of C give different solutions.
    shared, phase_only = rows["shared_gravity"][-1], rows["phase_only_gravity"][-1]
    assert abs(shared["total_energy"] - phase_only["total_energy"]) > 1e-12, \
        (shared["total_energy"], phase_only["total_energy"])

    # The tracer SUPG strong residual already contains -div C: it stays
    # available, with a quadratic phase for the Hessian terms.
    tracer_supg = qi.with_stabilization(qi.set_degrees(base, 2, 1, 2, 2),
                                        supg=False, consistency=False)
    qi.check_jacobian(qi.run(args.solver, args.workdir / "phase_only_tracer_supg",
                             tracer_supg + correction(False)))

    reject = args.workdir / "rejected"
    qi.check_rejected_configuration(
        args.solver, reject / "implicit_normal", base + correction(False, frozen=False),
        "in continuity = false requires enable profile correction = true and "
        "frozen normal = true")
    qi.check_rejected_configuration(
        args.solver, reject / "supg", qi.with_stabilization(base) + correction(False),
        "in continuity = false is not implemented with enable supg = true")
    qi.check_rejected_configuration(
        args.solver, reject / "mass_continuity",
        base + correction(False) +
        "\nsubsection Cahn Hilliard\n"
        "  set quasi incompressible mass continuity = true\nend\n",
        "in continuity = false is not available with quasi incompressible mass "
        "continuity")


if __name__ == "__main__":
    main()
