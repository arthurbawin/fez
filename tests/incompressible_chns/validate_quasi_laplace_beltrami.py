"""Numerical verification of the quasi-incompressible CSS representation."""

import argparse
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import validate_quasi_incompressible as qi


FIXTURES = Path(__file__).resolve().parent


def lb(text):
    return text.replace("set CHNS model = quasi_incompressible",
                        "set CHNS model = quasi_incompressible\n"
                        "  set surface tension representation = laplace beltrami")


def phase(text, expression):
    pattern = r"(subsection exact cahn hilliard tracer\s+set Function expression = )[^\n]+"
    text, count = re.subn(pattern, lambda m: m[1] + expression, text)
    assert count == 1
    return text


def jacobians(solver, workdir):
    fixture = (FIXTURES / "mms_quasi_incompressible_2d.prm").read_text()
    default = workdir / "default"
    explicit = workdir / "explicit_korteweg"
    qi.run(solver, default, fixture)
    qi.run(solver, explicit, fixture.replace("set CHNS model = quasi_incompressible",
                                            "set CHNS model = quasi_incompressible\n"
                                            "  set surface tension representation = korteweg"))
    a, b = qi.diagnostics(default), qi.diagnostics(explicit)
    assert len(a) == len(b) and "capillary_power" not in a[-1]
    for left, right in zip(a, b):
        assert left.keys() == right.keys()
        for key, value in left.items():
            assert (math.isnan(value) and math.isnan(right[key]) or
                    math.isclose(value, right[key], rel_tol=1e-12, abs_tol=1e-12)), key

    for dim in (2, 3):
        base = lb((FIXTURES / f"mms_quasi_incompressible_{dim}d.prm").read_text())
        # A bounded, oblique phase gradient exercises the face traction. The
        # mixed derivative also exercises the force variation for degree two.
        expression = "0.1+0.3*x+0.1*y+0.05*x*y*cos(t)"
        if dim == 3:
            expression += "+0.1*z+0.04*y*z"
        base = phase(base, expression)
        for scheme, time_case in (("bdf1", base), ("bdf2", qi.bdf2_fixture(base))):
            for momentum in (False, True):
                for tracer in (False, True):
                    for consistency in ((False, True) if momentum else (False,)):
                        case = qi.with_stabilization(time_case, momentum, tracer, consistency)
                        tag = f"{dim}d_{scheme}_m{int(momentum)}t{int(tracer)}c{int(consistency)}"
                        matches = qi.check_jacobian(qi.run(solver, workdir / tag, case))
                        print(f"{tag}: {matches} assembled Jacobians matched", flush=True)
        case = qi.with_stabilization(qi.set_degrees(base, 2, 1, 2, 2))
        matches = qi.check_jacobian(qi.run(solver, workdir / f"hessian_{dim}d", case))
        print(f"{dim}D quadratic phase: {matches} assembled Jacobians matched", flush=True)

    # On an oblique affine phase T is constant, with nonzero tangential
    # traction on every wall. Exact cancellation gives zero velocity even
    # though the tangential velocity test functions are free on slip walls.
    affine = phase(lb(fixture), "0.1+0.3*x+0.2*y")
    for field, expression in (("velocity", "0; 0"), ("pressure", "0"),
                              ("cahn hilliard potential", "0")):
        pattern = rf"(subsection exact {field}\s+set Function expression = )[^\n]+"
        affine, count = re.subn(pattern, lambda m: m[1] + expression, affine)
        assert count == 1
    affine = affine.replace("type = velocity_mms", "type = slip")
    affine = affine.replace("set body force = 0.2, -0.3", "set body force = 0, 0")
    affine = affine.replace("set compare jacobian matrix with finite differences = true",
                            "set compare jacobian matrix with finite differences = false")
    directory = workdir / "constant_stress_slip"
    qi.run(solver, directory, affine)
    rows = qi.diagnostics(directory)
    assert len(rows) >= 3 and max(r["velocity_l2"] for r in rows) < 1e-11

    periodic = lb((FIXTURES / "mms_quasi_incompressible_periodic.prm").read_text())
    periodic = periodic.replace("set write vtu results    = false", "set write vtu results    = true")
    # Periodic critical points can have exactly zero gradient. Test the output
    # here, leaving one-sided FD verification to the noncritical fields above.
    periodic = periodic.replace("set compare jacobian matrix with finite differences = true",
                                "set compare jacobian matrix with finite differences = false")
    directory = workdir / "periodic_vtu"
    qi.run(solver, directory, periodic)
    frames = list(directory.rglob("*.pvtu"))
    assert len(frames) >= 2, "Expected initial and evolved fields"
    for path in frames:
        fields = {a.get("Name") for a in ET.parse(path).findall(".//PPointData/PDataArray")}
        assert {"density", "physical_pressure", "surface_tension_force", "pressure"} <= fields, fields


def convergence(solver, workdir):
    base = lb((FIXTURES / "mms_quasi_incompressible_2d.prm").read_text())
    base = base.replace("set compare jacobian matrix with finite differences = true",
                        "set compare jacobian matrix with finite differences = false")
    # Resolve the viscous length on all three meshes in the steady study.
    base = base.replace("set kinematic viscosity = 0.001", "set kinematic viscosity = 1")
    base = base.replace("set dt               = 0.01", "set dt               = 0.5")
    base = base.replace("set t_end            = 0.02", "set t_end            = 1")
    steady = phase(base, "0.15+0.2*x+0.06*sin(pi*y)+0.03*x*y")
    steady = steady.replace("*(1+t)", "").replace("*cos(t)", "")
    steady = steady.replace("set convergence steps      = 1", "set convergence steps      = 3")
    steady = steady.replace("2, 2 : 0., 0.", "4, 4 : 0., 0.")
    # Use a non-polynomial velocity so its own interpolation error is measurable.
    steady = steady.replace("0.01*x*(1-x); 0.02*y*(1-y)",
                            "0.1*sin(pi*x)*sin(pi*y); 0.08*sin(pi*x)*sin(pi*y)")
    orders = qi.space_orders(qi.run(solver, workdir / "space", steady))
    print(f"Space L2 orders: {orders}", flush=True)

    # The quadratic spatial fields are exactly representable. A curved,
    # time-dependent phase makes the CSS force and the product term active.
    base = lb((FIXTURES / "mms_quasi_incompressible_bdf2.prm").read_text())
    base = qi.set_degrees(phase(base, "0.2+0.15*x+0.03*y*y*(1+0.2*cos(t))+0.1*sin(t)"),
                          2, 1, 2, 2)
    for scheme, expected in (("BDF1", 1), ("BDF2", 2)):
        errors = []
        for index, dt in enumerate((0.02, 0.01, 0.005)):
            text = base.replace("set scheme           = BDF2", f"set scheme           = {scheme}")
            text = text.replace("set dt               = 0.02", f"set dt               = {dt}")
            directory = workdir / f"time_{scheme}_{index}"
            qi.run(solver, directory, text)
            errors.append(qi.final_time_errors(directory))
        for field in ("u", "p", "phi", "mu"):
            rates = [math.log2(a[field] / b[field]) for a, b in zip(errors, errors[1:])]
            print(f"{scheme} {field}: {rates}", flush=True)
            assert all(expected - 0.3 < rate < expected + 0.4 for rate in rates), (field, rates)

    for name, values in orders.items():
        assert values[-1] > (2.45 if name == "velocity" else 1.65), (name, values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--suite", choices=("jacobian", "mms"), required=True)
    args = parser.parse_args()
    check = jacobians if args.suite == "jacobian" else convergence
    check(args.solver.resolve(), args.workdir.resolve())
