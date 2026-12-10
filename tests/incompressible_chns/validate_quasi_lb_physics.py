"""Closed-box BDF1 energy and unequal-density static drop benchmarks."""

import argparse
import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import validate_quasi_incompressible as qi
from validate_chns_postprocessing import table
from validate_quasi_laplace_beltrami import FIXTURES, lb


def energy(solver, workdir):
    case = lb((FIXTURES / "interface_quasi_incompressible.prm").read_text())
    case = case.replace("tanh(2*cos(pi*x))", "0.45*cos(pi*x)+0.2*cos(pi*y)")
    case = case.replace("type = no_slip", "type = slip")
    case = case.replace("set Function expression = 0; 0",
                        "set Function expression = 0.2*sin(pi*x)*cos(pi*y); -0.2*cos(pi*x)*sin(pi*y)")
    case += """
subsection Postprocessing
  subsection chns energy
    set enable = true
    set write results = true
    set output frequency = 1
    set precision = 16
    set verbosity = verbose
  end
end
"""
    log = qi.run(solver, workdir, case)
    assert "capillary power=" in log and "BDF1 balance=" in log
    rows = qi.diagnostics(workdir)
    energies = table(workdir, "chns_energy")
    assert len(energies) == len(rows)
    for monitored, detailed in zip(energies, rows):
        for key in ("capillary_power", "energy_balance_residual"):
            assert math.isclose(monitored[key], detailed[key], rel_tol=1e-12, abs_tol=1e-13)
    scale = max(1., abs(rows[0]["total_energy"]))
    largest, capillary_work = 0., 0.
    for old, new in zip(rows, rows[1:]):
        assert new["effective_bdf_order"] == 1
        work = new["dt"] * new["capillary_power"]
        balance = (new["total_energy"] - old["total_energy"] +
                   new["dt"] * (new["viscous_dissipation"] + new["diffusive_dissipation"]) +
                   new["numerical_kinetic_energy_loss"] + new["numerical_interfacial_energy_loss"] + work)
        largest = max(largest, abs(balance))
        capillary_work = max(capillary_work, abs(work))
        assert abs(balance - new["energy_balance_residual"]) < 1e-12 * scale
    # Newton tolerance is 1e-10. An inactive CSS term would make this test vacuous.
    assert capillary_work > 1e-8 * scale
    assert largest < 5e-10 * scale, largest
    print(f"Maximum |energy balance| = {largest:.4e}; maximum |dt R| = {capillary_work:.4e}")


def drop(solver, workdir):
    import numpy as np
    from vtkmodules.vtkIOXML import vtkXMLPUnstructuredGridReader
    from vtkmodules.util.numpy_support import vtk_to_numpy

    base = (FIXTURES / "static_drop_quasi_lb.prm").read_text()
    results = []
    final = []
    for cells in (48, 64):
        for model in ("korteweg", "laplace beltrami"):
            directory = workdir / f"{model.replace(' ', '_')}_{cells}"
            case = base.replace("48, 48 :", f"{cells}, {cells} :").replace(
                "representation = laplace beltrami", "representation = " + model)
            qi.run(solver, directory, case, timeout=14400)
            rows = qi.diagnostics(directory)
            pvd, = directory.rglob("*.pvd")
            for frame in ET.parse(pvd).findall(".//DataSet"):
                time = float(frame.attrib["timestep"])
                row = min(rows, key=lambda r: abs(r["time"] - time))
                assert abs(time - row["time"]) < 1e-8
                reader = vtkXMLPUnstructuredGridReader()
                reader.SetFileName(str(pvd.parent / frame.attrib["file"]))
                reader.Update()
                grid = reader.GetOutput()
                def field(name):
                    return vtk_to_numpy(grid.GetPointData().GetArray(name))
                xy = vtk_to_numpy(grid.GetPoints().GetData())[:, :2]
                radius = math.sqrt(row["bubble_area"] / math.pi)
                distance = np.linalg.norm(xy - 0.5, axis=1)
                inner, outer = distance < radius - 0.1, distance > radius + 0.1
                assert inner.any() and outer.any(), "Both bulk plateaus must be resolved"
                pb = field("pressure")
                p = pb + field("tracer") * field("potential")
                if model == "laplace beltrami":
                    np.testing.assert_allclose(field("physical_pressure"), p, atol=3e-6, rtol=3e-6)
                    assert np.isfinite(field("surface_tension_force")).all()
                jump = float(p[inner].mean() - p[outer].mean())
                result = dict(cells=cells, model=model, time=time, radius=radius,
                              pressure_jump=jump, laplace_jump=1. / radius,
                              pb_range=float(np.ptp(pb)), max_speed=float(np.linalg.norm(
                                  field("velocity"), axis=1).max()),
                              flux_l2=row["diffusive_flux_l2"], energy=row["total_energy"],
                              capillary_power=row.get("capillary_power", 0.),
                              balance=row["energy_balance_residual"])
                results.append(result)
            assert abs(results[-1]["time"] - rows[-1]["time"]) < 1e-8
            final.append(results[-1])
            print(results[-1], flush=True)
    report = workdir / "drop_history.csv"
    with report.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Pressure, sampled maximum speed, flux and energy histories: {report}")
    # Compare bulk plateaus to the sharp-interface limit on the finer mesh.
    # Pressure errors include both h/eps and the finite eps/R correction.
    for result in final[-2:]:
        target = result["laplace_jump"]
        assert abs(result["pressure_jump"] / target - 1.) < 0.15, result
        if result["model"] == "laplace beltrami":
            assert result["pb_range"] < 0.2 * target, result
        assert math.isfinite(result["max_speed"]) and math.isfinite(result["flux_l2"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--suite", required=True, choices=("energy", "drop"))
    args = parser.parse_args()
    check = energy if args.suite == "energy" else drop
    check(args.solver.resolve(), args.workdir.resolve())
