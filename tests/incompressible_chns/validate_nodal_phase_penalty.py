#!/usr/bin/env python3
"""Check active nodal penalty: BDF1/BDF2 energy, conservation and MPI agreement.

python3 tests/incompressible_chns/validate_nodal_phase_penalty.py \
  --solver buildRelease/incompressible_chns --workdir /tmp/fez-penalty-check
Add --bubble-prm tmp/incompressible_chns/static_bubble/static_bubble1000.prm
for a three-step smoke calculation on the actual bubble mesh, not the full run.
"""
import argparse
import csv
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import validate_quasi_incompressible as validation


def check(directory, require_active=True):
    rows = validation.diagnostics(directory)
    first = rows[0]
    scale = max(1., abs(first['total_energy']))
    assert len(rows) >= 3
    active = any(row['phase_penalty_energy'] > 1e-14 for row in rows[1:])
    if require_active:
        assert active, 'No numerically significant penalty activation'
    for row in rows:
        for key in ['phase_penalty_energy', 'phi_min_nodal', 'density_affine_min_nodal']:
            assert math.isfinite(row[key]), (key, row)
        assert row['phase_penalty_energy'] >= 0
        assert row['density_affine_min_nodal'] > 0
        assert row['phi_min_nodal'] <= row['phi_min_q']+1e-10
        assert abs(row['phase_integral']-first['phase_integral']) < 2e-9
        assert abs(row['mass_affine']-first['mass_affine']) < 2e-7
        assert abs(row['temporal_energy_balance_residual']) < 2e-8*scale
        if row['effective_bdf_order'] == 1:
            assert row['phase_penalty_numerical_loss'] >= 0
            assert abs(row['energy_balance_residual']) < 2e-9*scale
    error = max(abs(r['temporal_energy_balance_residual']) for r in rows)
    state = 'active penalty' if active else 'penalty configured, negligible activation at these early times'
    print(f'{directory.name}: {state}, positive nodal density, conserved phase/mass; '
          f'temporal energy residual {error:.3e}', flush=True)
    return rows


def fixture():
    text = (Path(__file__).parent/'energy_quasi_incompressible.prm').read_text()
    text = text.replace('set density             = 20', 'set density             = 1000')
    text = text.replace('set mobility model      = degenerate_absolute',
                        'set mobility model = constant\n'
                        '  set mobility = 6.1e-5\n'
                        '  set enable density mobility compensation = true\n'
                        '  set density mobility compensation cap = 2.5e5\n'
                        '  set phase lower bound penalty coefficient = 1e5')
    text = text.replace('set interface thickness = 1', 'set interface thickness = 7.81e-3')
    text = text.replace('set surface tension     = 1', 'set surface tension     = 1.96')
    text = text.replace('set body force = 0.2, -0.3', 'set body force = 0, 0')
    text = text.replace('subsection Line search\n    set enable = false', 'subsection Line search\n    set enable = true')
    text = text.replace('set Function expression = 0.05*sin(pi*x)^2*sin(2*pi*y); '
                        '-0.05*sin(2*pi*x)*sin(pi*y)^2',
                        'set Function expression = 0; 0')
    text = text.replace('set Function expression = 0.2',
                        'set Function expression = -1.00004+0.00002*cos(pi*x)*cos(pi*y)')
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solver', type=Path, required=True)
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--mpiexec', type=Path)
    parser.add_argument('--bubble-prm', type=Path)
    args = parser.parse_args()
    solver, work = args.solver.resolve(), args.workdir.resolve()
    text = fixture()
    for scheme, case in [('bdf1', text), ('bdf2', validation.bdf2_fixture(text)),
                         # Some nodes start 1e-9 above the hinge; diagnostics
                         # use doubles rather than the lower VTU precision.
                         ('crossing_bdf2', validation.bdf2_fixture(text.replace('0.00002*cos', '0.000040001*cos')))]:
        directory = work/scheme
        validation.run(solver, directory, case)
        rows = check(directory)
        if scheme == 'crossing_bdf2':
            assert rows[0]['phi_max_nodal'] > -1.
            assert rows[-1]['phi_max_nodal'] < -1.
            print('Initially inactive nodes crossed phi=-1 and activated the penalty.', flush=True)
    for name, case, message in [
        ('negative_kappa', text.replace('penalty coefficient = 1e5', 'penalty coefficient = -1'),
         'phase lower bound penalty coefficient'),
        ('abels', text.replace('set CHNS model = quasi_incompressible', 'set CHNS model = abels'),
         'The phase lower bound penalty requires'),
        ('degree_two', text.replace('set Tracer degree     = 1', 'set Tracer degree     = 2'),
         'The nodal phase lower bound penalty requires'),
    ]:
        validation.check_rejected_configuration(solver, work/name, case, message)
        print(f'Unsupported configuration rejected: {name}', flush=True)
    if args.mpiexec:
        directory = work/'bdf2_mpi2'
        validation.run(solver, directory, validation.bdf2_fixture(text),
                       (str(args.mpiexec), '-n', '2'))
        parallel, serial = check(directory), validation.diagnostics(work/'bdf2')
        assert len(parallel) == len(serial)
        for a, b in zip(parallel, serial):
            for key in ['phase_penalty_energy', 'total_energy', 'phase_integral',
                        'mass_affine', 'phi_min_nodal', 'density_affine_min_nodal']:
                assert abs(a[key]-b[key]) < 2e-8*max(1., abs(b[key])), key
        print('Serial / two-rank nodal penalty diagnostics agree.', flush=True)
    if args.bubble_prm:
        prm = args.bubble_prm.resolve()
        text = prm.read_text()
        mesh = re.search(r'set mesh file\s*=\s*(.+)', text)[1]
        mesh = (solver.parent/mesh).resolve()
        assert mesh.is_file()
        text = re.sub(r'(set mesh file\s*=\s*)[^\n]+', lambda m: m[1]+str(mesh), text)
        text = re.sub(r'(set output directory\s*=\s*)[^\n]+',
                      r'\g<1>./results_bubble_penalty_smoke/', text)
        text = re.sub(r'(set t_end\s*=\s*)[^\n]+', r'\g<1>0.01', text)
        text = re.sub(r'(set write vtu results\s*=\s*)true', r'\g<1>false', text)
        directory = work/'bubble_three_steps'
        validation.run(solver, directory, text)
        check(directory, require_active=False)


if __name__ == '__main__':
    main()
