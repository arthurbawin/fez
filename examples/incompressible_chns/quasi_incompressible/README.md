# Quasi-incompressible Cahn-Hilliard Navier-Stokes

This directory documents the `quasi_incompressible` model of the
`incompressible_chns` solver: a two-phase Cahn-Hilliard Navier-Stokes model
with mass-averaged velocity, discretized with the fully discrete,
unconditionally energy-stable Galerkin scheme of

> A. Brunk and M. F. P. ten Eikelder, *A simple, fully-discrete,
> unconditionally energy-stable method for the two-phase Navier-Stokes
> Cahn-Hilliard model with arbitrary density ratios*, J. Comput. Phys. 548
> (2026), 114558.

It is selected with

```text
subsection Cahn Hilliard
  set CHNS model = quasi_incompressible
end
```

## Model

### Notation and mixture laws

Fluid 0 corresponds to $\phi = 1$ and fluid 1 to $\phi = -1$. With the
densities $\rho_0, \rho_1$ and the dynamic viscosities
$\eta_i = \rho_i \nu_i$ (FEZ takes kinematic viscosities $\nu_i$ as input),

$$
\rho(\phi) = \frac{1+\phi}{2}\rho_0 + \frac{1-\phi}{2}\rho_1,
\qquad
\alpha = \frac{\rho_1-\rho_0}{\rho_0+\rho_1},
\qquad
\tilde\sigma = \frac{3\sigma}{2\sqrt 2}.
$$

The mass density $\rho(\phi)$ is affine and is used for the mass, the
convective mass flux and gravity. The inertia and the viscosity use positive
extensions, i.e. the same laws evaluated at the clipped phase:

$$
\tilde\rho(\phi) = \rho(\max(-1, \min(1, \phi))),
\qquad
\tilde\eta(\phi) = \eta(\max(-1, \min(1, \phi))).
$$

The phase unknown itself is never clipped. The mobility $M(\phi) \ge 0$ is

| `mobility model` | $M(\phi)$ |
|---|---|
| `constant` | `mobility` |
| `degenerate_absolute` | $m_0\,\varepsilon^2\,\lvert 1-\phi^2 \rvert$, with $m_0$ = `degenerate absolute mobility prefactor` |

For either **base** mobility, optional density compensation gives

$$
M_c(\phi)=M_b(\phi)\min\!\left[\left(\frac{\bar\rho}{\tilde\rho(\phi)}\right)^2,L\right],
\qquad \bar\rho=(\rho_0+\rho_1)/2.
$$

```text
subsection Cahn Hilliard
  set CHNS model = quasi_incompressible
  set mobility model = constant
  set mobility = 6.1e-5
  set enable density mobility compensation = true
  set density mobility compensation cap = 2.5e5
end
```

This option uses the positive clipped density extension, without clipping the
phase unknown. The assembled mobility, its Jacobian derivative, manufactured
sources, dissipation diagnostics and VTU `mobility` field all use the same law.
For a degenerate absolute base with $m_0=0.1$ and $L=1000$, replace the
mobility settings above with:

```text
  set mobility model = degenerate_absolute
  set degenerate absolute mobility prefactor = 0.1
  set enable density mobility compensation = true
  set density mobility compensation cap = 1000
```

The compensated degenerate law still vanishes at $\phi=\pm1$.
At a cap kink the derivative of the capped multiplier is used (zero);
the base mobility derivatives are retained through the product rule.
At the density extension endpoints the derivative from inside [-1,1] is used.
For the constant-base example above,
For densities 1000 and 1, the pure gas multiplier is capped from 250500.25
to 250000, giving $M_c=15.25$; the pure liquid gives approximately
$M_c=1.52805\times10^{-5}$. Algebraically,
$M_c(\tilde\rho/\bar\rho)^2=M_b$ wherever the cap is inactive. This identity
does not establish equal relaxation rates for the full coupled system.

### Equations

The unknowns are the velocity $\mathbf v$, the pressure $p$, the phase
$\phi$ and the chemical potential $\mu$. The pressure is the shifted pressure
$p = p^* + p_r - \phi\mu$, so that the capillary force reads
$\phi\nabla\mu$. With $\mathbf J = M(\phi)(\nabla\mu + \alpha\nabla p)$:

$$
\begin{aligned}
&\nabla\cdot\mathbf v - \alpha\,\nabla\cdot\mathbf J = 0,\\
&\tilde\rho\,\partial_t\mathbf v + \tfrac12(\partial_t\tilde\rho)\,\mathbf v
 + \rho\,(\mathbf v\cdot\nabla)\mathbf v
 + \tfrac12\,[\nabla\cdot(\rho\mathbf v)]\,\mathbf v
 - \nabla\cdot\Big[\tilde\eta\big(\nabla\mathbf v + \nabla\mathbf v^T
 - \tfrac{2}{d}(\nabla\cdot\mathbf v)\mathbf I\big)\Big]
 + \nabla p + \phi\nabla\mu = \rho\,\mathbf g,\\
&\partial_t\phi + \nabla\cdot(\phi\mathbf v) - \nabla\cdot\mathbf J = 0,\\
&\mu - \frac{\tilde\sigma}{\varepsilon}(\phi^3-\phi)
 + \tilde\sigma\varepsilon\,\Delta\phi = 0.
\end{aligned}
$$

Multiplying the phase equation by $(\rho_0-\rho_1)/2$ and the continuity
equation by $(\rho_0+\rho_1)/2$ and adding them, the diffusive fluxes cancel
and the mass of the affine density is conserved:
$\partial_t\rho + \nabla\cdot(\rho\mathbf v) = 0$. For $-1 \le \phi \le 1$,
$\tilde\rho = \rho$ and the momentum equation is equivalent to its
conservative form; outside $[-1, 1]$, the extended inertia is the
regularization used by the scheme.

### Boundary conditions

The domain must be closed:

- fluid boundaries are `no_slip` ($\mathbf v = 0$) or `slip`
  ($\mathbf v\cdot\mathbf n = 0$, zero tangential traction);
- Cahn-Hilliard boundaries are `no_flux`, which imposes naturally
  $\nabla\phi\cdot\mathbf n = 0$ and $\mathbf J\cdot\mathbf n = 0$;
- the pressure is defined up to a constant, fixed by exactly one of
  `enforce zero mean pressure` or `fix pressure constant`.

Manufactured solutions may use `velocity_mms` and `dirichlet_mms`. With
`quasi incompressible periodic box = true`, the opposite faces $2k$ and
$2k+1$ of a colorized `rectangle` are identified for every field; this
requires quadrilaterals, no boundary condition, zero body force, and a
pressure pinned at an interior `pressure reference point`.

## Discretization

### Weak form

For test functions $(\mathbf z, q, \psi, \chi)$, with $\mathbf z$ vanishing
on `no_slip` walls and $\mathbf z\cdot\mathbf n = 0$ on `slip` walls:

$$
\begin{aligned}
&-(q, \nabla\cdot\mathbf v) - \alpha\,(\mathbf J, \nabla q) = 0,\\
&(\tilde\rho\,\partial_t\mathbf v, \mathbf z)
 + \tfrac12(\partial_t\tilde\rho\,\mathbf v, \mathbf z)
 + \tfrac12(\rho\,(\mathbf v\cdot\nabla)\mathbf v, \mathbf z)
 - \tfrac12(\rho\,(\mathbf v\cdot\nabla)\mathbf z, \mathbf v)
 + (\tilde\eta\,(\nabla\mathbf v + \nabla\mathbf v^T), \nabla\mathbf z)
 - \tfrac2d(\tilde\eta\,\nabla\cdot\mathbf v, \nabla\cdot\mathbf z)\\
&\qquad - (p, \nabla\cdot\mathbf z) + (\phi\nabla\mu, \mathbf z)
 - (\rho\,\mathbf g, \mathbf z) = 0,\\
&(\partial_t\phi, \psi) - (\phi\mathbf v, \nabla\psi)
 + (\mathbf J, \nabla\psi) = 0,\\
&(\mu, \chi) - \frac{\tilde\sigma}{\varepsilon}(\phi^3-\phi, \chi)
 - \tilde\sigma\varepsilon\,(\nabla\phi, \nabla\chi) = 0.
\end{aligned}
$$

The two convective integrals cancel for $\mathbf z = \mathbf v$.

### Time discretization (BDF1)

Given $(\mathbf v^n, \phi^n)$, the four fields at $t^{n+1}$ are computed
simultaneously, with $\Delta t_n = t^{n+1} - t^n$. Every coefficient without a
superscript is evaluated at $t^{n+1}$, except:

- the first inertia term uses the previous density:
  $\tilde\rho(\phi^n)\,(\mathbf v^{n+1}-\mathbf v^n)/\Delta t_n
  + \big(\tilde\rho(\phi^{n+1})-\tilde\rho(\phi^n)\big)/(2\Delta t_n)\,\mathbf v^{n+1}$;
- the double-well potential uses the exact divided difference of
  $F(s) = (s^2-1)^2/4$:

$$
\frac{\tilde\sigma}{\varepsilon}\,
\frac{(\phi^{n+1}+\phi^n)\big((\phi^{n+1})^2+(\phi^n)^2-2\big)}{4},
\qquad
\frac{(\phi^{n+1}+\phi^n)\big((\phi^{n+1})^2+(\phi^n)^2-2\big)}{4}\,
(\phi^{n+1}-\phi^n) = F(\phi^{n+1}) - F(\phi^n),
$$

which reduces to $\tilde\sigma(\phi^3-\phi)/\varepsilon$ when
$\phi^{n+1} = \phi^n$.

### Space discretization

The velocity and pressure use a Taylor-Hood pair (e.g. $P_2/P_1$ or
$Q_2/Q_1$), or equal orders with PSPG (see Stabilization), and the phase and potential use continuous elements of degree
$\ge 1$. The energy identity below requires the same space for the phase and
the potential; with different degrees (e.g. a $P_2$ phase and a $P_1$
potential) the scheme still runs, but the identity no longer holds. The fully
coupled nonlinear system is solved with Newton's

method and the exact Jacobian; the fields at $t^n$ are fixed during the
solve. The SUPG/PSPG stabilization below is optional and off by default.

### Discrete energy identity

Testing with $\mathbf z = \mathbf v^{n+1}$, $q = p^{n+1}$,
$\psi = \mu^{n+1}$ and $\chi = \phi^{n+1}-\phi^n$, and treating gravity with
$q = \psi = \mathbf g\cdot\mathbf x$ (affine, hence in the discrete spaces up
to a constant for $q$), gives

$$
E^{n+1} - E^n
+ \Delta t_n\int_\Omega M\,\lvert\nabla\mu + \alpha\nabla p\rvert^2
+ \frac{\Delta t_n}{2}\int_\Omega \tilde\eta\,
  \Big\lvert\nabla\mathbf v + \nabla\mathbf v^T
  - \tfrac2d(\nabla\cdot\mathbf v)\mathbf I\Big\rvert^2
+ \frac12\int_\Omega \tilde\rho(\phi^n)\,\lvert\mathbf v^{n+1}-\mathbf v^n\rvert^2
+ \frac{\tilde\sigma\varepsilon}{2}\int_\Omega
  \lvert\nabla\phi^{n+1}-\nabla\phi^n\rvert^2 = 0,
$$

with the total energy

$$
E = \int_\Omega \frac{\tilde\rho(\phi)}{2}\lvert\mathbf v\rvert^2
+ \frac{\tilde\sigma}{\varepsilon}F(\phi)
+ \frac{\tilde\sigma\varepsilon}{2}\lvert\nabla\phi\rvert^2
- \rho(\phi)\,\mathbf g\cdot\mathbf x .
$$

The two integrals with $\Delta t_n$ are the physical (diffusive and viscous)
dissipations; the last two are the numerical dissipation of the scheme. The
energy is therefore non-increasing for any time step with the default Korteweg force.

### Laplace-Beltrami surface tension

The default is `surface tension representation = korteweg`. To use the diffuse
surface stress on a fixed mesh, select

```prm
subsection Cahn Hilliard
  set CHNS model = quasi_incompressible
  set surface tension representation = laplace beltrami
end
```

Denote the pressure unknown above by $p_B$. The physical pressure is
$p_B+\phi\mu$ and the diffusive flux uses $\nabla\mu+\alpha\nabla p_B$
in both representations. Write $g=\nabla\phi$, $n=g/|g|$ and
$T=(\sigma/2)|g|(I-n\otimes n)$. The additional momentum residual is

$$
(\mu\nabla\phi,z)+(T,\nabla z)-\int_{\partial\Omega}(T n_{\partial\Omega})\cdot z.
$$

All fields are evaluated at the current Newton state. Periodic seams are
interior faces. At zero phase gradient the stress, strong force and their
selected Newton variations are zero. There is no gradient floor. The stress
has a cusp at zero and the strong-force derivative can grow near critical points.

The strong momentum residual uses $\nabla(\phi\mu)-\nabla\cdot T$.
On affine $P_1$ simplices $T$ is constant within each cell. Its divergence
then enters the Galerkin force through jumps between cells, while its
elementwise contribution to SUPG/PSPG vanishes. Degree-two phase and
potential spaces permit a nonzero elementwise curvature. The VTU vector
`surface_tension_force` recovers $\nabla\cdot T$ by weak projection onto
continuous linear elements with a lumped mass matrix, including boundary
traction. The scalar `physical_pressure` evaluates $p_B+\phi\mu$ pointwise. The local operators and weak projection follow the
[CHNS reference implementation](https://github.com/malolescoul/fez_PR/tree/feat/enhanced-profile-correction).

Both representations write the affine mixture density as `density`. At
$\phi=+1$ it equals the density of Fluid 0, and at $\phi=-1$ that of Fluid 1.
With Korteweg, `surface_tension_force` is $\mu\nabla\phi$, the force per unit
volume in the same physical-pressure convention as the LB force. Its gradient
is evaluated on each cell and can jump across faces.

With $z=v^{n+1}$ the added residual is the signed power $R$. For closed or
periodic Galerkin BDF1 steps the balance is
$\Delta E+\Delta t(D_\mathrm{visc}+D_\mathrm{diff})+L_\mathrm{num}+\Delta t\,R=0$.
The energy table and detailed CSV record `capillary_power` and include
$\Delta t\,R$ in `energy_balance_residual`. The estimate permits physical
energy growth when $R<0$. Stabilized runs also contain the work of their
residual-based test terms. BDF2 reports the power and its temporal balance.

### BDF2 variant

With `scheme = BDF2` (and `bdf start method = BDF1`), the inertia becomes
$\sqrt{\tilde\rho}\,D_t^{BDF2}(\sqrt{\tilde\rho}\,\mathbf v)$, the phase rate
uses the BDF2 derivative, and the potential uses the implicit
$\phi^3-\phi$. This variant is second order in time, but the energy estimate
above is not proved for it. The diagnostics report the corresponding BDF2
modified energies and identity residuals for constant time steps.

### Stabilization

With `enable supg` and/or `enable tracer supg` (`subsection Stabilization`),
element terms built on the strong residuals are added. The time derivatives in
these residuals are the discrete ones of the Galerkin scheme
($\partial_t\to$ `inertia`, BDF phase rate) and the manufactured sources are
included, so the terms vanish for the exact solution:

$$
\begin{aligned}
R_m &= \mathrm{inertia}(\mathbf v) + \rho(\nabla\mathbf v)\mathbf v
 + \tfrac12\big(\rho\nabla\cdot\mathbf v + \beta\,\mathbf v\cdot\nabla\phi\big)\mathbf v
 - \tilde\eta\big(\Delta\mathbf v + (1-\tfrac2d)\nabla\nabla\cdot\mathbf v\big)\\
&\qquad - 2\tilde\eta'\big(\mathbf D(\mathbf v) - \tfrac1d(\nabla\cdot\mathbf v)\mathbf I\big)\nabla\phi
 + \nabla p + \phi\nabla\mu - \rho\mathbf g,\\
R_\phi &= D_t\phi + \mathbf v\cdot\nabla\phi + \phi\nabla\cdot\mathbf v - \nabla\cdot\mathbf J,\qquad
\nabla\cdot\mathbf J = M'\nabla\phi\cdot(\nabla\mu+\alpha\nabla p) + M(\Delta\mu+\alpha\Delta p),
\end{aligned}
$$

with $\beta = (\rho_1-\rho_2)/2$. With the fine scales
$\mathbf v' = -(\tau_m/\tilde\rho)R_m$ and $\phi' = -\tau_\phi R_\phi$, the
added terms are, on each cell $K$:

| Term | Row | Enabled by |
|---|---|---|
| $+\tau_m(R_m, (\mathbf v\cdot\nabla)\mathbf z)_K$ | momentum (SUPG) | `enable supg` |
| $-(\tau_m/\tilde\rho)(R_m, \nabla q)_K$ | continuity (PSPG, row assembled as $-(C)$) | `enable supg` |
| $+(\tau_m/\tilde\rho)(\phi R_m, \nabla\psi)_K$ | phase (mass consistency) | `enable supg` and `quasi incompressible mass consistency` (default `true`) |
| $+\tau_\phi(R_\phi, \mathbf v\cdot\nabla\psi)_K$ | phase (SUPG) | `enable tracer supg` |

The mass consistency term is the flux $\phi\mathbf v'$ of the phase equation.
With it, $\beta\,$(phase) $+\bar\rho\,$(continuity) gives
$\partial_t\rho + \nabla\cdot(\rho\mathbf v + \rho\mathbf v' + \beta\phi'\mathbf v) = 0$;
without it, $\mathbf v'$ carries $\bar\rho = (\rho_1+\rho_2)/2$ instead of
$\rho$, which in the light phase is a spurious mass flux of about
$\bar\rho\,\mathbf v'$. All terms vanish for $q = 1$ and $\psi = 1$, so
$\int\phi$ and $\int\rho$ are conserved as without stabilization.

$\tau_m$ and $\tau_\phi$ follow `StabilizationTools::compute_tau_supg`, with the
velocity degree and $\nu = \tilde\eta/\tilde\rho$ for $\tau_m$, the phase degree
and the diffusivity $2M\tilde\sigma/\varepsilon$ for $\tau_\phi$. Both are
evaluated with $\mathbf v^n$ and $\phi^n$: they do not depend on the unknowns,
and the Newton Jacobian, which differentiates $1/\tilde\rho(\phi)$, the SUPG
test functions and both strong residuals, is exact.

Remarks:

- PSPG is optional with Taylor-Hood pairs and required with equal
  velocity/pressure orders, which are accepted only with `enable supg`.
- On simplices, $\Delta p = 0$ for a $P_1$ pressure and $\Delta\mu = 0$ for a
  $P_1$ potential: $R_\phi$ then lacks $M(\Delta\mu + \alpha\Delta p)$, as for
  any SUPG method on linear elements.
- The stabilization terms are not sign-definite when tested with
  $(\mathbf v, -p, \mu, \cdot)$: the energy identity above then holds up to
  their work, which appears in `energy_balance_residual`.

## Nodal lower-bound penalty

An optional, one-sided Moreau-Yosida penalty acts below phi = -1:

$$
E_{p,h}=\frac{\kappa_p}{2}\sum_i m_i\min(\phi_i+1,0)^2,
\qquad m_i=\int_\Omega\psi_i\,dx.
$$

```text
subsection Cahn Hilliard
  set phase lower bound penalty coefficient = 1e5
end
```

The default is zero (disabled). This option requires the quasi-incompressible
model, degree-one tracer and potential, and no manufactured source terms.
It uses nodal values and positive row-sum lumped masses, rather than evaluating
the hinge at interior quadrature points. It supports P1 simplices and Q1 cells
on the existing fixed-mesh formulation.

The potential residual receives
`-sum_i m_i kappa_p min(phi_i+1,0) chi_i`. Its semi-smooth Jacobian uses
kappa_p below -1 and zero at and above -1. The phase and momentum equations
are unchanged. The coefficient is dimensional in the same convention as
`sigma_tilde / epsilon`; it is not multiplied by that well coefficient.

For BDF1, the fully implicit penalty adds the non-negative convexity remainder
`sum_i m_i [g'(a_i)(a_i-b_i)-g(a_i)+g(b_i)]` to the numerical interfacial
energy loss. The energy identity therefore includes both the lumped penalty
energy and this loss. For BDF2 the penalty is also implicit: its nodal temporal
power is included in the tested temporal balance, without asserting a general
BDF2 physical-energy inequality.

The bulk, interfacial, total and phase-resolved energies include the lumped
penalty. With the option enabled, the detailed CSV additionally outputs
`phase_penalty_energy`, `phase_penalty_temporal_power`,
`phase_penalty_numerical_loss` (BDF1 only), `phi_min_nodal`, `phi_max_nodal`
and `density_affine_min_nodal`. The energy table also identifies the penalty
energy and temporal power separately. Nodal extrema are reduced over MPI
ranks using the actual solution coefficients, independently of VTU precision.

A finite penalty allows a small undershoot: it is not a hard constraint or
a clipping operation. A local linearization in a uniform gas gives
`phi+1 ~ mu/(2 sigma_tilde/epsilon + kappa_p)`. Positivity of the affine
density must therefore still be checked in the nodal diagnostics.

## Enhanced profile correction

The nested parameters below select the transported-field correction from
`malolescoul/fez_PR`, branch `feat/enhanced-profile-correction` at `f437546`.

```text
subsection Cahn Hilliard
  subsection profile correction
    set enable profile correction = true
    set profile correction strength = 0.6
    set frozen normal = true
    subsection strain scaling
      set enable = true
      set target iso = 0.9999
      set safety factor = 2
    end
  end
end
```

All three switches default to false. For the implicit normal, set `frozen normal = false`.
The weak phase flux is $J+C$ with $J=M\nabla(\mu+\alpha p)$.
The continuity row uses the same $C$ multiplied by $-\alpha$ in the weak
pressure-gradient term. Eliminating $J+C$ between the two balances gives the
affine-density mass balance. The equivalent mass-continuity option performs
this elimination explicitly.

With $g=\nabla\phi_h$, $q=\max(1-\phi_h^2,0)/(\sqrt{2}\varepsilon)$,
$\delta=10^{-4}/\varepsilon$ and $\beta=0.05$, the implicit flux is
$C=Kr(1-Q/R)g$, where $Q^2=(1+\beta^2)q^2+\delta^2$ and
$R^2=|g|^2+\beta^2q^2+\delta^2$. It vanishes at the equilibrium gradient
and remains finite at zero gradient. The amplitude
$K=2s\tilde\sigma M_{\rm ref}/\varepsilon$ uses the same base mobility as the
existing QI correction. This keeps its strength independent of the density
compensation.

With the frozen normal, $e$ is the direction of the previous phase gradient,
and $w=|g^n|^2/(|g^n|^2+\delta^2)$. The flux is
$Kr w[(g\cdot e)-(1-\phi_h^2)/(\sqrt{2}\varepsilon)]e$ and vanishes when
$g^n=0$. Optional strain scaling builds $r$ from the normal stretching rate
of the previous **mass-averaged velocity**, dilates it across neighboring cells,
and smooths it with the Helmholtz operator. It is recomputed after mesh transfer
before the next solve and held fixed during Newton. With scaling disabled,
$r=1$. VTU output includes `interface_normal_strain` and
`profile_correction_strain_ratio` when the scaling field has been computed.

Tracer SUPG uses $-\nabla\cdot C$, including the spatial derivative of $r$,
and its Newton derivative. The energy diagnostic uses the work
$(C,\nabla\mu+\alpha\nabla p)$. Manufactured solutions support the implicit
normal with constant strength. The history-dependent options can be verified
with the assembled finite-difference Jacobian on a transient physical case.

### Correction in the phase row only

Combining the phase and continuity rows above gives

$$
\frac{D\phi}{Dt}=\frac{\rho(\phi)}{\bar\rho}\,\nabla\cdot(J+C),
$$

so in the light phase the correction is throttled like $J$:
$\rho/\bar\rho=0.002$ in the gas of Hysing case 2, $0.18$ in case 1.
With

```text
subsection Cahn Hilliard
  subsection profile correction
    set enable profile correction = true
    set frozen normal = true
    set in continuity = false
  end
end
```

$C$ is removed from the continuity row and kept in the phase row:

$$
\nabla\cdot\mathbf v-\alpha\nabla\cdot J=0,\qquad
\partial_t\phi+\nabla\cdot(\phi\mathbf v)-\nabla\cdot(J+C)=0,
\qquad
\frac{D\phi}{Dt}=\frac{\rho}{\bar\rho}\nabla\cdot J+\nabla\cdot C .
$$

The correction then acts at full strength in both phases, like a flux of the
volume fraction, while the physical flux $J$ and its coupling are unchanged.
With $\beta=\rho'(\phi)=(\rho_0-\rho_1)/2$, the affine density satisfies
$\partial_t\rho+\nabla\cdot(\rho\mathbf v-\beta C)=0$: phase and mass stay
conserved, with the mass flux $\rho\mathbf v-\beta C$. The momentum is
convected by this flux in skew-symmetric form, which adds

$$
-\tfrac{\beta}{2}\big[((\nabla\mathbf v)C,\mathbf z)-((\nabla\mathbf z)C,\mathbf v)\big]
$$

to the weak momentum row. This term does no work on $\mathbf v$; the energy
diagnostic uses the work $(C,\nabla\mu-\beta\mathbf g)$, where the gravity
part is the work of the relative mass flux. The option defaults to `true`
(previous formulation). `false` requires the frozen normal: the tangential
anti-diffusion of the implicit normal would no longer be throttled in the
light phase. It is not available with `enable supg` (the strong momentum
residual lacks the relative convection) nor with the mass-continuity option.
Tracer SUPG remains available, as the strong phase residual is unchanged.
`tests/incompressible_chns/validate_quasi_phase_only_profile.py` checks the
assembled Jacobian, the phase and mass conservation and the closure of the
BDF1 energy identity with and without gravity.

## Interface-band mesh adaptation

```text
subsection Mesh
  subsection Adaptation
    set enable = true
    set strategy = local refinement
    subsection Local refinement
      set refinement strategy = interface band
      set variables for adaptation = phase_tracer
      set interface band thresholds = 0.9, 0.999
      set interface band margin = 1
      set min grid level = 1
      set max grid level = 4
      set number of prerefinement steps = 3
      set adapt frequency = 1
    end
  end
end
```

[rising_bubble_interface_band.prm](rising_bubble_interface_band.prm) combines the two options in Hysing case 1.

Use quadrilaterals (hexahedra in 3D) with tree-based p4est adaptation.
A cell crossing $\phi=0$ has distance zero. Otherwise the closest phase
node sets its distance through $\sqrt{2}\varepsilon|\operatorname{atanh}\phi|$,
smoothly continued near the pure phases. In this example the inner and outer
bands target levels 4 and 3, and the bulk targets level 1. The margin extends
each band by one $\varepsilon$. Each adaptation can change one level.
With `combine with kelly = true`, the bands prescribe minimum levels and
Kelly can request additional refinement on the selected variables, for example
`velocity, phase_tracer`. Mesh transfer interpolates the BDF history.
Conservation across a coarsening operation is limited by that interpolation.

## Reconstructed profile correction

An optional implicit flux $C$ restores the equilibrium tanh profile:

```text
subsection Cahn Hilliard
  set enable profile correction   = true
  set profile correction strength = 0.6
end
```

$C$ is added to the diffusive flux $J$ in **both** the continuity and phase
rows, so the affine density remains locally conserved:
$-\alpha(J+C,\nabla q)$ and $(J+C,\nabla\psi)$. It is evaluated on the
reconstruction $\phi_r=\tanh(s_h)$, where $s_h$ interpolates
$\operatorname{atanh}$ of the nodal phase values (with a bounded continuation
near $\pm1$). The Cahn-Hilliard equation and the mobility still use $\phi_h$.
With $q=(1-\phi_r^2)/(\sqrt2\,\varepsilon)$,
$R^2=\lvert\nabla\phi_r\rvert^2+\beta^2q^2$, $c=\sqrt{1+\beta^2}$ and
$\beta=0.05$,

$$
C=A\,a(\phi_r)\Bigl(1-\frac{c\,q}{R}\Bigr)\nabla\phi_r,
\qquad
A=2\,s\,\frac{\tilde\sigma}{\varepsilon}\,M_\mathrm{ref},
$$

where $s$ is the strength, $a$ a $C^2$ activation switching the correction off
in the tails ($1-\phi_r^2\le t/4$, $t=1-0.999^2$, i.e.
$\lvert\phi_r\rvert\gtrsim0.99975$, with a transition from $1-\phi_r^2=t/2$),
and $M_\mathrm{ref}$ the base mobility
(`mobility`, or $m_0\varepsilon^2$ for `degenerate_absolute`). The density
compensation does not scale $C$. $C$ vanishes for the planar tanh profile. The
Newton Jacobian includes the derivative of $C$ through the nodal
reconstruction.

$C$ is not a gradient of the free energy. The BDF1 energy identity therefore
gains the work $\Delta t\,W$, $W=(C,\nabla\mu+\alpha\nabla p)$, which can have
either sign. With the option enabled, the energy table and the detailed CSV
output `profile_correction_work` and `profile_correction_flux_l2`, and
`energy_balance_residual` and `temporal_energy_balance_residual` include $W$
(together with the Laplace-Beltrami capillary power, if any). Both
representations of the surface tension are supported.

**One-sided variant.** With $b=1-c\,q/R$, the flux $C=A\,a\,b\,\nabla\phi_r$
has the normal diffusivity $\approx A\,a>0$ but the tangential diffusivity
$A\,a\,b$, which is negative where the profile is flatter than tanh
($\lvert\nabla\phi_r\rvert<q$). Where the Cahn-Hilliard regularization is
weak, as in the stretched gas-side tail under a rising bubble at density
ratio 1000, this backward diffusion along the level sets produces spikes of
$\mu$ and of the tail contours. With

```text
  set profile correction one sided = true
```

$b$ is replaced by its $C^2$ positive part $g(b)$: $g=0$ for $b\le0$, $g=b$
for $b\ge0.1$, and $0.1\,P(b/0.1)$ in between, $P(x)=6x^3-8x^4+3x^5$. The
correction then acts only where the profile is steeper than tanh, and both its
tangential and normal diffusivities are non-negative. Stretched profiles are
left to the Cahn-Hilliard equation. The Jacobian, the divergence of the
manufactured sources and the correction work use the same $g$.

The tracer SUPG is rejected with the correction: its strong phase residual
would need $\operatorname{div}C$, which is not assembled. Momentum SUPG/PSPG
is allowed. Manufactured sources include $\operatorname{div}C$ evaluated on
the exact phase.

## Parameters

In `subsection Cahn Hilliard`:

| Parameter | Description |
|---|---|
| `CHNS model` | `abels` (default) or `quasi_incompressible` |
| `mobility model` | `constant` or `degenerate_absolute` |
| `mobility` | constant mobility |
| `enable density mobility compensation` | compensate either base mobility using the clipped density (default false; quasi-incompressible only) |
| `density mobility compensation cap` | maximum compensation multiplier $L\ge1$ (default 2.5e5) |
| `phase lower bound penalty coefficient` | nodal lumped penalty coefficient $\kappa_p\ge0$ below phi = -1; default 0 |
| `quasi incompressible clip previous phase` | before each step, clip the phase of the BDF history to $[-1,1]$ at its dofs (eq. 60 of ten Eikelder and Schillinger, 2024); not conservative, the removed phase and mass are written in the `phase_change_clipping` and `mass_change_clipping` diagnostics columns (default false; not with MMS) |
| `enable profile correction` | add the reconstructed profile flux $C$ to $J$ (default false), see above |
| `profile correction strength` | multiplier $s\ge0$ of $C$ (default 0.6) |
| `profile correction one sided` | keep only the compressive part of $C$ ($b>0$), see above (default false; requires `enable profile correction`) |
| `degenerate absolute mobility prefactor` | $m_0$ in $m_0\varepsilon^2\lvert 1-\phi^2\rvert$ (default 0.1) |
| `surface tension`, `interface thickness` | $\sigma$ and $\varepsilon$ |
| `write quasi incompressible diagnostics` | write `quasi_incompressible_diagnostics.csv` |
| `quasi incompressible periodic box` | periodic rectangle, see above |

The model uses a fixed spatial frame with optional tree-based mesh adaptation, `scheme = BDF1`
or `BDF2`, and two fluids with positive densities. These requirements are
checked at startup.

## Outputs

In addition to the solution fields, the VTU/PVD output contains the
`mobility` field $M(\phi)$, evaluated at the visualization points from the
phase as in the assembly.

The following postprocessings, in `subsection Postprocessing`, write a table
`<output prefix>.txt` in the output directory. They are computed with the
assembly quadrature and do not require VTU output.

| Subsection | Content |
|---|---|
| `chns conservation` | domain volume, $\int\rho$, $\int\phi$, $\int\tilde\rho$, and their changes from the first monitored state and from the previous step |
| `chns energy` | kinetic, bulk, gradient, interfacial, gravitational and total energies, viscous and diffusive dissipations, and the residual of the discrete energy identity (`energy_balance_residual`, BDF1) or of the BDF2 identities |
| `chns phase energy` | the energy components integrated separately over $\phi \ge 0$ (`_phase_0`) and $\phi < 0$ (`_phase_1`) |

These tables and their reference state are saved with the checkpoint in the
`state.postprocessing` file inside the checkpoint directory, so that a restart continues them.
`quasi_incompressible_diagnostics.csv` additionally reports the numerical
dissipations, phase extrema and overshoot volumes, negative affine density
volume, $\lVert\mathbf v\rVert$, $\lVert\nabla\cdot\mathbf v\rVert$,
$\lVert\mathbf J\rVert$, the bubble ($\phi < 0$) area, centroid height and
rise velocity, and the BDF coefficients.

## Examples

| File | Case |
|---|---|
| `rising_bubble_case1.prm` | rising bubble, Hysing et al. case 1 (density ratio 10) |
| `rising_bubble_case2.prm` | rising bubble, Hysing et al. case 2 (density ratio 1000) |
| `phase_separation.prm` | spinodal decomposition in a periodic box |

Run them with

```sh
mpirun -n 4 ./incompressible_chns rising_bubble_case1.prm
```

## Tests

- `unit_tests/quasi_incompressible`: Jacobian against finite differences
  (BDF1/BDF2, constant and variable steps, both mobility laws, clipped
  phases), discrete energy identity, divided difference of the potential, BDF2
  kinetic identity and BDF2 restart coefficients.
- `unit_tests/zero_mean_pressure`: pivot of the zero-mean pressure constraint
  for linear and quadratic pressures.
- `incompressible_chns/quasi_incompressible_*`: assembled Jacobian, MMS time
  and space convergence orders, mass and energy balances, hydrostatic and
  periodic states, rejected configurations, BDF2 and restarts.
- `incompressible_chns/chns_postprocessing*`, `chns_phase_energy*`,
  `quasi_pressure_gauge`: monitoring tables against analytic fields, output
  options, checkpoint/restart and serial/MPI agreement.

The `quasi_lb_jacobian` and `quasi_lb_mms` CTest cases check the assembled
matrix and convergence. Run the physical checks from the repository root:

```sh
python3 tests/incompressible_chns/validate_quasi_lb_physics.py --solver buildRelease/incompressible_chns --workdir /tmp/fez-lb-energy --suite energy
python3 tests/incompressible_chns/validate_quasi_lb_physics.py --solver buildRelease/incompressible_chns --workdir /tmp/fez-lb-drop --suite drop
```

The drop check uses Python VTK and NumPy to read the saved velocity and
pressure fields. It compares the two representations at two resolutions and
writes `drop_history.csv` alongside the solver logs and per-step energy tables.

## Implementation

| What | Where |
|---|---|
| Residual, exact Jacobian and assembler | `include/assembly/quasi_incompressible_chns_assembler.h` |
| Mixture laws and mobility | `include/cahn_hilliard.h` |
| Parameter checks, MMS source terms, constraints, diagnostics | `src/incompressible_chns_solver.cpp` |
| Domain integrals | `PostProcessingTools::compute_chns_integrals` |
| Tables and checkpoint state | `PostProcessingHandler::process_chns_integrals` |
