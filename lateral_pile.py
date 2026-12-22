"""Lateral capacity of single piles by the p-y (nonlinear Winkler) method.

A laterally loaded pile is modeled as an elastic beam (flexural rigidity EI)
supported by a bed of independent nonlinear soil springs. The spring force per
unit length, p, is a function of the local lateral deflection y and depth z,
given by a "p-y curve". The beam-on-nonlinear-foundation equation is:

    EI * d4y/dx4 + Es(y, z) * y = 0          Es = p / y  (secant soil modulus)

Because Es depends on y, the system is solved by finite differences and Picard
iteration: assume springs -> solve the linear beam -> re-read the springs from
the new deflection profile -> repeat to convergence.

Head fixity is a boundary-condition swap at the top node:
  - FREE head : prescribed moment (EI*y'' = M_top) and shear (EI*y''' = P_top).
  - FIXED head: prescribed zero slope (y' = 0, the cap restrains rotation) and
                shear. A restraining ("fixing") moment develops at the head.
The tip is treated as a free end (M = 0, V = 0).

Outputs include the full deflection, slope, bending moment, shear, and soil
reaction profiles versus depth, plus the p-y curves at representative depths.

Units (Imperial, consistent with the rest of the package):
    lengths/diameter   ft          deflection reported in inches as well
    unit weight        pcf
    cohesion / c_u     psf
    EI                 lb-ft^2
    lateral load P     lb           moment M  lb-ft           shear V  lb
    soil reaction p    lb/ft        soil modulus Es  lb/ft^2

p-y models:
- Soft clay (cohesive)  : Matlock (1970)
- Sand (cohesionless)   : Reese, Cox & Koop (1974) / API RP 2A-WSD

References (analysis methods, author and year):
- Soft-clay p-y curve, p_u and y50 = 2.5*eps50*b :
    Matlock, H. (1970), "Correlations for design of laterally loaded piles in
    soft clay", Proc. 2nd Offshore Technology Conf., OTC 1204, Vol. 1, pp. 577-594.
- Sand p-y curve, wedge/flow p_u (C1, C2, C3) and the A*p_u*tanh(kz/(A*p_u)*y) form :
    Reese, L.C., Cox, W.R. & Koop, F.D. (1974), "Analysis of laterally loaded
    piles in sand", Proc. 6th Offshore Technology Conf., OTC 2080, Vol. 2,
    pp. 473-483; adopted by API RP 2A-WSD (2000), 21st ed.
- Initial modulus of subgrade reaction k for sand (above/below water table) :
    Terzaghi, K. (1955), "Evaluation of coefficients of subgrade reaction",
    Geotechnique, 5(4), pp. 297-326; values tabulated by Reese et al. (1974).
- Finite-difference solution of the beam-on-nonlinear-foundation equation :
    Gleser, S.M. (1953), "Lateral load tests on vertical fixed-head and
    free-head piles", ASTM STP 154; Reese, L.C. & Van Impe, W.F. (2011),
    "Single Piles and Pile Groups Under Lateral Loading", 2nd ed., CRC Press.
"""
import math
from typing import List, Optional

import numpy as np

from cli import print_header, prompt_float
from soil_properties import Stratums_and_SoilProps

__all__ = ["LateralPileCapacity"]


class LateralPileCapacity:
    """Single-pile lateral analysis by finite differences over p-y springs."""

    GAMMA_W = 62.4            # unit weight of water (pcf)
    PCI_TO_PCF = 1728.0       # lb/in^3 -> lb/ft^3 for the subgrade modulus k
    COHESIVE_PHI = 1.0        # phi below this (deg) => cohesive (clay) p-y model
    E_CONCRETE = 5.184e8      # default pile modulus (psf) ~ 3.6e6 psi (concrete)
    Y_FLOOR = 1.0e-5          # ft; floor on |y| for the secant Es = p/y

    # Initial modulus of subgrade reaction k for sand (lb/in^3) by relative
    # density, split above / below the water table (Reese / API typical values).
    K_SAND_ABOVE = {'loose': 25.0, 'medium': 90.0, 'dense': 225.0}
    K_SAND_BELOW = {'loose': 20.0, 'medium': 60.0, 'dense': 125.0}

    def __init__(self, pile_diameter, pile_length, lateral_load,
                 head_fixity='free', applied_moment=0.0,
                 EI: Optional[float] = None, pile_modulus: Optional[float] = None,
                 layers: Optional[List[dict]] = None,
                 gamma: float = 120.0, phi: float = 32.0, cohesion: float = 0.0,
                 epsilon50: float = 0.01, k_py: Optional[float] = None,
                 gwt_depth: Optional[float] = None, J: float = 0.5,
                 n_nodes: int = 101, max_iter: int = 200, tol: float = 1.0e-7,
                 relax: float = 0.5):
        """Initialize a laterally loaded single-pile analysis.

        Parameters
        ----------
        pile_diameter : float
            Pile diameter / width b (ft).
        pile_length : float
            Embedded pile length L (ft).
        lateral_load : float
            Lateral load P applied at the pile head (lb).
        head_fixity : str
            'free' or 'fixed'. Free heads may also carry applied_moment.
        applied_moment : float
            Moment applied at a free head (lb-ft); ignored for fixed heads.
        EI : float, optional
            Flexural rigidity (lb-ft^2). If omitted, computed from pile_modulus
            and a solid circular section, I = pi*b^4/64.
        pile_modulus : float, optional
            Pile Young's modulus (psf), used with the circular section when EI is
            not given. Defaults to concrete (~3.6e6 psi).
        layers : list of dict, optional
            Soil profile from the surface down; each dict may give 'thickness'
            (ft), 'gamma' (pcf), 'phi' (deg), 'c'/'c_u' (psf), 'epsilon50', and
            'k_py' (lb/in^3). When None, a homogeneous layer is built from the
            scalar gamma/phi/cohesion/epsilon50/k_py.
        gamma, phi, cohesion, epsilon50, k_py : float
            Homogeneous-layer fallback soil properties.
        gwt_depth : float, optional
            Depth to the water table (ft); None => dry.
        J : float
            Matlock's clay constant (typ. 0.5).
        n_nodes : int
            Number of finite-difference nodes along the pile (>= 11).
        max_iter, tol, relax : int, float, float
            Picard iteration controls (iterations, deflection tolerance in ft,
            and under-relaxation factor on the soil modulus).
        """
        if pile_diameter <= 0:
            raise ValueError("pile_diameter must be > 0")
        if pile_length <= 0:
            raise ValueError("pile_length must be > 0")
        if n_nodes < 11:
            raise ValueError("n_nodes must be >= 11")
        head_fixity = head_fixity.lower()
        if head_fixity not in ('free', 'fixed'):
            raise ValueError("head_fixity must be 'free' or 'fixed'")

        self.b = pile_diameter
        self.L = pile_length
        self.P = lateral_load
        self.head_fixity = head_fixity
        self.M_top = applied_moment if head_fixity == 'free' else 0.0
        self.gwt_depth = gwt_depth
        self.J = J
        self.n_nodes = n_nodes
        self.max_iter = max_iter
        self.tol = tol
        self.relax = relax

        if EI is not None:
            self.EI = EI
        else:
            E = pile_modulus if pile_modulus is not None else self.E_CONCRETE
            I = math.pi * self.b ** 4 / 64.0
            self.EI = E * I
        self.pile_modulus = pile_modulus

        self.layers = self._normalize_layers(
            layers, gamma, phi, cohesion, epsilon50, k_py)

        # Finite-difference grid
        self.n = n_nodes - 1                # last node index
        self.h = self.L / self.n            # node spacing (ft)
        self.z = np.linspace(0.0, self.L, n_nodes)

        # Per-node p-y parameters, frozen at the node depths
        self._node_props = [self._build_node(zi) for zi in self.z]

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #
    def _normalize_layers(self, layers, gamma, phi, cohesion, epsilon50, k_py):
        if not layers:
            layers = [{'thickness': self.L, 'gamma': gamma, 'phi': phi,
                       'c': cohesion, 'epsilon50': epsilon50, 'k_py': k_py}]
        out, top = [], 0.0
        for lay in layers:
            thickness = float(lay['thickness'])
            if thickness <= 0:
                raise ValueError("layer thickness must be > 0")
            c = lay.get('c', lay.get('c_u', cohesion))
            out.append({
                'top': top,
                'bot': top + thickness,
                'gamma': float(lay.get('gamma', gamma)),
                'phi': float(lay.get('phi', phi)),
                'c': float(c if c is not None else 0.0),
                'epsilon50': float(lay.get('epsilon50', epsilon50)),
                'k_py': lay.get('k_py', k_py),
            })
            top += thickness
        if out[-1]['bot'] < self.L:          # extend deepest stratum to the tip
            out[-1]['bot'] = self.L
        return out

    @classmethod
    def from_borings_data(cls, borings_data, boring_id, pile_diameter,
                          pile_length, lateral_load, **kwargs):
        """Build a lateral analysis from the shared SPT `borings_data` profile.

        Each boring layer's gamma/phi/cohesion come from Stratums_and_SoilProps
        soil-type correlations (cohesion converted ksf -> psf).
        """
        if boring_id not in borings_data:
            raise ValueError(f"Boring '{boring_id}' not found in borings_data")
        data = borings_data[boring_id]
        depths = data.get('depths') or []
        soil_types = data.get('soil types') or data.get('soil_types') or []
        n_for_corr = (data.get('n160_values') or data.get('n60_values')
                      or data.get('n_values') or [])
        if not (depths and soil_types):
            raise ValueError(f"Boring '{boring_id}' has no depth/soil-type profile.")

        layers = []
        for i, depth in enumerate(depths):
            thickness = depth if i == 0 else depths[i] - depths[i - 1]
            if thickness <= 0:
                continue
            n_val = n_for_corr[i] if i < len(n_for_corr) else 0.0
            strat = Stratums_and_SoilProps(
                thickness=thickness, n_value=n_val, soil_type=int(soil_types[i]))
            layers.append({
                'thickness': thickness,
                'gamma': strat.unit_weight,
                'phi': strat.phi,
                'c': strat.cohesion * 1000.0,   # ksf -> psf
            })
        if not layers:
            raise ValueError(f"Boring '{boring_id}' produced no usable layers.")
        return cls(pile_diameter, pile_length, lateral_load, layers=layers, **kwargs)

    def _layer_at(self, z):
        for lay in self.layers:
            if lay['top'] <= z <= lay['bot']:
                return lay
        return self.layers[-1]

    def _effective_stress_at(self, z):
        """Vertical effective stress sigma_v' (psf) at depth z (ft)."""
        gw = self.gwt_depth if self.gwt_depth is not None else float('inf')
        sigma = 0.0
        for lay in self.layers:
            top, bot = lay['top'], lay['bot']
            if z <= top:
                break
            seg_bot = min(z, bot)
            a_top, a_bot = top, min(seg_bot, gw)
            if a_bot > a_top:
                sigma += lay['gamma'] * (a_bot - a_top)
            b_top, b_bot = max(top, gw), seg_bot
            if b_bot > b_top:
                sigma += (lay['gamma'] - self.GAMMA_W) * (b_bot - b_top)
        return sigma

    def _k_sand(self, phi, submerged):
        """Initial subgrade modulus k (lb/ft^3) for sand from phi.

        Above/below-water-table values -- Terzaghi (1955); tabulated for the p-y
        method by Reese, Cox & Koop (1974).
        """
        density = 'loose' if phi < 30 else ('medium' if phi < 36 else 'dense')
        table = self.K_SAND_BELOW if submerged else self.K_SAND_ABOVE
        return table[density] * self.PCI_TO_PCF

    def _build_node(self, z):
        """Freeze the p-y parameters for the node at depth z."""
        lay = self._layer_at(z)
        sigma_v = self._effective_stress_at(max(z, 1e-6))
        cohesive = lay['phi'] < self.COHESIVE_PHI
        b = self.b

        if cohesive:
            # Soft-clay p_u (shallow wedge vs. deep flow) and y50 -- Matlock (1970)
            c_u = lay['c']
            pu1 = (3.0 + sigma_v / c_u + self.J * z / b) * c_u * b if c_u > 0 else 0.0
            pu2 = 9.0 * c_u * b
            p_u = min(pu1, pu2) if c_u > 0 else 0.0
            y50 = 2.5 * lay['epsilon50'] * b
            return {'z': z, 'cohesive': True, 'p_u': p_u, 'y50': y50}

        # Sand wedge/flow p_u and the C1, C2, C3 coefficients -- Reese, Cox &
        # Koop (1974); API RP 2A-WSD (2000)
        phi = lay['phi']
        phi_r = math.radians(phi)
        alpha = phi_r / 2.0
        beta = math.pi / 4.0 + phi_r / 2.0
        K0 = 0.4
        Ka = math.tan(math.pi / 4.0 - phi_r / 2.0) ** 2
        tb = math.tan(beta)
        tbf = math.tan(beta - phi_r) if abs(beta - phi_r) > 1e-9 else 1e9
        C1 = ((tb ** 2 * math.tan(alpha)) / tbf
              + K0 * ((math.tan(phi_r) * math.sin(beta)) / (math.cos(alpha) * tbf)
                      + tb * (math.tan(phi_r) * math.sin(beta) - math.tan(alpha))))
        C2 = tb / tbf - Ka
        C3 = Ka * (tb ** 8 - 1.0) + K0 * math.tan(phi_r) * tb ** 4

        p_us = (C1 * z + C2 * b) * sigma_v          # shallow wedge (lb/ft)
        p_ud = C3 * b * sigma_v                      # deep flow (lb/ft)
        p_u = max(min(p_us, p_ud), 0.0)
        A = max(3.0 - 0.8 * z / b, 0.9)              # static loading factor

        submerged = (self.gwt_depth is not None and z >= self.gwt_depth)
        k = (lay['k_py'] * self.PCI_TO_PCF if lay['k_py']
             else self._k_sand(phi, submerged))
        kz = k * z                                   # initial E_s slope (lb/ft^2)
        return {'z': z, 'cohesive': False, 'p_u': p_u, 'A': A, 'kz': kz}

    # ------------------------------------------------------------------ #
    # p-y curve and secant modulus
    # ------------------------------------------------------------------ #
    def _p_of_y(self, y, node):
        """Soil reaction p (lb/ft) for non-negative deflection y (ft)."""
        if node['p_u'] <= 0.0:
            return 0.0
        if node['cohesive']:
            # Matlock (1970) soft-clay backbone: p = 0.5*p_u*(y/y50)^(1/3), p_u beyond 8*y50
            y50, p_u = node['y50'], node['p_u']
            if y >= 8.0 * y50:
                return p_u
            return 0.5 * p_u * (y / y50) ** (1.0 / 3.0)
        # Reese et al. (1974) / API sand backbone: p = A*p_u*tanh(k*z/(A*p_u)*y)
        A, p_u, kz = node['A'], node['p_u'], node['kz']
        return A * p_u * math.tanh(kz / (A * p_u) * y)

    def _secant_Es(self, y, node):
        """Secant soil modulus Es = p/|y| (lb/ft^2), floored to avoid 1/0."""
        ya = max(abs(y), self.Y_FLOOR)
        return self._p_of_y(ya, node) / ya

    # ------------------------------------------------------------------ #
    # Finite-difference beam solver
    # ------------------------------------------------------------------ #
    def _solve_linear(self, Es):
        """Solve EI y'''' + Es y = 0 with current springs; return full y vector.

        Central-difference beam-on-foundation formulation with two fictitious
        nodes per end closed by the boundary equations -- Gleser (1953); Reese &
        Van Impe (2011). The returned array has length n_nodes+4 (index j = i + 2
        maps real node i to the array).
        """
        n, h, EI = self.n, self.h, self.EI
        N = self.n_nodes + 4
        A = np.zeros((N, N))
        bvec = np.zeros(N)

        # Beam equation at every real node i = 0..n  (rows 0..n)
        for i in range(n + 1):
            R = Es[i] * h ** 4 / EI
            A[i, i] = 1.0
            A[i, i + 1] = -4.0
            A[i, i + 2] = 6.0 + R
            A[i, i + 3] = -4.0
            A[i, i + 4] = 1.0

        # ---- top boundary conditions (rows n+1, n+2) ----
        if self.head_fixity == 'free':
            # moment: EI*y'' = M_top  ->  y_{-1} - 2y_0 + y_1 = M_top h^2/EI
            A[n + 1, 1] = 1.0
            A[n + 1, 2] = -2.0
            A[n + 1, 3] = 1.0
            bvec[n + 1] = self.M_top * h ** 2 / EI
        else:
            # fixed: zero slope  ->  y_{-1} = y_1
            A[n + 1, 1] = 1.0
            A[n + 1, 3] = -1.0
            bvec[n + 1] = 0.0
        # shear: EI*y''' = P  ->  -y_{-2}+2y_{-1}-2y_1+y_2 = 2 P h^3/EI
        A[n + 2, 0] = -1.0
        A[n + 2, 1] = 2.0
        A[n + 2, 3] = -2.0
        A[n + 2, 4] = 1.0
        bvec[n + 2] = 2.0 * self.P * h ** 3 / EI

        # ---- bottom (tip) boundary conditions: free end M=0, V=0 ----
        A[n + 3, n + 1] = 1.0
        A[n + 3, n + 2] = -2.0
        A[n + 3, n + 3] = 1.0
        A[n + 4, n] = -1.0
        A[n + 4, n + 1] = 2.0
        A[n + 4, n + 3] = -2.0
        A[n + 4, n + 4] = 1.0

        return np.linalg.solve(A, bvec)

    def solve(self):
        """Run the Picard iteration; return the full results dictionary."""
        n, h, EI = self.n, self.h, self.EI
        nodes = self._node_props

        # Initial spring estimate from a small seed deflection.
        seed = 0.01 * self.b
        Es = np.array([self._secant_Es(seed, nd) for nd in nodes])

        y_real = np.zeros(self.n_nodes)
        converged = False
        iterations = 0
        for it in range(self.max_iter):
            iterations = it + 1
            yfull = self._solve_linear(Es)
            y_new = yfull[2:2 + self.n_nodes]
            dmax = float(np.max(np.abs(y_new - y_real)))
            y_real = y_new
            Es_new = np.array([self._secant_Es(y_real[i], nodes[i])
                               for i in range(self.n_nodes)])
            Es = (1.0 - self.relax) * Es + self.relax * Es_new
            if dmax < self.tol:
                converged = True
                break

        # Internal forces from the converged (full) deflection vector.
        yfull = self._solve_linear(Es)
        y_real = yfull[2:2 + self.n_nodes]
        slope = np.gradient(y_real, h)
        moment = np.empty(self.n_nodes)
        shear = np.empty(self.n_nodes)
        for i in range(self.n_nodes):
            j = i + 2
            moment[i] = EI * (yfull[j - 1] - 2 * yfull[j] + yfull[j + 1]) / h ** 2
            shear[i] = EI * (-yfull[j - 2] + 2 * yfull[j - 1]
                             - 2 * yfull[j + 1] + yfull[j + 2]) / (2 * h ** 3)
        soil_p = np.array([self._p_of_y(abs(y_real[i]), nodes[i])
                           * (1.0 if y_real[i] >= 0 else -1.0)
                           for i in range(self.n_nodes)])

        i_mmax = int(np.argmax(np.abs(moment)))
        return {
            'z': self.z,
            'y': y_real,
            'y_in': y_real * 12.0,
            'slope': slope,
            'moment': moment,
            'shear': shear,
            'soil_reaction': soil_p,
            'head_fixity': self.head_fixity,
            'converged': converged,
            'iterations': iterations,
            'y_head': float(y_real[0]),
            'y_head_in': float(y_real[0] * 12.0),
            'M_head': float(moment[0]),
            'M_max': float(moment[i_mmax]),
            'M_max_depth': float(self.z[i_mmax]),
            'V_max': float(np.max(np.abs(shear))),
            'EI': EI, 'b': self.b, 'L': self.L,
            'P': self.P, 'M_top': self.M_top,
            'p_y_curves': self.p_y_curves(),
        }

    # convenience alias
    def calculate_response(self):
        return self.solve()

    # ------------------------------------------------------------------ #
    # p-y curves for inspection / plotting
    # ------------------------------------------------------------------ #
    def p_y_curves(self, depths=None, n_points=40, y_max=None):
        """Return {depth: {'y':[...], 'p':[...]}} p-y curves at sample depths."""
        if depths is None:
            depths = [self.L * f for f in (0.05, 0.2, 0.5)]
        y_max = y_max if y_max is not None else 0.10 * self.b
        ys = np.linspace(0.0, y_max, n_points)
        out = {}
        for d in depths:
            node = self._build_node(d)
            out[round(d, 2)] = {
                'y': ys.tolist(),
                'p': [self._p_of_y(y, node) for y in ys],
            }
        return out

    # ------------------------------------------------------------------ #
    # Reporting / CLI
    # ------------------------------------------------------------------ #
    def print_results(self):
        r = self.solve()
        print("=" * 70)
        print("LATERAL PILE CAPACITY  (p-y method, Imperial)")
        print("=" * 70)
        print("\nGeometry & Loading:")
        print(f"  Diameter (b):               {self.b:.2f} ft")
        print(f"  Length (L):                 {self.L:.2f} ft")
        print(f"  Flexural rigidity (EI):     {self.EI:,.0f} lb-ft^2")
        print(f"  Head fixity:                {self.head_fixity}")
        print(f"  Lateral load (P):           {self.P:,.0f} lb")
        if self.head_fixity == 'free':
            print(f"  Applied head moment (M):    {self.M_top:,.0f} lb-ft")
        gwt = "dry" if self.gwt_depth is None else f"{self.gwt_depth:.1f} ft"
        print(f"  Groundwater table:          {gwt}")

        print("\nConvergence:")
        status = "converged" if r['converged'] else "** NOT CONVERGED **"
        print(f"  {status} in {r['iterations']} iterations")

        print("\nResponse summary:")
        print(f"  Head deflection y_top:      {r['y_head_in']:.3f} in "
              f"({r['y_head']:.5f} ft)")
        print(f"  Head moment M_top:          {r['M_head']:,.0f} lb-ft")
        print(f"  Max bending moment:         {r['M_max']:,.0f} lb-ft "
              f"at z = {r['M_max_depth']:.1f} ft")
        print(f"  Max shear:                  {r['V_max']:,.0f} lb")

        print("\nProfile (every ~1/10 of length):")
        print(f"  {'z(ft)':>7} {'y(in)':>9} {'M(lb-ft)':>12} {'V(lb)':>11} "
              f"{'p(lb/ft)':>11}")
        step = max(1, self.n_nodes // 10)
        for i in range(0, self.n_nodes, step):
            print(f"  {r['z'][i]:7.1f} {r['y_in'][i]:9.3f} {r['moment'][i]:12.0f} "
                  f"{r['shear'][i]:11.0f} {r['soil_reaction'][i]:11.1f}")
        print("=" * 70)

    def run(self):
        """Interactive terminal flow: prompt geometry/loading + layers, report."""
        print_header("Lateral Pile Capacity Calculator (p-y method)")
        try:
            b = prompt_float(f"Pile diameter b (ft) [{self.b}]: ", self.b)
            L = prompt_float(f"Pile length L (ft) [{self.L}]: ", self.L)
            fixity = input("Head fixity (free/fixed) [free]: ").strip() or 'free'
            P = prompt_float(f"Lateral load P (lb) [{self.P}]: ", self.P)
            M = 0.0
            if fixity == 'free':
                M = prompt_float("Applied head moment M (lb-ft) [0]: ", 0.0)
            ei_raw = input("Flexural rigidity EI (lb-ft^2, blank = concrete): ").strip()
            EI = float(ei_raw) if ei_raw else None
            gwt_raw = input("Groundwater depth (ft, blank = dry): ").strip()
            gwt = float(gwt_raw) if gwt_raw else None

            n_layers = int(prompt_float("Number of soil layers [1]: ", 1))
            layers = []
            for i in range(max(1, n_layers)):
                print(f"\n-- Layer {i + 1} --")
                thickness = prompt_float("  Thickness (ft) [20]: ", 20.0)
                gamma = prompt_float("  Unit weight gamma (pcf) [120]: ", 120.0)
                phi = prompt_float("  Friction angle phi (deg; 0 = clay) [32]: ", 32.0)
                c = prompt_float("  Cohesion / c_u (psf) [0]: ", 0.0)
                eps = prompt_float("  Clay strain eps50 (clay only) [0.01]: ", 0.01)
                layers.append({'thickness': thickness, 'gamma': gamma,
                               'phi': phi, 'c': c, 'epsilon50': eps})
        except ValueError as e:
            print(f"Error: invalid input ({e})")
            return

        self.__init__(pile_diameter=b, pile_length=L, lateral_load=P,
                      head_fixity=fixity, applied_moment=M, EI=EI,
                      layers=layers, gwt_depth=gwt)
        self.print_results()
