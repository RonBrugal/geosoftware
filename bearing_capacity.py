"""Bearing capacity of shallow foundations (Brinch Hansen 1970 method)."""
import math

__all__ = ["BearingCapacity"]


class BearingCapacity:
    """
    A class to calculate ultimate bearing capacity using the complete Brinch
    Hansen (1970) method.

    Every factor group -- the bearing-capacity factors Nc, Nq, Nγ; the shape,
    depth, and load-inclination factors; and the base-tilt and ground-slope
    factors -- follows Brinch Hansen (1970), giving a single self-consistent
    formulation (see References below).

    The general bearing capacity equation (φ > 0) is:
    qu = c'*Nc*sc*dc*ic*gc*bc
       + q*Nq*sq*dq*iq*gq*bq
       + 0.5*γ*B*Nγ*sγ*dγ*iγ*gγ*bγ

    For φ = 0 Hansen uses an additive form instead:
    qu = 5.14*c'*(1 + s'c + d'c − i'c − b'c − g'c) + q

    Where:
    - c' = cohesion
    - q = effective stress at foundation level (γ * D)
    - γ = unit weight of soil
    - B = width of foundation (diameter for circular foundation)
    - Nc, Nq, Nγ = bearing capacity factors
    - sc, sq, sγ = shape factors
    - dc, dq, dγ = depth factors
    - ic, iq, iγ = load-inclination factors
    - gc, gq, gγ = ground-slope factors
    - bc, bq, bγ = base-tilt factors

    References (all Brinch Hansen 1970, "A Revised and Extended Formula for
    Bearing Capacity"; see also Bowles, "Foundation Analysis and Design"):
    - Nq = tan²(45+φ/2)·e^(π·tanφ)                    (== Reissner 1924)
    - Nc = (Nq-1)·cotφ ; 5.14 for φ=0                 (== Prandtl 1921)
    - Nγ = 1.5·(Nq-1)·tanφ                            : Brinch Hansen (1970)
    - Shape factors  sc, sq, sγ                       : Brinch Hansen (1970)
    - Depth factors  dc, dq, dγ                       : Brinch Hansen (1970)
    - Inclination    ic, iq, iγ (H/V = tanβ)          : Brinch Hansen (1970)
    - Base tilt      bc, bq, bγ                        : Brinch Hansen (1970)
    - Ground slope   gc, gq, gγ                        : Brinch Hansen (1970)
    - Groundwater corrections                         : NAVFAC DM7.2"
    """
    def __init__(self, cohesion, friction_angle, unit_weight, foundation_depth,
                 foundation_width, gwt_depth, foundation_length=None, load_inclination=0,
                 gamma_sat=None, base_tilt=0.0, ground_slope=0.0, vertical_load=None):
        """
        Initialize the bearing capacity calculator.

        Parameters:
        -----------
        cohesion : float
            Cohesion of soil (c') in kPa or psf
        friction_angle : float
            Internal friction angle (φ') in degrees
        unit_weight : float
            Unit weight of soil (γ) in kN/m³ or pcf
        foundation_depth : float
            Depth of foundation (D) in m or ft
        foundation_width : float
            Width of foundation (B) in m or ft (diameter for circular)
        foundation_length : float, optional
            Length of foundation (L) in m or ft. If None, assumes square/circular foundation
        load_inclination : float, optional
            Inclination of load from vertical (β) in degrees. Default is 0 (vertical load)
        gwt_depth : float
            Depth to the groundwater table
        gamma_sat : float, optional
            Saturated unit weight of soil below the water table (kN/m³ or pcf).
            Defaults to the moist unit_weight when not supplied.
        base_tilt : float, optional
            Inclination of the foundation base from horizontal (η) in degrees.
            Default 0 (horizontal base). Drives Hansen's base-tilt factors.
        ground_slope : float, optional
            Slope of the ground surface adjacent to the footing (ψ) in degrees.
            Default 0 (level ground). Drives Hansen's ground-slope factors.
        vertical_load : float, optional
            Applied vertical load V (force) on the footing. Used only to form
            the (V + A_f·c'·cotφ) denominator of Hansen's inclination factors
            when c' > 0. When None, the inclination factors collapse to the
            cohesionless reduction in which only H/V = tan β matters.
        """
        self.c = cohesion
        self.phi = friction_angle
        self.gamma = unit_weight
        # Pristine moist unit weight. groundwater_corrections() overwrites
        # self.gamma with the buoyancy-corrected value, so it must always
        # re-derive from this original input to stay idempotent across the
        # repeated calculate_ultimate_bearing_capacity() calls made by
        # calculate_allowable_bearing_capacity() and print_results().
        self._gamma_moist = unit_weight
        self.D = foundation_depth
        self.B = foundation_width
        self.L = foundation_length if foundation_length else foundation_width
        self.beta = load_inclination
        self.gwt_depth = gwt_depth
        self.gamma_sat = gamma_sat if gamma_sat is not None else unit_weight
        self.gamma_eff = self.gamma_sat - 62.4
        self.base_tilt = base_tilt
        self.ground_slope = ground_slope
        self.vertical_load = vertical_load
        # Effective footing area used by Hansen's inclination factors.
        self.A_f = self.B * self.L

        # Convert angles to radians
        self.phi_rad = math.radians(friction_angle)
        self.beta_rad = math.radians(load_inclination)
        self.eta_rad = math.radians(base_tilt)
        self.psi_rad = math.radians(ground_slope)

    def groundwater_corrections(self):
        # Three-case groundwater correction of the surcharge q and the self-weight
        # unit weight -- after Das, "Principles of Foundation Engineering"
        # Always derive from the pristine moist unit weight so repeated calls are
        # idempotent (self.gamma is overwritten below with the corrected value).
        gamma_moist = self._gamma_moist
        if self.gwt_depth <= self.D:
            # Water table at or above the base: moist soil above the table,
            # buoyant (effective) soil between the table and the base.
            self.q = (gamma_moist * self.gwt_depth) + (self.gamma_eff * (self.D - self.gwt_depth))
            gamma = self.gamma_eff
        else:
            # Water table below the base: full moist surcharge over depth D.
            self.q = gamma_moist * self.D
            gamma = gamma_moist
        if self.gwt_depth <= (self.D + self.B):
            gamma = gamma - ((self.D + self.B - self.gwt_depth)/(self.B))*(gamma - self.gamma_eff)
        self.gamma = gamma

    def calculate_bearing_capacity_factors(self):
        """
        Calculate Nc, Nq, and Nγ bearing capacity factors.

        Returns:
        --------
        tuple : (Nc, Nq, Nγ)
        """
        # Nq = tan²(45 + φ'/2) * e^(π * tan φ')   -- Reissner (1924)
        Nq = (math.tan(math.radians(45) + self.phi_rad / 2) ** 2) * math.exp(math.pi * math.tan(self.phi_rad))

        # Nc = (Nq - 1) * cot φ'   (cot = 1 / tan)   -- Brinch Hansen (== Prandtl 1921)
        if self.phi > 0:
            Nc = (Nq - 1) / math.tan(self.phi_rad)
        else:
            Nc = 5.14  # For φ = 0 (purely cohesive soil) -- Prandtl (1921)

        # Nγ = 1.5(Nq - 1) * tan φ'   -- Brinch Hansen (1970)
        Ngamma = 1.5 * (Nq - 1) * math.tan(self.phi_rad)

        return Nc, Nq, Ngamma

    def calculate_shape_factors(self):
        """
        Calculate shape factors sc, sq, sγ using Brinch Hansen (1970) relationships.

        Returns:
        --------
        tuple : (sc, sq, sγ)
        """

        Nc, Nq, _ = self.calculate_bearing_capacity_factors()
        B_L = self.B / self.L

        # sc = 1 + (Nq/Nc) * (B/L)
        Fcs = 1 + (Nq / Nc) * B_L

        # sq = 1 + (B/L) * sin φ'   (Hansen uses sin φ', not tan φ')
        Fqs = 1 + B_L * math.sin(self.phi_rad)

        # sγ = 1 - 0.4 * (B/L) >= 0.6
        Fgammas = max(1 - 0.4 * B_L, 0.6)

        return Fcs, Fqs, Fgammas

    def calculate_depth_factors(self):
        """
        Calculate depth factors dc, dq, dγ using Brinch Hansen (1970) relationships.

        Hansen takes the depth term k = D/B for shallow footings (D/B <= 1) and
        k = tan⁻¹(D/B) in radians for deeper ones (D/B > 1), which keeps the
        factor bounded as embedment grows.

        Returns:
        --------
        tuple : (dc, dq, dγ)
        """
        D_B_ratio = self.D / self.B
        # k = D/B for D/B <= 1, else tan⁻¹(D/B) in radians (already radians, no
        # degree conversion applied).
        k = D_B_ratio if D_B_ratio <= 1 else math.atan(D_B_ratio)

        Fcd = 1 + 0.4 * k
        Fqd = 1 + 2 * math.tan(self.phi_rad) * (1 - math.sin(self.phi_rad)) ** 2 * k
        Fgammad = 1.0

        return Fcd, Fqd, Fgammad

    def calculate_inclination_factors(self):
        """
        Calculate load-inclination factors ic, iq, iγ using Brinch Hansen (1970).

        The horizontal load is derived from the load-inclination angle β as
        H = V·tan β, so the reduction depends on H/(V + A_f·c'·cotφ). When no
        vertical load magnitude is supplied the cohesion term drops out and the
        result depends only on tan β (exact for cohesionless soil). The base
        tilt η enters iγ through the (0.7 − η°/450) coefficient.

        Returns:
        --------
        tuple : (ic, iq, iγ)
        """
        Nc, Nq, _ = self.calculate_bearing_capacity_factors()
        tan_beta = math.tan(self.beta_rad)

        # H/(V + A_f·c'·cotφ).  With H = V·tan β this is tan β scaled by the
        # cohesion contribution; when V is unknown or c' = 0 it reduces to tan β.
        if self.vertical_load is not None and self.phi > 0 and self.c > 0:
            V = self.vertical_load
            H = V * tan_beta
            denom = V + self.A_f * self.c / math.tan(self.phi_rad)
            h_ratio = H / denom if denom > 0 else 0.0
        else:
            h_ratio = tan_beta

        # φ = 0: Hansen's special cohesive inclination factor i'c.
        if self.phi <= 0:
            if self.c > 0 and self.vertical_load is not None:
                H = self.vertical_load * tan_beta
                arg = max(1 - H / (self.A_f * self.c), 0.0)
                Fci = 0.5 - 0.5 * math.sqrt(arg)
            else:
                Fci = 0.0  # no inclination -> additive form adds (1 - i'c) = 1
            return Fci, 1.0, 1.0

        # iq = [1 - 0.5·H/(V + A_f·c'·cotφ)]^5
        Fqi = max(1 - 0.5 * h_ratio, 0.0) ** 5

        # iγ = [1 - (0.7 - η°/450)·H/(V + A_f·c'·cotφ)]^5   (η = base tilt, deg)
        gamma_coeff = 0.7 - self.base_tilt / 450.0
        Fgammai = max(1 - gamma_coeff * h_ratio, 0.0) ** 5

        # ic = iq - (1 - iq)/(Nq - 1)
        Fci = Fqi - (1 - Fqi) / (Nq - 1)

        return Fci, Fqi, Fgammai

    def calculate_base_factors(self):
        """
        Calculate base-tilt factors bc, bq, bγ using Brinch Hansen (1970).

        η is the inclination of the foundation base from horizontal. For a
        horizontal base (η = 0) all three factors are 1.0.

        Returns:
        --------
        tuple : (bc, bq, bγ)
        """
        eta = self.eta_rad
        tan_phi = math.tan(self.phi_rad)

        # bc = 1 - η°/147   (b'c = η°/147 feeds the φ = 0 additive form)
        Fcb = 1 - self.base_tilt / 147.0
        # bq = exp(-2·η·tanφ) ;  bγ = exp(-2.7·η·tanφ)   (η in radians)
        Fqb = math.exp(-2.0 * eta * tan_phi)
        Fgammab = math.exp(-2.7 * eta * tan_phi)

        return Fcb, Fqb, Fgammab

    def calculate_ground_factors(self):
        """
        Calculate ground-slope factors gc, gq, gγ using Brinch Hansen (1970).

        ψ is the slope of the ground surface adjacent to the footing. For level
        ground (ψ = 0) all three factors are 1.0.

        Returns:
        --------
        tuple : (gc, gq, gγ)
        """
        # gc = 1 - ψ°/147   (g'c = ψ°/147 feeds the φ = 0 additive form)
        Fcg = 1 - self.ground_slope / 147.0
        # gq = gγ = (1 - 0.5·tan ψ)^5
        slope_term = max(1 - 0.5 * math.tan(self.psi_rad), 0.0) ** 5
        Fqg = slope_term
        Fgammag = slope_term

        return Fcg, Fqg, Fgammag

    def calculate_ultimate_bearing_capacity(self):
        """
        Calculate the ultimate bearing capacity using the general equation.

        Returns:
        --------
        dict : Dictionary containing:
            - qu: ultimate bearing capacity
            - Nc, Nq, Nγ: bearing capacity factors
            - All shape, depth, and inclination factors
        """

        self.groundwater_corrections()

        # Calculate all Brinch Hansen (1970) factor groups
        Nc, Nq, Ngamma = self.calculate_bearing_capacity_factors()
        Fcs, Fqs, Fgammas = self.calculate_shape_factors()
        Fcd, Fqd, Fgammad = self.calculate_depth_factors()
        Fci, Fqi, Fgammai = self.calculate_inclination_factors()
        Fcb, Fqb, Fgammab = self.calculate_base_factors()
        Fcg, Fqg, Fgammag = self.calculate_ground_factors()

        if self.phi > 0:
            # Multiplicative form:
            # qu = c'*Nc*sc*dc*ic*gc*bc
            #    + q*Nq*sq*dq*iq*gq*bq
            #    + 0.5*γ*B*Nγ*sγ*dγ*iγ*gγ*bγ
            term1 = self.c * Nc * Fcs * Fcd * Fci * Fcg * Fcb
            term2 = self.q * Nq * Fqs * Fqd * Fqi * Fqg * Fqb
            term3 = (0.5 * self.gamma * self.B * Ngamma
                     * Fgammas * Fgammad * Fgammai * Fgammag * Fgammab)
        else:
            # φ = 0: Hansen's additive cohesive form.
            # qu = 5.14*c'*(1 + s'c + d'c − i'c − b'c − g'c) + q
            # where the primed factors are the increments of the multiplicative
            # ones: s'c = 0.2(B/L), d'c = dc − 1, i'c = ic (returned directly),
            # b'c = 1 − bc, g'c = 1 − gc.
            sc_prime = 0.2 * (self.B / self.L)
            dc_prime = Fcd - 1.0
            ic_prime = Fci
            bc_prime = 1.0 - Fcb
            gc_prime = 1.0 - Fcg
            term1 = 5.14 * self.c * (1 + sc_prime + dc_prime
                                     - ic_prime - bc_prime - gc_prime)
            term2 = self.q  # Nq = 1 for φ = 0
            term3 = 0.0     # Nγ = 0 for φ = 0

        qu = term1 + term2 + term3

        return {
            'qu': qu,
            'Nc': Nc,
            'Nq': Nq,
            'Ngamma': Ngamma,
            # Shape factors (Hansen sc/sq/sγ); old Fcs/Fqs/Fgammas names kept as aliases.
            'sc': Fcs, 'sq': Fqs, 'sgamma': Fgammas,
            'Fcs': Fcs, 'Fqs': Fqs, 'Fgammas': Fgammas,
            # Depth factors (dc/dq/dγ); old Fcd/Fqd/Fgammad names kept as aliases.
            'dc': Fcd, 'dq': Fqd, 'dgamma': Fgammad,
            'Fcd': Fcd, 'Fqd': Fqd, 'Fgammad': Fgammad,
            # Inclination factors (ic/iq/iγ); old Fci/Fqi/Fgammai names kept as aliases.
            'ic': Fci, 'iq': Fqi, 'igamma': Fgammai,
            'Fci': Fci, 'Fqi': Fqi, 'Fgammai': Fgammai,
            # Base-tilt factors (bc/bq/bγ).
            'bc': Fcb, 'bq': Fqb, 'bgamma': Fgammab,
            # Ground-slope factors (gc/gq/gγ).
            'gc': Fcg, 'gq': Fqg, 'ggamma': Fgammag,
            'term1_cohesion': term1,
            'term2_surcharge': term2,
            'term3_self_weight': term3
        }

    def calculate_allowable_bearing_capacity(self, factor_of_safety=3.0):
        """
        Calculate the allowable bearing capacity.

        Parameters:
        -----------
        factor_of_safety : float, optional
            Factor of safety to apply. Default is 3.0

        Returns:
        --------
        float : Allowable bearing capacity
        """
        results = self.calculate_ultimate_bearing_capacity()
        qa = results['qu'] / factor_of_safety
        return qa

    def print_results(self, factor_of_safety=3.0):
        """
        Print a formatted summary of the bearing capacity calculation.

        Parameters:
        -----------
        factor_of_safety : float, optional
            Factor of safety to apply. Default is 3.0
        """
        results = self.calculate_ultimate_bearing_capacity()
        qa = self.calculate_allowable_bearing_capacity(factor_of_safety)

        print("=" * 70)
        print("BRINCH HANSEN (1970) BEARING CAPACITY CALCULATION")
        print("=" * 70)
        print(f"\nInput Parameters:")
        print(f"  Cohesion (c'):              {self.c:.2f}")
        print(f"  Friction Angle (φ'):        {self.phi:.2f}°")
        print(f"  Unit Weight (γ):            {self.gamma:.2f}")
        print(f"  Foundation Depth (D):       {self.D:.2f}")
        print(f"  Foundation Width (B):       {self.B:.2f}")
        print(f"  Foundation Length (L):      {self.L:.2f}")
        print(f"  Load Inclination (β):       {self.beta:.2f}°")
        print(f"  Base Tilt (η):              {self.base_tilt:.2f}°")
        print(f"  Ground Slope (ψ):           {self.ground_slope:.2f}°")
        print(f"  Effective Stress (q):       {self.q:.2f}")

        print(f"\nBearing Capacity Factors:")
        print(f"  Nc = {results['Nc']:.3f}")
        print(f"  Nq = {results['Nq']:.3f}")
        print(f"  Nγ = {results['Ngamma']:.3f}")

        print(f"\nShape Factors:")
        print(f"  sc = {results['sc']:.3f}")
        print(f"  sq = {results['sq']:.3f}")
        print(f"  sγ = {results['sgamma']:.3f}")

        print(f"\nDepth Factors:")
        print(f"  dc = {results['dc']:.3f}")
        print(f"  dq = {results['dq']:.3f}")
        print(f"  dγ = {results['dgamma']:.3f}")

        print(f"\nInclination Factors:")
        print(f"  ic = {results['ic']:.3f}")
        print(f"  iq = {results['iq']:.3f}")
        print(f"  iγ = {results['igamma']:.3f}")

        print(f"\nBase-Tilt Factors:")
        print(f"  bc = {results['bc']:.3f}")
        print(f"  bq = {results['bq']:.3f}")
        print(f"  bγ = {results['bgamma']:.3f}")

        print(f"\nGround-Slope Factors:")
        print(f"  gc = {results['gc']:.3f}")
        print(f"  gq = {results['gq']:.3f}")
        print(f"  gγ = {results['ggamma']:.3f}")

        print(f"\nBearing Capacity Components:")
        print(f"  Cohesion term:      {results['term1_cohesion']:.2f}")
        print(f"  Surcharge term:     {results['term2_surcharge']:.2f}")
        print(f"  Self-weight term:   {results['term3_self_weight']:.2f}")

        print(f"\nResults:")
        print(f"  Ultimate Bearing Capacity (qu): {results['qu']:.2f}")
        print(f"  Allowable Bearing Capacity (qa) with FS={factor_of_safety}: {qa:.2f}")
        print("=" * 70)

