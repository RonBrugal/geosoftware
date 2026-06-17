"""Bearing capacity of shallow foundations (Terzaghi general equation)."""
import math

__all__ = ["TerzaghiBearingCapacity"]


class TerzaghiBearingCapacity:
    """
    A class to calculate ultimate bearing capacity using the general bearing
    capacity equation.

    Note on naming: although this class is named ``TerzaghiBearingCapacity``, the
    implementation is the *general* (Meyerhof/Hansen/Vesić) bearing capacity
    equation rather than Terzaghi's original 1943 form. The bearing capacity
    factors Nc, Nq, Nγ follow Prandtl/Reissner/Vesić, and the shape, depth, and
    inclination factors follow De Beer, Hansen, and Meyerhof respectively (see
    References below).

    The general bearing capacity equation is:
    qu = c'*Nc*Fcs*Fcd*Fci + q*Nq*Fqs*Fqd*Fqi + 0.5*γ*B*Nγ*Fγs*Fγd*Fγi

    Where:
    - c' = cohesion
    - q = effective stress at foundation level (γ * D)
    - γ = unit weight of soil
    - B = width of foundation (diameter for circular foundation)
    - Nc, Nq, Nγ = bearing capacity factors
    - Fcs, Fqs, Fγs = shape factors
    - Fcd, Fqd, Fγd = depth factors
    - Fci, Fqi, Fγi = load inclination factors

    References:
    - Nq = tan²(45+φ/2)·e^(π·tanφ)      : Reissner (1924)
    - Nc = (Nq-1)·cotφ ; 5.14 for φ=0    : Prandtl (1921)
    - Nγ = 2(Nq+1)·tanφ                  : Vesić (1973)
    - Shape factors Fcs, Fqs, Fγs        : De Beer (1970)
    - Depth factors Fcd, Fqd, Fγd        : Hansen (1970)
    - Inclination factors Fci, Fqi, Fγi  : Meyerhof (1963)
    - Groundwater corrections            : after Das, "Principles of Foundation
      Engineering" (TODO: confirm source)
    """
    def __init__(self, cohesion, friction_angle, unit_weight, foundation_depth,
                 foundation_width, gwt_depth, foundation_length=None, load_inclination=0,
                 gamma_sat=None):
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
        """
        self.c = cohesion
        self.phi = friction_angle
        self.gamma = unit_weight
        self.D = foundation_depth
        self.B = foundation_width
        self.L = foundation_length if foundation_length else foundation_width
        self.beta = load_inclination
        self.gwt_depth = gwt_depth
        self.gamma_sat = gamma_sat if gamma_sat is not None else unit_weight
        self.gamma_eff = self.gamma_sat - 62.4

        # Convert angles to radians
        self.phi_rad = math.radians(friction_angle)
        self.beta_rad = math.radians(load_inclination)

    def groundwater_corrections(self):
        # Three-case groundwater correction of the surcharge q and the self-weight
        # unit weight -- after Das, "Principles of Foundation Engineering"
        # (TODO: confirm source)
        # Calculate effective stress at foundation level considering groundwater effects
        if self.gwt_depth <= self.D:
            # Water table at or above the base: moist soil above the table,
            # buoyant (effective) soil between the table and the base.
            self.q = (self.gamma * self.gwt_depth) + (self.gamma_eff * (self.D - self.gwt_depth))
            self.gamma = self.gamma_eff
        else:
            # Water table below the base: full moist surcharge over depth D.
            self.q = self.gamma * self.D
        if self.gwt_depth <= (self.D + self.B):
            self.gamma = self.gamma_eff+((self.gwt_depth - self.D)/(self.B))*(self.gamma - self.gamma_eff)
    def calculate_bearing_capacity_factors(self):
        """
        Calculate Nc, Nq, and Nγ bearing capacity factors.

        Returns:
        --------
        tuple : (Nc, Nq, Nγ)
        """
        # Nq = tan²(45 + φ'/2) * e^(π * tan φ')   -- Reissner (1924)
        Nq = (math.tan(math.radians(45) + self.phi_rad / 2) ** 2) * math.exp(math.pi * math.tan(self.phi_rad))

        # Nc = (Nq - 1) * cot φ'   (cot = 1 / tan)   -- Prandtl (1921)
        if self.phi > 0:
            Nc = (Nq - 1) / math.tan(self.phi_rad)
        else:
            Nc = 5.14  # For φ = 0 (purely cohesive soil) -- Prandtl (1921)

        # Nγ = 2(Nq + 1) * tan φ'   -- Vesić (1973)
        Ngamma = 2 * (Nq + 1) * math.tan(self.phi_rad)

        return Nc, Nq, Ngamma

    def calculate_shape_factors(self):
        """
        Calculate shape factors Fcs, Fqs, Fγs using DeBeer (1970) relationships.

        Returns:
        --------
        tuple : (Fcs, Fqs, Fγs)
        """

        Nc, Nq, _ = self.calculate_bearing_capacity_factors()

        # Fcs = 1 + (B/L) * (Nq/Nc)
        Fcs = 1 + (self.B / self.L) * (Nq / Nc)

        # Fqs = 1 + (B/L) * tan φ'
        Fqs = 1 + (self.B / self.L) * math.tan(self.phi_rad)

        # Fγs = 1 - 0.4 * (B/L)
        Fgammas = 1 - 0.4 * (self.B / self.L)

        return Fcs, Fqs, Fgammas
    def calculate_depth_factors(self):
        """
        Calculate depth factors Fcd, Fqd, Fγd using Hansen (1970) relationships.

        Returns:
        --------
        tuple : (Fcd, Fqd, Fγd)
        """
        Nc, Nq, _ = self.calculate_bearing_capacity_factors()
        D_B_ratio = self.D / self.B
        if D_B_ratio <= 1:
            if self.phi == 0:
                # For φ = 0
                Fcd = 1 + 0.4 * D_B_ratio
                Fqd = 1
                Fgammad = 1
            else:
                # For φ > 0
                Fqd=1+2*math.tan(self.phi_rad)*(1-math.sin(self.phi_rad)) ** 2 * D_B_ratio
                Fcd = Fqd - (1-Fqd)/(Nc*math.tan(self.phi_rad))
                Fgammad = 1
        else:
            # For D/B > 1 the Hansen factors use tan⁻¹(D/B) in radians (atan of the raw
            # ratio); the result is in radians already, so no degree conversion is applied.
            if self.phi == 0:
                # For φ = 0
                Fcd = 1 + 0.4 * math.atan(D_B_ratio)
                Fqd = 1
                Fgammad = 1
            else:
                # For φ > 0
                Fqd = 1 + 2 * math.tan(self.phi_rad) * (1 - math.sin(self.phi_rad)) ** 2 * math.atan(D_B_ratio)
                Fcd = Fqd - (1 - Fqd) / (Nc * math.tan(self.phi_rad))
                Fgammad = 1

        return Fcd, Fqd, Fgammad

    def calculate_inclination_factors(self):
        """
        Calculate load inclination factors Fci, Fqi, Fγi using Meyerhof (1963) relationships.

        Returns:
        --------
        tuple : (Fci, Fqi, Fγi)
        """
        # Fci = Fqi = (1 - β°/90°)²
        Fci = (1 - self.beta / 90) ** 2
        Fqi = (1 - self.beta / 90) ** 2

        # Fγi = (1 - β/φ)²
        if self.phi > 0:
            Fgammai = (1 - self.beta_rad / self.phi_rad) ** 2
        else:
            Fgammai = 1  # For φ = 0

        return Fci, Fqi, Fgammai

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
        
        #Calculate bearing capacity factors
        Nc, Nq, Ngamma = self.calculate_bearing_capacity_factors()

        # Calculate shape factors
        Fcs, Fqs, Fgammas = self.calculate_shape_factors()

        # Calculate depth factors
        Fcd, Fqd, Fgammad = self.calculate_depth_factors()

        # Calculate inclination factors
        Fci, Fqi, Fgammai = self.calculate_inclination_factors()

        # Calculate ultimate bearing capacity
        # qu = c'*Nc*Fcs*Fcd*Fci + q*Nq*Fqs*Fqd*Fqi + 0.5*γ*B*Nγ*Fγs*Fγd*Fγi
        term1 = self.c * Nc * Fcs * Fcd * Fci
        term2 = self.q * Nq * Fqs * Fqd * Fqi
        term3 = 0.5 * self.gamma * self.B * Ngamma * Fgammas * Fgammad * Fgammai

        qu = term1 + term2 + term3

        return {
            'qu': qu,
            'Nc': Nc,
            'Nq': Nq,
            'Ngamma': Ngamma,
            'Fcs': Fcs,
            'Fqs': Fqs,
            'Fgammas': Fgammas,
            'Fcd': Fcd,
            'Fqd': Fqd,
            'Fgammad': Fgammad,
            'Fci': Fci,
            'Fqi': Fqi,
            'Fgammai': Fgammai,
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
        print("TERZAGHI BEARING CAPACITY CALCULATION")
        print("=" * 70)
        print(f"\nInput Parameters:")
        print(f"  Cohesion (c'):              {self.c:.2f}")
        print(f"  Friction Angle (φ'):        {self.phi:.2f}°")
        print(f"  Unit Weight (γ):            {self.gamma:.2f}")
        print(f"  Foundation Depth (D):       {self.D:.2f}")
        print(f"  Foundation Width (B):       {self.B:.2f}")
        print(f"  Foundation Length (L):      {self.L:.2f}")
        print(f"  Load Inclination (β):       {self.beta:.2f}°")
        print(f"  Effective Stress (q):       {self.q:.2f}")

        print(f"\nBearing Capacity Factors:")
        print(f"  Nc = {results['Nc']:.3f}")
        print(f"  Nq = {results['Nq']:.3f}")
        print(f"  Nγ = {results['Ngamma']:.3f}")

        print(f"\nShape Factors:")
        print(f"  Fcs = {results['Fcs']:.3f}")
        print(f"  Fqs = {results['Fqs']:.3f}")
        print(f"  Fγs = {results['Fgammas']:.3f}")

        print(f"\nDepth Factors:")
        print(f"  Fcd = {results['Fcd']:.3f}")
        print(f"  Fqd = {results['Fqd']:.3f}")
        print(f"  Fγd = {results['Fgammad']:.3f}")

        print(f"\nInclination Factors:")
        print(f"  Fci = {results['Fci']:.3f}")
        print(f"  Fqi = {results['Fqi']:.3f}")
        print(f"  Fγi = {results['Fgammai']:.3f}")

        print(f"\nBearing Capacity Components:")
        print(f"  Cohesion term:      {results['term1_cohesion']:.2f}")
        print(f"  Surcharge term:     {results['term2_surcharge']:.2f}")
        print(f"  Self-weight term:   {results['term3_self_weight']:.2f}")

        print(f"\nResults:")
        print(f"  Ultimate Bearing Capacity (qu): {results['qu']:.2f}")
        print(f"  Allowable Bearing Capacity (qa) with FS={factor_of_safety}: {qa:.2f}")
        print("=" * 70)

