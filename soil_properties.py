
"""Soil property correlations and subsurface data flow.

SPT energy/overburden corrections (N60, N160), drained Young's modulus from
N60, soil-type property correlations (unit weight, phi, cohesion), and the
boring-data entry menu that feeds the rest of the calculators.
"""
from typing import List, Optional

from cli import print_header, parse_number_list
from liquefaction import Liquefaction

__all__ = [
    "convert_spt_to_n60",
    "convert_spt_to_n160",
    "effective_overburden",
    "compute_n_values",
    "store_n_values",
    "DEFAULT_N_CORRECTIONS",
    "DrainedModulus",
    "N60",
    "SPT",
    "Stratums_and_SoilProps",
]

# Default SPT correction parameters used when N60/N160 are auto-computed (e.g.
# as a boring is added). Mirrors the prompt defaults of N60.calculate_n60.
DEFAULT_N_CORRECTIONS = {
    "hammer_efficiency": 0.8,
    "borehole_diameter": 1.0,
    "sampler_correction": 1.0,
    "rod_length_correction": 1.0,
    "gwt_depth": 2.0,
    "unit_weight": 120.0,
    "atmospheric_pressure": 2116.0,
}


def convert_spt_to_n60(n_field, hammer_efficiency=0.6, borehole_diameter=1.0, sampler_correction=1.0,
                       rod_length_correction=1.0):
    """Convert SPT field N-value to N60 using energy and equipment corrections.

    References:
    - Energy normalization to ER = 60%        : Seed et al. (1985)
    - Equipment corrections CB, CS, CR        : Skempton (1986)
    """
    # Energy ratio correction -- normalize to the 60% reference (Seed et al. 1985)
    # N60 assumes 60% efficiency
    ER = hammer_efficiency / 0.6

    # Apply all correction factors -- borehole/sampler/rod corrections per Skempton (1986)
    # N60 = N-field × ER × CB × CS × CR
    N60 = n_field * ER * borehole_diameter * sampler_correction * rod_length_correction
    return N60

def convert_spt_to_n160(n_field, hammer_efficiency=0.6, overburden_pressure=0, atmospheric_pressure=2116.0,
                        borehole_diameter=1.0, sampler_correction=1.0, rod_length_correction=1.0):
    """Convert SPT field N-value to N160 (N1)60 using energy, equipment, and overburden correction."""
    # First calculate N60 with all equipment corrections
    N60 = convert_spt_to_n60(n_field, hammer_efficiency, borehole_diameter, sampler_correction, rod_length_correction)

    # Overburden correction factor CN
    # CN = (Pa / σ'v)^0.5 where Pa is atmospheric pressure and σ'v is effective overburden.
    # Guard against zero/negative effective stress (e.g. at the ground surface or above the
    # water table with a 0-ft depth) which would otherwise divide by zero, and cap CN at the
    # conventional 1.7 upper limit (Liao & Whitman 1986 / NCEER).
    if overburden_pressure <= 0:
        CN = 1.7
    else:
        CN = min(1.7, (atmospheric_pressure / overburden_pressure) ** 0.5)

    N160 = N60 * CN
    return N160


def effective_overburden(depth, gwt_depth, unit_weight):
    """Effective vertical stress (psf) at `depth` (ft) for a single soil column.

    Moist unit weight above the water table; buoyant (unit_weight - 62.4) below.
    """
    if gwt_depth >= depth:
        return unit_weight * depth
    return unit_weight * gwt_depth + (unit_weight - 62.4) * (depth - gwt_depth)


def compute_n_values(depths, n_values,
                     hammer_efficiency=0.8, borehole_diameter=1.0,
                     sampler_correction=1.0, rod_length_correction=1.0,
                     gwt_depth=2.0, unit_weight=120.0,
                     atmospheric_pressure=2116.0):
    """Compute (n60_values, n160_values) for a boring's depth/N arrays.

    Centralizes the SPT energy/equipment/overburden corrections so the same
    logic feeds the interactive N60 calculator, automatic storage on boring
    entry, and the GUI. Returns two new lists.
    """
    n60_values, n160_values = [], []
    for depth, n_field in zip(depths, n_values):
        eff = effective_overburden(depth, gwt_depth, unit_weight)
        n60_values.append(convert_spt_to_n60(
            n_field, hammer_efficiency, borehole_diameter,
            sampler_correction, rod_length_correction))
        n160_values.append(convert_spt_to_n160(
            n_field, hammer_efficiency, eff, atmospheric_pressure,
            borehole_diameter, sampler_correction, rod_length_correction))
    return n60_values, n160_values


def store_n_values(boring_entry, **corrections):
    """Compute N60/N160 for one boring dict and store them on it (in place).

    `boring_entry` must have 'depths' and 'n_values'. Writes (replacing, not
    appending) 'n60_values' and 'n160_values'. Unspecified correction params
    fall back to DEFAULT_N_CORRECTIONS. Returns the same dict.
    """
    params = {**DEFAULT_N_CORRECTIONS, **corrections}
    depths = boring_entry.get('depths') or []
    n_values = boring_entry.get('n_values') or []
    n60_values, n160_values = compute_n_values(depths, n_values, **params)
    boring_entry['n60_values'] = n60_values
    boring_entry['n160_values'] = n160_values
    return boring_entry


class DrainedModulus:
    """Drained Young's modulus E from N60 via soil-type-specific correlations.

    References:
    - All six E-from-N60 correlations (Sand NC/saturated/OC, Gravelly Sand,
      Clayey Sand, Silts) : Bowles (1996)
    """

    def __init__(self, borings_data=None):
        self.borings_data = borings_data
        self.soil_formulas = {
            1: {
                'name': 'Sand (NC)',
                'formula': 'E = 500(N60 + 15) in kPa',
                'description': 'Bowles 1996'
            },
            2: {
                'name': 'Sand (saturated)',
                'formula': 'E = 250(N60 + 15) in Kpa',
                'description': 'Bowles 1996'
            },
            3: {
                'name': 'Sand (OC)',
                'formula': 'E = 40000 + 1050N60 in kPa',
                'description': 'Bowles 1996'
            },
            4: {
                'name': 'Gravelly Sand',
                'formula': 'E = 600(N60 + 6) for N<= 15\nE = 600(N + 6) + 2000 for N> 15',
                'description': 'Bowles 1996'
            },
            5: {
                'name': 'Clayey Sand',
                'formula': 'E = 320(N60 + 15)',
                'description': 'Bowles 1996'
            },
            6: {
                'name': 'Silts, sandy silts or clayey silt',
                'formula': 'E = 300(N60 + 6',
                'description': 'Bowles 1996'
            }
        }

    def run(self):
        print_header("Drained Modulus Stiffness Calculator")
        print("Calculates E (kPa) using soil-specific formulas with N60 as input")

        while True:
            print("\nOptions:")
            print("  1. Calculate E")
            print("  2. View Formulas")
            print("  3. Proceed to Footing Settlement on Sand")
            print("  4. Back to Main Menu")
            choice = input("Enter choice: ").strip()

            if choice == '1':
                self.calculate_modulus()
            elif choice == '2':
                self.show_formulas()
            elif choice == '3':
                from settlements import FootingSettlementSand
                FootingSettlementSand(self.borings_data).run()
                return
            elif choice == '4':
                return
            else:
                print("Invalid choice")

    def calculate_e_from_formula(self, soil_type, n60):
        """
        Calculate E (ksf) based on soil type and N60 value.
        Each soil type uses a different formula. All correlations: Bowles (1996).
        """
        if soil_type == 1:  # Sand (NC) -- Bowles (1996)
            E = 10*(n60+15)
            return E

        elif soil_type == 2:  # Sand (saturated) -- Bowles (1996)
            E = 5*(n60+15)
            return E

        elif soil_type == 3:  # Sand (OC) -- Bowles (1996)
            E = (40000 + 1050*n60)/50
            return E

        elif soil_type == 4:  # Gravelly Sand -- Bowles (1996)
            if n60 > 15:
                E = (((n60 + 6) * 600 )+ 2000) / 50
            else:
                E = ((n60 + 6) * 600) / 50
            return E

        elif soil_type == 5:  # Clayey Sand -- Bowles (1996)
            E = (320*(n60+15))/50
            return E

        elif soil_type == 6:  # Silts, sandy silts or clayey silt -- Bowles (1996)
            E = (300*(n60+6)) / 50
            return E

        else:
            return None

    def show_formulas(self):
        """Display the formulas used for each soil type"""
        print("\nFormulas for Calculating E (kPa) from N60:")
        print("=" * 70)
        for soil_type, data in sorted(self.soil_formulas.items()):
            print(f"\nSoil Type {soil_type}: {data['name']}")
            print(f"Formula: {data['formula']}")
            print(f"Description: {data['description']}")
            print("-" * 70)

    def calculate_modulus(self):
        if not self.borings_data:
            print("Error: Please add boring data with soil types first")
            return

        for boring_id, data in self.borings_data.items():
            if 'n60_values' not in data:
                print(f"Error: No N60 values found for {boring_id}. Run N60 calculation first.")
                continue
            print(f"\n{'=' * 85}")
            print(f"BORING: {boring_id}")
            print(f"{'=' * 85}")
            print(f"{'Depth (ft)':<12} {'Soil Type':<12} {'Soil Name':<25} {'N60':<12} {'E (kPa)':<12}")
            print("-" * 85)

            # Reset so re-running the calculator does not append duplicates.
            data['E'] = []
            for depth, soil_type, n60 in zip(data['depths'], data['soil types'], data['n60_values']):
                if soil_type in self.soil_formulas:
                    soil_name = self.soil_formulas[soil_type]['name']
                    E = self.calculate_e_from_formula(soil_type, n60) if n60 is not None else None

                    data['E'].append(E)

                    if E is not None:
                        print(f"{depth:<12.1f} {soil_type:<12} {soil_name:<25} {n60:<12.2f} {E:<12.2f}")
                    else:
                        print(f"{depth:<12.1f} {soil_type or 'N/A':<12} {soil_name:<25} {'N/A':<12} {'N/A':<12}")
                else:
                    print(f"{depth:<12.1f} {soil_type:<12} {'Unknown':<25} {n60:<12.2f} {'N/A':<12}")
            print()

        print(f"\n{'=' * 85}")
        print("CALCULATION NOTES:")
        print(f"{'=' * 85}")
        print("Each soil type uses a different formula to calculate E from N60")
        print("Select 'View Formulas' to see the formulas for each soil type")
        from settlements import MatFoundationSettlement
        mat_calcs = MatFoundationSettlement(width=5, length=5, depth=2, borings_data=self.borings_data)
        for boring_id in self.borings_data.keys():
            print(mat_calcs.calculate_settlement(boring_id=boring_id))

class N60:
    def __init__(self, borings_data=None):
        self.borings_data = borings_data

    def run(self):
        print_header("N60 and N160 Calculator")

        while True:
            print("\nOptions:")
            print("  1. Calculate N60 & N160")
            print("  2. View Borehole Diameter Correction (CB) info")
            print("  3. View Sampler Correction (CS) info")
            print("  4. View Rod Length Correction (CR) info")
            print("  5. Proceed to Drained Modulus")
            print("  6. Proceed to Liquefaction Analysis")
            print("  7. Back to Main Menu")
            choice = input("Enter choice: ").strip()

            if choice == '1':
                self.calculate_n60()
            elif choice == '2':
                self.show_borehole_info()
            elif choice == '3':
                self.show_sampler_info()
            elif choice == '4':
                self.show_rod_info()
            elif choice == '5':
                self.open_modulus()
                return
            elif choice == '6':
                self.open_liquefaction()
                return
            elif choice == '7':
                return
            else:
                print("Invalid choice")

    def show_borehole_info(self):
        print("""
Borehole Diameter Correction (CB):

Common values:
  - 65-115 mm (2.5-4.5 in): CB = 1.00
  - 150 mm (6 in): CB = 1.05
  - 200 mm (8 in): CB = 1.15

Standard is typically 1.00 for normal borehole sizes.
""")

    def show_sampler_info(self):
        print("""
Sampler Correction (CS):

Common values:
  - Standard sampler: CS = 1.00
  - Sampler without liner: CS = 1.10 to 1.30
  - Sampler with liner: CS = 0.80 to 1.00

Standard split-spoon sampler with liner is typically 1.00.
""")

    def show_rod_info(self):
        print("""
Rod Length Correction (CR):

Common values based on rod length:
  - 3-4 m (10-13 ft): CR = 0.75
  - 4-6 m (13-20 ft): CR = 0.85
  - 6-10 m (20-33 ft): CR = 0.95
  - 10-30 m (33-98 ft): CR = 1.00
  - > 30 m (> 98 ft): CR = 1.00

Standard is 1.00 for rods longer than 10 m.
""")

    def open_modulus(self):
        if not self.borings_data:
            print("Error: Please calculate N60 values first")
            return
        DrainedModulus(self.borings_data).run()

    def open_liquefaction(self):
        if not self.borings_data:
            print("Error: Please calculate N60 values first")
            return
        Liquefaction(self.borings_data, magnitude=7.5,
                     peak_acceleration_g=0.20, gwt_depth=5.0).run()

    def _prompt_float(self, label, default):
        value = input(f"{label} [{default}]: ").strip()
        return float(value) if value else float(default)

    def calculate_n60(self):
        if not self.borings_data:
            print("Error: Please add at least one boring")
            return

        try:
            print("\nEnter correction parameters (press Enter to accept default):")
            print("Hammer Efficiency common values: Safety (0.45-0.60), Donut (0.70-0.80), Automatic (0.80-1.00)")
            hammer_eff = self._prompt_float("Hammer Efficiency (decimal)", "0.80")
            borehole_corr = self._prompt_float("Borehole Diameter Correction (CB)", "1.0")
            sampler_corr = self._prompt_float("Sampler Correction (CS)", "1.0")
            rod_corr = self._prompt_float("Rod Length Correction (CR)", "1.0")
            gwt_depth = self._prompt_float("Groundwater table in feet", "2")
            unit_weight = self._prompt_float("Unit Weight of Soil (pcf)", "120")
            atm_pressure = self._prompt_float("Atmospheric Pressure (psf)", "2116")

            if hammer_eff <= 0 or hammer_eff > 1:
                print("Error: Hammer efficiency must be between 0 and 1")
                return
            if unit_weight <= 0:
                print("Error: Unit weight must be greater than 0")
                return
            if atm_pressure <= 0:
                print("Error: Atmospheric pressure must be greater than 0")
                return

            for boring_id, data in self.borings_data.items():
                print(f"\n{'=' * 110}")
                print(f"BORING: {boring_id}")
                print(f"{'=' * 110}")
                header = f"{'Depth':<8} {'N-fld':<8} {chr(963)+chr(39)+'v':<10} {'ER':<6} {'CB':<6} {'CS':<6} {'CR':<6} {'CN':<6} {'N60':<10} {'N160':<10}"
                print(header)
                print("-" * 110)

                # Compute & store N60/N160 via the shared helper (replaces the
                # lists, so re-running does not append duplicates).
                store_n_values(
                    data,
                    hammer_efficiency=hammer_eff,
                    borehole_diameter=borehole_corr,
                    sampler_correction=sampler_corr,
                    rod_length_correction=rod_corr,
                    gwt_depth=gwt_depth,
                    unit_weight=unit_weight,
                    atmospheric_pressure=atm_pressure,
                )

                ER = hammer_eff / 0.6
                for depth, n_field, n60, n160 in zip(
                        data['depths'], data['n_values'],
                        data['n60_values'], data['n160_values']):
                    eff_overburden = effective_overburden(depth, gwt_depth, unit_weight)
                    # Mirror convert_spt_to_n160's guard/cap so the printed CN matches N160.
                    if eff_overburden <= 0:
                        CN = 1.7
                    else:
                        CN = min(1.7, (atm_pressure / eff_overburden) ** 0.5)

                    print(f"{depth:<8.1f} {n_field:<8} {eff_overburden:<10.2f} {ER:<6.3f} {borehole_corr:<6.2f} {sampler_corr:<6.2f} {rod_corr:<6.2f} {CN:<6.3f} {n60:<10.2f} {n160:<10.2f}")

            print(f"\n{'=' * 110}")
            print("CORRECTION PARAMETERS USED:")
            print(f"{'=' * 110}")
            print("Energy Correction:")
            print(f"  Hammer Efficiency: {hammer_eff:.2f} ({hammer_eff * 100:.0f}%)")
            print(f"  Energy Ratio (ER): {hammer_eff / 0.6:.3f}")
            print("\nEquipment Corrections:")
            print(f"  Borehole Diameter (CB): {borehole_corr:.2f}")
            print(f"  Sampler (CS): {sampler_corr:.2f}")
            print(f"  Rod Length (CR): {rod_corr:.2f}")
            print("\nOverburden Correction:")
            print(f"  Unit Weight: {unit_weight:.1f} pcf")
            print(f"  Atmospheric Pressure: {atm_pressure:.1f} psf")
            print("\nFormulas:")
            print("  N60 = N-field * ER * CB * CS * CR")
            print("  CN = (Pa / sigma'v)^0.5")
            print("  N160 = N60 * CN")
            print("  sigma'v = Unit Weight * Depth")
            print("\nNote: Depth units in feet, sigma'v in psf")

        except ValueError:
            print("Error: Invalid input values")

class SPT:

    def __init__(self):
        self.borings_data = {}

    def run(self):
        print_header("Boring Information (Stratum Info)")

        while True:
            print("\nOptions:")
            print("  1. Add Boring")
            print("  2. View Soil Type Codes")
            print("  3. Clear All")
            print("  4. List Current Borings")
            print("  5. Proceed to N60 Calculator")
            print("  6. Back to Main Menu")
            choice = input("Enter choice: ").strip()

            if choice == '1':
                self.add_boring()
            elif choice == '2':
                self.soil_type_text_box()
            elif choice == '3':
                self.clear_all()
            elif choice == '4':
                self.list_borings()
            elif choice == '5':
                self.open_n60()
                return
            elif choice == '6':
                return
            else:
                print("Invalid choice")

    def open_n60(self):
        if not self.borings_data:
            print("Error: Please add at least one boring before proceeding to N60 calculator")
            return
        N60(self.borings_data).run()

    def _prompt(self, label, default):
        value = input(f"{label} [{default}]: ").strip()
        return value if value else default

    def list_borings(self):
        if not self.borings_data:
            print("No borings stored.")
            return
        print("\nStored borings:")
        for bid, data in self.borings_data.items():
            print(f"  {bid}: depths={data['depths']}, N={data['n_values']}, soil_types={data['soil types']}")

    def add_boring(self):
        boring_id = self._prompt("Boring ID", "B-1")
        n_values_str = self._prompt("N-values (comma-separated)", "10,29,40,17")
        soil_type_text = self._prompt("Soil type (comma-separated, 1-6)", "1,2,1,1")
        depths_str = self._prompt("Depths in feet (comma-separated)", "1,3,5,7")

        if not boring_id:
            print("Error: Please enter a Boring ID")
            return

        if not n_values_str or not depths_str:
            print("Error: Please enter both N-values and depths")
            return

        try:
            soil_types = parse_number_list(soil_type_text, int)
            for value in soil_types:
                if value < 1 or value > 6:
                    print("Error: Soil type must be between 1 and 6")
                    return
        except ValueError:
            print("Error: Invalid soil type value")
            return

        try:
            n_values = parse_number_list(n_values_str, int)
            depths = parse_number_list(depths_str)

            if len(n_values) != len(depths) or len(n_values) != len(soil_types):
                print("Error: Number of values must match")
                return

            entry = {
                'n_values': n_values,
                'depths': depths,
                'soil types': soil_types
            }
            # Auto-compute and store N60/N160 immediately (default corrections);
            # the N60 calculator can later recompute with site-specific values.
            store_n_values(entry)
            self.borings_data[boring_id] = entry

            print(f"Success: Boring {boring_id} added with {len(n_values)} readings "
                  f"(N60/N160 computed with default corrections)")

        except ValueError:
            print("Error: Invalid input. Please use numbers only, separated by commas")

    def clear_all(self):
        self.borings_data = {}
        print("All data has been cleared")

    def soil_type_text_box(self):
        print("\nSoil Types:")
        print("  1: Sand (NC)")
        print("  2: Sand (saturated)")
        print("  3: Sand (OC)")
        print("  4: Gravelly Sand")
        print("  5: Clayey Sand")
        print("  6: Silts, sandy silts or clayey silt")

class Stratums_and_SoilProps:
    """Soil layer model with N-value -> property correlations.

    References:
    - N -> unit weight / φ' / cohesion / wall-friction linear correlations:
      ad-hoc "teaching" correlations, after Peck, Hanson & Thornburn (1974)
      (TODO: confirm source). Wall friction taken as δ ≈ φ'/2 (typical practice).
    """

    # Typical soil property correlations (Imperial units), keyed by numerical soil
    # type code. Linear N-correlations after Peck, Hanson & Thornburn (1974);
    # δ ≈ φ'/2 is typical practice.
    # TODO: confirm source -- check these correlations and have the code return these in the list
    SOIL_PROPERTIES = {
        1: {  # Sand (NC - Normally Consolidated)
            'name': 'Sand (NC)',
            'unit_weight': lambda n: 100 + 1.0 * n,  # Loose to dense (pcf)
            'phi': lambda n: 28 + 0.4 * n,  # Common correlation for NC sand
            'cohesion': lambda n: 0,  # Cohesionless
            'delta': lambda n: (28 + 0.4 * n) / 2
        },
        2: {  # Sand (saturated)
            'name': 'Sand (saturated)',
            'unit_weight': lambda n: 115 + 0.5 * n,  # Saturated unit weight (pcf)
            'phi': lambda n: 28 + 0.35 * n,  # Slightly reduced for saturated conditions
            'cohesion': lambda n: 0,  # Cohesionless
            'delta': lambda n: (28 + 0.35 * n) / 2
        },
        3: {  # Sand (OC - Overconsolidated)
            'name': 'Sand (OC)',
            'unit_weight': lambda n: 105 + 1.2 * n,  # Denser for OC (pcf)
            'phi': lambda n: 30 + 0.45 * n,  # Higher friction angle for OC
            'cohesion': lambda n: 0,  # Cohesionless
            'delta': lambda n: (30 + 0.45 * n) / 2
        },
        4: {  # Gravelly Sand
            'name': 'Gravelly Sand',
            'unit_weight': lambda n: 115 + 1.0 * n,  # Higher density (pcf)
            'phi': lambda n: 32 + 0.4 * n,  # Higher friction angle
            'cohesion': lambda n: 0,  # Cohesionless
            'delta': lambda n: (32 + 0.4 * n) / 2
        },
        5: {  # Clayey Sand
            'name': 'Clayey Sand',
            'unit_weight': lambda n: 105 + 0.8 * n,  # pcf
            'phi': lambda n: 26 + 0.35 * n,  # Reduced friction angle
            'cohesion': lambda n: 0.02 + 0.003 * n,  # Small cohesion (ksf)
            'delta': lambda n: (26 + 0.35 * n) / 2
        },
        6: {  # Silts, sandy silts or clayey silt
            'name': 'Silts, sandy silts or clayey silt',
            'unit_weight': lambda n: 100 + 0.7 * n,  # pcf
            'phi': lambda n: 24 + 0.3 * n,  # Lower friction angle
            'cohesion': lambda n: 0.025 + 0.004 * n,  # Moderate cohesion (ksf)
            'delta': lambda n: (24 + 0.3 * n) / 2
        }
    }

    def __init__(self, thickness: float = None, unit_weight: float = None,
                 phi: float = None, cohesion: Optional[float] = None, delta: Optional[float] = None,
                 n_value: float = None, soil_type: int = None):
        """
        Initialize a soil layer either with direct properties or from N-value correlations.

        Args:
            thickness: Layer thickness (ft)
            unit_weight: Unit weight (pcf - pounds per cubic foot)
            phi: Friction angle (degrees)
            cohesion: Cohesion (ksf - kips per square foot)
            delta: Wall friction angle (degrees), defaults to phi/2
            n_value: SPT N-value for property correlation
            soil_type: Soil type code (1-6):
                1: Sand (NC)
                2: Sand (saturated)
                3: Sand (OC)
                4: Gravelly Sand
                5: Clayey Sand
                6: Silts, sandy silts or clayey silt
        """
        self.thickness = thickness

        # If N-value and soil type provided, use correlations
        if n_value is not None and soil_type is not None:
            # Validate soil type code
            if soil_type not in self.SOIL_PROPERTIES:
                raise ValueError(f"Invalid soil type code: {soil_type}. Must be 1-6.")

            props = self.SOIL_PROPERTIES[soil_type]

            self.soil_type_name = props['name']
            self.unit_weight = unit_weight if unit_weight is not None else props['unit_weight'](n_value)
            self.phi = phi if phi is not None else props['phi'](n_value)
            self.cohesion = cohesion if cohesion is not None else props['cohesion'](n_value)
            self.delta = delta if delta is not None else props['delta'](n_value)
        else:
            # Use provided values or defaults
            self.soil_type_name = 'Unspecified'
            self.unit_weight = unit_weight if unit_weight is not None else 115.0  # pcf
            self.phi = phi if phi is not None else 30.0
            self.cohesion = cohesion if cohesion is not None else 0
            self.delta = delta if delta is not None else self.phi / 2

    @classmethod
    def from_boring_data(cls, boring_data: dict, boring_id: str) -> List['Stratums_and_SoilProps']:
        """
        Create soil layers from boring data dictionary.

        Args:
            boring_data: Dictionary with structure:
                {boring_id: {
                    'n_values': [list of N values],
                    'depths': [list of depths in feet],
                    'soil_types': [list of soil type codes 1-6]
                }}
            boring_id: ID of the boring to use

        Returns:
            List of SoilLayer objects
        """
        if boring_id not in boring_data:
            raise ValueError(f"Boring ID '{boring_id}' not found in boring data")

        data = boring_data[boring_id]
        n_values = data['n_values']
        depths = data['depths']
        soil_types = data['soil_types']

        # Validate data
        if not (len(n_values) == len(depths) == len(soil_types)):
            raise ValueError("n_values, depths, and soil_types must have same length")

        layers = []

        for i in range(len(depths)):
            # Calculate thickness
            if i == 0:
                thickness = depths[i]
            else:
                thickness = depths[i] - depths[i - 1]

            # Create layer using N-value correlation
            layer = cls(
                thickness=thickness,
                n_value=n_values[i],
                soil_type=soil_types[i]
            )

            layers.append(layer)

        return layers

    def __repr__(self):
        return (f"SoilLayer(type={self.soil_type_name}, thickness={self.thickness:.2f} ft, "
                f"γ={self.unit_weight:.1f} pcf, φ={self.phi:.1f}°, "
                f"c={self.cohesion:.3f} ksf)")

