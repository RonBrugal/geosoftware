"""Launch the desktop GUI by default or run the calculator menu with --cli.

The calculators now live in domain modules (soil_properties, settlements,
lateral_earth_pressures, liquefaction, bearing_capacity, slope_stability) with
shared CLI helpers in cli. This module re-exports every public name so existing
imports of the form ``import main; main.X`` (and ``from main import X``) keep
working, and provides the interactive ``main_menu`` entry point.
"""

from bearing_capacity import BearingCapacity
from cli import parse_number_list, print_header, prompt_float, prompt_int
from lateral_earth_pressures import (
    CaquotKerisel,
    DistributedLoad,
    LateralEarthPressure,
    LineLoad,
    LogSpiralEarthPressure,
    Strut,
    TiebackAnchorCapacity,
    caquot_kerisel,
    integrate_pressure,
)
from lateral_pile import LateralAnalysisError, LateralPileCapacity, LateralPileGroup
from liquefaction import Liquefaction, StressProfile
from pile_capacity import PileGeotechnicalCapacity
from retaining_wall import (
    Action,
    Foundation,
    RetainingWall,
    Soil,
    WallSection,
    Water,
    base_uplift,
    check_base,
    global_stability,
)
from settlements import (
    ConsolidationSettlement,
    FootingSettlementSand,
    MatFoundationSettlement,
    RigidFoundationSettlement,
)
from slope_stability import (
    BishopSimplifiedMethod,
    CorpsOneMethod,
    CorpsTwoMethod,
    JanbuSimplifiedMethod,
    LoweKarafiathMethod,
    ModifiedSwedishMethod,
    MorgensternPriceMethod,
    OrdinaryMethodOfSlices,
    SarmaMethod,
    SpencerMethod,
)
from soil_properties import (
    DEFAULT_N_CORRECTIONS,
    N60,
    SPT,
    DrainedModulus,
    Stratums_and_SoilProps,
    compute_n_values,
    convert_spt_to_n60,
    convert_spt_to_n160,
    effective_overburden,
    store_n_values,
)

# Compatibility API for scripts written before the calculators were split into modules.
__all__ = [
    "DEFAULT_N_CORRECTIONS",
    "N60",
    "SPT",
    "Action",
    "BearingCapacity",
    "BishopSimplifiedMethod",
    "CaquotKerisel",
    "ConsolidationSettlement",
    "CorpsOneMethod",
    "CorpsTwoMethod",
    "DistributedLoad",
    "DrainedModulus",
    "FootingSettlementSand",
    "Foundation",
    "JanbuSimplifiedMethod",
    "LateralAnalysisError",
    "LateralEarthPressure",
    "LateralPileCapacity",
    "LateralPileGroup",
    "LineLoad",
    "Liquefaction",
    "LogSpiralEarthPressure",
    "LoweKarafiathMethod",
    "MatFoundationSettlement",
    "ModifiedSwedishMethod",
    "MorgensternPriceMethod",
    "OrdinaryMethodOfSlices",
    "PileGeotechnicalCapacity",
    "RetainingWall",
    "RigidFoundationSettlement",
    "SarmaMethod",
    "Soil",
    "SpencerMethod",
    "Stratums_and_SoilProps",
    "StressProfile",
    "Strut",
    "TiebackAnchorCapacity",
    "WallSection",
    "Water",
    "base_uplift",
    "caquot_kerisel",
    "check_base",
    "compute_n_values",
    "convert_spt_to_n60",
    "convert_spt_to_n160",
    "effective_overburden",
    "global_stability",
    "integrate_pressure",
    "main_menu",
    "parse_number_list",
    "print_header",
    "prompt_float",
    "prompt_int",
    "run_rigid_settlement",
    "store_n_values",
]


def run_rigid_settlement():
    """Centered surface load on a rigid footing, imperial units."""
    print_header("Rigid footing settlement on a homogeneous elastic half-space")
    try:
        shape = input("Rectangle or circle (r/c) [r]: ").strip().lower() or "r"
        if shape == "r":
            dims = {
                "width_ft": prompt_float("Width (ft): "),
                "length_ft": prompt_float("Length (ft): "),
            }
        elif shape == "c":
            dims = {"radius_ft": prompt_float("Radius (ft): ")}
        else:
            raise ValueError("Choose r or c.")
        footing = RigidFoundationSettlement(
            modulus_ksf=prompt_float("Young's modulus E (ksf): "),
            poisson_ratio=prompt_float("Poisson ratio [0.30]: ", "0.30"),
            **dims,
        )
        r = footing.calculate(
            net_pressure_psf=prompt_float("Net pressure (psf) [0]: ", "0"),
            central_force_lb=prompt_float("Additional central force (lb) [0]: ", "0"),
        )
    except (TypeError, ValueError) as exc:
        print(f"Invalid rigid footing input: {exc}")
        return
    print(f"Total centered load qA + P = {r['total_load_lb']:,.2f} lb")
    print(f"Mean base pressure = {r['mean_pressure_psf']:,.2f} psf")
    print(f"Uniform settlement = {r['settlement_in']:.4f} in")


def _menu_options(spt):
    """Keep menu labels and actions together. Only construct the chosen calculator."""
    from retaining_wall import run_wall

    def slope(method):
        return lambda: method(slope_height=20.0, slope_angle_deg=30.0).run()

    return {
        "1": ("Subsurface Information (SPT)", spt.run),
        "2": ("N60 Calculator", lambda: N60(spt.borings_data).run()),
        "3": ("Drained Modulus Stiffness Calculator", lambda: DrainedModulus().run()),
        "4": ("Footing Settlement on Sand", lambda: FootingSettlementSand({}).run()),
        "5": (
            "Liquefaction Analysis (Youd et al. 2001)",
            lambda: Liquefaction(
                spt.borings_data, magnitude=7.5, peak_acceleration_g=0.20
            ).run(),
        ),
        "6": (
            "Slope Stability (Ordinary Method of Slices)",
            slope(OrdinaryMethodOfSlices),
        ),
        "7": (
            "Slope Stability (Bishop's Simplified Method)",
            slope(BishopSimplifiedMethod),
        ),
        "8": ("Slope Stability (Janbu Corrected Method)", slope(JanbuSimplifiedMethod)),
        "9": ("Slope Stability (Spencer's Method)", slope(SpencerMethod)),
        "10": (
            "Slope Stability (Morgenstern-Price Method)",
            slope(MorgensternPriceMethod),
        ),
        "11": (
            "Slope Stability (Modified Swedish Method - USACE)",
            slope(ModifiedSwedishMethod),
        ),
        "12": (
            "Tieback Anchor Capacity",
            lambda: TiebackAnchorCapacity(
                bond_length=25.0, bond_diameter=6.0, soil_type=4
            ).run(),
        ),
        "13": (
            "Pile Geotechnical Capacity",
            lambda: PileGeotechnicalCapacity(
                pile_diameter=1.0, embedded_length=40.0
            ).run(),
        ),
        "14": (
            "Lateral Pile Capacity (p-y method)",
            lambda: LateralPileCapacity(
                pile_diameter=1.0, pile_length=40.0, lateral_load=10000.0
            ).run(),
        ),
        "15": (
            "Consolidation Settlement of Clay (primary + secondary)",
            lambda: ConsolidationSettlement(
                clay_top_depth=10.0,
                clay_thickness=20.0,
                e0=0.9,
                Cc=0.30,
                delta_sigma=1500.0,
            ).run(),
        ),
        "17": (
            "Rigid Foundation Settlement (rectangle or circle)",
            run_rigid_settlement,
        ),
        "18": ("Retaining Wall Stability (gravity or cantilever)", run_wall),
        "16": ("Exit", None),
    }


def main_menu():
    """Run the terminal calculators with one shared boring log for the session."""
    options = _menu_options(SPT())
    while True:
        print_header("geo freeware - Main Menu")
        print("\nSelect an option:")
        for number, (name, _) in options.items():
            print(f"  {number}. {name}")
        choice = input("Enter choice: ").strip()
        if choice not in options:
            print("Invalid choice")
            continue
        _, action = options[choice]
        if action is None:
            print("Exiting...")
            return
        action()


if __name__ == "__main__":
    import sys

    if "--cli" in sys.argv[1:]:
        main_menu()
    else:
        from gui.app import main as launch_gui

        launch_gui()
