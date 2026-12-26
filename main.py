"""Launch the desktop GUI by default or run the calculator menu with --cli.

The calculators now live in domain modules (soil_properties, settlements,
lateral_earth_pressures, liquefaction, bearing_capacity, slope_stability) with
shared CLI helpers in cli. This module re-exports every public name so existing
imports of the form ``import main; main.X`` (and ``from main import X``) keep
working, and provides the interactive ``main_menu`` entry point.
"""
from cli import *
from soil_properties import *
from settlements import *
from lateral_earth_pressures import *
from retaining_wall import *
from liquefaction import *
from bearing_capacity import *
from slope_stability import *
from pile_capacity import *
from lateral_pile import *


def run_rigid_settlement():
    """Centered surface load on a rigid footing, imperial units."""
    print_header("Rigid footing settlement on a homogeneous elastic half-space")
    try:
        shape = input("Rectangle or circle (r/c) [r]: ").strip().lower() or "r"
        if shape == "r":
            dims = dict(width_ft=prompt_float("Width (ft): "),
                        length_ft=prompt_float("Length (ft): "))
        elif shape == "c":
            dims = dict(radius_ft=prompt_float("Radius (ft): "))
        else:
            raise ValueError("Choose r or c.")
        footing = RigidFoundationSettlement(
            modulus_ksf=prompt_float("Young's modulus E (ksf): "),
            poisson_ratio=prompt_float("Poisson ratio [0.30]: ", "0.30"), **dims)
        r = footing.calculate(net_pressure_psf=prompt_float("Net pressure (psf) [0]: ", "0"),
                              central_force_lb=prompt_float("Additional central force (lb) [0]: ", "0"))
    except (TypeError, ValueError) as exc:
        print(f"Invalid rigid footing input: {exc}")
        return
    print(f"Total centered load qA + P = {r['total_load_lb']:,.2f} lb")
    print(f"Mean base pressure = {r['mean_pressure_psf']:,.2f} psf")
    print(f"Uniform settlement = {r['settlement_in']:.4f} in")


def main_menu():
    """Display the terminal main menu and dispatch to calculators."""
    spt = SPT()
    while True:
        print_header("geo freeware - Main Menu")
        print("\nSelect an option:")
        print("  1. Subsurface Information (SPT)")
        print("  2. N60 Calculator")
        print("  3. Drained Modulus Stiffness Calculator")
        print("  4. Footing Settlement on Sand")
        print("  5. Liquefaction Analysis (Youd et al. 2001)")
        print("  6. Slope Stability (Ordinary Method of Slices)")
        print("  7. Slope Stability (Bishop's Simplified Method)")
        print("  8. Slope Stability (Janbu Corrected Method)")
        print("  9. Slope Stability (Spencer's Method)")
        print("  10. Slope Stability (Morgenstern-Price Method)")
        print("  11. Slope Stability (Modified Swedish Method - USACE)")
        print("  12. Tieback Anchor Capacity")
        print("  13. Pile Geotechnical Capacity")
        print("  14. Lateral Pile Capacity (p-y method)")
        print("  15. Consolidation Settlement of Clay (primary + secondary)")
        print("  17. Rigid Foundation Settlement (rectangle or circle)")
        print("  18. Retaining Wall Stability (gravity or cantilever)")
        print("  16. Exit")
        choice = input("Enter choice: ").strip()

        if choice == '1':
            spt.run()
        elif choice == '2':
            N60(spt.borings_data).run()
        elif choice == '3':
            DrainedModulus().run()
        elif choice == '4':
            FootingSettlementSand({}).run()
        elif choice == '5':
            Liquefaction(spt.borings_data, magnitude=7.5, peak_acceleration_g=0.20).run()
        elif choice == '6':
            OrdinaryMethodOfSlices(slope_height=20.0, slope_angle_deg=30.0).run()
        elif choice == '7':
            BishopSimplifiedMethod(slope_height=20.0, slope_angle_deg=30.0).run()
        elif choice == '8':
            JanbuSimplifiedMethod(slope_height=20.0, slope_angle_deg=30.0).run()
        elif choice == '9':
            SpencerMethod(slope_height=20.0, slope_angle_deg=30.0).run()
        elif choice == '10':
            MorgensternPriceMethod(slope_height=20.0, slope_angle_deg=30.0).run()
        elif choice == '11':
            ModifiedSwedishMethod(slope_height=20.0, slope_angle_deg=30.0).run()
        elif choice == '12':
            TiebackAnchorCapacity(bond_length=25.0, bond_diameter=6.0, soil_type=4).run()
        elif choice == '13':
            PileGeotechnicalCapacity(pile_diameter=1.0, embedded_length=40.0).run()
        elif choice == '14':
            LateralPileCapacity(pile_diameter=1.0, pile_length=40.0,
                                lateral_load=10000.0).run()
        elif choice == '15':
            ConsolidationSettlement(clay_top_depth=10.0, clay_thickness=20.0,
                                    e0=0.9, Cc=0.30, delta_sigma=1500.0).run()
        elif choice == '17':
            run_rigid_settlement()
        elif choice == '18':
            from retaining_wall import run_wall
            run_wall()
        elif choice == '16':
            print("Exiting...")
            return
        else:
            print("Invalid choice")


if __name__ == "__main__":
    import sys

    if "--cli" in sys.argv[1:]:
        main_menu()
    else:
        from gui.app import main as launch_gui

        launch_gui()
