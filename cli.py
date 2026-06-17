"""Shared CLI input/output helpers used by the geotechnical calculator menus."""

__all__ = ["prompt_float", "prompt_int", "parse_number_list", "print_header"]


# --------------------------------------------------------------------------- #
# CLI input/output helpers
#
# Small wrappers around the repeated input()/print() idioms used by the
# calculator run() methods. They intentionally preserve the original behavior:
# a blank entry falls back to `default`, and an unparseable entry raises
# ValueError (caught by the surrounding try/except at the call site) rather than
# re-prompting.
# --------------------------------------------------------------------------- #
def prompt_float(label, default=None):
    """Prompt for a float. Blank input returns `default` (cast to float)."""
    raw = input(label).strip()
    return float(raw if raw else default)


def prompt_int(label, default=None):
    """Prompt for an int. Blank input returns `default` (cast to int)."""
    raw = input(label).strip()
    return int(raw if raw else default)


def parse_number_list(text, cast=float):
    """Parse a comma-separated string into a list of numbers via `cast`."""
    return [cast(x.strip()) for x in text.split(',')]


def print_header(title, width=70):
    """Print the standard boxed section header used by the calculator menus."""
    print("\n" + "=" * width)
    print(title)
    print("=" * width)
