"""Compatibility checks for the terminal launcher and shared boring session."""

import main


def test_menu_uses_the_current_boring_profile(monkeypatch):
    profiles = [{"A": {}}, {"B": {}}]
    updates = iter(profiles)
    seen = []

    def replace_profile(session):
        session.borings_data = next(updates)

    monkeypatch.setattr(main.SPT, "run", replace_profile)
    monkeypatch.setattr(main.N60, "run", lambda self: seen.append(self.borings_data))
    commands = iter(["1", "2", "1", "2", "16"])
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    main.main_menu()
    assert seen == profiles


def test_menu_numbers_keep_their_original_slope_methods(monkeypatch, capsys):
    methods = []
    monkeypatch.setattr(
        main.OrdinaryMethodOfSlices, "run", lambda self: methods.append(type(self))
    )
    commands = iter(["invalid", "6", "7", "8", "9", "10", "11", "16"])
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    main.main_menu()
    assert methods == [
        main.OrdinaryMethodOfSlices,
        main.BishopSimplifiedMethod,
        main.JanbuSimplifiedMethod,
        main.SpencerMethod,
        main.MorgensternPriceMethod,
        main.ModifiedSwedishMethod,
    ]
    text = capsys.readouterr().out
    assert "Invalid choice" in text
    assert text.endswith("Exiting...\n")
