"""The settings of the renderer, such as exposure and reflections."""

import carb

_given = {}


def set_renderer(values: dict[str, bool | int | float | str]):
    """Give the renderer some of its settings, which are listed in Isaac Sim under /rtx/."""
    settings = carb.settings.get_settings()
    for name, value in values.items():
        settings.set(f"/rtx/{name}", value)
        _given[name] = settings.get(f"/rtx/{name}")


def restore_settings() -> bool:
    """Repeat the settings that the renderer has lost, and tell whether there were any.

    On its first start on a computer the renderer is ready late, and only then does it go back to its defaults.
    """
    settings = carb.settings.get_settings()
    lost = {name: value for name, value in _given.items() if settings.get(f"/rtx/{name}") != value}
    for name, value in lost.items():
        settings.set(f"/rtx/{name}", value)
    if lost:
        print("renderer settings were lost and are set again:", ", ".join(lost), flush=True)
    return bool(lost)
