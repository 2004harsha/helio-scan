"""Maintenance priority and energy impact per fault class.

The loss ranges are PLANNING ASSUMPTIONS for a single affected panel. They are
not predicted by the model or measured from the photo.
"""

from dataclasses import dataclass

DAYS_PER_MONTH = 30


@dataclass(frozen=True)
class Fault:
    priority: str
    loss_pct: tuple[int, int]  # assumed share of the panel's output lost
    action: str


FAULTS: dict[str, Fault] = {
    "Bird-drop": Fault(
        "medium", (5, 30), "Spot-clean the droppings soon; localised shading can cause hotspots."
    ),
    "Clean": Fault("none", (0, 0), "No action needed. Continue routine inspections."),
    "Dusty": Fault("low", (5, 25), "Add to the next scheduled cleaning round."),
    "Electrical-damage": Fault(
        "critical",
        (30, 100),
        "Isolate the panel and send a qualified electrician; possible fire or shock risk.",
    ),
    "Physical-Damage": Fault(
        "high", (10, 50), "Inspect on site for cracks and moisture ingress; plan repair or replacement."
    ),
    "Snow-Covered": Fault(
        "medium", (30, 100), "Temporary: let the snow slide or melt, or clear it with a soft roof rake."
    ),
}
CLASSES = tuple(FAULTS)
PRIORITIES = ("critical", "high", "medium", "low", "none")


def estimate_loss(label: str, settings: dict, panels: int = 1) -> dict:
    """Estimated monthly [low, high] loss for `panels` panels with this label."""
    full_output = settings["panel_watts"] / 1000 * settings["sun_hours"] * DAYS_PER_MONTH * panels
    kwh = [full_output * pct / 100 for pct in FAULTS[label].loss_pct]
    return {
        "est_loss_kwh_month": [round(v, 2) for v in kwh],
        "est_loss_inr_month": [round(v * settings["tariff_inr"], 2) for v in kwh],
    }


def assess(label: str, settings: dict) -> dict:
    fault = FAULTS[label]
    return {
        "priority": fault.priority,
        "action": fault.action,
        "loss_pct_range": list(fault.loss_pct),
        **estimate_loss(label, settings),
    }
