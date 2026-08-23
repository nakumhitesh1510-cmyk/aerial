from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Tuple
import yaml


def _optional_float(value):
    if value is None:
        return None
    if isinstance(value, str) and value.strip().upper() in {"", "UNKNOWN", "NULL", "NONE"}:
        return None
    try:
        return float(value)
    except Exception:
        return None


@dataclass
class ComponentSpec:
    name: str
    model: str
    quantity: int
    weight_g: Optional[float]
    power_w: Optional[float]
    interface: str
    role: str
    spec_source: str = "UNKNOWN"
    normal_autonomous_control: bool = True
    kill_switch_only: bool = False

    @property
    def weight_known(self) -> bool:
        return self.weight_g is not None

    @property
    def power_known(self) -> bool:
        return self.power_w is not None

    @property
    def total_weight_g(self) -> Optional[float]:
        return None if self.weight_g is None else self.weight_g * self.quantity

    @property
    def total_power_w(self) -> Optional[float]:
        return None if self.power_w is None else self.power_w * self.quantity


@dataclass
class HardwareManifest:
    components: List[ComponentSpec] = field(default_factory=list)
    payload_mass_g: Optional[float] = None

    @classmethod
    def from_yaml(cls, path: Path) -> "HardwareManifest":
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        comps = []
        for c in data.get("components", []):
            comps.append(
                ComponentSpec(
                    name=str(c.get("name", "UNKNOWN")),
                    model=str(c.get("model", "UNKNOWN")),
                    quantity=int(c.get("quantity", 1)),
                    weight_g=_optional_float(c.get("weight_g")),
                    power_w=_optional_float(c.get("power_w")),
                    interface=str(c.get("interface", "UNKNOWN")),
                    role=str(c.get("role", "UNKNOWN")),
                    spec_source=str(c.get("spec_source", "UNKNOWN")),
                    normal_autonomous_control=bool(c.get("normal_autonomous_control", True)),
                    kill_switch_only=bool(c.get("kill_switch_only", False)),
                )
            )

        payload = _optional_float(data.get("payload_mass_g"))
        return cls(components=comps, payload_mass_g=payload)

    def auw_g(self) -> Tuple[Optional[float], List[str]]:
        total = 0.0
        missing = []

        for c in self.components:
            tw = c.total_weight_g
            if tw is None:
                missing.append(f"{c.name} {c.model} x{c.quantity}")
            else:
                total += tw

        if self.payload_mass_g is None:
            missing.append("mission payload")
        else:
            total += self.payload_mass_g

        if missing:
            return None, missing

        return total, missing

    def total_power_w(self) -> Tuple[Optional[float], List[str]]:
        total = 0.0
        missing = []

        for c in self.components:
            tp = c.total_power_w
            if tp is None:
                missing.append(f"{c.name} {c.model} x{c.quantity}")
            else:
                total += tp

        if missing:
            return None, missing

        return total, missing

    def warnings(self) -> List[str]:
        warns = []

        _, missing_mass = self.auw_g()
        if missing_mass:
            warns.append("AUW cannot be verified. Missing mass specs: " + ", ".join(missing_mass))

        _, missing_power = self.total_power_w()
        if missing_power:
            warns.append("Power cannot be fully verified. Missing power specs: " + ", ".join(missing_power))

        for c in self.components:
            if "FlySky" in c.name or "receiver" in c.name.lower():
                if c.normal_autonomous_control:
                    warns.append("FlySky receiver must not be used for normal autonomous control.")
                if not c.kill_switch_only:
                    warns.append("FlySky receiver should be modeled as emergency/termination interface only.")

        return warns

    def text_report(self) -> str:
        lines = []
        lines.append("HARDWARE CONFIGURATION")
        lines.append("=" * 80)

        for c in self.components:
            w = "UNKNOWN" if c.weight_g is None else f"{c.weight_g:.2f} g"
            p = "UNKNOWN" if c.power_w is None else f"{c.power_w:.2f} W"
            lines.append(f"{c.name} | {c.model} | qty={c.quantity}")
            lines.append(f"  weight: {w} | power: {p}")
            lines.append(f"  interface: {c.interface}")
            lines.append(f"  role: {c.role}")
            if c.kill_switch_only:
                lines.append("  control: emergency/termination only")
            lines.append("")

        auw, missing = self.auw_g()
        if auw is None:
            lines.append("ESTIMATED AUW: UNKNOWN")
            lines.append("MISSING MASS SPECS:")
            for m in missing:
                lines.append(f"  - {m}")
        else:
            lines.append(f"ESTIMATED AUW: {auw:.1f} g")
            lines.append("AUW LIMIT: 750 g ±10 g")
            if auw <= 760.0:
                lines.append("AUW CHECK: PASS")
            else:
                lines.append("AUW CHECK: FAIL")

        warns = self.warnings()
        if warns:
            lines.append("")
            lines.append("WARNINGS:")
            for w in warns:
                lines.append(f"  ! {w}")

        return "\n".join(lines)