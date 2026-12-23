"""What the harness knows about each model: a file in ``models/`` for every one.

A file says how the model's makers sample it, how hard it may think in the suites, which tokens never belong into an
answer, which recipes are judged, and which suites and comparisons apply. ``SHAPE`` is the whole format; a file with a
name missing, or one too many, is refused, so that a typing error cannot pass for a setting.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as kit  # noqa: E402

FOLDER = Path(__file__).resolve().parent / "models"
SUITES = ("tools", "json", "quote", "gsm8k")
COMPARISONS = ("k", "streams", "cache", "constraint")
DRY = "mock"
"""The architecture that the mock server says it has."""

SHAPE = {
    "title": str, "arch": str, "served_as": [str],
    "recipes": {"stock": {str: str}, "reference_only": {str: str}},
    "sampling": {str: (int, float)},
    "reasoning": {"efforts": [str], "default": str, "suites": str, "reply_fields": [str]},
    "end_tokens": {str: int}, "markers": [str], "context": int,
    "suites": {str: int}, "comparisons": {str: (bool, str)},
    "notes": [str], "sources": {str: str},
}


@dataclass(frozen=True)
class Settings:
    name: str
    """The file's, without its ending."""
    title: str
    arch: str
    """What a sparkplug server calls the architecture on ``/v1/models``."""
    served_as: list[str]
    """How the names begin under which other servers know the model."""
    recipes: dict[str, dict[str, str]]
    sampling: dict[str, float]
    reasoning: dict
    end_tokens: dict[str, int]
    markers: list[str]
    """Control tokens as text. An answer that has one in it leaked it."""
    context: int
    suites: dict[str, int]
    """The suites that apply, and ``max_tokens`` for an answer of each."""
    comparisons: dict[str, bool | str]
    """True, or why the comparison does not apply."""
    notes: list[str]
    sources: dict[str, str]

    def not_judged(self, recipe: str | None) -> str | None:
        """Why a recipe is not one that is judged; ``None`` if it is, or if the server does not name it. The judged ones
        are under ``recipes.stock``. The key keeps its name for the files there are, though some of these recipes are
        quantized: NemoChonk's is sparkplug's own quantization, and nobody should call that stock."""
        if recipe is None or recipe in self.recipes["stock"]:
            return None
        return self.recipes["reference_only"].get(recipe) or f"models/{self.name}.json does not list it"


def fits(value, shape) -> bool:
    """Whether a value has the shape of one in ``SHAPE``."""
    if isinstance(shape, dict):
        if not isinstance(value, dict):
            return False
        if str in shape:
            return all(fits(inner, shape[str]) for inner in value.values())
        return value.keys() == shape.keys() and all(fits(value[name], inner) for name, inner in shape.items())
    if isinstance(shape, list):
        return isinstance(value, list) and all(fits(inner, shape[0]) for inner in value)
    if isinstance(value, bool):
        return shape == (bool, str)
    return isinstance(value, shape)


def problems(found) -> list[str]:
    """What is wrong with the content of a settings file."""
    if not isinstance(found, dict):
        return ["it is not a JSON object"]
    out = [f"`{name}` is missing" for name in SHAPE if name not in found]
    out += [f"`{name}` is not a setting" for name in found if name not in SHAPE]
    known = [name for name in SHAPE if name in found]
    out += [f"`{name}` does not have the right form" for name in known if not fits(found[name], SHAPE[name])]
    if out:
        return out
    reasoning = found["reasoning"]
    for which in ("default", "suites"):
        if reasoning[which] not in reasoning["efforts"]:
            out.append(f"`reasoning.{which}` is not one of the efforts")
    if lost := [token for token in found["end_tokens"] if token not in found["markers"]]:
        out.append(f"the end tokens {', '.join(lost)} are not among the markers")
    if unknown := found["suites"].keys() - set(SUITES):
        out.append(f"there is no suite {', '.join(sorted(unknown))}")
    if found["comparisons"].keys() != set(COMPARISONS):
        out.append(f"`comparisons` has to name {', '.join(COMPARISONS)}")
    if False in found["comparisons"].values():
        out.append("a comparison that does not apply needs its reason, not false")
    if both := found["recipes"]["stock"].keys() & found["recipes"]["reference_only"].keys():
        out.append(f"{', '.join(sorted(both))} cannot be judged and for reference only")
    # An empty marker is in every answer, and an empty name is how every model's begins.
    reasons = [why for why in found["comparisons"].values() if isinstance(why, str)]
    texts = {"title": [found["title"]], "served_as": found["served_as"], "markers": found["markers"]}
    out += [f"`{name}` has an empty text" for name, given in {**texts, "comparisons": reasons}.items()
            if not all(text.strip() for text in given)]
    tokens = {"context": found["context"], **{f"suites.{name}": most for name, most in found["suites"].items()}}
    out += [f"`{name}` is {count}, and no number of tokens" for name, count in tokens.items() if count < 1]
    out += [f"`sampling.{name}` is not a finite number" for name, value in found["sampling"].items()
            if not abs(value) < math.inf]
    return out


def load(path: Path) -> Settings:
    try:
        found = kit.read_json(path.read_text(encoding="utf-8"), object_pairs_hook=kit.unique)
    except OSError as e:
        raise kit.UsageError(f"{path}: {e.strerror}") from e
    except ValueError as e:
        raise kit.UsageError(f"{path}: {e}") from e
    if wrong := problems(found):
        raise kit.UsageError(f"{path}: {'; '.join(wrong)}")
    return Settings(path.stem, **found)


def every() -> list[Settings]:
    return [load(path) for path in sorted(FOLDER.glob("*.json"))]


def named(name: str) -> Settings:
    """The settings with a name, or in a file."""
    if name.endswith(".json"):
        return load(Path(name))
    known = {settings.name: settings for settings in every()}
    if name not in known:
        raise kit.UsageError(f"--profile {name}: there is {', '.join(known)}, or the path of a .json file")
    return known[name]


def of(target: kit.Target) -> Settings:
    """The settings of the model that a server serves: by its architecture if the server says it, else by its name."""
    arch, model = target.x_sparkplug.get("arch"), target.model.rpartition("/")[2].lower()
    for settings in every():
        if settings.arch == arch or (arch is None and model.startswith(tuple(settings.served_as))):
            return settings
    if arch == DRY:
        return named("nemochonk-nano")
    raise kit.UsageError(f"no settings are known for {arch or target.model}: name some with --profile")
