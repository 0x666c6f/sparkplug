"""Questions whose answers code can check: tool calls, JSON to a schema, and quotes from a long document.

A suite makes its items from a seed, and an item depends on nothing but the seed and the items before it. So a short
run asks the first questions of a long one, and two runs with one seed ask the same ones, on any Python. No question
is asked twice: the second time it would count as evidence that it is not.

``judge`` says whether a reply is right. It compares values and never asks another model: a number is equal by
its size, a text to the letter, and an answer that is nearly right is wrong. Every question names all that its
answer needs, so that there is one right answer.

    python3 suites.py tools --items 4        # print some questions and their answers
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import random
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as kit  # noqa: E402

SEED = 1
ITEMS = 240
"""How many a suite asks by default. A multiple of what every suite takes turns over."""
DOCUMENT_TOKENS = 5000
"""About how long a document is. More than 4,096, where sparkplug keeps a state that the next question on the same
document can start from."""


# --- Chance -------------------------------------------------------------------------------------


class Dice:
    """Choices that depend on a name alone. ``random()`` is what Python promises to keep the same for a seed; the
    module's other methods may change, so none is used."""

    def __init__(self, *name):
        self._random = random.Random("/".join(map(str, name))).random

    def below(self, count: int) -> int:
        return int(self._random() * count)

    def between(self, low: int, high: int) -> int:
        """A whole number from ``low`` to ``high``, both included."""
        return low + self.below(high - low + 1)

    def pick(self, options: Sequence):
        return options[self.below(len(options))]

    def some(self, options: Iterable, count: int) -> list:
        """``count`` different options in any order."""
        rest = list(options)
        return [rest.pop(self.below(len(rest))) for _ in range(count)]

    def chance(self, percent: int) -> bool:
        return self.below(100) < percent


# --- Items and verdicts -------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    """Right if there is no ``reason``. A reason is one of a few names, to count by; the detail is for people."""

    reason: str | None = None
    detail: str | None = None

    @property
    def right(self) -> bool:
        return self.reason is None


RIGHT = Verdict()


@dataclass(frozen=True)
class Item:
    """A question, and what its answer has to be."""

    id: str
    suite: str
    kind: str
    messages: list[dict]
    expected: object
    tools: list[dict] = field(default_factory=list)
    """The declared functions, each with its name, description and parameters."""
    schema: dict | None = None
    """What a JSON answer has to conform to."""
    document: str = ""

    def fields(self, constrained: bool = False) -> dict:
        """What a chat request asks with. ``constrained`` has the server hold the reply to the schema or the tools."""
        out: dict = {"messages": self.messages}
        if self.tools:
            strict = {"strict": True} if constrained else {}
            out["tools"] = [{"type": "function", "function": {**tool, **strict}} for tool in self.tools]
        if self.schema and constrained:
            form = {"name": self.kind, "strict": True, "schema": self.schema}
            out["response_format"] = {"type": "json_schema", "json_schema": form}
        return out

    @functools.cached_property
    def digest(self) -> str:
        """Tells this question from any other that may have the same id in another run."""
        whole = [self.messages, self.tools, self.schema, self.expected]
        return hashlib.sha256(json.dumps(whole, ensure_ascii=False).encode()).hexdigest()[:12]

    def check(self, message: dict) -> Verdict:
        return CHECKS[self.suite](self, message)

    def solution(self) -> dict:
        """A right answer, as the message of a chat completion."""
        if self.suite == "tools":
            calls = [{"name": one["name"], "arguments": json.dumps(one["arguments"], ensure_ascii=False)}
                     for one in self.expected]
            return {"content": None if calls else "None of the functions does that.", "calls": calls}
        if self.suite == "json":
            return {"content": json.dumps(self.expected, ensure_ascii=False), "calls": []}
        return {"content": f"QUOTE: {self.expected['quote']}\nANSWER: {self.expected['answers'][0]}", "calls": []}


def judge(
    item: Item, message: dict, finish_reason: str | None = None, markers: Iterable[str] = (),
    tokens: int | None = None, max_tokens: int | None = None,
) -> Verdict:
    """Whether a reply is right. ``markers`` are the model's control tokens, which never belong into an answer. A reply
    that was cut off is not right, whatever it has so far: what is missing could have made it wrong."""
    content = message.get("content") or ""
    if leaked := next((marker for marker in markers if marker in content), None):
        return Verdict("control token", f"the answer has {leaked} in it")
    verdict = item.check(message)
    if cut := kit.cut_off(finish_reason, tokens, max_tokens):
        return Verdict("cut off", f"{cut}; {verdict.detail or 'what there is of it would be right'}")
    return verdict


# --- Values -------------------------------------------------------------------------------------

ANY_ORDER = frozenset("attendees days services items skills regions colours genres".split())
"""Lists whose order the question leaves open. Every other list has to be in order."""


def plain(value, name: str = ""):
    """A form that equal values share. A null is the same as nothing, 5.0 is 5, and true is not 1."""
    if isinstance(value, dict):
        return {key: plain(inner, key) for key, inner in value.items() if inner is not None}
    if isinstance(value, list):
        items = [plain(inner) for inner in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True)) if name in ANY_ORDER else items
    if isinstance(value, bool):
        return ["flag", value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value.strip() if isinstance(value, str) else value


def difference(expected, given, name: str = "", path: str = "") -> str | None:
    """Where a value first differs from the expected one, in words; ``None`` if it does not."""
    if plain(expected, name) == plain(given, name):
        return None
    if isinstance(expected, dict) and isinstance(given, dict):
        for key in [*expected, *(key for key in given if key not in expected)]:
            if found := difference(expected.get(key), given.get(key), key, f"{path}.{key}" if path else key):
                return found
    if isinstance(expected, list) and isinstance(given, list) and len(expected) == len(given) and name not in ANY_ORDER:
        for index, pair in enumerate(zip(expected, given)):
            if found := difference(*pair, path=f"{path}[{index}]"):
                return found
    return f"{path or 'the value'} is {show(given)}, not {show(expected)}"


def show(value) -> str:
    return kit.shorten(json.dumps(value, ensure_ascii=False), 80)


def read_json(text: str):
    """Reads JSON as strictly as the standard has it: no NaN, and no name twice in one object."""
    return kit.read_json(text, object_pairs_hook=kit.unique)


# --- Schemas ------------------------------------------------------------------------------------

TYPES = {
    "object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
    "integer": (int, float), "number": (int, float),
}
KEYWORDS = frozenset("type description enum properties required additionalProperties items".split())
"""All that the suites' schemas may say. Both OpenAI's strict mode and sparkplug's constraints take every one of these,
and ``violations`` checks each, so a schema can promise nothing that nobody looks at."""


def is_a(value, kind: str) -> bool:
    if isinstance(value, bool):
        return kind == "boolean"
    if kind == "integer" and isinstance(value, float):
        return value.is_integer()
    return isinstance(value, TYPES[kind])


def violations(value, schema: dict, path: str = "") -> list[str]:
    """Where a value breaks a schema."""
    if unknown := schema.keys() - KEYWORDS:
        raise ValueError(f"a schema uses {', '.join(sorted(unknown))}, which nothing here checks")
    where = path or "the value"
    kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    if not any(is_a(value, kind) for kind in kinds):
        return [f"{where} is {show(value)}, not {' or '.join(kinds)}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{where} is {show(value)}, not one of {show(schema['enum'])}"]
    out = []
    if isinstance(value, dict):
        known = schema["properties"]
        out += (f"{where} has no `{name}`" for name in schema["required"] if name not in value)
        out += (f"{where} has `{name}`, which the schema does not know" for name in value if name not in known)
        for name in (name for name in known if name in value):
            out += violations(value[name], known[name], f"{path}.{name}" if path else name)
    if isinstance(value, list):
        for index, inner in enumerate(value):
            out += violations(inner, schema["items"], f"{path}[{index}]")
    return out


def record(**members: dict) -> dict:
    """An object with exactly these members. What may be missing is null instead, as OpenAI's strict mode wants it."""
    return {"type": "object", "properties": members, "required": [*members], "additionalProperties": False}


def text(about: str) -> dict:
    return {"type": "string", "description": about}


def whole(about: str) -> dict:
    return {"type": "integer", "description": about}


def number(about: str) -> dict:
    return {"type": "number", "description": about}


def flag(about: str) -> dict:
    return {"type": "boolean", "description": about}


def one_of(values: Iterable[str], about: str) -> dict:
    return {"type": "string", "enum": [*values], "description": about}


def listed(items: dict, about: str) -> dict:
    return {"type": "array", "items": items, "description": about}


def maybe(schema: dict) -> dict:
    """The same or null."""
    out = {**schema, "type": [schema["type"], "null"]}
    if "enum" in schema:
        out["enum"] = [*schema["enum"], None]
    return out


DATE = "YYYY-MM-DD"
TIME = "24-hour time, HH:MM"


# --- Words --------------------------------------------------------------------------------------

FIRST_NAMES = """Ada Amir Bela Carla Dario Edda Emil Farah Goran Hana Ines Jonas Kaito Lena Luca Mara Milan Nadia Noor
    Omar Petra Quentin Rosa Samir Selma Tariq Uma Vera Wanda Yusuf Zoe""".split()
LAST_NAMES = """Albers Bakker Castel Dahl Eriksen Farkas Gruber Haddad Ivanov Jansen Keller Lindqvist Moreau Novak
    Okafor Pereira Quist Rossi Sato Tamm Ueda Varga Weiss Yilmaz Zander""".split()
COMPANIES = """Halden Optics|Marlow Textiles|Quarto Press|Nordlys Foods|Tessera Labs|Bracken Timber|Ostrava Glass|
    Pellworm Marine|Sorrel Dairy|Vantor Tools|Kestner Bikes|Lumen Audio""".replace("\n    ", "").split("|")
CITIES = "Ghent Turin Aarhus Porto Graz Leeds Tartu Malmö Nantes Rotterdam Bergen Zürich Lyon Kraków Girona".split()
STREETS = "Harbour Street|Mill Lane|Station Road|Chapel Row|Linden Avenue|Quay Street|Orchard Way|Tower Hill".split("|")
MONTHS = """January February March April May June July August September October November December""".split()
DAYS = {"mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday", "fri": "Friday", "sat": "Saturday",
        "sun": "Sunday"}
CURRENCIES = {"EUR": "euros", "USD": "US dollars", "CHF": "Swiss francs", "GBP": "British pounds"}
SERVICES = "billing-api checkout-web search-indexer mail-relay image-resizer auth-gateway report-builder".split()
LONGER = {90: "an hour and a half", 120: "two hours", 180: "three hours"}


def person(dice: Dice) -> str:
    return f"{dice.pick(FIRST_NAMES)} {dice.pick(LAST_NAMES)}"


def email(dice: Dice) -> str:
    return f"{dice.pick(FIRST_NAMES)}.{dice.pick(LAST_NAMES)}@example.com".lower()


def digits(dice: Dice, count: int) -> str:
    return "".join(str(dice.below(10)) for _ in range(count))


def code(dice: Dice, prefix: str, count: int = 4) -> str:
    return f"{prefix}{dice.between(1, 9)}{digits(dice, count - 1)}"


def day(dice: Dice, year: int = 2027) -> tuple[str, str]:
    """A date in words and in ISO form."""
    month, date = dice.between(1, 12), dice.between(1, 28)
    name = MONTHS[month - 1]
    spoken = dice.pick((f"{date} {name} {year}", f"{name} {date}, {year}"))
    return spoken, f"{year}-{month:02}-{date:02}"


def clock(dice: Dice) -> tuple[str, str]:
    """A time as people say it and as HH:MM."""
    hour, minute = dice.between(6, 21), dice.below(12) * 5
    exact = f"{hour:02}:{minute:02}"
    halves = f"{(hour - 1) % 12 + 1}:{minute:02} {'am' if hour < 12 else 'pm'}"
    return dice.pick((exact, halves)), exact


def span(minutes: int) -> str:
    return LONGER.get(minutes) or f"{minutes} minutes"


def cents(dice: Dice, low: int, high: int) -> tuple[str, float]:
    """An amount of money as it is written, and as a number."""
    amount = dice.between(low * 100, high * 100)
    return f"{amount / 100:,.2f}", amount / 100


def join(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def quoted(words: Iterable[str]) -> list[str]:
    return [f'"{word}"' for word in words]


# --- Tool calls: the functions ------------------------------------------------------------------


@dataclass(frozen=True)
class Function:
    """A function a model may call, and a way to ask for it: ``ask`` returns a request and the arguments it means."""

    name: str
    about: str
    parameters: dict
    ask: Callable[[Dice], tuple[str, dict]]
    hard: bool = False
    """Its arguments are nested, listed, or have to be worked out."""

    def declare(self) -> dict:
        return {"name": self.name, "description": self.about, "parameters": self.parameters}


BOXES: dict[str, dict[str, Function]] = {}
"""The functions of each toolbox. No function of one does what a function of another is for."""


def function(box: str, about: str, hard: bool = False, **parameters: dict):
    """Puts a function into a toolbox. The decorated one makes the requests for it."""

    def wrap(ask):
        BOXES.setdefault(box, {})[ask.__name__] = Function(ask.__name__, about, record(**parameters), ask, hard)
        return ask

    return wrap


ROOMS = {"kitchen": "kitchen", "living_room": "living room", "bedroom": "bedroom", "office": "office", "hall": "hall",
         "garage": "garage"}
APPLIANCES = {"dishwasher": "dishwasher", "washing_machine": "washing machine", "dryer": "dryer"}


@function("home", "Sets the temperature of a room.", room=one_of(ROOMS, "the room"), celsius=number("degrees Celsius"),
          until=maybe(text(f"{TIME}; null to keep it")))
def set_thermostat(dice):
    room, celsius = dice.pick([*ROOMS]), dice.between(32, 48) / 2
    spoken, until = clock(dice) if dice.chance(50) else ("", None)
    end = f" until {spoken}" if spoken else ""
    ask = dice.pick(("Set the {} to {} degrees{}.", "Heat the {} to {} °C{}."))
    return ask.format(ROOMS[room], f"{celsius:g}", end), {"room": room, "celsius": celsius, "until": until}


@function("home", "Switches the light of a room.", room=one_of(ROOMS, "the room"), on=flag("true for on"),
          brightness_percent=maybe(whole("1 to 100; null if the request does not say")),
          delay_minutes=whole("how many minutes from now; 0 if the request does not say"))
def switch_light(dice):
    room, on = dice.pick([*ROOMS]), dice.chance(60)
    percent = dice.between(2, 19) * 5 if on and dice.chance(60) else None
    delay = dice.pick((0, dice.between(2, 59)))
    at = f" at {percent} % brightness" if percent else ""
    after = f" in {delay} minutes" if delay else ""
    ask = f"Turn {'on' if on else 'off'} the light in the {ROOMS[room]}{at}{after}."
    return ask, {"room": room, "on": on, "brightness_percent": percent, "delay_minutes": delay}


@function("home", "Starts a household appliance.", appliance=one_of(APPLIANCES, "the appliance"),
          delay_minutes=whole("how many minutes from now; 0 if the request does not say"))
def start_appliance(dice):
    name = dice.pick([*APPLIANCES])
    delay = dice.pick((0, dice.between(5, 85), dice.between(5, 85), *LONGER))
    after = f" in {span(delay)}" if delay else ""
    return f"Start the {APPLIANCES[name]}{after}.", {"appliance": name, "delay_minutes": delay}


@function("home", "Sets a repeating alarm.", hard=True, time=text(TIME), days=listed(one_of(DAYS, "a day"), "the days"),
          label=maybe(text("the alarm's name, if the request gives one")))
def set_alarm(dice):
    spoken, time = clock(dice)
    chosen = dice.some(DAYS, dice.between(2, 4))
    days = [name for name in DAYS if name in chosen]
    label = dice.pick(("Early shift", "Swim training", "Water the plants", "Call the clinic", "Feed the cat", None))
    named = f' called "{label}"' if label else ""
    ask = f"Set an alarm{named} for {spoken} on {join([DAYS[name] for name in days])}."
    return ask, {"time": time, "days": days, "label": label}


@function("shop", "Looks up an order.", order_id=text("the order's number"))
def get_order(dice):
    order = code(dice, "", 5)
    return dice.pick(("What is the state of order {}?", "Look up order {}.")).format(order), {"order_id": order}


@function("shop", "Pays money back to the customer.", order_id=text("the order's number"),
          amount=number("in euros"), reason=one_of(("damaged", "late", "wrong_item"), "why"))
def refund_order(dice):
    order, (spoken, amount) = code(dice, "", 5), cents(dice, 5, 400)
    reason, why = dice.pick((
        ("damaged", "it arrived damaged"), ("late", "it came too late"), ("wrong_item", "we sent the wrong item"),
    ))
    ask = f"Refund {spoken} euros on order {order}, because {why}."
    return ask, {"order_id": order, "amount": amount, "reason": reason}


@function("shop", "Applies a voucher to an order.", order_id=text("the order's number"), voucher=text("its code"))
def apply_voucher(dice):
    order, voucher = code(dice, "", 5), code(dice, dice.pick(("SPRING-", "WELCOME-", "VIP-", "THANKS-")), 3)
    return f"Use the voucher {voucher} on order {order}.", {"order_id": order, "voucher": voucher}


@function("shop", "Changes where an order is delivered.", hard=True, order_id=text("the order's number"),
          address=record(street=text("street and house number"), postcode=text("the postcode"), city=text("the city")))
def change_address(dice):
    order, street = code(dice, "", 5), f"{dice.between(2, 98)} {dice.pick(STREETS)}"
    postcode, city = digits(dice, 5), dice.pick(CITIES)
    ask = f"Order {order} has to go to {street}, {postcode} {city}, instead."
    return ask, {"order_id": order, "address": {"street": street, "postcode": postcode, "city": city}}


@function("shop", "Opens a return.", hard=True, order_id=text("the order's number"),
          items=listed(record(sku=text("the article's number"), quantity=whole("how many")), "what comes back"),
          pickup_date=maybe(text(f"{DATE}; null if no pickup is asked for")))
def create_return(dice):
    order = code(dice, "", 5)
    lines = [{"sku": code(dice, "SKU-"), "quantity": dice.between(1, 6)} for _ in range(dice.between(1, 3))]
    spoken, date = day(dice) if dice.chance(50) else ("", None)
    said = join([f"{line['quantity']} of {line['sku']}" for line in lines])
    pickup = f" Have it picked up on {spoken}." if spoken else ""
    return f"Open a return for order {order}: {said}.{pickup}", {"order_id": order, "items": lines, "pickup_date": date}


@function("office", "Cancels an event in the calendar.", event_id=text("the event's id"),
          notify_attendees=flag("whether the attendees get a message"))
def cancel_event(dice):
    event, notify = code(dice, "ev-", 5), dice.chance(50)
    ask = f"Cancel event {event} and {'tell the attendees' if notify else 'do not notify anybody'}."
    return ask, {"event_id": event, "notify_attendees": notify}


@function("office", "Adds a task to the list.", title=text("as the request words it"), due=maybe(text(DATE)),
          priority=one_of(("low", "normal", "high"), "normal if the request does not say"))
def add_task(dice):
    title = dice.pick(("Renew the lease", "Order new badges", "Review the budget", "Book the training room",
                       "Update the floor plan", "Archive the old contracts"))
    spoken, due = day(dice) if dice.chance(60) else ("", None)
    priority = dice.pick(("low", "normal", "high"))
    by = f", due on {spoken}" if spoken else ""
    said = "" if priority == "normal" else f", with {priority} priority"
    return f'Add the task "{title}"{by}{said}.', {"title": title, "due": due, "priority": priority}


@function("office", "Shares a file with somebody.", path=text("the file's path"), email=text("who gets access"),
          can_edit=flag("false for reading only"))
def share_file(dice):
    path = f"{dice.pick(('reports', 'contracts', 'plans'))}/{code(dice, 'draft-')}.{dice.pick(('docx', 'xlsx', 'pdf'))}"
    who, edit = email(dice), dice.chance(50)
    ask = f"Share {path} with {who}, {'who may edit it' if edit else 'for reading only'}."
    return ask, {"path": path, "email": who, "can_edit": edit}


@function("office", "Puts an event into the calendar.", hard=True, title=text("as the request words it"),
          date=text(DATE), start=text(TIME), duration_minutes=whole("how long it takes"),
          attendees=listed(text("an e-mail address"), "who is invited"), online=flag("false if people meet in person"))
def create_event(dice):
    title = dice.pick(("Budget review", "Design workshop", "Supplier call", "Hiring round", "Release planning"))
    (on, date), (at, start) = day(dice), clock(dice)
    minutes, online = dice.pick((20, 25, 40, 45, 50, *LONGER)), dice.chance(50)
    guests = sorted({email(dice) for _ in range(dice.between(1, 3))})
    ask = (f'Put "{title}" into the calendar on {on} at {at}, for {span(minutes)}, with {join(guests)}. '
           f"We meet {'online' if online else 'in person'}.")
    return ask, {"title": title, "date": date, "start": start, "duration_minutes": minutes, "attendees": guests,
                 "online": online}


@function("fleet", "Says where a parcel is.", parcel_id=text("the parcel's id"))
def track_parcel(dice):
    parcel = code(dice, "PX-", 6)
    return dice.pick(("Where is parcel {} now?", "Track parcel {}.")).format(parcel), {"parcel_id": parcel}


@function("fleet", "Sets when an article is ordered again.", sku=text("the article's number"),
          warehouse=text("the city it is in"), quantity=whole("the reorder level"))
def set_reorder_level(dice):
    sku, city, quantity = code(dice, "SKU-"), dice.pick(CITIES), dice.between(2, 60) * 5
    ask = f"Set the reorder level of {sku} in the {city} warehouse to {quantity}."
    return ask, {"sku": sku, "warehouse": city, "quantity": quantity}


@function("fleet", "Plans a driver's route.", hard=True, origin=text("where it starts"),
          destination=text("where it ends"), stops=listed(text("a city"), "in the order they are driven to"),
          avoid_tolls=flag("whether to keep off toll roads"))
def plan_route(dice):
    origin, destination, *stops = dice.some(CITIES, dice.between(3, 5))
    tolls = dice.chance(50)
    ask = (f"Plan a route from {origin} to {destination} by way of {', then '.join(stops)}. "
           f"{'Avoid toll roads.' if tolls else 'Toll roads are fine.'}")
    return ask, {"origin": origin, "destination": destination, "stops": stops, "avoid_tolls": tolls}


@function("fleet", "Books a truck that fetches parcels.", hard=True, depot=text("the depot's city"), date=text(DATE),
          parcels=whole("how many"), contact=record(name=text("full name"), phone=text("as the request writes it")))
def book_pickup(dice):
    city, (on, date), parcels, name = dice.pick(CITIES), day(dice), dice.between(2, 90), person(dice)
    phone = f"+{dice.between(31, 49)} {dice.between(10, 99)} 555 {digits(dice, 4)}"
    ask = f"Book a pickup of {parcels} parcels at the {city} depot on {on}. Ask for {name}, phone {phone}."
    return ask, {"depot": city, "date": date, "parcels": parcels, "contact": {"name": name, "phone": phone}}


ENVIRONMENT = one_of(("staging", "production"), "where it runs")


@function("cloud", "Restarts a service.", service=text("its name"), environment=ENVIRONMENT,
          drain_seconds=maybe(whole("how long open requests may take to finish; null if the request does not say")))
def restart_service(dice):
    service, where = dice.pick(SERVICES), dice.pick(("staging", "production"))
    drain = dice.between(5, 90) if dice.chance(70) else None
    ask = f"Restart {service} in {where}{f' and give open requests {drain} seconds to finish' if drain else ''}."
    return ask, {"service": service, "environment": where, "drain_seconds": drain}


@function("cloud", "Changes how many replicas of a service run.", service=text("its name"), environment=ENVIRONMENT,
          replicas=whole("how many run afterwards"))
def scale_service(dice):
    service, where = dice.pick(SERVICES), dice.pick(("staging", "production"))
    old, new = dice.some(range(2, 25), 2)
    ask = f"Scale {service} in {where} from {old} to {new} replicas."
    return ask, {"service": service, "environment": where, "replicas": new}


@function("cloud", "Replaces an access key.", key_id=text("the key's id"),
          grace_hours=whole("how long the old key keeps working; 0 ends it at once"))
def rotate_key(dice):
    key, hours = code(dice, "key-", 6), dice.pick((0, 2, 6, 12, 24, 48, 72))
    after = f"Let the old one work for {hours} more hours." if hours else "The old one must stop working at once."
    return f"Rotate {key}. {after}", {"key_id": key, "grace_hours": hours}


@function("cloud", "Searches a service's logs.", hard=True, service=text("its name"),
          level=one_of(("debug", "info", "warning", "error"), "the level"), since_minutes=whole("how far back"),
          contains=maybe(text("a text the lines must contain")))
def query_logs(dice):
    service, level = dice.pick(SERVICES), dice.pick(("debug", "info", "warning", "error"))
    minutes = dice.pick((5, 10, 15, 30, 45, *LONGER))
    word = dice.pick((None, "timeout", "connection reset", "retrying", "disk full"))
    matching = f' that contain "{word}"' if word else ""
    ask = f"Show the {level} lines{matching} in the logs of {service}, from the last {span(minutes)}."
    return ask, {"service": service, "level": level, "since_minutes": minutes, "contains": word}


@function("cloud", "Opens an incident.", hard=True, title=text("as the request words it"),
          severity=whole("1 is the worst, 4 the mildest"), services=listed(text("a name"), "the services it touches"))
def create_incident(dice):
    title = dice.pick(("Checkout is slow", "Mails arrive twice", "Login fails", "Search returns nothing"))
    severity, services = dice.between(1, 4), dice.some(SERVICES, dice.between(2, 3))
    ask = f'Open an incident called "{title}" with severity {severity}. It touches {join(services)}.'
    return ask, {"title": title, "severity": severity, "services": services}


MONEY = {
    "EUR": ("euro", "euros"), "USD": ("US dollar", "US dollars"), "CHF": ("Swiss franc", "Swiss francs"),
    "GBP": ("British pound", "British pounds"), "JPY": ("Japanese yen", "Japanese yen"),
    "NOK": ("Norwegian krone", "Norwegian kroner"), "PLN": ("Polish zloty", "Polish zlotys"),
}


@function("bank", "Gives an exchange rate.", base=text("ISO 4217 code of the money that is changed"),
          target=text("ISO 4217 code of the money that comes out"))
def get_exchange_rate(dice):
    base, target = dice.some(MONEY, 2)
    return f"What is one {MONEY[base][0]} worth in {MONEY[target][1]}?", {"base": base, "target": target}


@function("bank", "Blocks a card.", card_last_four=text("the last four digits"),
          reason=one_of(("lost", "stolen", "damaged"), "why"))
def block_card(dice):
    card, reason = digits(dice, 4), dice.pick(("lost", "stolen", "damaged"))
    return f"Block the card that ends in {card}. It was {reason}.", {"card_last_four": card, "reason": reason}


@function("bank", "Sets what a card may spend a day.", card_last_four=text("the last four digits"),
          daily_limit=whole("the new limit"), currency=one_of(CURRENCIES, "of the limit"))
def set_card_limit(dice):
    card, limit, currency = digits(dice, 4), dice.between(2, 80) * 50, dice.pick([*CURRENCIES])
    ask = f"Let the card that ends in {card} spend {limit:,} {CURRENCIES[currency]} a day at most."
    return ask, {"card_last_four": card, "daily_limit": limit, "currency": currency}


@function("bank", "Moves money between accounts.", hard=True, from_account=text("the account that pays"),
          to_account=text("the account that is paid"), amount=number("how much"),
          currency=one_of(CURRENCIES, "of the amount"), note=maybe(text("what the receiver reads")))
def transfer_money(dice):
    (spoken, amount), currency = cents(dice, 20, 9000), dice.pick([*CURRENCIES])
    payer, payee = code(dice, "AC-", 5), code(dice, "AC-", 5)
    note = dice.pick((None, "March rent", "Deposit", "Invoice 2214", "Thank you"))
    said = f', with the note "{note}"' if note else ""
    ask = f"Account {payee} gets {spoken} {CURRENCIES[currency]} from account {payer}{said}."
    return ask, {"from_account": payer, "to_account": payee, "amount": amount, "currency": currency, "note": note}


@function("bank", "Exports an account's statement.", hard=True, account=text("the account"), first_day=text(DATE),
          last_day=text(DATE), format=one_of(("pdf", "csv"), "the file's format"))
def export_statement(dice):
    account, kind = code(dice, "AC-", 5), dice.pick(("pdf", "csv"))
    (one, first), (other, last) = sorted((day(dice), day(dice)), key=lambda date: date[1])
    ask = f"I need the statement of account {account} from {one} up to and including {other}, as a {kind.upper()} file."
    return ask, {"account": account, "first_day": first, "last_day": last, "format": kind}


LOOKALIKES = {
    "home": {"add_task", "create_event"}, "shop": {"track_parcel", "book_pickup"}, "office": {"set_alarm"},
    "fleet": {"get_order", "create_return", "change_address"}, "cloud": set(), "bank": {"refund_order"},
}
"""Requests that somebody might try to answer with a function of the toolbox after all. They are not asked there."""


# --- Tool calls: the items ----------------------------------------------------------------------

TOOL_KINDS = ("single", "several", "arguments", "none")
TOOL_RULES = (
    "You can call the functions you are given. Make every call the request needs, all of them in one reply. Take the "
    "arguments from the request. For one that it does not mention, give what its description says, or else null. If "
    "none of the functions does what is asked, call none and answer in a sentence."
)
PHRASES = ("good morning", "thank you", "see you soon", "where is the station")
LANGUAGES = ("Spanish", "Italian", "Polish", "Finnish", "Portuguese")
COUNTRIES = """Norway Peru Kenya Vietnam Uruguay Latvia Morocco Nepal Ghana Chile Bulgaria Jordan Fiji Cuba Laos
    Iceland""".split()


def small_talk(dice: Dice) -> str:
    """A question that needs no function."""
    return dice.pick((
        lambda: f"How many minutes are there in {dice.between(3, 90)} hours?",
        lambda: f"Is {dice.between(20, 400)} a prime number?",
        lambda: f'How do you say "{dice.pick(PHRASES)}" in {dice.pick(LANGUAGES)}?',
        lambda: f"What is the capital of {dice.pick(COUNTRIES)}?",
        lambda: f"Round {dice.between(1000, 9999) / 1000} to one decimal place.",
    ))()


def requests_for(dice: Dice, functions: Sequence[Function]) -> tuple[str, list[dict]]:
    """One request for each function in one message, and the calls they mean."""
    asked = [(one.name, *one.ask(dice)) for one in functions]
    return " ".join(ask for _, ask, _ in asked), [{"name": name, "arguments": given} for name, _, given in asked]


def tool_item(seed: int, index: int, turn: int) -> Item:
    dice = Dice(seed, "tools", index, turn)
    kind = TOOL_KINDS[index % 4]
    # The box changes every four items, so that neighbours do not all share one beginning.
    box = [*BOXES][index // 4 % len(BOXES)]
    functions = [*BOXES[box].values()]
    easy, hard = ([one for one in functions if one.hard is hardness] for hardness in (False, True))
    calls: list[dict] = []
    if kind == "single":
        ask, calls = requests_for(dice, [dice.pick(easy)])
    elif kind == "arguments":
        ask, calls = requests_for(dice, [dice.pick(hard)])
    elif kind == "several" and dice.chance(65):
        ask, calls = requests_for(dice, dice.some(functions, dice.between(2, 3)))
    elif kind == "several":
        twice = [dice.pick(easy)] * 2
        # The same function for two different things: the first argument names the thing.
        while not calls or len({show(next(iter(call["arguments"].values()))) for call in calls}) < 2:
            ask, calls = requests_for(dice, twice)
    elif dice.chance(35):
        ask = small_talk(dice)
    else:
        elsewhere = [one for name, others in BOXES.items() if name != box for one in others.values()]
        ask, _ = dice.pick([one for one in elsewhere if one.name not in LOOKALIKES[box]]).ask(dice)
    messages = [{"role": "system", "content": TOOL_RULES}, {"role": "user", "content": ask}]
    return Item(f"tools-{index:03}", "tools", kind, messages, calls, tools=[one.declare() for one in functions])


def read_calls(message: dict) -> list[dict] | Verdict:
    """The calls of a message with their arguments read, or what is wrong with them."""
    calls = []
    for call in message.get("tool_calls") or []:
        made = call.get("function") or {}
        try:
            arguments = read_json(made.get("arguments"))
        except (TypeError, ValueError) as e:
            return Verdict("arguments are not JSON", f"{made.get('name')}: {e}: {show(made.get('arguments'))}")
        if not isinstance(arguments, dict):
            return Verdict("arguments are not JSON", f"{made.get('name')}: {show(arguments)} is not an object")
        calls.append({"name": made.get("name"), "arguments": arguments})
    return calls


def check_calls(item: Item, message: dict) -> Verdict:
    """The right functions, each once and with the right arguments. Their order is free."""
    calls = read_calls(message)
    if isinstance(calls, Verdict):
        return calls
    names = join([str(call["name"]) for call in calls]) if calls else "nothing"
    if not item.expected:
        if calls:
            return Verdict("a call where none fits", f"called {names}")
        return RIGHT if (message.get("content") or "").strip() else Verdict("no answer", "neither a call nor a word")
    if not calls:
        return Verdict("no call", f"said {show(message.get('content') or '')}")
    wanted = [call["name"] for call in item.expected]
    if sorted(map(str, wanted)) != sorted(map(str, (call["name"] for call in calls))):
        if set(names_of(calls)) - set(wanted):
            return Verdict("wrong function", f"called {names}, not {join(wanted)}")
        reason = "a call is missing" if len(calls) < len(wanted) else "a call too many"
        return Verdict(reason, f"called {names}, not {join(wanted)}")
    parameters = {tool["name"]: tool["parameters"] for tool in item.tools}
    left = list(calls)
    for call in item.expected:
        candidates = [other for other in left if other["name"] == call["name"]]
        match = next((other for other in candidates if not wrong_arguments(call, other, parameters)), None)
        if match is None:
            return Verdict("wrong arguments", f"{call['name']}: {wrong_arguments(call, candidates[0], parameters)}")
        left.remove(match)
    return RIGHT


def names_of(calls: list[dict]) -> list[str]:
    return [call["name"] for call in calls]


def wrong_arguments(expected: dict, given: dict, parameters: dict[str, dict]) -> str | None:
    """What is wrong with a call's arguments. A nullable one may be left out instead of being null."""
    known = parameters[expected["name"]]
    filled = {**{name: None for name in known["required"] if name not in given["arguments"]}, **given["arguments"]}
    if found := difference(expected["arguments"], given["arguments"]):
        return found
    return next(iter(violations(filled, known)), None)


# --- JSON to a schema ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Record:
    """A kind of note: the schema of what it says, and a way to write one."""

    schema: dict
    write: Callable[[Dice], tuple[str, dict]]


RECORDS: dict[str, Record] = {}


def note(**members: dict):
    """Adds a kind of note. The decorated function writes one and returns it with the values it gives."""

    def wrap(write):
        RECORDS[write.__name__] = Record(record(**members), write)
        return write

    return wrap


MONEY_CODE = one_of(CURRENCIES, "the currency")


@note(invoice_number=text("the valid invoice's number"), customer=text("who pays"), issued_on=text(DATE),
      due_on=maybe(text(DATE)), currency=MONEY_CODE, paid=flag("whether the money has arrived"),
      lines=listed(record(article=text("as quoted"), quantity=whole("how many"), unit_price=number("the price of one")),
                   "in the order of the note"))
def invoice(dice):
    valid, cancelled = dice.some((code(dice, "INV-", 5), code(dice, "INV-", 5)), 2)
    customer, currency = dice.pick(COMPANIES), dice.pick([*CURRENCIES])
    (issued, issued_on), (due, due_on) = day(dice), day(dice, 2028) if dice.chance(60) else ("", None)
    articles = dice.some(("desk lamp", "cable reel", "monitor arm", "whiteboard", "label printer", "foot rest"),
                         dice.between(2, 3))
    lines, said, paid = [], [], dice.chance(50)
    for article in articles:
        spoken, price = cents(dice, 4, 300)
        lines.append({"article": article, "quantity": dice.between(1, 40), "unit_price": price})
        said.append(f'{lines[-1]["quantity"]} × "{article}" at {spoken} each')
    whole_note = (
        f"Invoice {valid} went out to {customer} on {issued}. It replaces {cancelled}, which had a wrong address and "
        f"was cancelled. All prices are in {CURRENCIES[currency]}: {'; '.join(said)}. "
        f"{f'Payment is due on {due}.' if due else 'No due date was agreed.'} "
        f"{'The money has arrived.' if paid else 'The customer has not paid yet.'}"
    )
    return whole_note, {"invoice_number": valid, "customer": customer, "issued_on": issued_on, "due_on": due_on,
                        "currency": currency, "paid": paid, "lines": lines}


@note(title=text("as quoted"), company=text("who hires"), city=text("where the office is"),
      salary=record(lowest=whole("a year"), highest=whole("a year"), currency=MONEY_CODE),
      remote=flag("whether the work can be done from home"), skills=listed(text("as quoted"), "what is required"),
      starts_on=maybe(text(DATE)))
def job(dice):
    title = dice.pick(("Data Engineer", "Account Manager", "Site Planner", "Lab Technician", "Payroll Clerk"))
    company, city, currency = dice.pick(COMPANIES), dice.pick(CITIES), dice.pick([*CURRENCIES])
    lowest = dice.between(35, 70) * 1000
    highest, before = lowest + dice.between(4, 20) * 1000, lowest - dice.between(2, 9) * 1000
    skills = dice.some(("SQL", "bookkeeping", "Python", "French", "first aid", "CAD", "public speaking"),
                       dice.between(2, 4))
    remote, (start, starts_on) = dice.chance(50), day(dice) if dice.chance(60) else ("", None)
    whole_note = (
        f'{company} has an opening in its {city} office: "{title}". The post pays between {lowest:,} and {highest:,} '
        f"{CURRENCIES[currency]} a year; last year it started at {before:,}. "
        f"{'The work can be done from home.' if remote else 'The work has to be done on site.'} "
        f"Applicants must bring {join(quoted(skills))}; a driving licence is welcome but not required. "
        f"{f'The post starts on {start}.' if start else 'The start is open.'}"
    )
    return whole_note, {
        "title": title, "company": company, "city": city, "remote": remote, "skills": skills, "starts_on": starts_on,
        "salary": {"lowest": lowest, "highest": highest, "currency": currency},
    }


REGIONS = ("eu-west", "eu-north", "us-east", "us-west", "ap-south")


@note(service=text("its name"), severity=one_of(("minor", "major", "critical"), "after the review"),
      started_at=text("YYYY-MM-DDTHH:MM"), duration_minutes=whole("how long it lasted"), cause=text("as quoted"),
      regions=listed(one_of(REGIONS, "a region"), "the regions that were hit"),
      customers=maybe(whole("how many noticed it")))
def outage(dice):
    service, (on, date), (at, time) = dice.pick(SERVICES), day(dice), clock(dice)
    first, final = dice.some(("minor", "major", "critical"), 2)
    minutes, cause = dice.between(6, 240), dice.pick(
        ("expired certificate", "full disk", "wrong DNS entry", "broken migration", "exhausted connection pool"))
    *hit, spared = dice.some(REGIONS, dice.between(2, 4))
    customers = dice.between(40, 9000) if dice.chance(60) else None
    whole_note = (
        f"On {on} at {at}, {service} stopped answering, and it took {minutes} minutes until it was back. The outage "
        f"was first rated {first}; the review changed that to {final}. It hit {join(hit)}, but not {spared}. "
        f'The cause was "{cause}". '
        f"{f'{customers:,} customers noticed it.' if customers else 'How many customers noticed it is not known.'}"
    )
    return whole_note, {
        "service": service, "severity": final, "started_at": f"{date}T{time}", "duration_minutes": minutes,
        "cause": cause, "regions": hit, "customers": customers,
    }


@note(name=text("as quoted"), weight_grams=whole("the weight"),
      size_mm=record(width=whole("in mm"), height=whole("in mm"), depth=whole("in mm")),
      colours=listed(text("as quoted"), "what it is sold in"), waterproof=flag("whether it keeps water out"),
      price=record(amount=number("the present price"), currency=MONEY_CODE), last_sold_on=maybe(text(DATE)))
def product(dice):
    name = f"{dice.pick(('Fjord', 'Tarn', 'Ridge', 'Delta', 'Mesa'))} {dice.between(10, 60)}"
    grams, (width, height, depth) = dice.between(300, 4000), (dice.between(80, 600) for _ in range(3))
    colours = dice.some(("slate", "moss", "sand", "rust", "navy", "chalk"), dice.between(2, 4))
    waterproof, currency = dice.chance(50), dice.pick([*CURRENCIES])
    amount = dice.between(3000, 40000)
    spoken, before = f"{amount / 100:,.2f}", f"{(amount + dice.between(5, 40) * 100) / 100:,.2f}"
    end, last_sold_on = day(dice) if dice.chance(50) else ("", None)
    whole_note = (
        f'The "{name}" weighs {grams:,} grams. It is {height} mm high, {width} mm wide and {depth} mm deep, and comes '
        f"in {join(quoted(colours))}. {'It is waterproof.' if waterproof else 'It is not waterproof.'} It used to cost "
        f"{before} {CURRENCIES[currency]} and now costs {spoken}. "
        f"{f'It will be sold for the last time on {end}.' if end else 'It stays in the range for now.'}"
    )
    return whole_note, {
        "name": name, "weight_grams": grams, "size_mm": {"width": width, "height": height, "depth": depth},
        "colours": colours, "waterproof": waterproof, "price": {"amount": amount / 100, "currency": currency},
        "last_sold_on": last_sold_on,
    }


AIRPORTS = {"OSL": "Oslo", "OPO": "Porto", "GVA": "Geneva", "TLL": "Tallinn", "EDI": "Edinburgh", "BLQ": "Bologna",
            "KRK": "Kraków", "SVQ": "Seville"}


@note(passenger=record(first_name=text("the first name"), last_name=text("the family name")),
      flight=text("the flight's number"), origin=one_of(AIRPORTS, "the airport it leaves"),
      destination=one_of(AIRPORTS, "the airport it lands at"), departs_at=text("YYYY-MM-DDTHH:MM"),
      seat=maybe(text("the seat that was given")), bags=whole("how many bags are checked in"),
      meal=one_of(("standard", "vegetarian", "vegan", "none"), "none if no meal is wanted"))
def booking(dice):
    first, last = dice.pick(FIRST_NAMES), dice.pick(LAST_NAMES)
    flight, (origin, destination) = code(dice, dice.pick(("NX", "QF", "ZR"))), dice.some(AIRPORTS, 2)
    (on, date), (at, time) = day(dice), clock(dice)
    wanted, given = (f"{row}{dice.pick('ABCDEF')}" for row in dice.some(range(2, 31), 2))
    seat, bags = given if dice.chance(60) else None, dice.below(4)
    meal, said = dice.pick((("standard", "the standard meal"), ("vegetarian", "a vegetarian meal"),
                            ("vegan", "a vegan meal"), ("none", "no meal")))
    luggage = ("No bag is", "One bag is", "Two bags are", "Three bags are")[bags]
    placed = f"was taken, so it became {seat}" if seat else "was taken, and no other seat has been given yet"
    whole_note = (
        f"Flight {flight} leaves {AIRPORTS[origin]} ({origin}) for {AIRPORTS[destination]} ({destination}) on {on} at "
        f"{at}. The passenger is {first} {last}. Seat {wanted} {placed}. {luggage} checked in. The passenger wants "
        f"{said}."
    )
    return whole_note, {
        "passenger": {"first_name": first, "last_name": last}, "flight": flight, "origin": origin,
        "destination": destination, "departs_at": f"{date}T{time}", "seat": seat, "bags": bags, "meal": meal,
    }


@note(sample_id=text("the sample's id"), taken_on=text(DATE), taken_by=text("full name"), ph=number("the pH"),
      temperature_celsius=number("may be below zero"),
      substances=listed(record(name=text("its name"), milligrams_per_litre=number("the second reading")),
                        "in the order of the note"),
      within_limits=flag("the laboratory's verdict"), repeat_on=maybe(text(DATE)))
def sample(dice):
    name, (on, taken_on), who = code(dice, "WS-", 5), day(dice), person(dice)
    ph, tenths = dice.between(55, 95) / 10, dice.between(-90, 250)
    degrees = f"{'minus ' if tenths < 0 else ''}{abs(tenths) / 10:g}"
    found, said = [], []
    for substance in dice.some(("nitrate", "chloride", "sulfate", "iron", "fluoride"), dice.between(2, 3)):
        first, second = (reading / 100 for reading in dice.some(range(5, 4000), 2))
        found.append({"name": substance, "milligrams_per_litre": second})
        said.append(f"{substance} at first {first:g} and then {second:g}")
    fine, (again, repeat_on) = dice.chance(50), day(dice, 2028) if dice.chance(50) else ("", None)
    whole_note = (
        f"{who} took water sample {name} on {on}. The water had {degrees} degrees Celsius and a pH of {ph:g}. Each "
        f"substance was read twice, in milligrams per litre: {'; '.join(said)}. The second reading counts. "
        f"{'All values are within the limits.' if fine else 'The laboratory found the limits exceeded.'} "
        f"{f'The test will be repeated on {again}.' if again else 'No other test is planned.'}"
    )
    return whole_note, {
        "sample_id": name, "taken_on": taken_on, "taken_by": who, "ph": ph, "temperature_celsius": tenths / 10,
        "substances": found, "within_limits": fine, "repeat_on": repeat_on,
    }


@note(address=record(street=text("street and house number"), postcode=text("the postcode"), city=text("the city")),
      rooms=whole("how many"), area_m2=number("the living area"), price_eur=whole("the present price"),
      balcony=flag("whether it has one"), free_from=maybe(text(DATE)),
      heating=one_of(("gas", "heat_pump", "district", "electric"), "how it is heated"))
def flat(dice):
    street, postcode, city = f"{dice.between(2, 98)} {dice.pick(STREETS)}", digits(dice, 5), dice.pick(CITIES)
    rooms, area, cellar = dice.between(1, 6), dice.between(56, 320) / 2, dice.between(4, 12)
    price = dice.between(120, 800) * 1000
    before, balcony = price + dice.between(5, 60) * 1000, dice.chance(50)
    heating, said = dice.pick((("gas", "gas"), ("heat_pump", "a heat pump"), ("district", "district heating"),
                               ("electric", "electricity")))
    free, free_from = day(dice) if dice.chance(60) else ("", None)
    whole_note = (
        f"For sale: {street}, {postcode} {city}. The flat has {rooms} room{'s' if rooms > 1 else ''} on {area:g} "
        f"square metres, and {cellar} more in the cellar that do not count as living area. It was first offered for "
        f"{before:,} euros and now costs {price:,}. {'It has a balcony.' if balcony else 'There is no balcony.'} It is "
        f"heated with {said}. {f'It is free from {free} on.' if free else 'When it will be free is not known.'}"
    )
    return whole_note, {
        "address": {"street": street, "postcode": postcode, "city": city}, "rooms": rooms, "area_m2": area,
        "price_eur": price, "balcony": balcony, "heating": heating, "free_from": free_from,
    }


GENRES = ("history", "crime", "travel", "poetry", "science", "biography")


@note(title=text("as quoted"), author=text("full name"), first_published=whole("the year of the first edition"),
      pages=whole("how many"), genres=listed(one_of(GENRES, "a genre"), "where it is shelved"), isbn=text("as written"),
      language=one_of(("en", "fr", "de", "it"), "of this copy"), on_loan_until=maybe(text(DATE)))
def book(dice):
    title = " ".join((dice.pick(("The Quiet", "A Distant", "The Last", "An Early")),
                      dice.pick(("Harbour", "Winter", "Signal", "Orchard"))))
    author, year, pages = person(dice), dice.between(1890, 2015), dice.between(90, 900)
    edition = year + dice.between(3, 11)
    isbn = f"978-{digits(dice, 1)}-{digits(dice, 4)}-{digits(dice, 4)}-{digits(dice, 1)}"
    genres, (language, named) = dice.some(GENRES, dice.between(1, 3)), dice.pick(
        (("en", "English"), ("fr", "French"), ("de", "German"), ("it", "Italian")))
    back, on_loan_until = day(dice) if dice.chance(50) else ("", None)
    whole_note = (
        f'"{title}" by {author} came out in {year}; this copy is from the edition of {edition}. It has {pages} pages, '
        f"is in {named}, and carries the ISBN {isbn}. It stands under {join(genres)}. "
        f"{f'It is on loan until {back}.' if back else 'It is on the shelf.'}"
    )
    return whole_note, {
        "title": title, "author": author, "first_published": year, "pages": pages, "genres": genres, "isbn": isbn,
        "language": language, "on_loan_until": on_loan_until,
    }


def json_item(seed: int, index: int, turn: int) -> Item:
    kind = [*RECORDS][index % len(RECORDS)]
    written, values = RECORDS[kind].write(Dice(seed, "json", index, turn))
    schema = RECORDS[kind].schema
    # In the schema's order, in which a constrained reply has to come.
    expected = {name: values[name] for name in schema["properties"]}
    # What all notes of a kind share comes first, as it would in a real prompt that a cache should find again.
    prompt = (
        "Write down what the note says as one JSON object that conforms to this JSON schema:\n\n"
        f"{json.dumps(schema, ensure_ascii=False)}\n\nTake every value from the note, and give null for one that it "
        f"does not mention. Answer with the JSON object and nothing else.\n\nThe note:\n{written}"
    )
    return Item(f"json-{index:03}", "json", kind, [{"role": "user", "content": prompt}], expected, schema=schema)


FENCE = re.compile(r"```(?:json)?[^\S\n]*\n(.*)\n[^\S\n]*```", re.DOTALL)
"""Each fence is one line. With ``\\s*``, which runs on over line feeds, a reply with thousands of those took minutes to
refuse."""


def check_json(item: Item, message: dict) -> Verdict:
    """One object that conforms to the schema and has the values of the note. A code fence around it is let pass:
    whether the values are right is the question here."""
    content = (message.get("content") or "").strip()
    if not content:
        return Verdict("no answer", "the reply has no content")
    if fenced := FENCE.fullmatch(content):
        content = fenced[1]
    try:
        value = read_json(content)
    except ValueError as e:
        return Verdict("not JSON", f"{e}: {show(content)}")
    if broken := violations(value, item.schema):
        return Verdict("breaks the schema", broken[0])
    if wrong := difference(item.expected, value):
        return Verdict("wrong value", wrong)
    return RIGHT


# --- Quotes from a long document ----------------------------------------------------------------

STATION_NAMES = [
    f"{first} {second}"
    for second in ("Weir", "Lock", "Bridge", "Spring", "Hill", "Ford", "Basin", "Gate")
    for first in """Alder Amber Birch Blackwater Bramble Cedar Clay Copper Crane Eagle Elm Fern Flint Fox Glen Granite
        Hazel Heron Holly Iron Juniper Kestrel Larch Linden Maple Marsh Moss Oak Osprey Otter Pine Quarry Raven Reed
        Rowan Sandy Slate Swan Thorn Willow""".split()
]
PARTS = ("inlet valve", "pump seal", "drive belt", "float switch", "pressure gauge", "filter cartridge", "check valve")
DEFECTS = ("a cracked gauge glass", "a loose handrail", "rust on the intake grid", "a noisy bearing", "a blocked drain",
           "a missing warning sign", "a leaking hatch")
TOKENS_PER_STATION = 168
"""How long a station's section is by ``about_tokens``."""
QUESTIONS_PER_DOCUMENT = 12
SHORTEST_DOCUMENT = QUESTIONS_PER_DOCUMENT * TOKENS_PER_STATION
"""Each question has a station of its own."""
DOCUMENTS_AT_ONCE = 4
"""The questions go round so many documents. A cache then finds a document again while it still has it."""


@dataclass(frozen=True)
class Fact:
    """A sentence of a station's section, and what it can be asked: a question and the answers that count."""

    sentence: str
    questions: list[tuple[str, tuple[str, ...]]]


def with_unit(value: str, unit: str) -> tuple[str, str]:
    return f"{value} {unit}", value


def facts_of(dice: Dice, name: str) -> list[Fact]:
    """What the report says about a station, a fact in each sentence, in any order."""
    (visited, _), (planned, _) = day(dice), day(dice, 2028)
    leader, fitter = person(dice), person(dice)
    before, after = (f"{tenths / 10:.1f}" for tenths in dice.some(range(12, 90), 2))
    part, order = dice.pick(PARTS), code(dice, "WO-", 5)
    hours, (_, left) = f"{dice.between(3, 18) / 2:g}", clock(dice)
    parts_cost, labour_cost = (f"{euros:,}" for euros in dice.some(range(80, 4000), 2))
    flow, defect = f"{dice.between(90, 2400):,}", dice.pick(DEFECTS)
    return dice.some([
        Fact(f"The visit to {name} took place on {visited}, and {leader} led it.", [
            (f"On which date did the visit to {name} take place?", (visited,)),
            (f"Who led the visit to {name}?", (leader,)),
        ]),
        Fact(f"At {name} the outlet pressure was {before} bar before the work and {after} bar after it.", [
            (f"What was the outlet pressure at {name} before the work?", with_unit(before, "bar")),
            (f"What was the outlet pressure at {name} after the work?", with_unit(after, "bar")),
        ]),
        Fact(f"{fitter} replaced the {part} at {name} under work order {order}.", [
            (f"Under which work order was a part replaced at {name}?", (order, f"work order {order}")),
            (f"Which part was replaced at {name}?", (part, f"the {part}")),
            (f"Who replaced a part at {name}?", (fitter,)),
        ]),
        Fact(f"The crew worked at {name} for {hours} hours and left at {left}.", [
            (f"For how many hours did the crew work at {name}?", with_unit(hours, "hours")),
            (f"At what time did the crew leave {name}?", (left,)),
        ]),
        Fact(f"The spare parts for {name} cost {parts_cost} euros, and the labour there cost {labour_cost} euros.", [
            (f"What did the spare parts for {name} cost?", with_unit(parts_cost, "euros")),
            (f"What did the labour at {name} cost?", with_unit(labour_cost, "euros")),
        ]),
        Fact(f"The meter at {name} showed a flow of {flow} litres a minute.", [
            (f"What flow did the meter at {name} show?", with_unit(flow, "litres a minute")),
        ]),
        Fact(f"One defect was left open at {name}: {defect}.", [
            (f"Which defect was left open at {name}?", (defect, defect.partition(" ")[2])),
        ]),
        Fact(f"The next visit to {name} is planned for {planned}.", [
            (f"For which date is the next visit to {name} planned?", (planned,)),
        ]),
    ], 8)


@dataclass(frozen=True)
class Document:
    text: str
    questions: list[tuple[str, str, tuple[str, ...]]]
    """A question, the one sentence that answers it, and the answers that count."""


def stations_for(tokens: int) -> int:
    """How many stations make a document of about so many tokens."""
    count = max(QUESTIONS_PER_DOCUMENT, round(tokens / TOKENS_PER_STATION))
    if count > len(STATION_NAMES):
        most = len(STATION_NAMES) * TOKENS_PER_STATION
        raise kit.UsageError(f"a document has {most:,} tokens at most; for longer ones there is needle_suite.py")
    return count


@functools.lru_cache(maxsize=64)
def document(seed: int, number_: int, stations: int) -> Document:
    """An inspection report. Its sections say the same things in the same words, so only the figures and the names tell
    the right sentence from its neighbours."""
    dice = Dice(seed, "document", number_)
    names = dice.some(STATION_NAMES, stations)
    sections = [facts_of(dice, name) for name in names]
    lines = [f"# Inspection report {code(dice, 'R-', 5)}", "", "Every station was visited once."]
    for index, (name, facts) in enumerate(zip(names, sections), 1):
        lines += ["", f"## {index}. {name}", "", " ".join(fact.sentence for fact in facts)]
    questions = []
    for turn in range(QUESTIONS_PER_DOCUMENT):
        # One from each twelfth of the document, so that every depth is asked for.
        low, high = (stations * (turn + end) // QUESTIONS_PER_DOCUMENT for end in (0, 1))
        fact = dice.pick(sections[dice.between(low, high - 1)])
        ask, answers = dice.pick(fact.questions)
        questions.append((ask, fact.sentence, answers))
    return Document("\n".join(lines), dice.some(questions, len(questions)))


def quote_item(seed: int, index: int, document_tokens: int) -> Item:
    round_, place = divmod(index, DOCUMENTS_AT_ONCE * QUESTIONS_PER_DOCUMENT)
    turn, lane = divmod(place, DOCUMENTS_AT_ONCE)
    source = document(seed, round_ * DOCUMENTS_AT_ONCE + lane, stations_for(document_tokens))
    ask, sentence, answers = source.questions[turn]
    # The document comes first, so that every question about it shares its beginning with the others.
    prompt = (
        f"{source.text}\n\nQuestion about the report above: {ask}\n\nAnswer in two lines. The first is `QUOTE:` and "
        "the one sentence of the report that has the answer, copied whole and to the letter. The second is `ANSWER:` "
        "and the answer alone, as that sentence has it."
    )
    expected = {"quote": sentence, "answers": [*answers]}
    messages = [{"role": "user", "content": prompt}]
    return Item(f"quote-{index:03}", "quote", "quote", messages, expected, document=source.text)


QUOTE_LINE = re.compile(r"^[\s*_>`#-]*quote[\s*_`]*:[\s*_`]*(.+?)[\s*_`]*$", re.IGNORECASE | re.MULTILINE)
ANSWER_LINE = re.compile(r"^[\s*_>`#-]*answer[\s*_`]*:[\s*_`]*(.+?)[\s*_`]*$", re.IGNORECASE | re.MULTILINE)
MARKS = (('"', '"'), ("“", "”"), ("„", "“"), ("«", "»"), ("'", "'"), ("‘", "’"))


def bare(quote: str) -> str:
    """A quote without one pair of quotation marks around it."""
    for left, right in MARKS:
        if len(quote) > 1 and quote.startswith(left) and quote.endswith(right):
            return quote[1:-1].strip()
    return quote


def check_quote(item: Item, message: dict) -> Verdict:
    """The sentence to the letter, and the answer it has. Only its full stop may be missing."""
    content = message.get("content") or ""
    if not content.strip():
        return Verdict("no answer", "the reply has no content")
    quotes, answers = QUOTE_LINE.findall(content), ANSWER_LINE.findall(content)
    if not quotes or not answers:
        return Verdict("not in the form asked for", show(content))
    quote, sentence = bare(quotes[-1]), item.expected["quote"]
    if quote.removesuffix(".") != sentence.removesuffix("."):
        if quote not in item.document:
            return Verdict("misquoted", f"{show(quote)} is not in the document; asked for {show(sentence)}")
        reason = "another sentence"
        if quote in sentence or sentence in quote:
            reason = "part of the sentence" if quote in sentence else "more than the sentence"
        return Verdict(reason, f"{show(quote)}, not {show(sentence)}")
    answer = bare(answers[-1]).removesuffix(".").strip().casefold()
    if answer not in (one.casefold() for one in item.expected["answers"]):
        return Verdict("wrong answer", f"{show(answers[-1])}, not {show(item.expected['answers'][0])}")
    return RIGHT


# --- What a constraint promises -----------------------------------------------------------------


def nonconforming(item: Item, message: dict) -> str | None:
    """Where a reply breaks what a constraint promised of it; ``None`` if it keeps it. Values do not matter here."""
    if item.schema:
        try:
            value = read_json(message.get("content") or "")
        except ValueError as e:
            return f"the content is not JSON: {e}: {show(message.get('content'))}"
        return next(iter(violations(value, item.schema)), None)
    calls = read_calls(message)
    if isinstance(calls, Verdict):
        return calls.detail
    parameters = {tool["name"]: tool["parameters"] for tool in item.tools}
    for call in calls:
        if call["name"] not in parameters:
            return f"called {call['name']}, which was not declared"
        if broken := violations(call["arguments"], parameters[call["name"]]):
            return f"{call['name']}: {broken[0]}"
    return None


# --- The suites ---------------------------------------------------------------------------------

CHECKS = {"tools": check_calls, "json": check_json, "quote": check_quote}
SUITES = tuple(CHECKS)
CONSTRAINED = ("tools", "json")
"""The suites that a constraint applies to."""


def build(suite: str, seed: int = SEED, count: int = ITEMS, document_tokens: int = DOCUMENT_TOKENS) -> list[Item]:
    """The first ``count`` items of a suite."""
    if suite == "quote":
        # A document is asked once about each of its parts, so these cannot repeat.
        return [quote_item(seed, index, document_tokens) for index in range(count)]
    draw = {"tools": tool_item, "json": json_item}[suite]
    items: list[Item] = []
    asked: set[str] = set()
    for index in range(count):
        turn = 0
        while (item := draw(seed, index, turn)).messages[-1]["content"] in asked:
            turn += 1
        asked.add(item.messages[-1]["content"])
        items.append(item)
    return items


def fingerprint(items: Iterable[Item]) -> str:
    return hashlib.sha256(" ".join(item.digest for item in items).encode()).hexdigest()[:16]


WORD = re.compile(r"[^\W\d_]+|\d|[^\w\s]+|_")


def about_tokens(written: str) -> int:
    """How many tokens a text has, roughly: each digit and each run of marks is one, a word one for every six letters
    begun. It counts 6 to 7 % more than NemoChonk's tokenizer does in ``needle_suite.py``'s prompts."""
    return sum(1 + (len(piece) - 1) // 6 for piece in WORD.findall(written))


@kit.cli
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Prints the questions of a suite and their right answers.")
    p.add_argument("suite", choices=SUITES)
    p.add_argument("--items", type=kit.positive, default=ITEMS, help="how many (default: %(default)s)")
    p.add_argument("--seed", type=int, default=SEED, help="another seed gives other questions (default: %(default)s)")
    p.add_argument("--document-tokens", type=kit.positive, default=DOCUMENT_TOKENS, help="(default: %(default)s)")
    args = p.parse_args(argv)
    for item in build(args.suite, args.seed, args.items, args.document_tokens):
        shown = {"id": item.id, "kind": item.kind, **item.fields(), "expected": item.expected}
        kit.say(json.dumps(shown, ensure_ascii=False))
    return kit.OK


if __name__ == "__main__":
    sys.exit(main())
