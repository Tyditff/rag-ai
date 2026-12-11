"""Bounded arithmetic and clock calculations with explicit operands."""

import re
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, Field


NUMBER = r"(?:\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)"
CLOCK_HOUR = r"(?:[01]?\d|2[0-3])"
CLOCK = rf"{CLOCK_HOUR}:[0-5]\d"
CLOCK_MENTION = re.compile(r"(?<![\d:])\d{1,2}:\d{2}(?![\d:])")
CLOCK_OFFSET = re.compile(rf"{CLOCK_MENTION.pattern}\s*[+−-](?=\s*\d)")
HOUR = r"(?:giờ|hours?|hrs?|h)"
MINUTE = r"(?:phút|minutes?|mins?|m)"
DURATION = rf"(?:\d{{1,6}}\s*{HOUR}(?:\s+(?:(?:and|và)\s+)?\d{{1,6}}\s*{MINUTE})?|\d{{1,6}}\s*{MINUTE})"
DIRECT_SCHEDULE = re.compile(
    r"(?:hãy\s+)?tính\s+(?:(?P<count>\d{1,2}|hai|ba|bốn|năm)\s+|các\s+)?"
    r"mốc(?: thời gian)?(?: cụ thể)?|"
    r"(?:please\s+)?calculate\s+(?:(?:the|all)\s+)?(?:specific\s+)?(?:times|deadlines)",
    re.IGNORECASE,
)
DIRECT_EXPRESSION = re.compile(
    rf"(?:tính\s+|calculate\s+|what is\s+)?(?P<left>{CLOCK}|-?{NUMBER})\s*"
    rf"(?P<op>[+−\-×*÷/])\s*(?P<right>{CLOCK}|{DURATION}|-?{NUMBER})\s*(?:=|là mấy giờ)?",
    re.IGNORECASE,
)
OPERATORS = {"+": "+", "-": "−", "*": "×", "/": "÷",
             "time_add": "+", "time_subtract": "−", "time_difference": "−"}
UNIT_DEFINITIONS = {
    "length": (("mm", "1/1000", "milimét"), ("cm", "1/100", "centimét"),
               ("m", "1", "meter meters metre metres mét"), ("km", "1000", "kilometer kilometers kilômét")),
    "mass": (("mg", "1/1000", "milligram milligrams miligam"),
             ("g", "1", "gram grams gam"), ("kg", "1000", "kilogram kilograms kilôgam")),
    "time": (("s", "1", "sec second seconds giây"), ("min", "60", "minute minutes phút"),
             ("h", "3600", "hr hour hours giờ"), ("d", "86400", "day days ngày")),
    "volume": (("mL", "1/1000", "milliliter milliliters mililít"), ("L", "1", "liter liters litre litres lít")),
    "storage": (("B", "1", "byte bytes"), ("KB", "1000", ""), ("MB", "1000000", ""), ("GB", "1000000000", ""),
                ("KiB", "1024", ""), ("MiB", "1048576", ""), ("GiB", "1073741824", "")),
}
UNITS = {alias.casefold(): (dimension, symbol, Fraction(factor))
         for dimension, definitions in UNIT_DEFINITIONS.items() for symbol, factor, aliases in definitions
         for alias in (symbol, *aliases.split())}
UNIT_NAMES = "|".join(sorted(map(re.escape, UNITS), key=len, reverse=True))
UNIT_QUANTITY = re.compile(rf"(?<![\w.,])(-?{NUMBER})\s*({UNIT_NAMES})(?!\w)", re.I)


class Step(BaseModel):
    op: Literal["+", "-", "*", "/", "time_add", "time_subtract", "time_difference", "convert"]
    left: str = Field(min_length=1, max_length=64)
    right: str = Field(min_length=1, max_length=64)


class Calculation(BaseModel):
    steps: list[Step] = Field(min_length=1, max_length=6)


@dataclass(frozen=True)
class Clock:
    minutes: int


@dataclass(frozen=True)
class Duration:
    minutes: int


@dataclass(frozen=True)
class Quantity:
    amount: Fraction
    unit: str


@dataclass(frozen=True)
class CalculationResult:
    value: Fraction | Clock | Duration | Quantity
    equations: tuple[str, ...]
    clocks: frozenset[int]

    @property
    def text(self) -> str:
        return "; ".join(self.equations)

    @property
    def output(self) -> str:
        return _format(self.value)


@dataclass(frozen=True)
class DirectCalculation:
    label: str
    evidence: tuple[str, ...]
    calculation: Calculation
    result: CalculationResult


def decimal_number(value: str) -> Decimal:
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", value):
        return Decimal(value.replace(".", ""))
    return Decimal(value.replace(".", "").replace(",", ".") if "," in value else value)


def clock_mentions(text: str) -> set[str]:
    return {match.group().zfill(5) for match in CLOCK_MENTION.finditer(text)}


def unit_quantities(text: str) -> set[Quantity]:
    return {Quantity(Fraction(decimal_number(number)), UNITS[unit.casefold()][1])
            for number, unit in UNIT_QUANTITY.findall(text)}


def relative_time_calculation(question: str, quotes: list[str]) -> tuple[Calculation, str] | None:
    """Recover a simple clock offset from an explicit question anchor and a cited relative duration."""
    start = re.search(
        rf"\b(?:starts?\s+at|begins?\s+at|started\s+at|bắt đầu\s+lúc|phát hiện\s+lúc)\s+({CLOCK})(?![\d:])",
        question, re.IGNORECASE,
    )
    if not start or len(clock_mentions(question)) != 1 or not re.search(
        r"\b(?:when|what time|mấy giờ|khi nào|mốc thời gian)\b", question, re.IGNORECASE,
    ):
        return None
    source = "\n".join(quotes)
    durations = re.findall(rf"\b({DURATION})\b", source, re.IGNORECASE)
    if len(durations) != 1:
        return None
    duration = durations[0]
    literal = re.escape(duration)
    if not re.search(rf"(?:\b{literal}\s+(?:after|sau)\b|\bsau\s+{literal}\b)", source, re.IGNORECASE):
        return None
    return Calculation(steps=[Step(op="time_add", left=start[1], right=duration)]), start.group()


def _literal(text: str) -> Fraction | Clock | Duration:
    if re.fullmatch(CLOCK, text):
        hour, minute = map(int, text.split(":"))
        return Clock(hour * 60 + minute)
    if re.fullmatch(DURATION, text, re.IGNORECASE):
        hours = re.search(rf"(\d+)\s*{HOUR}(?!\w)", text, re.IGNORECASE)
        minutes = re.search(rf"(\d+)\s*{MINUTE}(?!\w)", text, re.IGNORECASE)
        return Duration((int(hours[1]) * 60 if hours else 0) + (int(minutes[1]) if minutes else 0))
    if re.fullmatch(rf"-?{NUMBER}", text) and len(re.sub(r"\D", "", text)) <= 18:
        return Fraction(decimal_number(text))
    raise ValueError("Unsupported calculator operand")


def _format(value: Fraction | Clock | Duration | Quantity) -> str:
    if isinstance(value, Clock):
        days, minute = divmod(value.minutes, 1440)
        hour, minute = divmod(minute, 60)
        return f"{hour:02}:{minute:02}" + (f" ({days:+d} d)" if days else "")
    if isinstance(value, Duration):
        return f"{value.minutes} min"
    if isinstance(value, Quantity):
        return f"{_format(value.amount)} {value.unit}"
    if value.denominator == 1:
        return str(value.numerator)
    digits = Decimal(value.numerator) / Decimal(value.denominator)
    return format(digits, "f") if Fraction(digits) == value else str(value)


def _apply(op: str, left: Fraction | Clock | Duration, right: Fraction | Clock | Duration) -> Fraction | Clock | Duration:
    if op == "time_difference" and isinstance(left, Clock) and isinstance(right, Clock):
        return Duration(left.minutes - right.minutes)
    if op in {"time_add", "time_subtract"} and isinstance(left, Clock) and isinstance(right, Duration):
        return Clock(left.minutes + (right.minutes if op == "time_add" else -right.minutes))
    if isinstance(left, Duration) and isinstance(right, Duration) and op in {"+", "-"}:
        return Duration(left.minutes + (right.minutes if op == "+" else -right.minutes))
    if isinstance(left, Fraction) and isinstance(right, Fraction):
        if op == "+":
            return left + right
        if op == "-":
            return left - right
        if op == "*":
            return left * right
        if op == "/":
            return left / right
    raise ValueError("Incompatible calculator operands")


def calculate(calculation: Calculation, evidence: list[str] | tuple[str, ...]) -> CalculationResult | None:
    """Use only literals found in the supplied evidence or earlier step results."""
    values = []
    equations = []
    clocks = set()
    normalized = [" ".join(item.casefold().split()) for item in evidence]

    def cited(text: str) -> bool:
        pattern = rf"(?<![\w.,:+−-]){re.escape(text)}(?![\w:]|[.,]\d)"
        return any(re.search(pattern, item) for item in normalized)

    def operand(text: str, *, duration: bool = False) -> Fraction | Clock | Duration:
        text = " ".join(text.casefold().split())
        if re.fullmatch(r"\$[1-6]", text):
            return values[int(text[1:]) - 1]
        if duration and re.fullmatch(r"\d{1,6}", text):
            # Recover an omitted unit only when the evidence gives the amount an unambiguous unit.
            amounts = {
                _literal(match.group())
                for item in normalized
                for match in re.finditer(rf"(?<![\w.:,]){DURATION}(?!\w)", item)
                if re.fullmatch(rf"{text}\s*(?:{HOUR}|{MINUTE})", match.group())
            }
            if len(amounts) != 1:
                raise ValueError("Calculator duration has no unique unit in evidence")
            return amounts.pop()
        if not cited(text):
            raise ValueError("Calculator operand is missing from evidence")
        return _literal(text)

    try:
        for step in calculation.steps:
            if step.op == "convert":
                amount = " ".join(step.left.casefold().split())
                target = step.right.strip().casefold()
                match = UNIT_QUANTITY.fullmatch(amount)
                if not match or target not in UNITS or not cited(amount) or not cited(target):
                    return None
                dimension, unit, factor = UNITS[match[2].casefold()]
                target_dimension, target_unit, target_factor = UNITS[target]
                if dimension != target_dimension:
                    return None
                initial = Quantity(Fraction(decimal_number(match[1])), unit)
                value = Quantity(initial.amount * factor / target_factor, target_unit)
                values.append(value)
                equations.append(f"{_format(initial)} = {_format(value)}")
                continue
            left = operand(step.left)
            right = operand(step.right, duration=step.op in {"time_add", "time_subtract"})
            value = _apply(step.op, left, right)
            for item in (left, right, value):
                if isinstance(item, Clock):
                    clocks.add(item.minutes % 1440)
            values.append(value)
            equations.append(f"{_format(left)} {OPERATORS[step.op]} {_format(right)} = {_format(value)}")
    except (ValueError, IndexError, ZeroDivisionError):
        return None
    return CalculationResult(values[-1], tuple(equations), frozenset(clocks))


def direct_calculations(question: str) -> list[DirectCalculation]:
    """Recognize self-contained requests for expressions or a list of deadlines."""
    parts = [part.strip() for part in re.split(r"[?;\n]+", question.strip(" .!?;\n")) if part.strip()]
    expressions = []
    for part in parts:
        if conversion := re.fullmatch(
            rf"(?:convert|đổi|quy đổi)\s+(-?{NUMBER}\s*(?:{UNIT_NAMES}))\s+(?:to|sang|ra)\s+({UNIT_NAMES})",
            part, re.I,
        ):
            expressions.append(("", part, "", conversion[1], "convert", conversion[2]))
            continue
        match = DIRECT_EXPRESSION.fullmatch(part)
        if not match:
            break
        left, operator, right = match.groups()
        operator = {"−": "-", "×": "*", "÷": "/"}.get(operator, operator)
        if re.fullmatch(CLOCK, left) and operator in {"+", "-"}:
            operator = ("time_add" if operator == "+" else "time_subtract")
            if re.fullmatch(CLOCK, right) and operator == "time_subtract":
                operator = "time_difference"
        if operator == "/" and re.fullmatch(r"\d{1,2}/\d{1,2}", part):
            break
        expressions.append(("", part, "", left, operator, right))
    else:
        if expressions:
            return _evaluate_direct(expressions)

    statements = re.split(r"(?<=[.!?])\s+", question.strip(), maxsplit=1)
    if len(statements) != 2 or not (request := DIRECT_SCHEDULE.fullmatch(statements[1].strip(" .!?"))):
        return []
    facts = re.split(r"[,;]\s*|\s+(?:và|and)\s+", statements[0].rstrip(".!?"), flags=re.IGNORECASE)
    anchor = re.fullmatch(rf"[^\d]+?\b(?:lúc|at)\s+({CLOCK})", facts[0], re.IGNORECASE)
    if not anchor or len(facts) < 2 or re.search(r"\b(?:không|chưa|not|before|trước)\b", statements[0], re.IGNORECASE):
        return []
    counts = {"hai": 2, "ba": 3, "bốn": 4, "năm": 5}
    count = request["count"]
    if count and (int(count) if count.isdecimal() else counts[count.casefold()]) != len(facts) - 1:
        return []
    expressions = []
    for fact in facts[1:]:
        match = re.fullmatch(rf"([^\d]+?)\s+(?:là|is|are)\s+({DURATION})", fact.strip(), re.IGNORECASE)
        if not match:
            return []
        expressions.append((match[1].strip(), facts[0], fact.strip(), anchor[1], "time_add", match[2]))
    return _evaluate_direct(expressions)


def _evaluate_direct(expressions) -> list[DirectCalculation]:
    results = []
    for label, first, second, left, op, right in expressions:
        evidence = (first, second) if second else (first,)
        calculation = Calculation(steps=[Step(op=op, left=left, right=right)])
        # The full-match grammar already ties both operands to the original expression.
        result = calculate(calculation, (left, right))
        if result is None:
            return []
        results.append(DirectCalculation(label, evidence, calculation, result))
    return results
