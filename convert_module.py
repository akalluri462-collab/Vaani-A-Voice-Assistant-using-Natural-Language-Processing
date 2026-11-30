"""
convert_module.py
-----------------
Unit conversion (length, weight, volume, speed, area, time, data, temperature)
and live currency conversion (Frankfurter API: free, no key, European Central
Bank reference rates).
"""

import re

from modules.http_util import ServiceError, get_json

CURRENCY_URL = "https://api.frankfurter.dev/v1/latest"

FACTORS = {
    "length": {"millimetre": 0.001, "centimetre": 0.01, "metre": 1.0, "kilometre": 1000.0,
               "inch": 0.0254, "foot": 0.3048, "yard": 0.9144, "mile": 1609.344},
    "weight": {"gram": 0.001, "kilogram": 1.0, "tonne": 1000.0, "quintal": 100.0,
               "pound": 0.45359237, "ounce": 0.028349523},
    "volume": {"millilitre": 0.001, "litre": 1.0, "gallon": 3.785411784,
               "cup": 0.2365882365, "tablespoon": 0.01478676478, "teaspoon": 0.00492892159},
    "speed": {"metre per second": 1.0, "kilometre per hour": 0.2777777778,
              "mile per hour": 0.44704, "knot": 0.5144444444},
    "area": {"square metre": 1.0, "square foot": 0.09290304, "square kilometre": 1e6,
             "acre": 4046.8564224, "hectare": 10000.0, "cent": 40.468564224,
             "gunta": 101.17141056},
    "time": {"second": 1.0, "minute": 60.0, "hour": 3600.0, "day": 86400.0, "week": 604800.0},
    "data": {"byte": 1.0, "kilobyte": 1024.0, "megabyte": 1048576.0, "gigabyte": 1073741824.0},
}
SYNONYMS = {
    "millimetre": ["mm", "millimeter", "millimeters", "millimetres"],
    "centimetre": ["cm", "centimeter", "centimeters", "centimetres"],
    "metre": ["m", "meter", "meters", "metres"],
    "kilometre": ["km", "kms", "kilometer", "kilometers", "kilometres"],
    "inch": ["inches"], "foot": ["ft", "feet"], "yard": ["yards", "yd"], "mile": ["miles", "mi"],
    "gram": ["g", "gm", "grams", "grammes"],
    "kilogram": ["kg", "kgs", "kilo", "kilos", "kilograms"],
    "tonne": ["tonnes", "ton", "tons"], "quintal": ["quintals"],
    "pound": ["pounds", "lb", "lbs"], "ounce": ["ounces", "oz"],
    "millilitre": ["ml", "millilitres", "milliliter", "milliliters"],
    "litre": ["l", "liter", "liters", "litres", "ltr"], "gallon": ["gallons", "gal"],
    "cup": ["cups"], "tablespoon": ["tablespoons", "tbsp"], "teaspoon": ["teaspoons", "tsp"],
    "metre per second": ["m/s", "meters per second", "metres per second"],
    "kilometre per hour": ["km/h", "kmh", "kph", "kilometers per hour",
                           "kilometres per hour", "km per hour"],
    "mile per hour": ["mph", "miles per hour"], "knot": ["knots"],
    "square metre": ["sqm", "sq m", "square meter", "square meters", "square metres"],
    "square foot": ["sqft", "sq ft", "square feet"],
    "square kilometre": ["sq km", "sqkm", "square kilometer", "square kilometers"],
    "acre": ["acres"], "hectare": ["hectares", "ha"], "cent": ["cents"], "gunta": ["guntas"],
    "second": ["seconds", "sec", "secs"], "minute": ["minutes", "min", "mins"],
    "hour": ["hours", "hr", "hrs"], "day": ["days"], "week": ["weeks"],
    "byte": ["bytes"], "kilobyte": ["kb", "kilobytes"], "megabyte": ["mb", "megabytes"],
    "gigabyte": ["gb", "gigabytes"],
}
TEMPERATURE = {"celsius": ["c", "centigrade", "degree celsius", "degrees celsius", "\u00b0c"],
               "fahrenheit": ["f", "degree fahrenheit", "degrees fahrenheit", "\u00b0f"],
               "kelvin": ["k", "kelvins"]}
CURRENCIES = {
    "USD": (["usd", "dollar", "dollars", "us dollar", "us dollars", "bucks"], "US dollars"),
    "INR": (["inr", "rupee", "rupees", "rs", "indian rupee", "indian rupees"], "Indian rupees"),
    "EUR": (["eur", "euro", "euros"], "euros"),
    "GBP": (["gbp", "pound sterling", "pounds sterling", "british pound", "british pounds",
             "pounds", "pound"], "British pounds"),
    "JPY": (["jpy", "yen"], "Japanese yen"),
    "AUD": (["aud", "australian dollar", "australian dollars"], "Australian dollars"),
    "CAD": (["cad", "canadian dollar", "canadian dollars"], "Canadian dollars"),
    "CNY": (["cny", "yuan", "renminbi"], "Chinese yuan"),
    "CHF": (["chf", "swiss franc", "swiss francs", "franc", "francs"], "Swiss francs"),
    "SGD": (["sgd", "singapore dollar", "singapore dollars"], "Singapore dollars"),
    "KRW": (["krw", "won"], "South Korean won"), "THB": (["thb", "baht"], "Thai baht"),
    "MYR": (["myr", "ringgit"], "Malaysian ringgit"), "ZAR": (["zar", "rand"], "South African rand"),
    "BRL": (["brl", "reais"], "Brazilian reais"), "MXN": (["mxn", "peso", "pesos"], "Mexican pesos"),
    "NZD": (["nzd", "new zealand dollar", "new zealand dollars"], "New Zealand dollars"),
    "HKD": (["hkd", "hong kong dollar", "hong kong dollars"], "Hong Kong dollars"),
    "IDR": (["idr", "rupiah"], "Indonesian rupiah"), "SEK": (["sek", "krona"], "Swedish krona"),
}

UNIT_LOOKUP = {}
for _cat, _units in FACTORS.items():
    for _canon in _units:
        UNIT_LOOKUP[_canon] = (_cat, _canon)
        for _alias in SYNONYMS.get(_canon, []):
            UNIT_LOOKUP[_alias] = (_cat, _canon)
for _canon, _aliases in TEMPERATURE.items():
    UNIT_LOOKUP[_canon] = ("temperature", _canon)
    for _alias in _aliases:
        UNIT_LOOKUP[_alias] = ("temperature", _canon)
CURRENCY_LOOKUP = {a: code for code, (aliases, _n) in CURRENCIES.items() for a in aliases + [code.lower()]}

IRREGULAR = {"foot": "feet", "inch": "inches", "celsius": "degrees Celsius",
             "fahrenheit": "degrees Fahrenheit", "kelvin": "kelvin"}
PHRASE = r"[a-z\u00b0/]+(?: [a-z/]+){0,2}"


def plural(name, value=2):
    if abs(value - 1) < 1e-9:
        return name
    if name in IRREGULAR:
        return IRREGULAR[name]
    if " per " in name:
        first, rest = name.split(" per ", 1)
        return f"{plural(first)} per {rest}"
    return name + "s"


def _resolve(words, lookup):
    """Longest word-prefix that is a known unit name."""
    parts = words.split()
    for n in range(len(parts), 0, -1):
        key = " ".join(parts[:n])
        if key in lookup:
            return lookup[key]
    return None


def parse_conversion(text):
    """Find 'N unit to unit' / 'how many X in N Y'. Returns a dict or None."""
    t = (text or "").lower()
    for symbol, word in (("\u20b9", " rupees "), ("$", " dollars "), ("\u20ac", " euros "),
                         ("\u00a3", " pounds ")):
        t = t.replace(symbol, word)
    m = re.search(rf"(\d+(?:\.\d+)?)\s*({PHRASE}?)\s+(?:to|in|into)\s+({PHRASE})", t)
    if m:
        value, frm, to = float(m[1]), m[2], m[3]
    else:
        m = re.search(rf"how many ({PHRASE}?) (?:are |is )?(?:there )?in (\d+(?:\.\d+)?)\s*({PHRASE})", t)
        if not m:
            return None
        value, frm, to = float(m[2]), m[3], m[1]
    uf, ut = _resolve(frm, UNIT_LOOKUP), _resolve(to, UNIT_LOOKUP)
    if uf and ut and uf[0] == ut[0]:
        return {"kind": "unit", "category": uf[0], "value": value, "from": uf[1], "to": ut[1]}
    cf, ct = _resolve(frm, CURRENCY_LOOKUP), _resolve(to, CURRENCY_LOOKUP)
    if cf and ct and cf != ct:
        return {"kind": "currency", "value": value, "from": cf, "to": ct}
    return None


def convert_units(value, frm, to, category):
    if category == "temperature":
        celsius = {"celsius": value, "fahrenheit": (value - 32) * 5 / 9,
                   "kelvin": value - 273.15}[frm]
        return {"celsius": celsius, "fahrenheit": celsius * 9 / 5 + 32,
                "kelvin": celsius + 273.15}[to]
    table = FACTORS[category]
    return value * table[frm] / table[to]


def number(value):
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".") if abs(value) >= 0.01 else f"{value:.6g}"
    return f"{value:,}"


def convert_currency(value, frm, to):
    data = get_json(CURRENCY_URL, {"base": frm, "symbols": to})
    try:
        rate = float(data["rates"][to])
    except (KeyError, TypeError, ValueError):
        raise ServiceError(f"The exchange-rate service has no rate for {frm} to {to}.")
    return value * rate, data.get("date", "")


def conversion_text(request):
    """Run a parse_conversion() result and describe it in one sentence."""
    value = request["value"]
    if request["kind"] == "currency":
        result, date = convert_currency(value, request["from"], request["to"])
        names = {c: n for c, (_a, n) in CURRENCIES.items()}
        return (f"{number(value)} {names[request['from']]} is about {number(round(result, 2))} "
                f"{names[request['to']]}. (European Central Bank reference rate"
                + (f", {date}" if date else "") + ")")
    result = convert_units(value, request["from"], request["to"], request["category"])
    result = round(result, 4)
    return (f"{number(value)} {plural(request['from'], value)} is {number(result)} "
            f"{plural(request['to'], result)}.")
