"""Shared recipe-matching logic for the Streamlit app and the PySpark notebook.

Both front ends import this module, so the rules (parsing, normalization,
filters, scoring, ranking, de-duplication) cannot drift apart.

Ingredient matching is token-level:

* Each ingredient string (for example ``"2 ⅔ cups evaporated milk"``) is
  normalized to a sorted tuple of name tokens (``("evaporated", "milk")``).
  Quantities, units, parentheticals, and preparation words are dropped and
  simple plurals are singularized.
* A user ingredient matches a recipe ingredient when every token of the user
  ingredient appears among the recipe ingredient's tokens. Matching is never
  substring-based, so ``egg`` does not match ``eggplant`` and ``milk`` does not
  match ``buttermilk``.
"""

from __future__ import annotations

import ast
import re
import unicodedata
from functools import lru_cache
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# A normalized ingredient: sorted, de-duplicated name tokens.
Ingredient = Tuple[str, ...]

DIET_VALUES = ("vegan", "veg", "non-veg")
SPEED_VALUES = ("fast", "moderate", "slow")

_DIET_ALIASES = {
    "vegetarian": "veg",
    "non veg": "non-veg",
    "non_veg": "non-veg",
    "nonveg": "non-veg",
}
_SPEED_ALIASES = {"medium": "moderate"}

# Words that describe quantity, packaging, or preparation rather than the
# ingredient itself. They are dropped before matching.
_NON_NAME_WORDS = {
    # units and packaging
    "cup", "cups", "tablespoon", "tablespoons", "tbsp", "tbs", "tsp",
    "teaspoon", "teaspoons", "ounce", "ounces", "oz", "pound", "pounds",
    "lb", "lbs", "gram", "grams", "g", "kg", "kilogram", "kilograms",
    "ml", "liter", "liters", "litre", "litres", "quart", "quarts", "pint",
    "pints", "gallon", "gallons", "fl", "fluid", "package", "packages",
    "pkg", "can", "cans", "bottle", "bottles", "jar", "jars", "bag", "bags",
    "box", "boxes", "pinch", "pinches", "dash", "dashes", "drop", "drops",
    "clove", "cloves", "slice", "slices", "stick", "sticks", "head",
    "heads", "bunch", "bunches", "sprig", "sprigs", "piece", "pieces",
    "handful", "inch", "inches", "large", "small", "medium", "whole",
    # size, state and preparation
    "fresh", "freshly", "chopped", "diced", "minced", "sliced", "peeled",
    "grated", "shredded", "crushed", "dried", "frozen", "cooked", "uncooked",
    "melted", "softened", "divided", "optional", "finely", "coarsely",
    "thinly", "roughly", "lightly", "beaten", "drained", "rinsed", "packed",
    "sifted", "cut", "halved", "quartered", "cubed", "toasted", "boneless",
    "skinless", "extra", "about", "ground", "room", "temperature", "warm",
    "cold", "hot", "good", "quality", "store", "bought", "homemade",
    "prepared", "chilled", "thawed", "trimmed", "seeded", "pitted",
    # function words
    "a", "an", "and", "or", "of", "to", "for", "the", "with", "without",
    "in", "into", "at", "as", "such", "more", "plus", "taste", "needed",
    "any", "some", "per", "each",
}


# --------------------------------------------------------------------------
# Filter values
# --------------------------------------------------------------------------

def normalize_diet(value: Optional[str]) -> Optional[str]:
    """Map user diet input to one of DIET_VALUES, or None if skipped."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    return _DIET_ALIASES.get(text, text)


def normalize_speed(value: Optional[str]) -> Optional[str]:
    """Map user cook-speed input to one of SPEED_VALUES, or None if skipped."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    return _SPEED_ALIASES.get(text, text)


# --------------------------------------------------------------------------
# Ingredient parsing and normalization
# --------------------------------------------------------------------------

def to_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def parse_ingredients(value: object) -> List[str]:
    """Split a raw ``ingredients_raw`` cell into its ingredient strings.

    The dataset stores a JSON/Python-list-like string. ``ast.literal_eval``
    handles it correctly even when an item contains a comma. The fallback
    (plain comma split) is only used for malformed cells.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []

    text = str(value).strip()
    if not text:
        return []

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except (ValueError, SyntaxError):
            pass

    cleaned = text.replace("[", "").replace("]", "").replace('"', "").replace("'", "")
    return [x.strip() for x in cleaned.split(",") if x.strip()]


def _singular(token: str) -> str:
    """Very small plural stemmer. Applied identically to both sides."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"  # berries -> berry
    if len(token) > 4 and token.endswith(("ches", "shes", "sses", "xes")):
        return token[:-2]  # peaches -> peach, boxes -> box
    if len(token) > 3 and token.endswith("oes"):
        return token[:-2]  # tomatoes -> tomato, potatoes -> potato
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]  # eggs -> egg, onions -> onion
    return token


@lru_cache(maxsize=None)
def normalize_ingredient(text: str) -> Ingredient:
    """Reduce an ingredient string to its sorted name tokens.

    Examples::

        "2 ⅔ cups evaporated milk"            -> ("evaporated", "milk")
        "1 cucumber, chopped"                  -> ("cucumber",)
        "1 (16 ounce) package penne pasta"     -> ("penne", "pasta")
        "3 tomatoes, diced"                    -> ("tomato",)
        "salt and pepper to taste"             -> ("pepper", "salt")
    """
    if not isinstance(text, str):
        return ()

    # Drop accents (jalapeño -> jalapeno), then lowercase.
    s = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    s = s.lower()
    s = re.sub(r"\([^)]*\)", " ", s)   # parentheticals: "(16 ounce)", "(such as tabasco)"
    s = s.split(",")[0]                # "1 cucumber, chopped" -> "1 cucumber"
    s = re.sub(r"[^a-z]+", " ", s)     # digits, fractions, punctuation -> space

    tokens = set()
    for raw in s.split():
        stemmed = _singular(raw)
        if raw in _NON_NAME_WORDS or stemmed in _NON_NAME_WORDS:
            continue
        tokens.add(stemmed)
    return tuple(sorted(tokens))


def parse_user_ingredients(items: Iterable[str]) -> List[Ingredient]:
    """Normalize the ingredients a user typed, de-duplicated, order preserved."""
    seen = set()
    result: List[Ingredient] = []
    for item in items:
        norm = normalize_ingredient(str(item))
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


def count_matches(user_items: Sequence[Ingredient], recipe_items: Sequence[Ingredient]) -> int:
    """Count user ingredients that match at least one recipe ingredient.

    A user ingredient matches when all its tokens appear in one recipe
    ingredient. Each user ingredient counts at most once.
    """
    recipe_sets = [set(r) for r in recipe_items if r]
    total = 0
    for user in user_items:
        if not user:
            continue
        user_set = set(user)
        if any(user_set <= rec for rec in recipe_sets):
            total += 1
    return total


# --------------------------------------------------------------------------
# Derived recipe columns (pandas)
# --------------------------------------------------------------------------

def _numeric_column(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        return pd.Series(0.0, index=df.index)
    return pd.to_numeric(df[name], errors="coerce").fillna(0.0)


def prepare_recipes(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns that recommend_recipes() relies on.

    Adds ``required_ingredients`` (raw strings), ``ingredient_norm``
    (normalized tokens), ``diet_category``, ``cook_time_category``, and
    ``healthiness_score_num``.
    """
    out = df.copy()

    raw_lists = out["ingredients_raw"].apply(parse_ingredients)
    out["required_ingredients"] = raw_lists
    out["ingredient_norm"] = raw_lists.apply(
        lambda items: [n for n in (normalize_ingredient(x) for x in items) if n]
    )

    is_vegan = (out["is_vegan"].map(to_bool) if "is_vegan" in out
                else pd.Series(False, index=out.index)).to_numpy(dtype=bool)
    is_veg = (out["is_vegetarian"].map(to_bool) if "is_vegetarian" in out
              else pd.Series(False, index=out.index)).to_numpy(dtype=bool)
    out["diet_category"] = np.select(
        [is_vegan, is_veg], ["vegan", "veg"], default="non-veg"
    )

    fast = _numeric_column(out, "fast_hits").to_numpy()
    moderate = _numeric_column(out, "medium_hits").to_numpy()
    slow = _numeric_column(out, "slow_hits").to_numpy()
    # Ties resolve to fast, then moderate, then slow. Same order as the Spark side.
    out["cook_time_category"] = np.select(
        [(fast >= moderate) & (fast >= slow), moderate >= slow],
        ["fast", "moderate"],
        default="slow",
    )

    out["healthiness_score_num"] = _numeric_column(out, "healthiness_score")
    return out


# --------------------------------------------------------------------------
# Recommendation
# --------------------------------------------------------------------------

def recommend_recipes(
    df: pd.DataFrame,
    available_ingredients: Iterable[str],
    dietary: Optional[str],
    cook_speed: Optional[str],
    food_category: Optional[str],
    top_k: int,
) -> pd.DataFrame:
    """Rank recipes. ``df`` must come from prepare_recipes().

    Order of operations:
      1. Exact filters for diet and cook speed.
      2. Case-insensitive, literal substring filter on category.
      3. Score = number of user ingredients matched. Drop score 0.
      4. Sort by score, then health score, then title.
      5. Keep one row per title (the best-ranked one).
      6. Return the top ``top_k`` rows.
    """
    filtered = df

    diet = normalize_diet(dietary)
    if diet:
        filtered = filtered[filtered["diet_category"] == diet]

    speed = normalize_speed(cook_speed)
    if speed:
        filtered = filtered[filtered["cook_time_category"] == speed]

    term = (food_category or "").strip().lower()
    if term:
        filtered = filtered[
            filtered["category"].fillna("").str.lower().str.contains(term, regex=False)
        ]

    user_items = parse_user_ingredients(available_ingredients)
    if not user_items:
        return filtered.iloc[0:0].assign(ingredient_match_count=pd.Series(dtype="int64"))

    scores = filtered["ingredient_norm"].apply(lambda recs: count_matches(user_items, recs))
    filtered = filtered.assign(ingredient_match_count=scores.astype("int64"))
    filtered = filtered[filtered["ingredient_match_count"] > 0]

    filtered = filtered.sort_values(
        by=["ingredient_match_count", "healthiness_score_num", "recipe_title"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    filtered = filtered.drop_duplicates(subset=["recipe_title"], keep="first")
    return filtered.head(max(1, int(top_k)))
