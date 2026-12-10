"""Unit tests for recipe_engine. Run from the repo root with: pytest"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recipe_engine import (  # noqa: E402
    count_matches,
    normalize_diet,
    normalize_ingredient,
    normalize_speed,
    parse_ingredients,
    parse_user_ingredients,
    prepare_recipes,
    recommend_recipes,
)


# --- ingredient normalization ------------------------------------------------

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2 ⅔ cups evaporated milk", ("evaporated", "milk")),
        ("1 cucumber, chopped", ("cucumber",)),
        ("1 (16 ounce) package penne pasta", ("pasta", "penne")),
        ("3 tomatoes, diced", ("tomato",)),
        ("¼ cup cold water", ("water",)),
        ("2 eggs", ("egg",)),
        ("2 jalapeño peppers, seeded", ("jalapeno", "pepper")),
        ("1 tablespoon gluten-free soy sauce (tamari)", ("free", "gluten", "sauce", "soy")),
    ],
)
def test_normalize_ingredient_strips_quantities_units_and_prep(raw, expected):
    assert normalize_ingredient(raw) == expected


def test_normalize_ingredient_returns_empty_for_non_names():
    assert normalize_ingredient("salt and pepper to taste") == ("pepper", "salt")
    assert normalize_ingredient("1 cup, chopped") == ()


# --- matching rules -----------------------------------------------------------

def test_substring_is_not_a_match():
    assert count_matches([normalize_ingredient("egg")], [normalize_ingredient("1 eggplant")]) == 0
    assert count_matches([normalize_ingredient("milk")], [normalize_ingredient("1 cup buttermilk")]) == 0


def test_plural_and_quantity_do_not_block_a_match():
    user = [normalize_ingredient("potatoes")]
    assert count_matches(user, [normalize_ingredient("2 large potatoes, peeled")]) == 1


def test_all_tokens_must_match():
    # "white" alone should not match "red wine vinegar"; "white sugar" needs both tokens.
    assert count_matches([normalize_ingredient("white sugar")], [normalize_ingredient("1 cup sugar")]) == 0
    assert count_matches([normalize_ingredient("white sugar")], [normalize_ingredient("1 cup white sugar")]) == 1


def test_duplicate_user_ingredients_count_once():
    items = parse_user_ingredients(["milk", "Milk ", "milk,"])
    assert count_matches(items, [normalize_ingredient("milk")]) == 1


def test_parse_ingredients_keeps_commas_inside_items():
    raw = '["1 cucumber, chopped", "2 eggs"]'
    assert parse_ingredients(raw) == ["1 cucumber, chopped", "2 eggs"]


# --- filter values ------------------------------------------------------------

def test_filter_aliases():
    assert normalize_diet("Vegetarian") == "veg"
    assert normalize_diet("nonveg") == "non-veg"
    assert normalize_diet("") is None
    assert normalize_speed("medium") == "moderate"
    assert normalize_speed(None) is None


# --- derived columns and ranking ---------------------------------------------

def _recipes():
    rows = [
        # title, category, raw ingredients, vegan, vegetarian, fast, medium, slow, health
        ("Potato Soup", "Soups", '["2 potatoes", "1 cup milk", "1 clove garlic"]', "False", "True", 1, 0, 0, 70),
        ("Potato Soup", "Soups", '["2 potatoes", "1 cup milk"]', "False", "True", 1, 0, 0, 90),  # duplicate title, healthier
        ("Garlic Bread", "Breads", '["1 loaf bread", "3 cloves garlic"]', "True", "True", 0, 1, 0, 60),
        ("Beef Stew", "Main Dishes", '["1 lb beef", "2 potatoes"]', "False", "False", 0, 0, 3, 40),
        ("Buttermilk Pancakes", "Breakfast", '["1 cup buttermilk", "2 eggs"]', "False", "True", 0, 0, 0, 50),
        ("Eggplant Dip", "Appetizers", '["1 eggplant"]', "True", "True", 0, 0, 0, 80),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "recipe_title", "category", "ingredients_raw", "is_vegan", "is_vegetarian",
            "fast_hits", "medium_hits", "slow_hits", "healthiness_score",
        ],
    )


def test_cook_speed_ties_resolve_to_fast():
    df = prepare_recipes(pd.DataFrame({
        "ingredients_raw": ["[]", "[]", "[]", "[]"],
        "fast_hits": [2, 1, 0, 0], "medium_hits": [2, 3, 0, 0], "slow_hits": [2, 0, 0, 2],
        "healthiness_score": [1, 1, 1, 1],
    }))
    # Row 0: full tie -> fast. Row 1: moderate wins. Row 2: all zero -> fast. Row 3: slow wins.
    assert list(df["cook_time_category"]) == ["fast", "moderate", "fast", "slow"]


def test_diet_categories():
    df = prepare_recipes(_recipes())
    assert list(df["diet_category"]) == ["veg", "veg", "vegan", "non-veg", "veg", "vegan"]


def test_zero_match_recipes_are_excluded():
    df = prepare_recipes(_recipes())
    result = recommend_recipes(df, ["zucchini"], None, None, None, 10)
    assert result.empty


def test_empty_ingredient_input_returns_nothing():
    df = prepare_recipes(_recipes())
    assert recommend_recipes(df, ["", "  "], None, None, None, 10).empty


def test_ranking_and_dedupe_before_limit():
    df = prepare_recipes(_recipes())
    result = recommend_recipes(df, ["potatoes", "milk", "garlic"], None, None, None, 2)
    # Potato Soup appears twice. The copy with more matches (it includes garlic) ranks first.
    # Match count is the primary sort key, so the healthier copy with fewer matches loses.
    assert list(result["recipe_title"]) == ["Potato Soup", "Garlic Bread"]
    assert result.iloc[0]["ingredient_match_count"] == 3
    assert result.iloc[0]["healthiness_score_num"] == 70


def test_limit_returns_unique_titles_up_to_k():
    df = prepare_recipes(_recipes())
    result = recommend_recipes(df, ["potatoes", "milk", "garlic", "beef"], None, None, None, 3)
    assert result["recipe_title"].is_unique
    assert len(result) == 3


def test_diet_speed_and_category_filters():
    df = prepare_recipes(_recipes())
    result = recommend_recipes(df, ["potatoes"], "non-veg", "slow", "main", 5)
    assert list(result["recipe_title"]) == ["Beef Stew"]


def test_category_is_literal_not_regex():
    df = prepare_recipes(_recipes())
    # A bare "(" would be an invalid regex. It should simply match nothing.
    assert recommend_recipes(df, ["potatoes"], None, None, "(", 5).empty
