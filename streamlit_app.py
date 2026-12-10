import ast
from pathlib import Path
from typing import List

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Recipe Recommendation System",
    page_icon="🍲",
    layout="wide",
)


def _to_bool(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _parse_ingredients(value: object) -> List[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []

    text = str(value).strip()
    if not text:
        return []

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(x).strip().lower() for x in parsed if str(x).strip()]
        except (ValueError, SyntaxError):
            pass

    cleaned = text.replace("[", "").replace("]", "").replace('"', "").replace("'", "")
    return [x.strip().lower() for x in cleaned.split(",") if x.strip()]


def _get_cook_speed(row: pd.Series) -> str:
    fast = pd.to_numeric(row.get("fast_hits", 0), errors="coerce")
    moderate = pd.to_numeric(row.get("medium_hits", 0), errors="coerce")
    slow = pd.to_numeric(row.get("slow_hits", 0), errors="coerce")

    scores = {
        "fast": 0 if pd.isna(fast) else int(fast),
        "moderate": 0 if pd.isna(moderate) else int(moderate),
        "slow": 0 if pd.isna(slow) else int(slow),
    }
    return max(scores, key=scores.get)


@st.cache_data(show_spinner=False)
def load_recipes() -> pd.DataFrame:
    local_csv = Path(__file__).parent / "recipes_extended.csv"

    if local_csv.exists():
        csv_path = local_csv
    else:
        import kagglehub

        kaggle_dir = Path(
            kagglehub.dataset_download("wafaaelhusseini/extended-recipes-dataset-64k-dishes")
        )
        csv_path = kaggle_dir / "recipes_extended.csv"

    df = pd.read_csv(csv_path, low_memory=False)

    df["required_ingredients"] = df["ingredients_raw"].apply(_parse_ingredients)
    df["diet_category"] = df.apply(
        lambda row: "vegan"
        if _to_bool(row.get("is_vegan"))
        else ("veg" if _to_bool(row.get("is_vegetarian")) else "non-veg"),
        axis=1,
    )
    df["cook_time_category"] = df.apply(_get_cook_speed, axis=1)
    df["healthiness_score_num"] = pd.to_numeric(df["healthiness_score"], errors="coerce").fillna(0)
    return df


def recommend_recipes(
    df: pd.DataFrame,
    available_ingredients: List[str],
    dietary: str | None,
    cook_speed: str | None,
    food_category: str | None,
    top_k: int,
) -> pd.DataFrame:
    filtered = df.copy()

    if dietary:
        diet_norm = dietary.strip().lower()
        if diet_norm == "vegetarian":
            diet_norm = "veg"
        filtered = filtered[filtered["diet_category"].str.lower() == diet_norm]

    if cook_speed:
        filtered = filtered[filtered["cook_time_category"].str.lower() == cook_speed.strip().lower()]

    if food_category:
        term = food_category.strip().lower()
        filtered = filtered[filtered["category"].fillna("").str.lower().str.contains(term)]

    input_ings = [x.strip().lower() for x in available_ingredients if x.strip()]

    def count_matches(recipe_ings: List[str]) -> int:
        if not input_ings:
            return 0
        return sum(any(user_ing in rec_ing for rec_ing in recipe_ings) for user_ing in input_ings)

    filtered["ingredient_match_count"] = filtered["required_ingredients"].apply(count_matches)
    filtered = filtered[filtered["ingredient_match_count"] > 0]

    filtered = filtered.sort_values(
        by=["ingredient_match_count", "healthiness_score_num", "recipe_title"],
        ascending=[False, False, True],
    )

    # Keep one row per recipe title, preferring healthier duplicates.
    filtered = filtered.drop_duplicates(subset=["recipe_title"], keep="first")

    return filtered.head(max(1, top_k))


st.markdown(
    """
    <style>
    .main-title {
        text-align: center;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
    .sub-title {
        text-align: center;
        color: #64748b;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 12px;
        background: #f8fafc;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">Recipe Recommendation System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Find recipes based on your ingredients, diet, and cooking speed.</div>',
    unsafe_allow_html=True,
)

with st.spinner("Loading recipes..."):
    recipes_df = load_recipes()

with st.container(border=True):
    col1, col2 = st.columns(2)
    with col1:
        ingredients_text = st.text_input(
            "Enter ingredients you have (comma-separated):",
            value="potatoes, milk, garlic",
            placeholder="e.g., potatoes, milk, garlic",
        )
        dietary_input = st.selectbox(
            "Enter diet (vegan / veg / vegetarian / non-veg) or press Enter to skip:",
            options=["", "vegan", "veg", "vegetarian", "non-veg"],
            index=2,
        )
    with col2:
        cook_speed_input = st.selectbox(
            "Enter cook speed (fast / moderate / slow) or press Enter to skip:",
            options=["", "fast", "moderate", "slow"],
            index=1,
        )
        category_input = st.text_input(
            "Enter food category (or press Enter to skip):",
            value="",
            placeholder="e.g., soups, salads, desserts",
        )

    top_k = st.number_input(
        "How many recipes do you want? (default 10):",
        min_value=1,
        max_value=50,
        value=5,
        step=1,
    )

    generate = st.button("Get Recommendations", type="primary", use_container_width=True)

if generate:
    available_ingredients = [x.strip() for x in ingredients_text.split(",") if x.strip()]
    recs = recommend_recipes(
        df=recipes_df,
        available_ingredients=available_ingredients,
        dietary=dietary_input or None,
        cook_speed=cook_speed_input or None,
        food_category=category_input or None,
        top_k=int(top_k),
    )

    st.markdown("### Recommendations")

    if recs.empty:
        st.warning("No matching recipes found. Try relaxing one or more filters.")
    else:
        st.success(f"Found {len(recs)} matching recipe(s).")

        st.dataframe(
            recs[
                [
                    "recipe_title",
                    "category",
                    "diet_category",
                    "cook_time_category",
                    "healthiness_score_num",
                    "ingredient_match_count",
                ]
            ].rename(
                columns={
                    "recipe_title": "Recipe",
                    "category": "Category",
                    "diet_category": "Diet",
                    "cook_time_category": "Cook Speed",
                    "healthiness_score_num": "Health Score",
                    "ingredient_match_count": "Ingredient Matches",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Recipe Details")
        for _, row in recs.iterrows():
            with st.expander(f"{row['recipe_title']} ({row.get('category', 'N/A')})"):
                c1, c2, c3 = st.columns(3)
                c1.metric("Diet", str(row.get("diet_category", "N/A")))
                c2.metric("Cook Speed", str(row.get("cook_time_category", "N/A")))
                c3.metric("Health Score", f"{float(row.get('healthiness_score_num', 0)):.1f}")
                st.write("**Matched ingredients:**", int(row.get("ingredient_match_count", 0)))
                st.write("**Directions:**")
                st.write(str(row.get("directions_text", "No directions available.")))
