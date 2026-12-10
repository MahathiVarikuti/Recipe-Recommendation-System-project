from pathlib import Path

import pandas as pd
import streamlit as st

from recipe_engine import prepare_recipes, recommend_recipes


DATASET_NAME = "wafaaelhusseini/extended-recipes-dataset-64k-dishes"
CSV_NAME = "recipes_extended.csv"

st.set_page_config(
    page_title="Recipe Recommendation System",
    page_icon="🍲",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_recipes() -> pd.DataFrame:
    """Load the dataset from the repo folder, or download it with kagglehub."""
    local_csv = Path(__file__).parent / CSV_NAME

    if local_csv.exists():
        csv_path = local_csv
    else:
        import kagglehub  # only needed when the CSV is not present locally

        kaggle_dir = Path(kagglehub.dataset_download(DATASET_NAME))
        csv_path = kaggle_dir / CSV_NAME

    raw = pd.read_csv(csv_path, low_memory=False)
    return prepare_recipes(raw)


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
        "How many recipes do you want? (default 5):",
        min_value=1,
        max_value=50,
        value=5,
        step=1,
    )

    generate = st.button("Get Recommendations", type="primary", width="stretch")

if generate:
    recs = recommend_recipes(
        df=recipes_df,
        available_ingredients=ingredients_text.split(","),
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
            width="stretch",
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
