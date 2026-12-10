# Recipe Recommendation System

Suggests recipes from the ingredients you have, filtered by diet, cooking speed, and food category.

The project has two front ends that share one recommendation engine:

| File | What it is |
|---|---|
| `streamlit_app.py` | Interactive web app. Start here. |
| `bda_recommendation_system.ipynb` | PySpark notebook. Runs the same ranking on Spark, plus an ALS experiment. |
| `recipe_engine.py` | Shared logic: parsing, ingredient normalization, filters, scoring, ranking. Both front ends import it, so they always agree. |
| `tests/test_recipe_engine.py` | Unit tests for the shared engine. |

## The dataset

The app and the notebook use the Kaggle dataset
[`wafaaelhusseini/extended-recipes-dataset-64k-dishes`](https://www.kaggle.com/datasets/wafaaelhusseini/extended-recipes-dataset-64k-dishes).
It is about 300 MB, so it is **not stored in this repository**. Choose one of these options:

1. **Automatic download (default).** Install `kagglehub` and set up Kaggle credentials,
   either `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables or `~/.kaggle/kaggle.json`.
   The app and notebook download the dataset on first run.
2. **Manual download.** Download `recipes_extended.csv` from the Kaggle page and place it in the
   repository root, next to `streamlit_app.py`. The app then skips the download.

The CSV has 62,126 recipes and 38 columns. The app reads `ingredients_raw`, `category`, `is_vegan`,
`is_vegetarian`, `fast_hits`, `medium_hits`, `slow_hits`, `healthiness_score`, and `directions_text`.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run the app

```bash
streamlit run streamlit_app.py
```

The app opens in your browser. Enter ingredients, choose filters, and click **Get Recommendations**.

### Run the notebook

The notebook needs Java 17 or newer, because PySpark runs on the JVM.

```bash
pip install -r requirements-notebook.txt
jupyter lab bda_recommendation_system.ipynb
```

Run it from the repository root. The notebook imports `recipe_engine.py` from there.

### Run the tests

```bash
pip install pytest
pytest
```

The tests use small hand-written recipes, so they do not need the dataset.

## How recommendations work

1. **Filters.** Diet (`vegan`, `veg`, `non-veg`) and cook speed (`fast`, `moderate`, `slow`) must match exactly.
   Category is a case-insensitive text match. Leave a filter blank to skip it.
2. **Ingredient matching.** Each ingredient string is reduced to its name tokens. Quantities, units,
   parentheticals, and preparation words are removed, and simple plurals are singularized.
   `"2 ⅔ cups evaporated milk"` becomes `evaporated milk`, and `"3 tomatoes, diced"` becomes `tomato`.
   A typed ingredient matches a recipe ingredient when every one of its tokens appears in it.
   Matching is never substring-based: `egg` does not match `eggplant`, and `milk` does not match `buttermilk`.
3. **Score.** Each recipe's score is the number of your ingredients it matches. Each ingredient counts once,
   even if you type it twice. Recipes with score 0 are dropped, so at least one ingredient must match.
4. **Ranking.** Sort by score (highest first), then health score (highest first), then title.
5. **De-duplication.** Keep one row per recipe title, the best-ranked one. This happens before the
   result limit, so you always get up to *k* unique recipes.
6. **Cook speed.** Each recipe's speed is whichever of `fast_hits`, `medium_hits`, or `slow_hits` is highest.
   Ties go to fast, then moderate, then slow.

Aliases: `vegetarian` means `veg`, `nonveg` and `non_veg` mean `non-veg`, and `medium` means `moderate`.

## Known limitations

- **ALS is an experiment, not the recommender.** The notebook's ALS section trains on randomly generated
  ratings, so it learns nothing useful. Its RMSE (about 1.42) is what you get by predicting the mean of
  uniform random ratings. The interactive recommendations come from the rule-based engine above.
- **`veg` excludes vegan recipes.** Diet is an exact match, so choosing `veg` returns only `veg` recipes
  and not `vegan` ones. Change `recommend_recipes` if you want vegan recipes included.
- **Token matching is coarse.** `pepper` also matches `red pepper flakes`, because all of its tokens appear
  in that ingredient. Plural stemming is simple, so `cookie` and `cookies` may not match each other.
- **Ingredient quantities are ignored**, and so are substitutions and cooking steps.
- **Notebook outputs.** Outputs saved in the notebook from an earlier run still contain a local
  username path and machine name. Clear them before publishing the repository publicly
  (`Kernel` → `Restart Kernel and Clear All Outputs` in Jupyter).

## Repository layout

```
streamlit_app.py                 Streamlit UI
recipe_engine.py                 Shared parsing, matching, scoring, and ranking
bda_recommendation_system.ipynb  PySpark notebook (same ranking, plus ALS experiment)
tests/test_recipe_engine.py      Unit tests for recipe_engine.py
requirements.txt                 App dependencies
requirements-notebook.txt        Notebook dependencies (includes requirements.txt)
```

## Tested with

- Streamlit 1.68.0 (app loaded, returned results, and handled empty and odd input, verified headlessly)
- pandas 3.0 and 3.1
- PySpark 4.3.0 on Python 3.11 (every changed notebook cell ran end to end, and its ranking matched the app on six input sets)
