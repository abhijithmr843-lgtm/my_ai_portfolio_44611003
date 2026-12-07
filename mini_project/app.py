"""
AI-32 | Weekly Meal Planner & Grocery List
Single-file Streamlit application. All filtering, calculations and validation run in Python/Pandas.
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
DEFAULT_CSV = DATA_DIR / "recipes.csv"
DEFAULT_JSON = DATA_DIR / "dataset.json"
MODEL = "openai/gpt-oss-20b"
REQUIRED_COLUMNS = [
    "recipe_id", "recipe_name", "meal_type", "diet",
    "calories", "ingredients", "prep_minutes"
]
OPTIONAL_COLUMNS = ["cuisine"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MEALS = ["Breakfast", "Lunch", "Dinner"]
DIETS = ["Any", "Veg", "Non-veg", "Vegan"]


def infer_cuisine(name: str, ingredients: str) -> str:
    text = f"{name} {ingredients}".lower()
    groups = {
        "South Indian": ["dosa", "idli", "pongal", "sambar", "rasam", "upma", "appam", "avial", "puttu", "poriyal", "curd rice", "lemon rice", "pesarattu", "adai", "ragi"],
        "North Indian": ["paratha", "paneer", "rajma", "chole", "dal", "roti", "naan", "tikka", "korma", "biryani", "pulao", "gobi", "aloo", "palak", "kadhi"],
        "Asian": ["noodle", "hakka", "fried rice", "stir fry", "manchurian", "momos", "tofu"],
        "Continental": ["pasta", "sandwich", "salad", "soup", "omelette", "toast", "pancake", "oat", "smoothie", "wrap", "grilled"],
    }
    for cuisine, keywords in groups.items():
        if any(word in text for word in keywords):
            return cuisine
    return "Indian"


def validate_dataset(data: Any) -> pd.DataFrame:
    if isinstance(data, dict):
        # Permit common wrappers without silently accepting arbitrary structures.
        for key in ("recipes", "data", "items"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list) or not data:
        raise ValueError("The dataset is empty or is not a list of recipe records.")
    df = pd.DataFrame(data)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    df = df.copy()
    for col in ("recipe_id", "recipe_name", "meal_type", "diet", "ingredients"):
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["calories"] = pd.to_numeric(df["calories"], errors="coerce")
    df["prep_minutes"] = pd.to_numeric(df["prep_minutes"], errors="coerce")
    if df[["recipe_id", "recipe_name", "meal_type", "diet", "ingredients"]].eq("").any().any():
        raise ValueError("Every recipe must have an ID, name, meal type, diet and ingredients.")
    if df[["calories", "prep_minutes"]].isna().any().any():
        raise ValueError("Calories and preparation time must be valid numbers.")
    if (df["calories"] <= 0).any() or (df["prep_minutes"] < 0).any():
        raise ValueError("Calories must be positive and preparation time cannot be negative.")
    df["calories"] = df["calories"].astype(int)
    df["prep_minutes"] = df["prep_minutes"].astype(int)
    df["recipe_id"] = df["recipe_id"].astype(str)
    df["meal_type"] = df["meal_type"].str.title()
    df["diet"] = df["diet"].str.casefold().map({"veg": "Veg", "vegetarian": "Veg", "non-veg": "Non-veg", "non veg": "Non-veg", "nonvegetarian": "Non-veg", "vegan": "Vegan"}).fillna(df["diet"])
    if df["recipe_id"].duplicated().any():
        dupes = df.loc[df["recipe_id"].duplicated(), "recipe_id"].tolist()
        raise ValueError("Duplicate recipe IDs found: " + ", ".join(dupes[:5]))
    invalid_meals = sorted(set(df["meal_type"]) - set(MEALS))
    if invalid_meals:
        raise ValueError("Invalid meal_type values: " + ", ".join(invalid_meals))
    invalid_diets = sorted(set(df["diet"]) - {"Veg", "Non-veg", "Vegan"})
    if invalid_diets:
        raise ValueError("Invalid diet values: " + ", ".join(invalid_diets))
    if "cuisine" not in df.columns:
        df["cuisine"] = [
            infer_cuisine(n, i) for n, i in zip(df["recipe_name"], df["ingredients"])
        ]
    else:
        df["cuisine"] = df["cuisine"].fillna("").astype(str).str.strip()
        blank = df["cuisine"].eq("")
        df.loc[blank, "cuisine"] = [
            infer_cuisine(n, i) for n, i in zip(df.loc[blank, "recipe_name"], df.loc[blank, "ingredients"])
        ]
    return df.reset_index(drop=True)


def load_dataset_file(file_obj, filename: str | None = None) -> pd.DataFrame:
    name = (filename or getattr(file_obj, "name", "")).lower()
    if name.endswith(".csv"):
        raw = pd.read_csv(file_obj)
        return validate_dataset(raw.to_dict("records"))
    if name.endswith(".json"):
        raw = json.load(file_obj)
        return validate_dataset(raw)
    raise ValueError("Please upload a CSV or JSON recipe dataset.")


def load_default_dataset() -> pd.DataFrame:
    if DEFAULT_CSV.exists():
        return validate_dataset(pd.read_csv(DEFAULT_CSV).to_dict("records"))
    if DEFAULT_JSON.exists():
        return validate_dataset(json.loads(DEFAULT_JSON.read_text(encoding="utf-8")))
    raise FileNotFoundError("The sample dataset is missing from the data folder.")


def filter_recipes(
    df: pd.DataFrame,
    diet: str = "Any",
    cuisine: str = "Any",
    max_prep_minutes: int | None = None,
    avoid_ingredients: list[str] | None = None,
) -> pd.DataFrame:
    result = df.copy()
    if diet == "Veg":
        # Vegetarian includes vegan recipes; vegan remains a stricter separate choice.
        result = result[result["diet"].isin(["Veg", "Vegan"])]
    elif diet in ("Non-veg", "Vegan"):
        result = result[result["diet"] == diet]
    if cuisine not in (None, "", "Any"):
        result = result[result["cuisine"].astype(str).str.casefold() == str(cuisine).casefold()]
    if max_prep_minutes is not None:
        result = result[result["prep_minutes"] <= int(max_prep_minutes)]
    for ingredient in avoid_ingredients or []:
        token = str(ingredient).strip()
        if token:
            result = result[~result["ingredients"].astype(str).str.contains(re.escape(token), case=False, na=False)]
    return result.reset_index(drop=True)


def parse_json_response(content: str) -> dict:
    text = (content or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("The AI response must be a JSON object.")
    return result


def extract_preferences(client, request_text: str) -> dict:
    system = """Return only a JSON object with keys diet, cuisine, daily_calorie_limit,
max_prep_minutes, avoid_ingredients. diet must be Any, Veg, Non-veg or Vegan.
Use null for unspecified numeric limits and [] for unspecified exclusions.
Interpret vegetarian as Veg (which includes Vegan options); do not infer allergies.
The calorie limit is the combined total for breakfast, lunch and dinner per day."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": request_text},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    prefs = parse_json_response(response.choices[0].message.content)
    diet = prefs.get("diet", "Any")
    if diet not in DIETS:
        diet = "Any"
    return {
        "diet": diet,
        "cuisine": str(prefs.get("cuisine") or "Any"),
        "daily_calorie_limit": _positive_int_or_none(prefs.get("daily_calorie_limit")),
        "max_prep_minutes": _positive_int_or_none(prefs.get("max_prep_minutes")),
        "avoid_ingredients": _string_list(prefs.get("avoid_ingredients")),
    }


def _positive_int_or_none(value):
    if value in (None, "", 0, "0"):
        return None
    try:
        n = int(value)
        return n if n > 0 else None
    except (TypeError, ValueError):
        return None


def _string_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    return []


def candidate_summary(df: pd.DataFrame) -> dict:
    return {
        meal: int((df["meal_type"] == meal).sum())
        for meal in MEALS
    }


def preflight_check(candidates: pd.DataFrame, calorie_limit: int | None = None) -> list[str]:
    counts = candidate_summary(candidates)
    problems = []
    for meal, count in counts.items():
        if count < 2:
            problems.append(f"Only {count} {meal.lower()} option(s) remain; at least 2 are needed to avoid adjacent-day repeats.")
    if all(count > 0 for count in counts.values()) and calorie_limit:
        minimum = sum(int(candidates.loc[candidates.meal_type == meal, "calories"].min()) for meal in MEALS)
        if minimum > int(calorie_limit):
            problems.append(f"The lowest possible daily total is {minimum} kcal, above your {calorie_limit} kcal limit.")
    return problems


def build_plan_prompt(candidates: pd.DataFrame, prefs: dict, previous_errors: list[str] | None = None) -> tuple[str, str]:
    # Send only the fields needed by the model, and only already-filtered rows.
    rows = candidates[["recipe_id", "recipe_name", "meal_type", "diet", "calories", "prep_minutes"]].to_dict("records")
    system = """You are a careful weekly meal planner. Return ONLY a JSON object:
{"days":[{"day":"Monday","meals":[{"meal_type":"Breakfast","recipe_id":"ID"}]}],
"prep_ahead_tips":["..."]}.
Return exactly 7 days Monday-Sunday, each with exactly Breakfast, Lunch and Dinner.
Choose recipe IDs only from the supplied candidate rows, and match the meal_type exactly.
Do not use a recipe twice on the same day. Do not use the same recipe on consecutive days.
The combined calories of all three meals on each day must not exceed daily_calorie_limit.
If impossible, return {"days":[],"prep_ahead_tips":[],"error":"brief reason"}.
Do not invent IDs, recipes, nutrition facts, ingredients or grocery quantities."""
    user = {
        "preferences": prefs,
        "filtered_candidate_recipes": rows,
        "previous_validation_errors_to_correct": previous_errors or [],
    }
    return system, json.dumps(user, ensure_ascii=False)


def generate_week_plan(client, candidates: pd.DataFrame, prefs: dict, max_attempts: int = 2) -> tuple[dict, list[str]]:
    last_errors = []
    for attempt in range(max_attempts):
        system, payload = build_plan_prompt(candidates, prefs, last_errors)
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": payload},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        plan = parse_json_response(response.choices[0].message.content)
        errors = validate_week_plan(plan, candidates, prefs.get("daily_calorie_limit"))
        if not errors:
            return plan, []
        last_errors = errors
    return {}, last_errors


def validate_week_plan(plan: dict, candidates: pd.DataFrame, calorie_limit: int | None = None) -> list[str]:
    if plan.get("error"):
        return [str(plan["error"])]
    days = plan.get("days")
    if not isinstance(days, list) or len(days) != 7:
        return ["The AI response must contain exactly 7 days."]
    lookup = candidates.set_index("recipe_id").to_dict("index")
    allowed = set(lookup)
    used_by_day = []
    errors = []
    for index, day in enumerate(days):
        expected_day = DAYS[index]
        if day.get("day") != expected_day:
            errors.append(f"Day {index + 1} must be {expected_day}.")
        meals = day.get("meals")
        if not isinstance(meals, list) or len(meals) != 3:
            errors.append(f"{expected_day} must contain exactly three meals.")
            used_by_day.append(set())
            continue
        meal_types = [m.get("meal_type") for m in meals]
        if sorted(meal_types) != sorted(MEALS):
            errors.append(f"{expected_day} must contain Breakfast, Lunch and Dinner exactly once.")
        ids = []
        total = 0
        for meal in meals:
            rid = str(meal.get("recipe_id", ""))
            if rid not in allowed:
                errors.append(f"{expected_day} contains unknown or filtered-out recipe ID {rid}.")
                continue
            row = lookup[rid]
            if row["meal_type"] != meal.get("meal_type"):
                errors.append(f"{rid} is not a {meal.get('meal_type')} recipe.")
            ids.append(rid)
            total += int(row["calories"])
        if len(ids) != len(set(ids)):
            errors.append(f"{expected_day} repeats a recipe.")
        if calorie_limit is not None and total > int(calorie_limit):
            errors.append(f"{expected_day} totals {total} kcal, above the {calorie_limit} kcal limit.")
        used_by_day.append(set(ids))
    for i in range(1, len(used_by_day)):
        repeated = used_by_day[i] & used_by_day[i - 1]
        if repeated:
            errors.append(f"Recipe(s) repeated on consecutive days: {', '.join(sorted(repeated))}.")
    return errors


def ingredient_totals(plan: dict, candidates: pd.DataFrame) -> pd.DataFrame:
    lookup = candidates.set_index("recipe_id").to_dict("index")
    totals = defaultdict(float)
    for day in plan.get("days", []):
        for meal in day.get("meals", []):
            row = lookup.get(str(meal.get("recipe_id")))
            if not row:
                continue
            raw = str(row.get("ingredients") or "")
            for item in raw.split(";"):
                parts = item.strip().split(":")
                if len(parts) != 3:
                    continue
                name, qty_text, unit = parts
                try:
                    qty = float(qty_text)
                except (TypeError, ValueError):
                    continue
                if not name.strip() or not unit.strip():
                    continue
                key = (name.strip().casefold(), unit.strip().casefold())
                totals[key] += qty
    rows = [
        {"ingredient": name.title(), "quantity": round(quantity, 2), "unit": unit}
        for (name, unit), quantity in sorted(totals.items())
    ]
    return pd.DataFrame(rows, columns=["ingredient", "quantity", "unit"])


def plan_table(plan: dict, candidates: pd.DataFrame) -> pd.DataFrame:
    lookup = candidates.set_index("recipe_id").to_dict("index")
    rows = []
    for day in plan["days"]:
        daily = 0
        for meal in day["meals"]:
            recipe = lookup[str(meal["recipe_id"])]
            daily += int(recipe["calories"])
            rows.append({
                "Day": day["day"],
                "Meal": meal["meal_type"],
                "Recipe": recipe["recipe_name"],
                "Calories (kcal)": int(recipe["calories"]),
                "Prep (min)": int(recipe["prep_minutes"]),
                "Recipe ID": str(meal["recipe_id"]),
            })
        rows[-1]["Daily total (kcal)"] = daily
    return pd.DataFrame(rows)


def main():
    import streamlit as st
    from groq import Groq

    st.set_page_config(page_title="NourishAI | Weekly Meal Planner", page_icon="🥗", layout="wide")
    st.markdown("""
    <style>
    .block-container{padding-top:1.7rem;padding-bottom:3rem;max-width:1400px}
    [data-testid="stSidebar"]{background:#f6f8f7}
    .hero{padding:1.45rem 1.6rem;border-radius:18px;background:linear-gradient(120deg,#123c32,#23745b);color:white;margin-bottom:1rem}
    .hero h1{color:white;margin:0;font-size:2.1rem}
    .hero p{color:#e4f2ec;margin:.45rem 0 0 0}
    .muted{color:#65736d}
    .small-card{border:1px solid #e2e9e5;border-radius:14px;padding:1rem;background:white}
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="hero"><h1>🥗 NourishAI Weekly Meal Planner</h1><p>Personalized 7-day meal plans • Verified recipe data • Smart grocery consolidation</p></div>', unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### Your recipe library")
        upload = st.file_uploader("Upload recipe dataset", type=["csv", "json"], help="CSV is the assignment format. JSON is also supported.")
        use_sample = st.checkbox("Use the included sample dataset", value=upload is None)
        st.caption("Sample library: 108 recipes across breakfast, lunch and dinner.")
        st.divider()
        st.markdown("### Planning principles")
        st.caption("• Pandas filters the recipe library before AI planning.")
        st.caption("• Python verifies every recipe ID and daily calorie total.")
        st.caption("• Grocery quantities are aggregated from recipe ingredients.")

    try:
        if upload is not None:
            df = load_dataset_file(upload, upload.name)
        elif use_sample:
            df = load_default_dataset()
        else:
            st.info("Upload a CSV or select the included sample dataset to begin.")
            return
    except Exception as exc:
        st.error(f"Dataset could not be loaded: {exc}")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Verified recipes", f"{len(df):,}")
    m2.metric("Breakfast", int((df.meal_type == "Breakfast").sum()))
    m3.metric("Lunch", int((df.meal_type == "Lunch").sum()))
    m4.metric("Dinner", int((df.meal_type == "Dinner").sum()))

    with st.expander("Preview recipe dataset", expanded=False):
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("## Build your week")
    st.write("Describe what you need, extract preferences, review them, then generate a validated plan.")

    if "planner_preferences" not in st.session_state:
        st.session_state.planner_preferences = {
            "diet": "Any", "cuisine": "Any", "daily_calorie_limit": 2200,
            "max_prep_minutes": 60, "avoid_ingredients": []
        }
    if "planner_request" not in st.session_state:
        st.session_state.planner_request = ""

    with st.form("request_form"):
        request_text = st.text_area(
            "Describe your meal plan",
            value=st.session_state.planner_request,
            placeholder="Example: Plan a vegetarian South Indian week under 2,000 kcal per day. Keep recipes under 30 minutes and avoid peanuts.",
            height=105,
        )
        extract_clicked = st.form_submit_button("Understand my request", use_container_width=True)
    if extract_clicked:
        st.session_state.planner_request = request_text
        if not request_text.strip():
            st.warning("Enter a short description first, or set preferences manually below.")
        else:
            api_key = None
            try:
                api_key = st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
            except Exception:
                api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                st.error("Groq API key not found. Add GROQ_API_KEY to .streamlit/secrets.toml.")
            else:
                try:
                    with st.spinner("Understanding your request..."):
                        extracted = extract_preferences(Groq(api_key=api_key), request_text)
                    st.session_state.planner_preferences = extracted
                    st.success("Preferences extracted. Review and edit them below.")
                except Exception as exc:
                    st.error(f"Could not extract preferences: {exc}")

    prefs = st.session_state.planner_preferences
    cuisine_options = ["Any"] + sorted(df["cuisine"].dropna().astype(str).unique().tolist())
    if prefs.get("cuisine") not in cuisine_options:
        prefs["cuisine"] = "Any"

    with st.form("preferences_form"):
        st.markdown("### Review and edit preferences")
        c1, c2 = st.columns(2)
        with c1:
            diet = st.selectbox("Diet", DIETS, index=DIETS.index(prefs.get("diet", "Any")))
            cuisine = st.selectbox("Cuisine", cuisine_options, index=cuisine_options.index(prefs.get("cuisine", "Any")))
            daily_limit = st.number_input("Maximum daily calories (all 3 meals)", min_value=300, max_value=10000, value=int(prefs.get("daily_calorie_limit") or 2200), step=50)
        with c2:
            prep_limit = st.number_input("Maximum preparation time per recipe (minutes)", min_value=0, max_value=600, value=int(prefs.get("max_prep_minutes") or 60), step=5)
            avoid_text = st.text_input("Ingredients to avoid (comma-separated)", value=", ".join(prefs.get("avoid_ingredients", [])))
        generate_clicked = st.form_submit_button("Generate my validated 7-day plan", type="primary", use_container_width=True)

    if generate_clicked:
        prefs = {
            "diet": diet, "cuisine": cuisine,
            "daily_calorie_limit": int(daily_limit),
            "max_prep_minutes": int(prep_limit) if prep_limit > 0 else None,
            "avoid_ingredients": _string_list(avoid_text),
        }
        st.session_state.planner_preferences = prefs
        filtered = filter_recipes(df, diet, cuisine, prefs["max_prep_minutes"], prefs["avoid_ingredients"])
        counts = candidate_summary(filtered)
        st.markdown("### Recipe availability")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Matching recipes", len(filtered))
        c2.metric("Breakfast options", counts["Breakfast"])
        c3.metric("Lunch options", counts["Lunch"])
        c4.metric("Dinner options", counts["Dinner"])
        problems = preflight_check(filtered, prefs["daily_calorie_limit"])
        if problems:
            st.error("Your current filters cannot produce a complete week:")
            for problem in problems:
                st.write(f"• {problem}")
            st.info("Try broadening the cuisine, increasing preparation time, or removing an exclusion. Your preferences remain selected.")
            return
        api_key = None
        try:
            api_key = st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
        except Exception:
            api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            st.error("Groq API key not found. Add GROQ_API_KEY to .streamlit/secrets.toml.")
            return
        try:
            with st.spinner("Groq is selecting recipes from the filtered dataset..."):
                plan, errors = generate_week_plan(Groq(api_key=api_key), filtered, prefs, max_attempts=2)
            if errors:
                st.error("The AI plan did not pass validation after one correction attempt. No unverified plan is displayed.")
                for error in errors:
                    st.write(f"• {error}")
                return
            st.success("Plan verified: 21 meals, valid recipe IDs, meal types, no adjacent-day repeats, and daily calorie limits.")
            table = plan_table(plan, filtered)
            st.markdown("## Your 7-day meal plan")
            st.dataframe(table, use_container_width=True, hide_index=True)
            totals = table.groupby("Day", sort=False)["Calories (kcal)"].sum().reset_index(name="Daily calories")
            st.markdown("### Daily calorie summary")
            st.dataframe(totals, use_container_width=True, hide_index=True)
            tips = plan.get("prep_ahead_tips", [])
            if tips:
                st.markdown("### Prep-ahead tips")
                for tip in tips:
                    st.write(f"• {tip}")
            grocery = ingredient_totals(plan, filtered)
            st.markdown("## Combined grocery list")
            st.dataframe(grocery, use_container_width=True, hide_index=True)
            csv_bytes = grocery.to_csv(index=False).encode("utf-8-sig")
            st.download_button("Download grocery list (CSV)", csv_bytes, "weekly_grocery_list.csv", "text/csv")
            st.download_button("Download meal plan (JSON)", json.dumps(plan, indent=2).encode("utf-8"), "weekly_meal_plan.json", "application/json")
        except json.JSONDecodeError:
            st.error("Groq returned invalid JSON. Please retry; no unverified plan was displayed.")
        except Exception as exc:
            st.error(f"Meal planning failed: {exc}")

    st.divider()
    st.caption("Responsible AI: This tool is for meal-planning support, not medical diet advice. Nutrition values are estimates. Verify ingredients, allergens and dietary suitability before cooking. Do not upload personal or confidential information.")


if __name__ == "__main__":
    main()
