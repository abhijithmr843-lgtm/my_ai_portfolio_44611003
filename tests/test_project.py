import sys
import unittest
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import (
    load_default_dataset, validate_dataset, filter_recipes,
    validate_week_plan, ingredient_totals, preflight_check,
    candidate_summary, plan_table
)

class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_default_dataset()

    def valid_plan(self):
        days = []
        for day_index, day in enumerate(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]):
            meals = []
            for meal in ["Breakfast","Lunch","Dinner"]:
                options = self.df[self.df.meal_type == meal].reset_index(drop=True)
                # Cycle across options so adjacent days do not repeat.
                recipe = options.iloc[day_index % len(options)]
                meals.append({"meal_type":meal,"recipe_id":recipe.recipe_id})
            days.append({"day":day,"meals":meals})
        return {"days":days,"prep_ahead_tips":["Prep vegetables in advance."]}

    def test_01_sample_dataset_at_least_60_unique(self):
        self.assertGreaterEqual(len(self.df), 60)
        self.assertEqual(self.df.recipe_id.nunique(), len(self.df))

    def test_02_all_required_columns_present(self):
        for col in ["recipe_id","recipe_name","meal_type","diet","calories","ingredients","prep_minutes","cuisine"]:
            self.assertIn(col, self.df.columns)

    def test_03_all_three_meal_types_present(self):
        self.assertEqual(set(self.df.meal_type), {"Breakfast","Lunch","Dinner"})

    def test_04_vegetarian_includes_vegan(self):
        out = filter_recipes(self.df, diet="Veg")
        self.assertTrue(set(out.diet).issubset({"Veg","Vegan"}))
        self.assertGreater(len(out), 0)

    def test_05_vegan_is_strict(self):
        out = filter_recipes(self.df, diet="Vegan")
        self.assertTrue((out.diet == "Vegan").all())

    def test_06_nonveg_is_strict(self):
        out = filter_recipes(self.df, diet="Non-veg")
        self.assertTrue((out.diet == "Non-veg").all())

    def test_07_prep_time_filter(self):
        out = filter_recipes(self.df, max_prep_minutes=20)
        self.assertTrue((out.prep_minutes <= 20).all())

    def test_08_ingredient_exclusion(self):
        out = filter_recipes(self.df, avoid_ingredients=["peanuts"])
        self.assertFalse(out.ingredients.str.contains("peanuts", case=False).any())

    def test_09_impossible_filter_is_empty(self):
        out = filter_recipes(self.df, cuisine="not-a-cuisine", max_prep_minutes=1)
        self.assertTrue(out.empty)

    def test_10_duplicate_ids_rejected(self):
        records = self.df.to_dict("records")
        records.append(records[0])
        with self.assertRaises(ValueError):
            validate_dataset(records)

    def test_11_missing_column_rejected(self):
        records = self.df.drop(columns=["ingredients"]).to_dict("records")
        with self.assertRaises(ValueError):
            validate_dataset(records)

    def test_12_unknown_recipe_id_rejected(self):
        plan = self.valid_plan()
        plan["days"][0]["meals"][0]["recipe_id"] = "FAKE_ID"
        self.assertTrue(any("unknown" in e for e in validate_week_plan(plan, self.df)))

    def test_13_daily_calorie_limit_enforced(self):
        plan = self.valid_plan()
        self.assertTrue(validate_week_plan(plan, self.df, calorie_limit=300))

    def test_14_consecutive_repeat_rejected(self):
        plan = self.valid_plan()
        plan["days"][1]["meals"][0]["recipe_id"] = plan["days"][0]["meals"][0]["recipe_id"]
        self.assertTrue(any("consecutive" in e for e in validate_week_plan(plan, self.df)))

    def test_15_wrong_meal_type_rejected(self):
        plan = self.valid_plan()
        plan["days"][0]["meals"][0]["meal_type"] = "Lunch"
        self.assertTrue(validate_week_plan(plan, self.df))

    def test_16_grocery_totals_have_expected_columns(self):
        plan = self.valid_plan()
        grocery = ingredient_totals(plan, self.df)
        self.assertEqual(list(grocery.columns), ["ingredient","quantity","unit"])
        self.assertGreater(len(grocery), 0)

    def test_17_plan_table_contains_21_meals(self):
        table = plan_table(self.valid_plan(), self.df)
        self.assertEqual(len(table), 21)

    def test_18_preflight_reports_insufficient_candidates(self):
        small = self.df[self.df.meal_type == "Breakfast"].head(1)
        problems = preflight_check(small, 2000)
        self.assertTrue(any("lunch" in p.lower() for p in problems))

if __name__ == "__main__":
    unittest.main(verbosity=2)
