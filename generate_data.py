"""Validate and refresh the JSON copy from data/recipes.csv."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
csv_path = ROOT / "data" / "recipes.csv"
json_path = ROOT / "data" / "dataset.json"
df = pd.read_csv(csv_path)
required = {"recipe_id","recipe_name","meal_type","diet","calories","ingredients","prep_minutes","cuisine"}
missing = required - set(df.columns)
if missing:
    raise SystemExit(f"Missing columns: {sorted(missing)}")
if len(df) < 60 or df.recipe_id.nunique() != len(df):
    raise SystemExit("Dataset must contain at least 60 rows and unique recipe IDs.")
json_path.write_text(df.to_json(orient="records", indent=2, force_ascii=False), encoding="utf-8")
print(f"Success: validated {len(df)} unique recipes and refreshed data/dataset.json")
