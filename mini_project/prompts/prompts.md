# Prompts used by NourishAI

## 1. Preference extraction
System prompt: Extract diet, cuisine, daily combined calorie limit, maximum preparation time, and excluded ingredients. Return only a JSON object. Use the allowed diet values Any, Veg, Non-veg, Vegan. Treat the calorie limit as the combined total for breakfast, lunch and dinner. Do not infer allergies.

## 2. Weekly plan generation
System prompt: Select exactly 7 days (Monday-Sunday), with Breakfast, Lunch and Dinner each day. Use only recipe IDs in the filtered Pandas rows, match meal types, avoid same-day duplicates and consecutive-day repeats, and keep each daily calorie total within the requested cap. Return strict JSON. If impossible, return a JSON error instead of inventing data.

## 3. Validation correction
The application re-sends only the filtered recipe candidates and the exact Python validation errors for one correction attempt. The model must correct its JSON response using only supplied recipe IDs.

## Data minimization
The second prompt receives only recipe_id, recipe_name, meal_type, diet, calories and prep_minutes from the already-filtered rows. Ingredient quantities are not sent to the LLM; Pandas/Python computes the grocery list.
