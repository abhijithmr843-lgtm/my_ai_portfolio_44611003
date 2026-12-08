# NourishAI — Weekly Meal Planner & Grocery List

AI-32 Generative AI mini-project for T.I.M.E. Placement Training.

## Problem and dataset source
The app creates a 7-day plan with breakfast, lunch and dinner, then consolidates ingredients into a weekly grocery list. The included sample dataset is based on the 108-row `recipes.csv` supplied for this project. It contains the required recipe columns and an additional `cuisine` field used for cuisine filtering. Cuisine labels were inferred from recipe names and ingredient descriptions where the uploaded file did not provide them; review these labels before treating them as authoritative.

The assignment requires at least 60 recipes. The included dataset contains **108** records with unique IDs. Both `data/recipes.csv` (assignment format) and `data/dataset.json` (student-guide compatibility) are included. The app accepts CSV and JSON uploads.

## AI workflow
1. Load and validate CSV/JSON into a Pandas DataFrame.
2. Groq extracts preferences as strict JSON from the user's natural-language request.
3. Streamlit forms retain preferences across reruns and let the user edit them.
4. Pandas filters the recipe data before the second AI call.
5. Groq receives only filtered recipe rows and returns recipe IDs for 21 meal slots.
6. Python validates day order, meal types, candidate IDs, repeat rules and daily calorie totals. Invalid plans are re-prompted once; invalid output is never displayed.
7. Pandas/Python aggregates ingredient quantities by ingredient and unit; grocery CSV is downloadable.

## Model used
`openai/gpt-oss-20b` via Groq API.

## Run locally
```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Create `.streamlit/secrets.toml`:
```toml
GROQ_API_KEY = "your_groq_api_key_here"
```
Then:
```bash
streamlit run app.py
```

## Run automated tests
```bash
python -m unittest discover -s tests -v
```
The test suite is designed to test the deterministic validation and Pandas logic. Actual Groq integration tests must be performed with a valid API key and recorded in `test-log.md`.

## Prompt improvement and re-test
The plan-generation prompt was tightened to state that the calorie limit is the total for all three meals, prohibit adjacent-day repeats, and require an explicit error if the filtered candidates cannot satisfy the request. Live re-test result: pending.

## Responsible AI checks
- This tool is not medical diet advice.
- Nutrition values are estimates; users should verify ingredients, allergens and dietary suitability.
- Vegan plans are restricted to recipes marked Vegan.
- No personal or confidential data should be uploaded.
- Python validates recipe IDs and all hard constraints; the AI does not calculate grocery totals.

## Submission status
- [x] `app.py`, `requirements.txt`, `generate_data.py`
- [x] Sample CSV in `data/` and JSON compatibility dataset
- [x] `prompts/prompts.md`, `.env.example`, `.gitignore`
- [x] Automated test suite and honest test log template
- [ ] Complete 10 live input tests and record Pass/Fail
- [ ] Push repository to GitHub (exclude `.streamlit/secrets.toml`)
- [ ] Deploy to Streamlit Community Cloud and add the live URL here

**Live app link:** https://myaiportfolio44611003-64od8iq7zr9jvpaozd7nk4.streamlit.app/
