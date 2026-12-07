# Test Log — AI-32 Weekly Meal Planner

Automated tests were run with `python -m unittest discover -s tests -v` in the build environment: **18 passed, 0 failed**.
The automated tests cover dataset validation, diet and ingredient filters, preparation time,
plan structure, unknown IDs, daily calorie limits, consecutive-day repeats, and grocery aggregation.
These are deterministic Python tests; they do not replace the 10 required end-to-end Groq/UI input tests below.

| Test # | Input / Scenario | Expected Result | Actual Result | Status |
|---|---|---|---|---|
| 1 | Load included sample dataset | At least 60 rows and unique IDs | Pending live run | Not run |
| 2 | Vegetarian plan | Veg and Vegan recipes only | Pending Groq run | Not run |
| 3 | Vegan plan | Vegan recipes only | Pending Groq run | Not run |
| 4 | Non-vegetarian plan | Non-veg recipes only | Pending Groq run | Not run |
| 5 | Prep time <= 20 minutes | All candidates meet prep limit | Pending live run | Not run |
| 6 | Exclude peanuts | No candidate ingredient contains peanuts | Pending live run | Not run |
| 7 | Impossible cuisine and prep filters | Clear infeasibility message; no AI plan | Pending live run | Not run |
| 8 | Daily limit of 300 kcal | Reject infeasible plan | Pending live run | Not run |
| 9 | AI returns an unknown recipe ID | Python rejects it and retries once | Pending Groq run | Not run |
| 10 | AI returns a repeated adjacent-day recipe | Python rejects it and retries once | Pending Groq run | Not run |

## Prompt improvement and re-test
**Improvement:** The weekly-plan prompt explicitly states that the daily calorie limit applies to all three meals combined, prohibits consecutive-day repeats, and requires an explicit JSON error when the candidate set cannot satisfy the constraints.

**Re-test:** Pending a live Groq API run. Record the observed result after testing; do not mark unrun tests as passed.
