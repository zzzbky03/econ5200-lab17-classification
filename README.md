# Classification: Ranking Is Not Calibration

## Objective
I wanted to show that a model can rank loans well but still give wrong probabilities.

## Methodology
- Simulated 8,000 loans with a known default model (13.3% default)
- Fit a logistic regression and a random forest and checked them with AUC, Brier score and a reliability diagram
- Trained the forest again on a balanced sample (50% defaults)
- Fixed the balanced forest with Platt scaling on held-out rows
- Compared the cost of the rule t = 1/9 before and after the fix (a missed default costs 8 times a false alarm)
- Wrote my own expected calibration error function and put it in `src/classify_tools.py`

## Key Findings
- The two models had similar AUCs (0.8389 and 0.8232), but the forest's predictions never went above 0.735
- The balanced forest had AUC 0.8249, but its mean prediction was 38.8% when the real rate was 13.3%
- Platt scaling lowered the Brier score from 0.1710 to 0.0930 and did not change AUC
- At t = 1/9 the raw probabilities cost 791.7 per 1,000 decisions and the fixed ones cost 508.3
- My calibration error was 0.2613 before the fix and 0.0242 after
- AUC only looks at the order, so it can't tell if the probabilities are right
