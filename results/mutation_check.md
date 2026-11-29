# Scorer Mutation Check Report

Evaluated against all **120** samples (**1080** questions) in `samples.json`.

- **Perfect answer set** scores **100.00%** plain and **100.00%** weighted (`0` errors).
- **Every single mutated answer** (`120/120` per suite) is caught as wrong by `evaluate/score.py`.
- **Severity weighting verified:** Critical mutations (`3x`) reduce weighted accuracy by **13.04 pp** vs. **4.35 pp** for the minor category mutation (`1x`) at identical plain accuracy.

| Answer Set / Mutation | Severity (Weight) | Mutated Items | Caught Wrong | Plain Accuracy | Weighted Accuracy | Weighted Drop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Perfect Ground Truth** | - | 0 | 0 | 100.00% | 100.00% | -0.00 pp |
| **Wrong Income Digit** | critical (3x) | 120 | 120 | 88.89% | 86.96% | -13.04 pp |
| **Flipped Signature Yes/No** | critical (3x) | 120 | 120 | 88.89% | 86.96% | -13.04 pp |
| **Wrong Application Date** | critical (3x) | 120 | 120 | 88.89% | 86.96% | -13.04 pp |
| **Missing Checkbox** | critical (3x) | 120 | 120 | 88.89% | 86.96% | -13.04 pp |
| **Random Wrong Category** | minor (1x) | 120 | 120 | 88.89% | 95.65% | -4.35 pp |

