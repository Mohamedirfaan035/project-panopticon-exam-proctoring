# Project Panopticon: Intelligent Exam Proctoring

A machine learning pipeline that detects suspicious behaviour in online exams while minimising false accusations of innocent students. Built as the capstone project of the Artificial Intelligence Internship at Internship Studio.

## Problem
Existing proctoring software flags students for harmless actions such as sneezing or glancing at the keyboard. A false accusation can damage a student's academic career, so the system must flag a student only when it is highly certain.

## Approach
1. Aligned asynchronous video telemetry (every second) with system events using Pandas merge_asof with a 1-second tolerance.
2. Handled missing sensor data with forward-fill (eye gaze) and interpolation (audio).
3. Engineered 10-second rolling-window features to ignore one-second noise.
4. Trained a class-balanced Random Forest (under 1% of the data is cheating).
5. Used predict_proba to compare the default 0.50 threshold with a strict 0.90 threshold, and evaluated with confusion matrices and a Precision-Recall curve.

## Results (test set: 1,999 rows, 20 cheating cases)
| | Threshold 0.50 | Threshold 0.90 |
|---|---|---|
| Innocent students flagged | 1 | 1 |
| Cheaters caught | 15 | 2 |
| Precision | 93.8% | 66.7% |

The strict threshold did not improve precision on this small test set. Recommendation: no fully automatic accusations; every flagged student should be reviewed by a human.

## Tools
Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Google Colab

## Files
- `AI_Student_code_project.ipynb`: the full notebook with outputs
- `Project_Panopticon_Supporting_Report.pdf`: the project report

## Data
The datasets (video_telemetry.csv and system_events.csv) were provided by Internship Studio as part of the internship and are not included in this repository.

## Author
Mohamed Irfaan A
