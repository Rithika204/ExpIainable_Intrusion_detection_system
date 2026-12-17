# IIoT Intrusion Detection System (v2)

## Setup
    pip install -r requirements.txt

## Run
    streamlit run ids_core.py

## What it does
Dataset tab: upload any network-traffic CSV. Every row gets SAFE or ATTACK, attack type,
severity, how it happens, why it was flagged (SHAP and LIME), and how to prevent it.
If the file has a label column, a Random Forest model is trained on it.

Single input tab: type one record as `name: value` lines. Rules run on any record.
The ML model always runs; missing fields are filled with typical values and a warning is shown.

## Algorithms
- Rule engine: port scan, brute force, SYN flood, ICMP flood, data exfiltration (thresholds from file statistics).
- Random Forest classifier (80 trees, depth 18, balanced class weights): attack vs normal, and attack type.
- Isolation Forest: anomaly detection when the file has no label column.
- SHAP (TreeExplainer): which features pushed the model towards the attack class.
- LIME (tabular): local rules explaining the same row.
- Knowledge base: severity, meaning, how it happens and prevention per attack type.

## Notes
- Models trained before this version have no LIME background sample. Train again to enable LIME.
- The old app.py and train.py were removed because they called functions that do not exist in ids_core.py.

## Command-line evaluation (no dashboard)
    python evaluate.py ML-EdgeIIoT-dataset.csv Attack_type
    python evaluate.py ML-EdgeIIoT-dataset.csv Attack_type --external other_file.csv

Prints the standard metrics, per-class report and confusion matrix, and saves
artifacts/standard_metrics.json. The same dataset always gives the same numbers.

## Version 4 changes
- Training uses stratified sampling (rare attack classes are kept).
- Features are ranked and the top 25 are used by the final Random Forest (lighter and faster).
- Each row explanation shows SHAP and LIME reasons.
- Single input runs the ML model too; missing fields are filled with typical values and a warning is shown.

## Step by step
1. pip install -r requirements.txt
2. python evaluate.py ML-EdgeIIoT-dataset.csv Attack_type      (standard metrics in the terminal)
3. streamlit run ids_core.py                                    (dashboard)
