import pandas as pd
from pathlib import Path

BASE_PATH = Path(r"C:\Users\HP\OneDrive\Desktop\suresh\Workout_Recommender_System\Main_Code")
CSV_PATH = BASE_PATH / "all_workouts_fixed.csv"

df = pd.read_csv(CSV_PATH)
df['body_group'] = df['body_group'].astype(str).str.lower().str.strip()
body_groups = sorted(df["body_group"].unique().tolist())
print("Your exact body_groups:", body_groups)