import pandas as pd

def load_scholarships(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"scholarship_name", "country", "degree_level", "field", "minimum_gpa"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return data
