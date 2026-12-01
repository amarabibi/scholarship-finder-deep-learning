import pandas as pd
from src.preprocessing.features import normalize_text

def rank_scholarships(student: dict, scholarships: pd.DataFrame) -> pd.DataFrame:
    """Transparent demo ranking; this is not a legal eligibility decision."""
    ranked = scholarships.copy()
    country = normalize_text(student.get("country", ""))
    degree = normalize_text(student.get("degree_level", ""))
    field = normalize_text(student.get("field", ""))
    gpa = float(student.get("gpa", 0))

    ranked["match_score"] = 0.0
    ranked.loc[ranked["country"].map(normalize_text) == country, "match_score"] += 35
    ranked.loc[ranked["degree_level"].map(normalize_text) == degree, "match_score"] += 30
    ranked.loc[ranked["field"].map(normalize_text) == field, "match_score"] += 25
    ranked.loc[gpa >= ranked["minimum_gpa"], "match_score"] += 10
    return ranked.sort_values("match_score", ascending=False).reset_index(drop=True)
