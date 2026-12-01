from src.prediction.recommender import rank_scholarships
import pandas as pd

def test_matching_scholarship_ranks_first():
    data = pd.DataFrame([
        {"scholarship_name": "Match", "country": "Pakistan",
         "degree_level": "Undergraduate", "field": "Computer Science",
         "minimum_gpa": 3.0},
        {"scholarship_name": "Other", "country": "India",
         "degree_level": "Masters", "field": "Biology",
         "minimum_gpa": 3.5},
    ])
    student = {"country": "Pakistan", "degree_level": "Undergraduate",
               "field": "Computer Science", "gpa": 3.6}
    result = rank_scholarships(student, data)
    assert result.iloc[0]["scholarship_name"] == "Match"
