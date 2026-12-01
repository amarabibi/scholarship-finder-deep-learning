from src.data.loader import load_scholarships
from src.prediction.recommender import rank_scholarships

def main():
    scholarships = load_scholarships("data/raw/sample_scholarships.csv")
    student = {
        "country": "Pakistan",
        "degree_level": "Undergraduate",
        "field": "Computer Science",
        "gpa": 3.6,
    }
    ranked = rank_scholarships(student, scholarships)
    print("\nTop scholarship matches (demo data):")
    print(ranked[["scholarship_name", "match_score"]].to_string(index=False))

if __name__ == "__main__":
    main()
