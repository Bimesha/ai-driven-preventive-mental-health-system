import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.intervention_engine import HybridEngine

engine = HybridEngine(project_root=PROJECT_ROOT)

sample = {
    "Age": 22,
    "Gender": "Female",
    "Year_of_Study": "2nd Year",
    "Sleep_Duration": "4 to 6 hours",
    "Meal_Regularity": "Yes",
    "Screen_Time": "4 to 6 hours",
    "Physical_Activity": "1 to 2 times",
    "Social_Interaction": "2 to 3 times a week",
    "Help_Seeking": "No",
    "Preferred_Support": "Short videos"
}

result = engine.analyze_student(sample)
print(json.dumps(result, indent=2))
