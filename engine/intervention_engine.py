from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer


# Compatibility patch: saved pipelines were trained with scikit-learn 1.3.x.
# In newer environments, unpickled SimpleImputer objects may miss _fill_dtype.
_ORIGINAL_SIMPLE_IMPUTER_TRANSFORM = SimpleImputer.transform


def _patched_simple_imputer_transform(self, X):
    if not hasattr(self, "_fill_dtype") and hasattr(self, "_fit_dtype"):
        self._fill_dtype = self._fit_dtype
    return _ORIGINAL_SIMPLE_IMPUTER_TRANSFORM(self, X)


SimpleImputer.transform = _patched_simple_imputer_transform


@dataclass
class EnginePaths:
    project_root: Path
    models_dir: Path
    rules_path: Path
    feature_metadata_path: Path


class HybridEngine:
    """
    Hybrid mental-health intervention engine.

    What it does:
    1. Accepts a student's original questionnaire/lifestyle inputs.
    2. Recreates the engineered features used during training.
    3. Runs the trained binary and multiclass pipelines.
    4. Generates personalized micro-intervention recommendations.
    5. Returns a structured result suitable for notebooks, demos, or a simple app.
    """

    def __init__(
        self,
        project_root: Optional[Union[str, Path]] = None,
        binary_pipeline_name: str = "binary_complete_pipeline.pkl",
        multiclass_pipeline_name: str = "multiclass_complete_pipeline.pkl",
    ) -> None:
        self.paths = self._resolve_paths(project_root)
        self.rules = self._load_rules()
        self.feature_metadata = self._load_feature_metadata()
        self.binary_pipeline = self._patch_loaded_estimator(joblib.load(self.paths.models_dir / binary_pipeline_name))
        self.multiclass_pipeline = self._patch_loaded_estimator(joblib.load(self.paths.models_dir / multiclass_pipeline_name))
        self.expected_columns = list(self.binary_pipeline.feature_names_in_)


    def _patch_loaded_estimator(self, estimator: Any) -> Any:
        """Patch older scikit-learn objects so saved models remain runnable in newer environments."""
        if hasattr(estimator, "steps"):
            for _, step in estimator.steps:
                self._patch_loaded_estimator(step)
        if hasattr(estimator, "transformers"):
            for _, transformer, _ in estimator.transformers:
                if transformer not in ("drop", "passthrough"):
                    self._patch_loaded_estimator(transformer)
        if estimator.__class__.__name__ == "DecisionTreeClassifier" and not hasattr(estimator, "monotonic_cst"):
            estimator.monotonic_cst = None
        return estimator

    def _resolve_paths(self, project_root: Optional[Union[str, Path]]) -> EnginePaths:
        base = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
        return EnginePaths(
            project_root=base,
            models_dir=base / "models",
            rules_path=base / "engine" / "rules.json",
            feature_metadata_path=base / "data" / "processed" / "feature_metadata.json",
        )

    def _load_rules(self) -> Dict[str, Any]:
        with open(self.paths.rules_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_feature_metadata(self) -> Dict[str, Any]:
        if self.paths.feature_metadata_path.exists():
            with open(self.paths.feature_metadata_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _to_dataframe(self, student_input: Union[pd.DataFrame, Dict[str, Any]]) -> pd.DataFrame:
        if isinstance(student_input, pd.DataFrame):
            return student_input.copy()
        if isinstance(student_input, dict):
            return pd.DataFrame([student_input])
        raise TypeError("student_input must be a dict or pandas DataFrame")

    def _normalize_categories(self, df: pd.DataFrame) -> pd.DataFrame:
        value_map = {
            "4-6": "4 to 6 hours",
            "4 to 6": "4 to 6 hours",
            "6-8": "6 to 8 hours",
            "6 to 8": "6 to 8 hours",
            "<4": "Less than 4 hours",
            "less than 4": "Less than 4 hours",
            "less than 4 hours": "Less than 4 hours",
            ">8": "More than 8 hours",
            "more than 8": "More than 8 hours",
            "more than 8 hours": "More than 8 hours",
            "<2": "Less than 2 hours",
            "less than 2": "Less than 2 hours",
            "less than 2 hours": "Less than 2 hours",
            "2-4": "2 to 4 hours",
            "2 to 4": "2 to 4 hours",
            "2 to 4 hours": "2 to 4 hours",
            ">6": "More than 6 hours",
            "more than 6": "More than 6 hours",
            "more than 6 hours": "More than 6 hours",
            "1-2": "1 to 2 times",
            "1 to 2": "1 to 2 times",
            "3-5": "3 to 5 times",
            "3 to 5": "3 to 5 times",
            "once": "Once a week",
            "once per week": "Once a week",
            "rarely": "Rarely or never",
            "never social": "Rarely or never",
            "2 to 3 times": "2 to 3 times a week",
            "2-3 times a week": "2 to 3 times a week",
            "yes": "Yes",
            "no": "No",
        }
        categorical_cols = [
            "Sleep_Duration", "Screen_Time", "Physical_Activity", "Social_Interaction",
            "Meal_Regularity", "Help_Seeking", "Preferred_Support", "Gender", "Year_of_Study"
        ]
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: self._canonicalize_value(x, value_map))
        return df

    @staticmethod
    def _canonicalize_value(value: Any, value_map: Dict[str, str]) -> Any:
        if pd.isna(value):
            return value
        text = str(value).strip()
        key = text.lower()
        return value_map.get(key, text)

    def _engineer_features(self, student_input: Union[pd.DataFrame, Dict[str, Any]]) -> pd.DataFrame:
        df = self._to_dataframe(student_input)
        df = self._normalize_categories(df)

        required_original = self.feature_metadata.get(
            "original_features",
            [
                "Age", "Gender", "Year_of_Study", "Sleep_Duration", "Meal_Regularity",
                "Screen_Time", "Physical_Activity", "Social_Interaction", "Help_Seeking", "Preferred_Support"
            ],
        )
        missing = [col for col in required_original if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")

        sleep = df["Sleep_Duration"].astype(str)
        screen = df["Screen_Time"].astype(str)
        physical = df["Physical_Activity"].astype(str)
        social = df["Social_Interaction"].astype(str)

        df["sleep_screen_interaction"] = sleep + "_" + screen
        df["activity_social_interaction"] = physical + "_" + social

        df["poor_sleep_flag"] = sleep.isin(["Less than 4 hours", "4 to 6 hours"]).astype(int)
        df["high_screen_flag"] = screen.isin(["4 to 6 hours", "More than 6 hours"]).astype(int)

        sleep_order = {
            "Less than 4 hours": 0,
            "4 to 6 hours": 1,
            "6 to 8 hours": 2,
            "More than 8 hours": 3,
        }
        activity_order = {
            "Never": 0,
            "1 to 2 times": 1,
            "3 to 5 times": 2,
            "More than 5 times": 3,
        }

        df["sleep_ordinal"] = df["Sleep_Duration"].map(sleep_order).fillna(-1)
        df["physical_ordinal"] = df["Physical_Activity"].map(activity_order).fillna(-1)

        extra_missing = [col for col in self.expected_columns if col not in df.columns]
        if extra_missing:
            raise ValueError(f"Could not create all expected model columns: {extra_missing}")

        return df[self.expected_columns]

    def predict_binary(self, student_input: Union[pd.DataFrame, Dict[str, Any]]) -> Dict[str, Any]:
        X = self._engineer_features(student_input)
        pred = int(self.binary_pipeline.predict(X)[0])
        prob = None
        if hasattr(self.binary_pipeline, "predict_proba"):
            prob = float(self.binary_pipeline.predict_proba(X)[0][1])

        confidence = "Unknown"
        if prob is not None:
            confidence = "High" if prob >= 0.80 else "Medium" if prob >= 0.60 else "Low"

        return {
            "prediction": pred,
            "label": "At-Risk" if pred == 1 else "Not-At-Risk",
            "probability": prob,
            "confidence": confidence,
        }

    def predict_multiclass(self, student_input: Union[pd.DataFrame, Dict[str, Any]]) -> Dict[str, Any]:
        binary = self.predict_binary(student_input)
        if binary["prediction"] == 0:
            return {
                "prediction": 0,
                "label": "Not-At-Risk",
                "severity": "Low",
                "probability": 1.0 - (binary["probability"] or 0.0),
                "confidence": binary["confidence"],
            }

        X = self._engineer_features(student_input)
        pred = int(self.multiclass_pipeline.predict(X)[0])
        severity_map = {1: "Moderate", 2: "High", 3: "Critical"}
        severity = severity_map.get(pred, f"Class_{pred}")

        prob = None
        if hasattr(self.multiclass_pipeline, "predict_proba"):
            proba = self.multiclass_pipeline.predict_proba(X)[0]
            prob = float(max(proba))

        confidence = "Unknown"
        if prob is not None:
            confidence = "High" if prob >= 0.70 else "Medium" if prob >= 0.50 else "Low"

        return {
            "prediction": pred,
            "label": "At-Risk",
            "severity": severity,
            "probability": prob,
            "confidence": confidence,
        }

    def _risk_probability_to_band(self, prob: Optional[float]) -> str:
        if prob is None:
            return "Unknown"
        if prob >= 0.80:
            return "Very High"
        if prob >= 0.60:
            return "High"
        if prob >= 0.40:
            return "Elevated"
        return "Low"

    def _collect_profile_flags(self, student_input: Dict[str, Any]) -> Dict[str, bool]:
        row = self._normalize_categories(pd.DataFrame([student_input])).iloc[0].to_dict()
        sleep = str(row.get("Sleep_Duration", ""))
        screen = str(row.get("Screen_Time", ""))
        physical = str(row.get("Physical_Activity", ""))
        social = str(row.get("Social_Interaction", ""))
        meals = str(row.get("Meal_Regularity", ""))
        help_seek = str(row.get("Help_Seeking", ""))

        return {
            "poor_sleep": sleep in {"Less than 4 hours", "4 to 6 hours"},
            "very_poor_sleep": sleep == "Less than 4 hours",
            "high_screen": screen in {"4 to 6 hours", "More than 6 hours"},
            "very_high_screen": screen == "More than 6 hours",
            "low_activity": physical in {"Never", "1 to 2 times"},
            "no_activity": physical == "Never",
            "low_social": social in {"Rarely or never", "Once a week"},
            "very_low_social": social == "Rarely or never",
            "irregular_meals": meals == "No",
            "not_help_seeking": help_seek == "No",
        }

    def _condition_matches(self, row: Dict[str, Any], flags: Dict[str, bool], condition: Dict[str, Any]) -> bool:
        source = condition.get("source", "field")
        key = condition.get("key")
        operator = condition.get("operator", "eq")
        value = condition.get("value")

        current = flags.get(key) if source == "flag" else row.get(key)

        if operator == "eq":
            return current == value
        if operator == "neq":
            return current != value
        if operator == "in":
            return current in value
        if operator == "not_in":
            return current not in value
        if operator == "contains":
            return str(value).lower() in str(current).lower()
        return False

    def _select_rule_objects(self, student_input: Dict[str, Any], severity: str) -> List[Dict[str, Any]]:
        normalized_row = self._normalize_categories(pd.DataFrame([student_input])).iloc[0].to_dict()
        flags = self._collect_profile_flags(normalized_row)
        selected: List[Dict[str, Any]] = []

        rule_bank = self.rules.get("rules", [])
        for rule in rule_bank:
            if severity not in rule.get("severities", []):
                continue
            conditions = rule.get("conditions", [])
            if all(self._condition_matches(normalized_row, flags, cond) for cond in conditions):
                selected.append(rule)

        selected.sort(key=lambda x: (x.get("priority", 99), x.get("id", "")))
        return selected

    def generate_interventions(self, student_input: Union[pd.DataFrame, Dict[str, Any]]) -> List[str]:
        row = self._to_dataframe(student_input).iloc[0].to_dict()
        severity = self.predict_multiclass(row)["severity"]
        detailed = self.generate_detailed_interventions(row, severity)
        return [item["message"] for item in detailed]

    def generate_detailed_interventions(
        self, student_input: Union[pd.DataFrame, Dict[str, Any]], severity: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        row = self._to_dataframe(student_input).iloc[0].to_dict()
        severity = severity or self.predict_multiclass(row)["severity"]
        normalized_row = self._normalize_categories(pd.DataFrame([row])).iloc[0].to_dict()
        preferred_support = normalized_row.get("Preferred_Support", "Talking to someone")

        selected_rules = self._select_rule_objects(normalized_row, severity)
        interventions: List[Dict[str, Any]] = []
        seen_messages = set()

        for rule in selected_rules:
            support_variants = rule.get("support_adaptations", {})
            extra_support_tip = support_variants.get(preferred_support)

            for rec in rule.get("recommendations", []):
                if rec in seen_messages:
                    continue
                item = {
                    "rule_id": rule.get("id"),
                    "category": rule.get("category"),
                    "priority": rule.get("priority"),
                    "title": rule.get("title"),
                    "message": rec,
                    "why": rule.get("rationale"),
                }
                if extra_support_tip:
                    item["support_channel_tip"] = extra_support_tip
                interventions.append(item)
                seen_messages.add(rec)

        return interventions[:10]

    def build_explanation(self, student_input: Union[pd.DataFrame, Dict[str, Any]]) -> Dict[str, Any]:
        row = self._normalize_categories(self._to_dataframe(student_input)).iloc[0].to_dict()
        risk_factors: List[str] = []
        protective_factors: List[str] = []

        sleep = str(row.get("Sleep_Duration", ""))
        screen = str(row.get("Screen_Time", ""))
        physical = str(row.get("Physical_Activity", ""))
        social = str(row.get("Social_Interaction", ""))
        meal = str(row.get("Meal_Regularity", ""))
        help_seek = str(row.get("Help_Seeking", ""))

        if sleep in {"Less than 4 hours", "4 to 6 hours"}:
            risk_factors.append(f"Short sleep duration ({sleep})")
        else:
            protective_factors.append(f"More stable sleep duration ({sleep})")

        if screen in {"4 to 6 hours", "More than 6 hours"}:
            risk_factors.append(f"High screen exposure ({screen})")
        else:
            protective_factors.append(f"Lower screen exposure ({screen})")

        if physical in {"Never", "1 to 2 times"}:
            risk_factors.append(f"Low physical activity ({physical})")
        else:
            protective_factors.append(f"Better physical activity pattern ({physical})")

        if social in {"Rarely or never", "Once a week"}:
            risk_factors.append(f"Lower social interaction ({social})")
        else:
            protective_factors.append(f"More regular social interaction ({social})")

        if meal == "No":
            risk_factors.append("Irregular meal pattern")
        else:
            protective_factors.append("Regular meal pattern")

        if help_seek == "No":
            risk_factors.append("Not currently seeking support")
        else:
            protective_factors.append("Open to seeking support")

        return {
            "risk_factors": risk_factors,
            "protective_factors": protective_factors,
            "recommendation_focus": [
                "sleep regulation" if any("sleep" in x.lower() for x in risk_factors) else None,
                "screen-time management" if any("screen" in x.lower() for x in risk_factors) else None,
                "activity and social routine" if any("physical" in x.lower() or "social" in x.lower() for x in risk_factors) else None,
                "meal regularity" if any("meal" in x.lower() for x in risk_factors) else None,
                "support seeking" if any("support" in x.lower() for x in risk_factors) else None,
            ],
        }

    def analyze_student(self, student_input: Union[pd.DataFrame, Dict[str, Any]]) -> Dict[str, Any]:
        normalized_row = self._normalize_categories(self._to_dataframe(student_input)).iloc[0].to_dict()
        binary = self.predict_binary(normalized_row)
        multi = self.predict_multiclass(normalized_row)
        explanation = self.build_explanation(normalized_row)
        explanation["recommendation_focus"] = [x for x in explanation["recommendation_focus"] if x]
        detailed_interventions = self.generate_detailed_interventions(normalized_row, multi["severity"])

        return {
            "timestamp": datetime.now().isoformat(),
            "student_profile": normalized_row,
            "binary_classification": binary,
            "multiclass_classification": multi,
            "risk_band": self._risk_probability_to_band(binary.get("probability")),
            "interventions": [item["message"] for item in detailed_interventions],
            "detailed_interventions": detailed_interventions,
            "explanation": explanation,
            "summary": self._build_summary(binary, multi, explanation),
        }

    def predict_proba(self, student_input: Union[pd.DataFrame, Dict[str, Any]]) -> Dict[str, Any]:
        return self.analyze_student(student_input)

    def _build_summary(self, binary: Dict[str, Any], multi: Dict[str, Any], explanation: Dict[str, Any]) -> str:
        top_factors = ", ".join(explanation.get("risk_factors", [])[:3])

        if binary["label"] == "Not-At-Risk":
            if top_factors:
                return (
                    "The student is currently predicted as not at risk. Preventive well-being guidance is still suggested, "
                    f"especially around: {top_factors}."
                )
            return "The student is currently predicted as not at risk, with preventive suggestions recommended to maintain healthy routines."

        if multi["severity"] == "Moderate":
            return (
                "The student is predicted as at risk with moderate severity. Early self-management and timely social or academic support are recommended, "
                f"especially because of: {top_factors}."
            )
        if multi["severity"] == "High":
            return (
                "The student is predicted as at risk with high severity. Stronger support, closer monitoring, and referral to counseling should be considered, "
                f"especially because of: {top_factors}."
            )
        return (
            "The student is predicted as at risk with critical severity. Immediate help-seeking and urgent follow-up are strongly recommended, "
            f"especially because of: {top_factors}."
        )


MicroInterventionEngine = HybridEngine
