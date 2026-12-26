from typing import Optional, List
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None
    currency: Optional[str] = None   # symbol the dashboard shows next to amounts


class ModelInfoResponse(BaseModel):
    model_version: str
    model_file: str
    decision_threshold: float
    selection_rule: str
    validation_metrics_at_threshold: dict
    test_metrics_at_frozen_threshold: dict
    feature_columns: List[str]


class RiskScoreResponse(BaseModel):
    transaction_id: str
    model_version: str
    fraud_probability: float
    risk_score: int
    risk_category: str


class ContributionItem(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: str
    magnitude: float


class RiskExplainResponse(BaseModel):
    transaction_id: str
    model_version: str
    fraud_probability: float
    additivity_check_passed: bool
    header: str
    reasons: List[str]
    contributions: List[ContributionItem]
    cold_start_context: Optional[str] = None  # V2: contextual signal for 0 prior txns (NOT a SHAP contribution)


class RiskEvaluateResponse(BaseModel):
    request_id: str
    transaction_id: str
    model_version: str
    fraud_probability: float
    threshold: float
    risk_score: int
    risk_category: str
    action: str
    policy_rule_id: str
    policy_reason: str
    explanation_header: str
    reasons: List[str]
    threats: List[dict] = []  # named payment attacks: {rule_id, name, message}
    explanation_available: bool = True  # V2: indicates if SHAP succeeded
    cold_start_context: Optional[str] = None  # V2: contextual signal for 0 prior txns (NOT a SHAP contribution)
    timestamp: str
    signal_quality: Optional[dict] = None  # V2: historical context quality {"level", "prior_transaction_count", "message"}
    prior_transaction_count: int = 0  # V2: count of prior transactions provided
    audit_persisted: bool
    audit_error: Optional[str] = None


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: Optional[str] = None
