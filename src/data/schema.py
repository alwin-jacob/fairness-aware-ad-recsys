"""Pydantic models for data validation at pipeline boundaries."""

from pydantic import BaseModel, Field, field_validator


class UserRecord(BaseModel):
    user_id: int
    age_bucket: int = Field(ge=0, le=5)
    gender: int = Field(ge=0, le=2)
    location_tier: int = Field(ge=0, le=2)
    interest_vector: list[float] = Field(min_length=16, max_length=16)


class AdvertiserRecord(BaseModel):
    advertiser_id: int
    ad_category: int = Field(ge=0, le=49)
    bid_price: float = Field(gt=0)
    daily_budget: float = Field(gt=0)
    quality_score: float = Field(ge=0, le=1)
    account_age_days: int = Field(ge=0)


class InteractionRecord(BaseModel):
    user_id: int
    advertiser_id: int
    timestamp: int
    position: int = Field(ge=1, le=10)
    clicked: int = Field(ge=0, le=1)
    hour_of_day: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    device_type: int = Field(ge=0, le=3)


class DataConfig(BaseModel):
    n_users: int = 50000
    n_advertisers: int = 5000
    n_interactions: int = 2000000
    n_ad_categories: int = 50
    temporal_split_ratio: float = 0.8
    cold_start_advertiser_frac: float = 0.1
    power_law_alpha: float = 1.5
    bid_range: list[float] = Field(default=[0.1, 10.0], min_length=2, max_length=2)
    budget_range: list[float] = Field(default=[50.0, 10000.0], min_length=2, max_length=2)


class FeaturesConfig(BaseModel):
    user_embedding_dim: int = 64
    advertiser_embedding_dim: int = 64
    context_features: list[str] = ["hour_of_day", "day_of_week", "device_type", "ad_category"]
    n_device_types: int = 4


class TrainingConfig(BaseModel):
    batch_size: int = 4096
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    epochs: int = 50
    early_stopping_patience: int = 5
    optimizer: str = "adam"


class EvaluationConfig(BaseModel):
    k_values: list[int] = [5, 10, 20]
    primary_k: int = 10


class ServingConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_ttl: int = 300
    model_path: str = "checkpoints/best_model.pt"


class ALSModelConfig(BaseModel):
    type: str = "als"
    n_factors: int = 128
    regularization: float = 0.01
    n_iterations: int = 20


class FairnessConfig(BaseModel):
    method: str = "cvxpy"
    target_gini: float = 0.3
    lambda_fairness: float = 0.5
    loss_type: str | None = None
    target_distribution: str | None = None


class OptunaConfig(BaseModel):
    n_trials: int = 100
    objectives: list[str] = ["ndcg_at_10", "advertiser_gini"]
    directions: list[str] = ["maximize", "minimize"]


class PipelineConfig(BaseModel):
    engine: str = "polars+duckdb"


class ABTestingConfig(BaseModel):
    enabled: bool = True
    significance_level: float = 0.05
    min_sample_size: int = 1000


class CalibrationConfig(BaseModel):
    n_bins: int = 15
    method: str = "isotonic"


class PositionBiasConfig(BaseModel):
    n_positions: int = 10
    ipw_clip: float = 0.1


class BaseConfig(BaseModel):
    seed: int = 42
    data: DataConfig = DataConfig()
    features: FeaturesConfig = FeaturesConfig()
    training: TrainingConfig = TrainingConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    serving: ServingConfig = ServingConfig()


class Phase1Config(BaseConfig):
    model: ALSModelConfig = ALSModelConfig()
    fairness: FairnessConfig = FairnessConfig()
    optuna: OptunaConfig = OptunaConfig()
    pipeline: PipelineConfig = PipelineConfig()
    ab_testing: ABTestingConfig = ABTestingConfig()


class Phase2Config(BaseConfig):
    model: dict = {}
    fairness: FairnessConfig = FairnessConfig(method="differentiable")
    optuna: OptunaConfig = OptunaConfig(
        n_trials=200,
        objectives=["ndcg_at_10", "advertiser_gini", "revenue_per_impression"],
        directions=["maximize", "minimize", "maximize"],
    )
    pipeline: PipelineConfig = PipelineConfig(engine="polars")
    calibration: CalibrationConfig = CalibrationConfig()
    position_bias: PositionBiasConfig = PositionBiasConfig()


def load_config(base_path: str, phase_path: str | None = None) -> BaseConfig:
    """Load configuration from YAML files, merging base with phase overrides."""
    import yaml

    with open(base_path) as f:
        base_dict = yaml.safe_load(f)

    if phase_path is not None:
        with open(phase_path) as f:
            phase_dict = yaml.safe_load(f)
        base_dict.update(phase_dict)

    if "model" in base_dict and isinstance(base_dict["model"], dict):
        if base_dict["model"].get("type") == "als":
            return Phase1Config(**base_dict)
        elif "ctr_model" in base_dict["model"]:
            return Phase2Config(**base_dict)

    return BaseConfig(**base_dict)
