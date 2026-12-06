"""Request and response shapes of the prediction API.

`Booking` is the input contract: the 18 columns of DEFAULT_FEATURES (docs/stage1_decisions.md).
Two layers of defence:
    rejected (HTTP 422)  what the model cannot score or what is impossible: a missing or unknown
                         field, a wrong type, a negative or fractional count, a calendar value
                         out of range, an unknown month name
    accepted, scored     values that are valid but unusual: a negative or extreme price (negative
                         `adr` occurs in real bookings), a long lead time, a category never seen
                         in training. Monitoring is what flags these shifts.

Pydantic's default (lax) mode converts 2.0 or "2" to 2, so clients can send pandas floats.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_BATCH = 10_000  # bookings per /predict_batch request

Count = Annotated[int, Field(ge=0)]
Category = Annotated[str, Field(min_length=1)]
Month = Literal[
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]  # fmt: skip

EXAMPLE = {
    "lead_time": 120,
    "arrival_date_week_number": 18,
    "arrival_date_day_of_month": 2,
    "stays_in_weekend_nights": 1,
    "stays_in_week_nights": 3,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "adr": 95.0,
    "total_of_special_requests": 1,
    "hotel": "City Hotel",
    "arrival_date_month": "May",
    "meal": "BB",
    "market_segment": "Online TA",
    "distribution_channel": "TA/TO",
    "customer_type": "Transient",
}


class Booking(BaseModel):
    """One booking, as known before arrival."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]})

    lead_time: Count  # days between booking and arrival
    arrival_date_week_number: Annotated[int, Field(ge=1, le=53)]
    arrival_date_day_of_month: Annotated[int, Field(ge=1, le=31)]
    stays_in_weekend_nights: Count
    stays_in_week_nights: Count
    adults: Count
    children: Count | None = None  # the only column with missing values in the data
    babies: Count
    is_repeated_guest: Literal[0, 1]
    previous_cancellations: Count
    adr: Annotated[float, Field(allow_inf_nan=False)]  # average daily rate
    total_of_special_requests: Count
    hotel: Category
    arrival_date_month: Month
    meal: Category
    market_segment: Category
    distribution_channel: Category
    customer_type: Category


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bookings: Annotated[list[Booking], Field(min_length=1, max_length=MAX_BATCH)]


class Prediction(BaseModel):
    probability: float  # predicted probability that the booking will be canceled
    label: Literal[0, 1]  # 1 = likely cancellation: probability >= threshold


class ModelInfo(BaseModel):
    threshold: float  # cost-minimizing threshold stored on the model version
    version: str  # MLflow registry version
    semver: str


class PredictResponse(ModelInfo, Prediction):  # prediction fields first
    pass


class BatchResponse(ModelInfo):
    predictions: list[Prediction]  # same order as the request


class Health(ModelInfo):
    status: Literal["ok"]
    model: str  # registered model name
