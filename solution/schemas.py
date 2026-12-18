"""Pydantic schemas matching data/schema/*.json contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ModuleName = Literal["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]
VisibilityName = Literal["direct", "technical_restricted", "manual"]
AudienceName = Literal["client", "functional", "support", "developer"]
SourceTypeName = Literal["ticket", "module_note"]


class TicketInput(BaseModel):
    """Schema for an incoming support ticket."""

    model_config = ConfigDict(extra="ignore")

    ticket_id: str
    created_at: str = ""
    client_id: str = ""
    priority: str | None = "P3"
    module: str | None = None
    subject: str = ""
    description: str = ""
    attachments_text: str | None = None


class SolvabilityOutput(BaseModel):
    value: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(max_length=400)


class ClarityOutput(BaseModel):
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str | None = None

    @model_validator(mode="after")
    def _validate_rewrite(self) -> "ClarityOutput":
        if not self.is_clear and not self.suggested_rewrite:
            self.suggested_rewrite = (
                "Please describe: (1) the exact screen/module, (2) document/employee/item ID, "
                "(3) exact error code or message, and (4) expected vs actual behavior."
            )
        if self.is_clear:
            self.suggested_rewrite = None
        return self


class ClassificationOutput(BaseModel):
    module: ModuleName


class PublicSolution(BaseModel):
    summary: str
    steps: list[str]
    audience: AudienceName


class TechnicalSolution(BaseModel):
    root_cause_hypothesis: str
    fix_steps: list[str]
    affected_components: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    source_type: SourceTypeName
    id: str
    relevance: float = Field(ge=0.0, le=1.0)
    quote: str | None = Field(default=None, max_length=500)


class Telemetry(BaseModel):
    latency_ms: float = Field(ge=0.0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    model: str


class TicketPrediction(BaseModel):
    """Schema matching data/schema/prediction.schema.json."""

    ticket_id: str
    solvable_by_ai: SolvabilityOutput
    clarity: ClarityOutput
    classification: ClassificationOutput
    requires_technical_team: bool
    visibility: VisibilityName
    solution: PublicSolution | None
    technical_solution: TechnicalSolution | None
    citations: list[Citation]
    similar_ticket_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    telemetry: Telemetry
    debug: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _enforce_consistency(self) -> "TicketPrediction":
        if self.visibility == "manual":
            self.solution = None
            self.technical_solution = None
        elif self.solution is None:
            self.solution = PublicSolution(
                summary="Support review required before applying changes.",
                steps=["Review ticket details and follow up with the requester."],
                audience="support",
            )
        if not self.requires_technical_team:
            self.technical_solution = None
        return self
