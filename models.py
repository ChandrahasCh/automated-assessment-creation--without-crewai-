from typing import List, Optional
from pydantic import BaseModel, Field


class FinalOutput(BaseModel):
    suggested_traits: List[str] = Field(..., description="List of suggested trait IDs for the role (only IDs)")
    reasoning: str = Field(..., description="Overall reasoning for why the assessment is aptly curated for the role")


class AssessmentRequest(BaseModel):
    role: str = Field(..., description="The candidate role, e.g., 'Backend Developer'")
    job_description: str = Field(..., description="The job description text")
    duration: str = Field(..., description="Assessment duration in minutes, e.g., '30'")


class CatalogTrait(BaseModel):
    trait_id: str
    factor_name: str
    trait_name: str
    measured_in: str
    module_name: str
    duration: str
    description: Optional[str] = None


