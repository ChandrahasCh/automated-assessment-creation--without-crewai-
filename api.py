from fastapi import FastAPI, HTTPException
from dotenv import load_dotenv
from pathlib import Path

from .models import AssessmentRequest, FinalOutput
from .pipeline import AsyncAssessmentPipeline


load_dotenv()

app = FastAPI(title="Assessment Bot API (async, no CrewAI)", version="1.0.0")


@app.post("/assess", response_model=FinalOutput)
async def assess(request: AssessmentRequest) -> FinalOutput:
    try:
        csv_path = Path(r"D:\Study\Projects\assessment_bot_async\knowledge\traitdatanew.csv")
        pipeline = AsyncAssessmentPipeline(catalog_csv=csv_path)
        return await pipeline.run(
            role=request.role,
            duration_minutes=int(request.duration),
            job_description=request.job_description,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


