import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

from pipeline import AsyncAssessmentPipeline


def main() -> None:
    load_dotenv()
    role = input("Enter the candidate role (e.g., 'Backend Developer'): ")
    job_description = input("Paste the job description (or leave blank to generate): ")
    duration = input("Enter the duration of the assessment in minutes (e.g., 30): ")

    csv_path = Path(r"D:\Study\Projects\assessment_bot_async\knowledge\traitdatanew.csv")
    pipeline = AsyncAssessmentPipeline(catalog_csv=csv_path)

    def log_callback(kind: str, text: str) -> None:
        print(f"\n--- LLM {kind} ---\n{text}\n")

    result = asyncio.run(
        pipeline.run(
            role=role,
            duration_minutes=int(duration),
            job_description=job_description or None,
            log_callback=log_callback,
        )
    )
    print("\nSuggested Traits:\n")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()


