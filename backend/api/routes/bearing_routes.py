
from fastapi import APIRouter, HTTPException

from backend.api.schemas.telemetry_schemas import TelemetryRequest
from backend.services.telemetry_service import TelemetryService
from backend.services.condition_assessment import assess_all_bearings
from backend.services.alert_service import generate_maintenance_alerts

router = APIRouter(
    prefix="/bearings",
    tags=["Bearing Monitoring"]
)

telemetry_service = TelemetryService()


@router.post("/process-telemetry")
def process_telemetry(request: TelemetryRequest):
    try:
        # 1. Process recordings and generate ML predictions.
        predictions_df = telemetry_service.process_directory(
            relative_directory=request.directory,
            dataset=request.dataset,
            max_recordings=request.max_recordings
        )

        # 2. Assess bearing conditions.
        assessments = assess_all_bearings(predictions_df)

        # 3. Prepare individual readings for historical charts.
        readings_df = predictions_df.sort_values(
            ["bearing_id", "sensor_id", "timestamp"]
        ).copy()

        readings_df["timestamp"] = (
            readings_df["timestamp"].apply(
                lambda value: value.isoformat()
                if hasattr(value, "isoformat")
                else str(value)
            )
        )

        readings = readings_df[
            [
                "timestamp",
                "bearing_id",
                "sensor_id",
                "anomaly_score",
                "is_anomaly"
            ]
        ].to_dict(orient="records")

        return {
            "success": True,
            "dataset": request.dataset,
            "processed_readings": len(predictions_df),
            "processed_sensors": predictions_df["sensor_id"].nunique(),
            "total_bearings": len(assessments),
            "assessments": assessments,
            "readings": readings
        }

    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Telemetry processing failed: {str(error)}"
        )

@router.post("/maintenance-alerts")
def maintenance_alerts(request: TelemetryRequest):

    try:
        predictions_df = telemetry_service.process_directory(
            relative_directory=request.directory,
            dataset=request.dataset,
            max_recordings=request.max_recordings
        )

        alerts = generate_maintenance_alerts(predictions_df)

        return {
            "success": True,
            "dataset": request.dataset,
            "total_alerts": len(alerts),
            "critical_alerts": sum(
                a["severity"] == "Critical" for a in alerts
            ),
            "warning_alerts": sum(
                a["severity"] == "Warning" for a in alerts
            ),
            "alerts": alerts
        }

    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Alert generation failed: {str(error)}"
        )