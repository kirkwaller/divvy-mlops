"""
export_model.py - Copy the champion model out of MLflow into model_export/.

Run from anywhere:   python src/export_model.py
Output:              model_export/   (an MLflow model folder; gitignored)

The Docker image serves this folder, so the container does not need the
tracking database or the ./mlruns artifact store.
"""
import shutil

import mlflow

from train import CHAMPION_ALIAS, MODEL_NAME, ROOT, setup_mlflow

# ---- Paths --------------------------------------------------------------------
EXPORT_DIR = ROOT / "model_export"


def main() -> None:
    setup_mlflow()
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    if EXPORT_DIR.exists():
        shutil.rmtree(EXPORT_DIR)
    mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}", dst_path=str(EXPORT_DIR))
    print(f"Exported {MODEL_NAME} v{version.version} ({CHAMPION_ALIAS}) to {EXPORT_DIR}")


if __name__ == "__main__":
    main()
