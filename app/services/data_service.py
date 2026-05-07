import uuid
import json
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from app.config.settings import settings
from app.models.schemas import ColumnInfo, DatasetMetadata
from app.utils.logger import get_logger

logger = get_logger(__name__)

# In-memory cache so we don't re-read metadata JSON on every request
_metadata_store: dict[str, DatasetMetadata] = {}


class DataService:

    def __init__(self) -> None:
        self.data_dir: Path = settings.DATA_DIR

    def save_dataset(
        self, file_bytes: bytes, original_filename: str
    ) -> Tuple[bool, str, Optional[DatasetMetadata]]:
        logger.info(f"Received upload: {original_filename} ({len(file_bytes)} bytes)")

        if not original_filename.lower().endswith(".csv"):
            return False, "Only CSV files are supported.", None

        size_mb = len(file_bytes) / (1024 * 1024)
        if size_mb > settings.MAX_FILE_SIZE_MB:
            return False, f"File too large ({size_mb:.1f} MB). Max: {settings.MAX_FILE_SIZE_MB} MB.", None

        try:
            df = pd.read_csv(BytesIO(file_bytes))
        except Exception as e:
            logger.error(f"CSV parse error: {e}")
            return False, f"Could not parse CSV: {e}", None

        if df.empty:
            return False, "The uploaded CSV is empty.", None

        if df.shape[1] < 2:
            return False, "CSV must have at least 2 columns.", None

        dataset_id = str(uuid.uuid4())
        save_path = self.data_dir / f"{dataset_id}.csv"
        df.to_csv(save_path, index=False)
        logger.info(f"Dataset saved: {save_path} | id={dataset_id}")

        metadata = self._build_metadata(df, original_filename, dataset_id, len(file_bytes))

        # Save metadata to disk so it survives a server restart
        meta_path = self.data_dir / f"{dataset_id}_meta.json"
        with open(meta_path, "w") as f:
            json.dump(metadata.model_dump(), f, default=str)

        _metadata_store[dataset_id] = metadata
        return True, "Dataset uploaded successfully.", metadata

    def load_dataset(self, dataset_id: str) -> Optional[pd.DataFrame]:
        csv_path = self.data_dir / f"{dataset_id}.csv"
        if not csv_path.exists():
            logger.error(f"Dataset not found: {dataset_id}")
            return None
        df = pd.read_csv(csv_path)
        logger.info(f"Loaded dataset {dataset_id}: {df.shape[0]} rows × {df.shape[1]} cols")
        return df

    def get_metadata(self, dataset_id: str) -> Optional[DatasetMetadata]:
        if dataset_id in _metadata_store:
            return _metadata_store[dataset_id]
        meta_path = self.data_dir / f"{dataset_id}_meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                data = json.load(f)
            metadata = DatasetMetadata(**data)
            _metadata_store[dataset_id] = metadata
            return metadata
        return None

    def _build_metadata(
        self, df: pd.DataFrame, filename: str, dataset_id: str, file_bytes: int
    ) -> DatasetMetadata:
        column_info = [
            ColumnInfo(
                name=col,
                dtype=str(df[col].dtype),
                non_null_count=int(df[col].notna().sum()),
                null_count=int(df[col].isna().sum()),
                null_percentage=round(df[col].isna().sum() / len(df) * 100, 2),
            )
            for col in df.columns
        ]
        return DatasetMetadata(
            filename=filename,
            upload_timestamp=datetime.now().isoformat(),
            rows=len(df),
            columns=len(df.columns),
            column_info=column_info,
            file_size_kb=round(file_bytes / 1024, 2),
            dataset_id=dataset_id,
        )


data_service = DataService()
