from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from preprocessing import preprocess_audio
from rawboost import rawboost


LABEL_MAP = {
    "bonafide": 0,
    "spoof": 1,
}


class ASVspoofDataset(Dataset):
    """
    Dataset loader untuk ASVspoof 2019 LA.

    CSV yang digunakan memiliki kolom:
        file_id
        speaker_id
        file_path
        label
        attack

    RawBoost hanya diterapkan untuk data training.
    """

    def __init__(self, csv_file, use_rawboost=False):
        self.csv_file = Path(csv_file)
        self.use_rawboost = use_rawboost

        if not self.csv_file.exists():
            raise FileNotFoundError(
                f"CSV dataset tidak ditemukan: {self.csv_file}"
            )

        self.data = pd.read_csv(self.csv_file)

        required_columns = [
            "file_id",
            "speaker_id",
            "file_path",
            "label",
            "attack",
        ]

        missing_columns = [
            col for col in required_columns
            if col not in self.data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Kolom CSV tidak lengkap. Missing: {missing_columns}"
            )

        self.data = self.data.reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        file_id = str(row["file_id"])
        file_path = Path(row["file_path"])
        label_text = str(row["label"]).strip().lower()

        if label_text not in LABEL_MAP:
            raise ValueError(
                f"Label tidak dikenal: {label_text}"
            )

        if not file_path.exists():
            raise FileNotFoundError(
                f"Audio tidak ditemukan: {file_path}"
            )

        waveform = preprocess_audio(file_path)

        if self.use_rawboost:
            waveform = rawboost(waveform)

        label = torch.tensor(
            LABEL_MAP[label_text],
            dtype=torch.long,
        )

        return waveform, label, file_id, label_text