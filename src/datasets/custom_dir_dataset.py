from pathlib import Path

from hydra.utils import instantiate

from src.datasets.base_dataset import BaseDataset

AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3")


class CustomDirDataset(BaseDataset):
    def __init__(
        self,
        dir_path,
        mode="text",
        get_spectrogram=None,
        text2mel=None,
        *args,
        **kwargs,
    ):
        assert mode in ("text", "resynthesize"), f"Unknown mode: {mode}"
        self.mode = mode
        self._dir_path = Path(dir_path)

        get_spectrogram = instantiate(get_spectrogram)

        self.text2mel = None
        if mode == "text":
            assert text2mel is not None, "mode='text' requires a text2mel config"
            self.text2mel = instantiate(text2mel)

        index = self._create_index()

        super().__init__(index, get_spectrogram=get_spectrogram, *args, **kwargs)

    def _create_index(self):
        transcription_dir = self._dir_path / "transcriptions"
        assert transcription_dir.exists(), (
            f"'{transcription_dir}' does not exist. Expected "
            f"'{self._dir_path}/transcriptions/UtteranceID.txt' files."
        )

        index = []
        for txt_path in sorted(transcription_dir.glob("*.txt")):
            utterance_id = txt_path.stem
            text = txt_path.read_text().strip()
            entry = {"utterance_id": utterance_id, "text": text}

            if self.mode == "resynthesize":
                entry["audio_path"] = self._find_audio_path(utterance_id)

            index.append(entry)
        return index

    def _find_audio_path(self, utterance_id):
        audio_dirs = [self._dir_path / "audio", self._dir_path / "gt_audio"]
        candidates = [
            audio_dir / f"{utterance_id}{ext}"
            for audio_dir in audio_dirs
            for ext in AUDIO_EXTENSIONS
        ]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)
        raise FileNotFoundError(
            f"mode='resynthesize' requires a ground-truth audio file for "
            f"utterance '{utterance_id}', expected at one of: "
            f"{[str(c) for c in candidates]}"
        )

    def _assert_index_is_valid(self, index):
        for entry in index:
            assert "utterance_id" in entry and "text" in entry, (
                "Each dataset item should include fields 'utterance_id' " "and 'text'."
            )
            if self.mode == "resynthesize":
                assert "audio_path" in entry, (
                    "mode='resynthesize' requires field 'audio_path' for " "every item."
                )

    def __getitem__(self, ind):
        data_dict = self._index[ind]
        instance_data = {
            "utterance_id": data_dict["utterance_id"],
            "text": data_dict["text"],
        }

        if self.mode == "text":
            mel = self.text2mel(data_dict["text"]).squeeze(0)
        else:
            audio = self.load_audio(data_dict["audio_path"])
            instance_data["audio"] = audio.squeeze(0)
            mel = self.get_spectrogram(audio).squeeze(0)

        instance_data["mel"] = mel
        return instance_data
