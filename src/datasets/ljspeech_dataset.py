import random
import tarfile
import urllib.request
from pathlib import Path

import soundfile as sf
import torch
from tqdm.auto import tqdm

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH, read_json, write_json

LJSPEECH_URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"


class LJSpeechDataset(BaseDataset):
    def __init__(
        self,
        part,
        data_dir=None,
        segment_size=8192,
        val_size=50,
        seed=42,
        *args,
        **kwargs,
    ):
        if data_dir is None:
            data_dir = ROOT_PATH / "data" / "datasets" / "ljspeech"
        self._data_dir = Path(data_dir)

        self.part = part
        self.segment_size = segment_size

        index = self._get_or_create_index(val_size, seed)[part]

        super().__init__(index, *args, **kwargs)

    def _get_or_create_index(self, val_size, seed):
        index_path = self._data_dir / "index.json"
        if index_path.exists():
            return read_json(str(index_path))

        self._load_dataset()

        index = self._create_index()

        rng = random.Random(seed)
        shuffled = index[:]
        rng.shuffle(shuffled)
        split = {
            "val": shuffled[:val_size],
            "train": shuffled[val_size:],
        }
        write_json(split, str(index_path))
        return split

    def _load_dataset(self):
        if (self._data_dir / "wavs").exists():
            return

        self._data_dir.parent.mkdir(exist_ok=True, parents=True)
        extracted_dir = self._data_dir.parent / "LJSpeech-1.1"

        if not (extracted_dir / "wavs").exists():
            archive_path = self._data_dir.parent / "LJSpeech-1.1.tar.bz2"

            print(f"Downloading LJSpeech-1.1 to {archive_path} ...")
            urllib.request.urlretrieve(LJSPEECH_URL, archive_path)

            print(f"Extracting {archive_path} ...")
            with tarfile.open(archive_path) as tar:
                tar.extractall(path=self._data_dir.parent)

            archive_path.unlink()

        if extracted_dir != self._data_dir:
            extracted_dir.rename(self._data_dir)

    def _create_index(self):
        wav_paths = sorted((self._data_dir / "wavs").glob("*.wav"))
        index = []
        print("Indexing LJSpeech...")
        for path in tqdm(wav_paths):
            info = sf.info(str(path))
            audio_len = info.duration
            index.append({"path": str(path), "audio_len": audio_len})
        return index

    @staticmethod
    def _assert_index_is_valid(index):
        for entry in index:
            assert "path" in entry, "Each dataset item should include field 'path'."
            assert (
                "audio_len" in entry
            ), "Each dataset item should include field 'audio_len'."

    def __getitem__(self, ind):
        data_dict = self._index[ind]
        audio_path = data_dict["path"]
        audio = self.load_audio(audio_path)

        if self.instance_transforms is not None and "audio" in self.instance_transforms:
            audio = self.instance_transforms["audio"](audio)

        if self.part == "train":
            audio = self._crop_or_pad(audio, self.segment_size)

        mel = self.get_spectrogram(audio).squeeze(0)

        instance_data = {
            "audio": audio.squeeze(0),
            "mel": mel,
            "audio_path": audio_path,
        }
        return instance_data

    @staticmethod
    def _crop_or_pad(audio, segment_size):
        length = audio.shape[-1]
        if length < segment_size:
            audio = torch.nn.functional.pad(audio, (0, segment_size - length))
            return audio

        start = random.randint(0, length - segment_size)
        return audio[:, start : start + segment_size]
