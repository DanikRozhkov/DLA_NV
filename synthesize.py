import warnings

import hydra
import soundfile as sf
import torch
from hydra.utils import instantiate

from src.datasets.data_utils import get_dataloaders
from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    set_random_seed(config.synthesizer.seed)

    if config.synthesizer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.synthesizer.device

    model = instantiate(config.model).to(device)
    checkpoint = torch.load(
        config.synthesizer.from_pretrained, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint.get("state_dict", checkpoint))
    model.eval()
    model.generator.remove_weight_norm()

    sample_rate = config.mel_spectrogram.config.sr

    save_path = ROOT_PATH / "data" / "saved" / config.synthesizer.save_path
    save_path.mkdir(exist_ok=True, parents=True)

    if config.synthesizer.text is not None:
        text2mel = instantiate(config.datasets.inference.text2mel)
        with torch.no_grad():
            mel = text2mel(config.synthesizer.text).to(device)
            audio_fake = model(mel)["audio_fake"]

        out_path = save_path / "cli_output.wav"
        sf.write(str(out_path), audio_fake[0].squeeze().cpu().numpy(), sample_rate)
        print(f"Synthesized audio saved to {out_path}")
        return

    dataloaders, _ = get_dataloaders(config, device)
    dataloader = dataloaders["inference"]
    with torch.no_grad():
        for batch in dataloader:
            mel = batch["mel"].to(device)
            audio_fake = model(mel)["audio_fake"]

            for i, utterance_id in enumerate(batch["utterance_id"]):
                sf.write(
                    str(save_path / f"{utterance_id}.wav"),
                    audio_fake[i].squeeze().cpu().numpy(),
                    sample_rate,
                )

                if "audio" in batch:
                    sf.write(
                        str(save_path / f"{utterance_id}_gt.wav"),
                        batch["audio"][i].squeeze().cpu().numpy(),
                        sample_rate,
                    )

    print(f"Saved generated audio to {save_path}")


if __name__ == "__main__":
    main()
