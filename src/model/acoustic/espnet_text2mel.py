import scipy.signal

# espnet2's PQMF module does `from scipy.signal import kaiser`, a top-level
# alias removed in scipy>=1.13; restore it so espnet2 works on any scipy
# version instead of forcing an upper bound on the whole project.
if not hasattr(scipy.signal, "kaiser"):
    from scipy.signal.windows import kaiser

    scipy.signal.kaiser = kaiser

import math

import torch
from torch import nn
from espnet2.bin.tts_inference import Text2Speech

_MEL_KEY_CANDIDATES = ("feat_gen_denorm", "feat_gen")


class EspnetText2Mel(nn.Module):
    def __init__(self, tag="espnet/kan-bayashi_ljspeech_tacotron2", device="cpu"):
        super().__init__()

        self.text2speech = Text2Speech.from_pretrained(model_tag=tag, device=device)

        # ESPnet's TTS LogMelFbank defaults to log_base=10.0 (log10), while our
        # own MelSpectrogram (and the HiFiGAN trained on it) uses natural log;
        # same mel filterbank otherwise (n_fft/hop/fmin/fmax all match), so
        # convert by this single scalar instead of re-deriving the mel.
        log_base = self.text2speech.model.feats_extract.logmel.log_base
        self._log_base_to_natural = 1.0 if log_base is None else math.log(log_base)

    @torch.no_grad()
    def forward(self, text: str) -> torch.Tensor:
        output = self.text2speech(text)

        mel = None
        for key in _MEL_KEY_CANDIDATES:
            if key in output:
                mel = output[key]
                break

        mel = mel * self._log_base_to_natural

        return mel.transpose(0, 1).unsqueeze(0)
