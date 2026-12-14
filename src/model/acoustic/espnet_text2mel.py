import torch
from torch import nn
from espnet2.bin.tts_inference import Text2Speech

_MEL_KEY_CANDIDATES = ("feat_gen_denorm", "feat_gen")


class EspnetText2Mel(nn.Module):

    def __init__(self, tag="kan-bayashi/ljspeech_tacotron2", device="cpu"):
        super().__init__()

        self.text2speech = Text2Speech.from_pretrained(model_tag=tag, device=device)

    @torch.no_grad()
    def forward(self, text: str) -> torch.Tensor:
        output = self.text2speech(text)

        mel = None
        for key in _MEL_KEY_CANDIDATES:
            if key in output:
                mel = output[key]
                break

        return mel.transpose(0, 1).unsqueeze(0)
