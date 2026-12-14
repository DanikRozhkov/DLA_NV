import torch
import torch.nn.functional as F
from torch import nn


class DiscriminatorLoss(nn.Module):

    def forward(self, real_scores, fake_scores, **batch):
        loss_d = 0.0
        for real_score, fake_score in zip(real_scores, fake_scores):
            loss_d = (
                loss_d + torch.mean((real_score - 1) ** 2) + torch.mean(fake_score**2)
            )
        return {"loss_d": loss_d}


class GeneratorLoss(nn.Module):

    def __init__(self, mel_spectrogram, lambda_fm=2.0, lambda_mel=45.0):
        super().__init__()
        self.mel_spectrogram = mel_spectrogram
        self.lambda_fm = lambda_fm
        self.lambda_mel = lambda_mel

    def forward(self, fake_scores, real_feats, fake_feats, mel, audio_fake, **batch):
        loss_adv = sum(torch.mean((fake_score - 1) ** 2) for fake_score in fake_scores)

        loss_fm = 0.0
        for real_feat_list, fake_feat_list in zip(real_feats, fake_feats):
            for real_feat, fake_feat in zip(real_feat_list, fake_feat_list):
                loss_fm = loss_fm + F.l1_loss(fake_feat, real_feat)

        mel_fake = self.mel_spectrogram(audio_fake.squeeze(1))
        loss_mel = F.l1_loss(mel_fake, mel)

        loss_g = loss_adv + self.lambda_fm * loss_fm + self.lambda_mel * loss_mel
        return {
            "loss_g": loss_g,
            "loss_adv": loss_adv,
            "loss_fm": loss_fm,
            "loss_mel": loss_mel,
            "mel_fake": mel_fake,
        }
