import torch

from src.logger.utils import plot_spectrogram_to_numpy
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]

        mel = batch["mel"]

        autocast_kwargs = dict(
            device_type=self.autocast_device_type,
            dtype=torch.bfloat16,
            enabled=self.use_amp,
        )

        with torch.autocast(**autocast_kwargs):
            outputs = self.model(mel)
        audio_fake = outputs["audio_fake"].float()
        batch["audio_fake"] = audio_fake

        real_audio = batch["audio"][:, : audio_fake.shape[-1]]

        if self.is_train:
            self.optimizer["discriminator"].zero_grad()
            with torch.autocast(**autocast_kwargs):
                real_scores, _ = self.model.discriminators(real_audio)
                fake_scores, _ = self.model.discriminators(audio_fake.detach())
                d_losses = self.criterion["discriminator"](real_scores, fake_scores)
            d_losses["loss_d"].backward()
            self._clip_grad_norm(self.model.discriminators.parameters())
            metrics.update(
                "grad_norm_discriminator",
                self._get_grad_norm(self.model.discriminators.parameters()),
            )
            self.optimizer["discriminator"].step()

            self.optimizer["generator"].zero_grad()
            with torch.autocast(**autocast_kwargs):
                real_scores, real_feats = self.model.discriminators(real_audio)
                fake_scores, fake_feats = self.model.discriminators(audio_fake)
                g_losses = self.criterion["generator"](
                    fake_scores=fake_scores,
                    real_feats=real_feats,
                    fake_feats=fake_feats,
                    mel=mel,
                    audio_fake=audio_fake,
                )
            g_losses["loss_g"].backward()
            self._clip_grad_norm(self.model.generator.parameters())
            metrics.update(
                "grad_norm_generator",
                self._get_grad_norm(self.model.generator.parameters()),
            )
            self.optimizer["generator"].step()
        else:
            with torch.autocast(**autocast_kwargs):
                real_scores, real_feats = self.model.discriminators(real_audio)
                fake_scores, fake_feats = self.model.discriminators(audio_fake)
                d_losses = self.criterion["discriminator"](real_scores, fake_scores)
                g_losses = self.criterion["generator"](
                    fake_scores=fake_scores,
                    real_feats=real_feats,
                    fake_feats=fake_feats,
                    mel=mel,
                    audio_fake=audio_fake,
                )

        g_losses["mel_fake"] = g_losses["mel_fake"].float()
        batch.update(d_losses)
        batch.update(g_losses)
        batch["loss"] = (
            d_losses["loss_d"] + g_losses["loss_g"]
        ).detach()

        # update metrics for each loss (in case of multiple losses)
        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            metrics.update(met.name, met(**batch))
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        sample_rate = self.config.mel_spectrogram.config.sr
        n_examples = min(2, batch["audio"].shape[0])

        for i in range(n_examples):
            self.writer.add_audio(f"audio_real_{i}", batch["audio"][i], sample_rate)
            self.writer.add_audio(
                f"audio_fake_{i}", batch["audio_fake"][i, 0], sample_rate
            )
            self.writer.add_image(
                f"mel_real_{i}", plot_spectrogram_to_numpy(batch["mel"][i])
            )
            self.writer.add_image(
                f"mel_fake_{i}", plot_spectrogram_to_numpy(batch["mel_fake"][i])
            )
