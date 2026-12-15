# HiFiGAN Neural Vocoder

A from-scratch PyTorch implementation of HiFiGAN, trained on LJSpeech to turn mel-spectrograms into waveforms. Supports both resynthesizing real audio and full text-to-speech from a dataset directory or a single command-line sentence

## How to run

```bash
git clone https://github.com/DanikRozhkov/DLA_NV.git && cd DLA_NV
pip install -r requirements.txt
```

Download the trained checkpoint from [Hugging Face](https://huggingface.co/DanikRozhkov/DLA_NV):

```bash
python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download('DanikRozhkov/DLA_NV', 'model_best.pth', local_dir='checkpoints')"
```

Run inference on a directory of sentences (text -> mel -> audio):

```bash
python3 synthesize.py \
    synthesizer.from_pretrained=checkpoints/model_best.pth \
    datasets.inference.dir_path=path/to/dir \
    datasets.inference.mode=text
```

Or synthesize a single sentence directly from the command line:

```bash
python3 synthesize.py \
    synthesizer.from_pretrained=checkpoints/model_best.pth \
    synthesizer.text="Your text here"
```

(Use `datasets.inference.mode=resynthesize` to instead feed real ground-truth audio through the vocoder.)

See [`Demo.ipynb`](Demo.ipynb) for a self-contained, runnable demo (code, checkpoint and dataset download included) — open it directly in Colab.

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
