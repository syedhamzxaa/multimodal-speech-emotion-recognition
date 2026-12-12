# Multimodal Speech Emotion Recognition

Recognising the emotion of a spoken utterance from what was said (text) and how it was said (audio), and checking whether using both is better than using one.

The dataset is [MELD](https://github.com/declare-lab/MELD), made of dialogue clips from the TV show Friends, labelled with 7 emotions: anger, disgust, fear, joy, neutral, sadness and surprise.

## Questions

1. How far can text alone and audio alone get on MELD?
2. Does combining them help, and does the way of combining them matter?
3. How do the results change with less training data?

## Short answer

Text is much stronger than audio. Combining them with gated or late fusion scored slightly higher than text alone (macro-F1 0.407 and 0.399 against 0.386), but the difference is small compared with the variation between runs, so I do not treat it as a proven improvement. Simply concatenating the two vectors did not help.

Those numbers use frozen encoders. Fine-tuning DistilBERT on the transcripts did more than any fusion: text alone reached macro-F1 0.420, and adding the audio model by late fusion raised it to 0.432 (see [Fine-tuning DistilBERT](#fine-tuning-distilbert)).

## How it works

```
transcript --> DistilBERT (frozen) --> 768-d vector ---+
                                                       +--> fusion --> 7 emotions
audio -------> WavLM (frozen) -------> 768-d vector ---+
```

- **Text:** the sentence is encoded by DistilBERT and the token vectors are averaged.
- **Audio:** the clip (16 kHz mono, cut to 6 s) is encoded by WavLM-base-plus and averaged over time. The layer to use was picked on the dev set (layer 12, although layers 6 to 12 score almost the same).
- **Classifiers:** small networks trained on top of these vectors.

Three ways of combining the two:

| Method | What it does |
|---|---|
| Early fusion | Concatenates both vectors and feeds them to one MLP |
| Late fusion | Averages the class probabilities of the text model and the audio model, with a weight picked on dev |
| Gated fusion | Learns a gate that decides, feature by feature, how much to take from text and from audio |

In the main experiments both encoders are frozen. I did this because I only had a CPU, and it also means every fusion method gets exactly the same inputs.

## Try it

After the features are prepared (steps 1 and 2 under "Running it") and `select_wavlm_layer` results are in place (they are included), train the demo models once:

```bash
python -m scripts.train_demo
```

Then predict the emotion of a random test clip, or of your own recording and its words:

```bash
python -m scripts.predict --example
python -m scripts.predict --audio clip.wav --text "I can't believe you did that!"
```

It prints the prediction from text only, audio only and both together. `--text` or `--audio` can also be used alone. The models were trained on acted sitcom dialogue and get the right answer only a little over half of the time on MELD, so expect mistakes, especially on other kinds of recordings.

## Dashboard

```bash
python -m streamlit run dashboard.py
```

![Overview](docs/screenshots/overview.png)

| | |
|---|---|
| ![Try it](docs/screenshots/try-it.png) | ![3D emotion map](docs/screenshots/emotion-map.png) |
| ![Model comparison](docs/screenshots/comparison.png) | ![Results by emotion](docs/screenshots/by-emotion.png) |

It opens in the browser and has eight pages:

- **Overview:** the main scores and how the pipeline works.
- **3D emotion map:** every test clip as a point in a rotatable 3D space (PCA of the model features), coloured by emotion. Hover to read the line.
- **Try it:** predict the emotion of a random MELD test clip, an uploaded file, or a recording from the microphone, with the words typed in. Shows the text-only, audio-only and combined predictions side by side.
- **Model comparison:** bar chart and data-fraction curves for any metric, with a table view.
- **By emotion:** F1 per emotion and an interactive confusion matrix for every model, seed and data fraction.
- **Training curves:** loss and dev macro-F1 for each run.
- **Test predictions:** filter all 2,610 test clips by emotion, model and right or wrong, and listen to any of them.
- **Dataset:** class counts for each split.

The dashboard shows the frozen-encoder models, not the fine-tuned one. The result pages only need the files in `results/`. "Try it", "3D emotion map" and "Test predictions" also need the demo models from `python -m scripts.train_demo`, and the MELD clips for the test-clip options.

## Dataset

Official MELD splits:

| Split | Utterances used |
|---|---|
| Train | 9,988 |
| Dev | 1,108 |
| Test | 2,610 |

One train clip could not be converted and one dev clip is missing from the download, so those two are left out of both the text and audio models.

The classes are very unbalanced. In the training set neutral is 47.1% while fear and disgust are 2.7% each. The loss is class-weighted, and macro-F1 is the main metric because accuracy mostly reflects the large classes.

## Results

All numbers are on the test set. Early stopping and all other choices used the dev set.

### All training data (mean and standard deviation over 3 seeds)

| Model | Macro-F1 | Weighted-F1 | Accuracy |
|---|---|---|---|
| Text only | 0.386 ± 0.009 | 0.547 | 0.521 |
| Audio only | 0.263 ± 0.015 | 0.379 | 0.348 |
| Early fusion | 0.381 ± 0.021 | 0.547 | 0.521 |
| Late fusion | 0.399 ± 0.001 | 0.562 | 0.540 |
| Gated fusion | 0.407 ± 0.011 | 0.567 | 0.545 |

![Model comparison](results/figures/wavlm_model_comparison.png)

### F1 for each emotion

| Model | anger | disgust | fear | joy | neutral | sadness | surprise |
|---|---|---|---|---|---|---|---|
| Text only | 0.373 | 0.208 | 0.104 | 0.534 | 0.685 | 0.277 | 0.522 |
| Audio only | 0.352 | 0.110 | 0.046 | 0.323 | 0.475 | 0.251 | 0.281 |
| Early fusion | 0.444 | 0.151 | 0.104 | 0.513 | 0.685 | 0.306 | 0.462 |
| Late fusion | 0.436 | 0.204 | 0.103 | 0.539 | 0.697 | 0.317 | 0.497 |
| Gated fusion | 0.437 | 0.199 | 0.114 | 0.551 | 0.696 | 0.339 | 0.515 |

Audio helps most with anger and sadness. No model learned fear in a useful way.

![Gated fusion confusion matrix](results/figures/wavlm_confusion_gated.png)

### Less training data (macro-F1)

| Training data | Text | Audio | Early | Late | Gated |
|---|---|---|---|---|---|
| 10% | 0.360 ± 0.014 | 0.226 ± 0.006 | 0.347 ± 0.007 | 0.369 ± 0.018 | 0.364 ± 0.014 |
| 25% | 0.366 ± 0.023 | 0.247 ± 0.007 | 0.359 ± 0.013 | 0.372 ± 0.019 | 0.372 ± 0.008 |
| 50% | 0.376 ± 0.001 | 0.243 ± 0.010 | 0.383 ± 0.016 | 0.383 ± 0.003 | 0.397 ± 0.001 |
| 75% | 0.392 ± 0.011 | 0.263 ± 0.007 | 0.389 ± 0.007 | 0.401 ± 0.011 | 0.390 ± 0.007 |
| 100% | 0.386 ± 0.009 | 0.263 ± 0.015 | 0.381 ± 0.021 | 0.399 ± 0.001 | 0.407 ± 0.011 |

![Data fraction curves](results/figures/wavlm_fraction_curves.png)

Scores rise only a little with more data, which suggests that the frozen features are the limit here and not the amount of data. I did not see fusion helping more when data is scarce.

### What the gate learned

The average gate value towards text was between 0.57 and 0.64 over the three seeds, and it was almost the same for every emotion. So the model leans somewhat more on text, but I found no sign that it relies on audio for particular emotions.

### Other audio features I tried

Single runs on all training data (seed 42):

| Audio model | Macro-F1 |
|---|---|
| CNN on log-Mel spectrograms, first version | 0.144 |
| CNN on log-Mel spectrograms, current version | 0.179 |
| 34 hand-made statistics (MFCC, pitch, energy and others) with an MLP | 0.205 |
| WavLM (3-seed mean, from the table above) | 0.263 |

The first CNN pooled over the zero padding of short clips. I fixed that and added SpecAugment (this is the CNN in the code now). It did better, but the training loss still barely moved and it stayed below the hand-made statistics, so I switched to a pretrained model.

## Setup

Python 3.14 on Windows was used. No GPU is needed.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The DistilBERT and WavLM weights are downloaded from Hugging Face on first use.

## Running it

**1. Get the data.** Download `MELD.Raw.tar.gz` (about 10.9 GB) from the [MELD repository](https://github.com/declare-lab/MELD) or its [Hugging Face copy](https://huggingface.co/datasets/declare-lab/MELD) and put it in `data/raw/`. Keep around 25 GB of disk space free.

**2. Prepare the data and features.**

```bash
python -m src.data.prepare --archive data/raw/MELD.Raw.tar.gz
python -m scripts.extract_features
python -m scripts.extract_wavlm
```

The WavLM step took about 2 hours on my laptop. It saves its progress, so it can be stopped and started again.

**3. Train and evaluate.**

```bash
python -m scripts.select_wavlm_layer
python -m scripts.run_experiments
python -m scripts.make_plots
```

`run_experiments` skips any run that already has a file in `results/fusion/`. The repository includes my result files, so delete that folder first if you want to train again.

The single-modality baselines can be run with:

```bash
python -m scripts.run_unimodal --model text
python -m scripts.run_unimodal --model hand
python -m scripts.run_unimodal --model audio
```

**Tests:**

```bash
python -m pytest
```

## Fine-tuning DistilBERT

To see how much the frozen text encoder was holding things back, I also fine-tuned all of DistilBERT on the transcripts (4 epochs, batch size 32, learning rate 2e-5, class-weighted loss, best epoch picked on dev). Then I combined it with the same WavLM audio classifier by late fusion, with the weight picked on dev.

```bash
python -m scripts.finetune_text
python -m scripts.fuse_finetuned
```

On my laptop CPU one seed took a bit over an hour. A checkpoint of about 1 GB is saved after every epoch, so an interrupted run carries on where it stopped, and it is deleted when the seed finishes. Run `select_wavlm_layer` and the data preparation first.

Test results (mean and standard deviation over 3 seeds):

| Model | Macro-F1 | Weighted-F1 | Accuracy |
|---|---|---|---|
| Frozen text only | 0.386 ± 0.009 | 0.547 | 0.521 |
| Best frozen fusion (gated) | 0.407 ± 0.011 | 0.567 | 0.545 |
| Fine-tuned text only | 0.420 ± 0.006 | 0.581 | 0.562 |
| Fine-tuned text + audio (late fusion) | 0.432 ± 0.001 | 0.588 | 0.570 |

F1 for each emotion:

| Model | anger | disgust | fear | joy | neutral | sadness | surprise |
|---|---|---|---|---|---|---|---|
| Fine-tuned text only | 0.387 | 0.228 | 0.141 | 0.580 | 0.718 | 0.323 | 0.561 |
| Fine-tuned text + audio | 0.427 | 0.263 | 0.136 | 0.583 | 0.717 | 0.349 | 0.548 |

Audio still helps a little: macro-F1 went up in all 3 seeds (by 0.006 to 0.018), mostly from anger, disgust and sadness. The gain is small, I did not run a significance test, and there are few disgust examples, so I would not claim much from it. Fear is still poor.

I only used late fusion here. The fine-tuned model has already seen the training sentences, so a fusion network trained on its features would learn to trust the text too much.

`notebooks/finetune_distilbert_colab.ipynb` is a version of the text fine-tuning for a Colab GPU. I have not run it, and the results above come from the local script.

## Project layout

```
dashboard.py  interactive dashboard (Streamlit)
configs/     settings (paths, audio parameters, training parameters)
src/         data preparation, features, models, fusion, training, metrics, plots
scripts/     entry points for each step
notebooks/   Colab notebook for fine-tuning
tests/       unit tests
results/     result files (json) and figures
```

## Limitations

- The audio encoder was never fine-tuned, and the text encoder only for the late-fusion comparison. The fraction experiments and the dashboard use frozen encoders.
- Each utterance is classified on its own. The dialogue history is ignored, although it matters a lot for emotion in conversations.
- The clips come from a sitcom, with laughter and overlapping voices, and the emotions are acted.
- Only 3 seeds, and they change the initialisation, data order and training subset, not the test set. There are only 50 fear and 68 disgust examples in the test set.
- The transcripts are the ones provided with MELD. A real system would need speech recognition first.
- The video is not used.

## Possible next steps

- Fine-tune the audio encoder.
- Add the previous utterances as context.
- Pool the audio frames with attention instead of a plain average.

## Acknowledgements

- MELD: Poria et al., "MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations", ACL 2019. The data has its own terms and is not included in this repository.
- DistilBERT: Sanh et al., 2019.
- WavLM: Chen et al., 2022.
- Built with PyTorch, Hugging Face Transformers, librosa and scikit-learn.
- I used an AI assistant (Claude) while building this project.

## License

The code is released under the MIT License.
