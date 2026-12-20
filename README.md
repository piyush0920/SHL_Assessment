# Spoken-English Grammar Scoring Engine

A multimodal regression project that predicts a spoken-English grammar score from short audio recordings. The pipeline combines linguistic information extracted from speech transcripts with acoustic representations learned directly from audio.

**Task:** Predict a continuous grammar score from 0 to 5 using information about both what the speaker says and how the speaker speaks.

## Problem and data

The notebook works with the SHL spoken-English assessment dataset:

| Partition | Samples |
|---|---:|
| Training | 769 labelled recordings |
| Test | 216 recordings |
| Total | 985 recordings |
| Audio duration | Approximately 45–60 seconds per clip |
| Target | Grammar score on a 0–5 scale |

The audio dataset and pretrained model files are not included in this repository. The notebook discovers source files from a Kaggle input environment, so reproducing the full pipeline requires access to the original assessment data and a compatible runtime.

## V14 methodology

V14 combines complementary transcript-based and audio-based signals. The selected final stack uses the **CoLA-enhanced feature variant**.

### 1. Speech transcription

- Transcribe recordings with **Whisper-medium.en**.
- Retain useful speech disfluencies such as fillers, repetitions, and false starts.
- Cache transcript outputs to avoid repeating expensive inference.
- Keep train/test split and filename identity explicit when locating recordings and caches.

### 2. Linguistic and grammar features

Engineer interpretable transcript features across several dimensions:

- Grammar-error density using **LanguageTool**.
- Syntactic structure and dependency features using **spaCy**.
- Sentence length, complexity, and structural variation.
- Vocabulary richness and lexical diversity.
- Repetition, filler words, disfluency, and punctuation patterns.
- GPT-2 language-model perplexity.

### 3. Grammatical acceptability (CoLA)

V14 adds a pretrained **RoBERTa CoLA classifier** (`textattack/roberta-base-CoLA`) as an independent grammatical-acceptability signal. Sentences are scored individually, then aggregated into continuous recording-level features. The frozen classifier is used as a feature extractor; competition test labels are not used to create these features.

### 4. Text representations

- Generate contextual sentence embeddings using **MPNet** (`sentence-transformers/all-mpnet-base-v2`).
- Fine-tune **DeBERTa-v3-base** for transcript-based regression.
- Average a three-seed DeBERTa branch to reduce sensitivity to one initialization.

### 5. Acoustic representations

Extract pooled hidden-state representations from complementary pretrained speech encoders:

- **WavLM-base**
- **WavLM-large**
- **Whisper encoder**

Mean and standard-deviation pooling produce fixed-length acoustic feature vectors. These features preserve speech information that may be weakened or lost during transcription.

### 6. Cross-validation, model comparison, and stacking

- Use **five-fold stratified cross-validation** for the labelled training recordings.
- Generate out-of-fold (OOF) predictions for base regressors and evaluate candidate feature variants.
- Compare engineered-feature, text, acoustic, multimodal, and fine-tuned transformer models.
- Combine the selected base-model predictions using a **non-negative linear stacking model**.
- Compare the baseline engineered-feature variant against the CoLA-enhanced variant and include ablation diagnostics.

## V14 results

The notebook's final recorded OOF comparison is:

| Feature variant | Stacked CV RMSE | Stacked CV Pearson |
|---|---:|---:|
| Baseline engineered features | 0.4777 | 0.9229 |
| **CoLA-enhanced features (selected)** | **0.4760** | **0.9234** |

The selected V14 stack uses the CoLA-enhanced variant and 12 base models. The notebook also records a training RMSE of 0.1890 and training Pearson correlation of 0.9884; these are in-sample values and should not be compared directly with the out-of-fold estimate.

**Interpretation:** V14's selected stack slightly improves on the baseline-feature stack in the recorded five-fold OOF comparison. The difference is modest, so it should be treated as an experimental result rather than evidence of a large performance gain. RMSE is reported on the 0–5 score scale; Pearson is the correlation between predicted and observed scores.

## Architecture at a glance

```text
                    Speech recording
                           |
                  Whisper-medium.en
                     transcription
                           |
           +---------------+----------------+
           |                                |
  Transcript feature branch        Acoustic feature branch
           |                                |
  +--------+---------+           +----------+-----------+
  |        |         |           |          |           |
Grammar  spaCy     GPT-2       WavLM-base WavLM-large Whisper encoder
features syntax perplexity
  |        |         |           |          |           |
  +--------+---------+-----------+----------+-----------+
                           |
                 MPNet text embeddings
                 Fine-tuned DeBERTa
                 CoLA acceptability
                           |
                 Cross-validated base models
                           |
                 Five-fold OOF predictions
                           |
              Non-negative linear stacker
                           |
              Predicted grammar score (0–5)
```

## Repository contents

```text
.
├── README.md
├── shl-assessment-grammer-scoring-final.ipynb
└── piyush_sharma.csv
```

The final notebook contains the V14 workflow and recorded outputs. Audio clips, cached embeddings, checkpoints, and other intermediate artifacts are not committed to this repository.

## Execution notes

The notebook is designed for a Kaggle-style environment and expects the original audio files and CSV labels to be available under the input directory. It uses `/kaggle/input` for data discovery and `/kaggle/working` for generated artifacts and caches.

A GPU-backed runtime is strongly recommended because the workflow loads large pretrained speech and language models. Install compatible versions of the dependencies used by the notebook, for example:

```bash
pip install numpy pandas scikit-learn scipy matplotlib seaborn \
  librosa soundfile transformers sentence-transformers \
  torch spacy language-tool-python jupyter tqdm
```

Additional setup may be required for the LanguageTool Java runtime, the spaCy language model, and pretrained model downloads. This is a dependency starting point rather than a fully pinned environment; the repository does not currently include a `requirements.txt` or environment lockfile.

The notebook includes switches for expensive stages (WavLM-base, WavLM-large, Whisper encoder, DeBERTa fine-tuning, and additional fine-tuning seeds). Cached features can reduce repeat execution time, but cache files are generated artifacts and are not included in the repository.

## Limitations and responsible use

- The dataset is relatively small; generalisation to different accents, recording conditions, ages, and speech contexts has not been established.
- Labels are subjective ratings, which places a practical limit on how precisely small RMSE differences should be interpreted.
- Automatic speech recognition can normalise or mis-transcribe speaker errors. The acoustic branches help retain speech information beyond the transcript.
- Predictions may be compressed near the lowest and highest score values.
- Cross-validation results are estimates on this dataset, not a guarantee of performance on unseen populations or assessment settings.
- A predicted score should not be treated as a definitive measure of a person's communication ability.

## Author

**Piyush Sharma**  
[GitHub](https://github.com/piyush0920) · [Portfolio](https://piyush0920.github.io/) · [LinkedIn](https://www.linkedin.com/in/piyush0920/)
