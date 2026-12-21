# How old does this child sound?

Predicting a young child's age (in months) from **what they say** and **how they sound**, using the CHILDES child-language database. Final project for a data science class (DF Final Project), by Alicia Wang.

Slides: [`slides/childes_presentation.pdf`](slides/childes_presentation.pdf)

## What's in this repo

| Folder | What it is |
|---|---|
| `notebook/childes.ipynb` | The full Google Colab notebook: data loading, exploring the data, text models, audio models, improvements, and the web app setup. Every code cell has comments explaining what it does. |
| `webapp/` | A small Gradio web app: upload or record a child's voice and it estimates an age. See [`webapp/README.md`](webapp/README.md). |
| `slides/` | The presentation as a PDF. |

## The two questions

1. **Text:** Given 30 things a child said in a row, can we guess how old the child is?
   Data: the Manchester corpus (12 English-speaking children, recorded from about age 2 to 3).
2. **Audio:** Given recordings of a child's voice, can we guess their age?
   Data: a sample of CHILDES-Aligned (child speech clips with ages).

## Headline results

Lower is better. MAE = mean absolute error, the average number of months the guess is off by.

| Model | How it's tested | MAE (months) |
|---|---|---|
| Text, baseline (always guess the median age) | 3 held-out children | 3.17 |
| Text, ridge regression on word counts + hand-made features | 3 held-out children | 2.87 |
| Text, DistilBERT | 3 held-out children | 2.64 |
| Text, ridge regression | leave-one-child-out | 2.06 |
| **Text, final model** | **leave-one-child-out** | **1.95** |
| Audio, baseline (always guess the median age) | recording held out | 13.96 |
| Audio, single clips | recording held out | 9.97 |
| **Audio, final model (averaged per recording, WavLM + pitch)** | **recording held out** | **8.73** |

"Leave-one-child-out" means we train on 11 children and test on the 12th, then repeat for every child. It's the fairest test, because the model never sees the test child.

The final text model averages two models: a ridge regression (word TF-IDF + hand-made features + grammar markers) and boosted trees (hand-made + grammar features). The audio model works best for ages 2 to 4 and pulls younger and older children toward the middle.

## What we learned about children

As children get older (in this data), sentences get longer (average utterance length 1.70 to 2.63 words), they say "I" much more often (0.7 to 4.2 per 100 words), they use "is/are/am" more, and their voice pitch drops (about 300 Hz under age 3 to about 224 Hz at age 10+).

## Data (not included)

The data comes from [CHILDES](https://childes.talkbank.org/) (TalkBank), which has its own terms of use, so it is **not** in this repo. To re-run the notebook, download the Manchester corpus and the CHILDES-Aligned sample and put them in a Google Drive folder at `MyDrive/childes/`, as the notebook's first cells expect. The trained web app model (`webapp/model/app_voice_age_model.joblib`) is also not included; the notebook cell "App 1" re-creates it.

## Running it

- **Notebook:** open `notebook/childes.ipynb` in Google Colab, mount your Google Drive, and run the cells in order. A full run from "Improve 0" down takes about 15 minutes on CPU.
- **Web app:** see [`webapp/README.md`](webapp/README.md).

## Limits

This is a rough estimate for a class project, not a developmental assessment. The text data covers only 12 children, and the audio model is weak for children under 2 and over 4.
