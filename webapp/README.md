# Child age from voice: Gradio web app

Upload or record a child's speech, and the app estimates an age (for example "about 2 y 9 m"), a likely range and an age band, such as "2-3 years".

## Files

| File | What it is | Do you change it when you retrain? |
|---|---|---|
| `model/app_voice_age_model.joblib` | The trained model plus all its settings: WavLM layers, pitch range, chunk length, age bands and test errors | **Yes. This is the only file that changes.** |
| `features.py` | Turns audio into model inputs: WavLM embedding and pitch | Only if you add or change a feature type |
| `app.py` | The web page: upload, predict, show the result | Rarely |
| `requirements.txt` | Python packages, with scikit-learn pinned to the version used in training | If Colab's versions change |

## How a prediction works

1. Load the audio as 16 kHz mono.
2. Cut it into short chunks (3 seconds by default), skipping silence.
3. For each chunk, compute WavLM layers 3, 6, 9 and 12, each averaged over time and then averaged together (768 numbers), plus 7 pitch numbers, as in the notebook (Improve A3).
4. Ridge predicts an age for each chunk. The app averages the chunk predictions, the same idea as recording averaging in the notebook.
5. It shows the estimated age, a likely range (± the typical test error at that age) and the age band.

## Updating the model

1. Improve the model in the notebook. The model must take a DataFrame of the columns listed in the bundle and return age in months.
2. Re-run the cell **App 1**. It saves a new bundle with a new version string and refreshes the band errors.
3. The app reads the new `model/app_voice_age_model.joblib` the next time it starts. The app code stays the same.

If the new model uses a new kind of feature, such as speech rate from a speech recogniser, add a function for it in `features.py` and add its columns in `chunk_features()`.

## Run it

- **In Colab:** run the cell **App 3** to test the app, then **App 4** to start it. App 4 prints a temporary public link (about 72 hours, only while Colab is running).
- **On your own computer:** `pip install -r requirements.txt`, then `python app.py`, and open the local address it prints.

## Limits to state in the app and the presentation

- Most reliable for ages 2 to 4. It pulls younger and older children toward the middle.
- The recording should contain only the child's voice, not adults.
- Recording setups unlike CHILDES may do worse.
- This is a rough estimate, not a developmental assessment. Uploads are not stored.
