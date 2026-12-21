"""Child age from voice: a small Gradio web app.

Upload (or record) a child's speech and get an estimated age, a likely range and an age band.
The app itself never changes when you retrain: it loads everything it needs from the model bundle
(model/app_voice_age_model.joblib), which the notebook cell "App 1" creates. To update the model,
replace that one file.
"""
from pathlib import Path
import joblib
import numpy as np
import gradio as gr
from features import load_audio, split_into_chunks, chunk_features

BUNDLE_PATH = Path(__file__).parent / 'model' / 'app_voice_age_model.joblib'
BUNDLE = joblib.load(BUNDLE_PATH)


def age_band(months):
    """Map an age in months to one of the bands saved in the bundle."""
    for band in BUNDLE['bands']:
        if band['from_months'] <= months < band['to_months']:
            return band
    return BUNDLE['bands'][-1]


def predict(audio_path):
    if audio_path is None:
        return 'Please upload or record some audio first.'
    chunks = split_into_chunks(load_audio(audio_path), BUNDLE['settings'])
    if not chunks:
        return 'No speech found: the recording is too short or too quiet. Please try a longer, clearer recording.'

    per_chunk = BUNDLE['model'].predict(chunk_features(chunks, BUNDLE))
    months = float(np.mean(per_chunk))            # average over chunks, like recording averaging in the notebook
    months = round(months)
    band = age_band(months)
    err = round(band['test_mae_months'])
    return (f"## Estimated age: about {as_years(months)}\n\n"
            f"**Likely range:** {as_years(max(months - err, 0))} to {as_years(months + err)} "
            f"(± {err} months, the typical test error at this age)\n\n"
            f"**Age band:** {band['label']}\n\n"
            f"Based on {len(chunks)} chunk(s) of speech.\n\n"
            f"_{BUNDLE['notes']}_")


def as_years(months):
    years, rest = divmod(int(months), 12)
    return f'{years} y {rest} m'


demo = gr.Interface(
    fn=predict,
    inputs=gr.Audio(sources=['upload', 'microphone'], type='filepath', label="Child's speech (only the child talking)"),
    outputs=gr.Markdown(),
    title='How old does this child sound?',
    description=(f"A class project model trained on CHILDES-Aligned recordings. Model version: {BUNDLE['version']}. "
                 'Audio is processed in memory and not stored.'),
    flagging_mode='never',
)

if __name__ == '__main__':
    demo.launch()
