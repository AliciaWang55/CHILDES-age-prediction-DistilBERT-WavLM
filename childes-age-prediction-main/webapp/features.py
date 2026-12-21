"""Turn an audio file into the numbers the age model was trained on.

This must compute features exactly the way the notebook did (Audio 1 for pitch, Audio 10 for WavLM).
If you change how features are made in the notebook, change them here too.
All settings (which WavLM model, which layers, pitch range, chunk length) come from the saved model
bundle, so retraining with different settings usually needs no code change here.
"""
import numpy as np
import pandas as pd
import torch
import librosa
import parselmouth
from transformers import AutoFeatureExtractor, AutoModel

SAMPLE_RATE = 16000          # WavLM and the CHILDES-Aligned clips both use 16 kHz mono
_wavlm_cache = {}            # load WavLM once, then reuse it for every request


def load_audio(path):
    """Read any common audio file (wav, mp3, m4a, ...) as 16 kHz mono floats between -1 and 1."""
    wave, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return wave.astype(np.float32)


def split_into_chunks(wave, settings):
    """Cut a long recording into short chunks, like the short clips the model was trained on.
    Chunks that are too short or nearly silent are skipped."""
    size = int(settings['chunk_seconds'] * SAMPLE_RATE)
    chunks = []
    for start in range(0, len(wave), size):
        chunk = wave[start:start + size]
        long_enough = len(chunk) >= settings['min_chunk_seconds'] * SAMPLE_RATE
        loud_enough = np.sqrt(np.mean(chunk ** 2)) >= settings['silence_rms']
        if long_enough and loud_enough:
            chunks.append(chunk)
    return chunks


def wavlm_embedding(chunk, settings):
    """Average WavLM's hidden states over time, for each chosen layer (768 numbers per layer).
    layer_mode 'mean' averages the layers into one 768-number vector; 'concat' puts them side by side."""
    name = settings['wavlm_name']
    if name not in _wavlm_cache:
        _wavlm_cache[name] = (AutoFeatureExtractor.from_pretrained(name), AutoModel.from_pretrained(name).eval())
    extractor, model = _wavlm_cache[name]
    inputs = extractor([chunk], sampling_rate=SAMPLE_RATE, return_tensors='pt')
    with torch.no_grad():
        hidden = model(inputs['input_values'], output_hidden_states=True).hidden_states
    per_layer = [hidden[layer][0].mean(dim=0).numpy() for layer in settings['wavlm_layers']]
    if settings.get('layer_mode', 'concat') == 'mean':
        return np.mean(per_layer, axis=0)
    return np.concatenate(per_layer)


def pitch_features(chunk, pitch):
    """The 7 pitch numbers from the notebook's extract_pitch() (Praat autocorrelation)."""
    f0 = parselmouth.Sound(chunk.astype(np.float64), sampling_frequency=SAMPLE_RATE).to_pitch_ac(
        time_step=pitch['time_step'], pitch_floor=pitch['floor_hz'], pitch_ceiling=pitch['ceiling_hz']
    ).selected_array['frequency']
    voiced = f0[f0 > 0]
    out = {'voiced_fraction': float(len(voiced) / len(f0)) if len(f0) else 0.0}
    if len(voiced) >= 3:
        out.update({'f0_mean_hz': np.mean(voiced), 'f0_median_hz': np.median(voiced), 'f0_sd_hz': np.std(voiced),
                    'f0_iqr_hz': np.percentile(voiced, 75) - np.percentile(voiced, 25),
                    'f0_p10_hz': np.percentile(voiced, 10), 'f0_p90_hz': np.percentile(voiced, 90)})
    else:  # too little voicing: leave as missing, the model's imputer fills these in
        out.update({c: np.nan for c in ['f0_mean_hz', 'f0_median_hz', 'f0_sd_hz', 'f0_iqr_hz', 'f0_p10_hz', 'f0_p90_hz']})
    return out


def chunk_features(chunks, bundle):
    """One row of model inputs per chunk, with columns in exactly the order the model expects."""
    s = bundle['settings']
    rows = []
    for chunk in chunks:
        emb = wavlm_embedding(chunk[:int(s['max_seconds'] * SAMPLE_RATE)], s)
        row = {f"{s['wavlm_prefix']}{i}": v for i, v in enumerate(emb)}
        row.update(pitch_features(chunk, s['pitch']))
        rows.append(row)
    return pd.DataFrame(rows)[bundle['columns']]
