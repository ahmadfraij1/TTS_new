import os
import json
import torch
import soundfile as sf
from TTS.tts.models.xtts import Xtts
from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainerConfig, XttsAudioConfig
from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.layers.xtts.tokenizer import VoiceBpeTokenizer  # <-- correct tokenizer import

# === Paths ===
CONFIG_JSON = "/home/afraij/Documents/TTS_main/TTS/recipes/ljspeech/xtts_v2/run/training/XTTS_v2.0_original_model_files/config.json"
BASE_DIR = "/home/afraij/Documents/TTS_main/TTS/recipes/ljspeech/xtts_v2/run/training/XTTS_v2.0_original_model_files"

def full_path(p):
    return p if os.path.isabs(p) else os.path.join(BASE_DIR, p)

# Load config.json
with open(CONFIG_JSON, "r") as f:
    config_data = json.load(f)

# Fix paths in model_args
model_args_data = config_data["model_args"]
for key in ["mel_norm_file", "dvae_checkpoint", "xtts_checkpoint", "tokenizer_file"]:
    if key in model_args_data and model_args_data[key]:
        model_args_data[key] = full_path(model_args_data[key])

model_args = GPTArgs(**model_args_data)
audio_cfg_data = config_data.get("audio", {})
audio_config = XttsAudioConfig(**audio_cfg_data)

config = GPTTrainerConfig(output_path=BASE_DIR, model_args=model_args, audio=audio_config)
default_language = "en"
dataset_config = BaseDatasetConfig(language=default_language)

# Initialize model
model = Xtts.init_from_config(config)

# Load and assign tokenizer
model.tokenizer = VoiceBpeTokenizer(model_args.tokenizer_file)

# Load checkpoint with strict=False
checkpoint_raw = torch.load(model_args.xtts_checkpoint, map_location="cpu")
checkpoint = checkpoint_raw.get("model", checkpoint_raw)

print(f"Loading checkpoint from: {model_args.xtts_checkpoint}")
missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
print(f"Missing keys: {missing_keys}")
print(f"Unexpected keys: {unexpected_keys}")

model.eval()

# Test sentence
test_sentences = [{
    "text": "This is a test of my fine-tuned XTTS model.",
    "speaker_wav": ["/home/afraij/Documents/TTS_main/TTS/recipes/ljspeech/LJSpeech-1.1/wavs/LJ001-0003.wav"],
    "language": "en"
}]

for i, example in enumerate(test_sentences):
    text = example["text"]
    speaker_wav_list = example.get("speaker_wav", [])
    language = example.get("language", default_language)

    if not speaker_wav_list:
        print(f"Example {i} missing speaker_wav path, skipping.")
        continue

    speaker_wav_path = full_path(speaker_wav_list[0])

    print(f"\nSynthesizing example {i} with text: {text}")
    print(f"Using speaker WAV: {speaker_wav_path}")
    print(f"Language: {language}")

    out = model.synthesize(
        text=text,
        config=config,
        speaker_wav=speaker_wav_path,
        language=language
    )

    out_wav_path = os.path.join(BASE_DIR, f"output_example_{i}.wav")
    sf.write(out_wav_path, out["wav"], audio_config.output_sample_rate)
    print(f"✅ Saved synthesized audio to: {out_wav_path}")

print("\n✅ All synthesis complete.")
