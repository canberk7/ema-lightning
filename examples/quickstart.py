"""Say one sentence and save it."""
import logging
from ema_lightning import EMA

logging.basicConfig(level=logging.INFO)

tts = EMA()
speech = tts.say("Merhaba! Bugün hava çok güzel.", path="merhaba.wav")
print(f"{speech.duration:.2f} s at {speech.sample_rate} Hz, seed {speech.seed}")
