PATH = "/Users/luisreyes/Sonify/SonifyOCT/utilities/runs/physics_based_injection_006_inference_20_02_2026_11_54_24/recording.wav"
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

# plot spectrogram and cutoff at 8196
y, sr = librosa.load(PATH, sr=None)
S = librosa.stft(y)
S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)
plt.figure(figsize=(10, 6))
librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='log')
plt.colorbar(format='%+2.0f dB')
plt.title('Spectrogram (dB)')
plt.ylim(0, 8196)
plt.show()