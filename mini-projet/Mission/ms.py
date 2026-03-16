from IPython.display import Javascript, display
from google.colab import output
import base64

def save_audio(b64):
    with open("ma_voix.webm", "wb") as f:
        f.write(base64.b64decode(b64))
    print("✅ Voix enregistrée ! Fichier ma_voix.webm prêt")

output.register_callback('notebook.saveAudio', save_audio)

display(Javascript('''
navigator.mediaDevices.getUserMedia({audio: true}).then(stream => {
  let recorder = new MediaRecorder(stream);
  let chunks = [];
  recorder.ondataavailable = e => chunks.push(e.data);
  recorder.start();
  setTimeout(() => {
    recorder.stop();
    let blob = new Blob(chunks, {type: 'audio/webm'});
    let reader = new FileReader();
    reader.onload = () => google.colab.kernel.invokeFunction('notebook.saveAudio', [reader.result.split(',')[1]]);
    reader.readAsDataURL(blob);
  }, 5000);
});
'''))


import librosa
import matplotlib.pyplot as plt
import numpy as np

y, sr = librosa.load("ma_voix.webm")

plt.figure(figsize=(10,3))
plt.plot(y, color='blue')
plt.title("Mon signal temporel")
plt.xlabel("Échantillons")
plt.ylabel("Amplitude")
plt.grid()
plt.show()


N = len(y)
yf = np.fft.rfft(y)
xf = np.fft.rfftfreq(N, 1/sr)

plt.figure(figsize=(10,3))
plt.plot(xf[:N//10], np.abs(yf[:N//10]), color='red')
plt.title("Mon spectre FFT")
plt.xlabel("Fréquence (Hz)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()

# Pitch (fréquence fondamentale)
idx = np.where((xf > 50) & (xf < 400))[0]
pitch = xf[idx[np.argmax(np.abs(yf[idx]))]]
print(f"Ma fréquence fondamentale ≈ {pitch:.1f} Hz")

from IPython.display import Javascript, display
from google.colab import output
import base64

def save_audio(b64):
    with open("voix_binome.webm", "wb") as f:
        f.write(base64.b64decode(b64))
    print("✅ Voix binôme enregistrée !")

output.register_callback('notebook.saveAudio', save_audio)

display(Javascript('''
navigator.mediaDevices.getUserMedia({audio: true}).then(stream => {
  let recorder = new MediaRecorder(stream);
  let chunks = [];
  recorder.ondataavailable = e => chunks.push(e.data);
  recorder.start();
  setTimeout(() => {
    recorder.stop();
    let blob = new Blob(chunks, {type: 'audio/webm'});
    let reader = new FileReader();
    reader.onload = () => google.colab.kernel.invokeFunction('notebook.saveAudio', [reader.result.split(',')[1]]);
    reader.readAsDataURL(blob);
  }, 5000);
});
'''))