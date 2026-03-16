import numpy as np
import matplotlib.pyplot as plt
from scipy import signal   # pour spectrogramme
import scipy.io.wavfile as wav  # pour sauvegarder les sons (écoute locale)

A = 1.0
f0 = 10
phi = 0
fs = 100
duree = 1.0

t = np.arange(0, duree, 1/fs)
x = A * np.sin(2 * np.pi * f0 * t + phi)

plt.figure(figsize=(10,4))
plt.plot(t, x, 'b-', linewidth=2)
plt.title("1.1 - Signal sinusoïdal x(t) = sin(2π·10·t)")
plt.xlabel("Temps (s)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()

bruit = np.random.normal(0, 0.5, len(x))   # Bruit Blanc Gaussien
y = x + bruit

plt.figure(figsize=(10,4))
plt.plot(t, x, 'b-', label="Signal pur", linewidth=2)
plt.plot(t, y, 'r-', alpha=0.7, label="Signal bruité")
plt.title("1.2 - Signal pur vs signal bruité")
plt.xlabel("Temps (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)
plt.show()

n = np.arange(0, 100)
porte = np.zeros(100)
porte[20:41] = 1                     # porte entre indices 20 et 40

conv = np.convolve(porte, porte, mode='full')

plt.figure(figsize=(10,4))
plt.plot(conv, 'g-', linewidth=2)
plt.title("1.3 - Convolution de la porte avec elle-même")
plt.xlabel("Échantillons")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()

print("Observation : le résultat est un signal triangulaire (largeur doublée).")


# TP2  2.1 Analyse spectrale d’un son pur
fs = 44100
t = np.arange(0, 1, 1/fs)
signal = np.sin(2*np.pi*440*t) + np.sin(2*np.pi*880*t)   # La3 + La4

Y = np.fft.fft(signal)
freq = np.fft.fftfreq(len(t), 1/fs)

plt.figure(figsize=(10,4))
plt.plot(freq[:len(freq)//2], np.abs(Y)[:len(Y)//2], 'r-')
plt.title("2.1 - Module de la FFT (spectre en Hz)")
plt.xlabel("Fréquence (Hz)")
plt.ylabel("Amplitude")
plt.xlim(0, 2000)
plt.grid(True)
plt.show()



# Ajout du bruit (sifflement 5000 Hz) 2.2 Identification et Filtrage d’un bruit
fbruit = 5000
signal_bruit = signal + 0.1 * np.sin(2*np.pi*fbruit*t)

# FFT
Yb = np.fft.fft(signal_bruit)
freq = np.fft.fftfreq(len(t), 1/fs)

# Filtre coupe-bande (Notch) autour de 5000 Hz
idx = np.argmin(np.abs(freq - fbruit))
Yb[idx-30:idx+31] = 0
Yb[-idx-30:-idx+31] = 0

# Reconstruction
signal_filtre = np.real(np.fft.ifft(Yb))

# Tracés
plt.figure(figsize=(12,6))
plt.subplot(2,1,1)
plt.plot(t[:2000], signal_bruit[:2000], 'r-', label="Bruité")
plt.plot(t[:2000], signal_filtre[:2000], 'b-', label="Filtré")
plt.title("Signal temporel avant / après filtrage")
plt.legend()
plt.grid()

plt.subplot(2,1,2)
plt.plot(freq[:len(freq)//2], np.abs(Yb)[:len(Yb)//2])
plt.title("Spectre après filtrage (pic 5000 Hz supprimé)")
plt.xlabel("Fréquence (Hz)")
plt.xlim(0, 6000)
plt.grid()
plt.show()

# Sauvegarde pour écoute locale
wav.write("signal_filtre.wav", fs, signal_filtre.astype(np.float32))
print("Fichier 'signal_filtre.wav' créé → écoutez-le avec VLC ou Audacity")


#  TP3 Partie 1 : Audio et Repliement (Aliasing)

fs = 44100
t = np.arange(0, 1, 1/fs)
# Signal avec fréquence aiguë pour montrer l'aliasing
signal = np.sin(2*np.pi*440*t) + 0.6 * np.sin(2*np.pi*8000*t)

# Sous-échantillonnage sauvage (1/10)
signal_down = signal[::10]
fs_down = fs // 10

# Sauvegarde pour écoute
wav.write("original.wav", fs, signal.astype(np.float32))
wav.write("downsampled.wav", fs_down, signal_down.astype(np.float32))
print("Écoutez 'original.wav' puis 'downsampled.wav' → les aigus deviennent graves !")

# Spectrogrammes
plt.figure(figsize=(12,6))
plt.subplot(2,1,1)
plt.specgram(signal, Fs=fs, NFFT=1024, cmap='viridis')
plt.title("Spectrogramme original")
plt.ylabel("Fréquence (Hz)")

plt.subplot(2,1,2)
plt.specgram(signal_down, Fs=fs_down, NFFT=256, cmap='viridis')
plt.title("Spectrogramme après sous-échantillonnage (aliasing visible)")
plt.xlabel("Temps (s)")
plt.ylabel("Fréquence (Hz)")
plt.show()

print("Observation : les sons aigus (8000 Hz) se replient vers des fréquences graves.")

# Partie 2 : Image et Quantification

# Image de dégradé (256 niveaux de gris)
x = np.linspace(0, 255, 256)
img = np.tile(x, (256, 1)).astype(np.uint8)

plt.figure(figsize=(14,8))

plt.subplot(2,2,1)
plt.imshow(img, cmap='gray')
plt.title("Image originale (8 bits - 256 niveaux)")

# 2 bits (4 niveaux)
img_2b = (img // 64) * 64
plt.subplot(2,2,2)
plt.imshow(img_2b, cmap='gray')
plt.title("Quantification 2 bits (4 niveaux)")

# 1 bit (2 niveaux)
img_1b = (img // 128) * 128
plt.subplot(2,2,3)
plt.imshow(img_1b, cmap='gray')
plt.title("Quantification 1 bit (2 niveaux)")

# Pixelisation (résolution /8)
img_small = img[::8, ::8]
img_pixel = np.repeat(np.repeat(img_small, 8, axis=0), 8, axis=1)
plt.subplot(2,2,4)
plt.imshow(img_pixel, cmap='gray')
plt.title("Pixelisation (résolution divisée par 8)")

plt.tight_layout()
plt.show()

print("Observation : apparition de 'banding' (contouring) sur les dégradés + effet escalier.")