import numpy as np
import cv2
import matplotlib.pyplot as plt

from google.colab import files
uploaded = files.upload()

img = cv2.imread(list(uploaded.keys())[0])
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img)
plt.title("Image originale")
plt.axis("off")

message = "Hello SupNum"

print("Message original :", message)

binary_message = ''.join(format(ord(i),'08b') for i in message)

print("Message binaire :")
print(binary_message)

stego = img.copy()
data_index = 0

for row in range(stego.shape[0]):
    for col in range(stego.shape[1]):
        for channel in range(3):

            if data_index < len(binary_message):

                pixel = int(stego[row, col, channel])

                pixel = pixel & ~1
                pixel = pixel | int(binary_message[data_index])

                stego[row, col, channel] = pixel

                data_index += 1

plt.imshow(stego)
plt.title("Image avec message caché")
plt.axis("off")

bits = ""

for row in range(stego.shape[0]):
    for col in range(stego.shape[1]):
        for channel in range(3):

            bits += str(stego[row,col,channel] & 1)

chars = [bits[i:i+8] for i in range(0,len(bits),8)]

decoded = ""

for c in chars:
    decoded += chr(int(c,2))

    if decoded.endswith("SupNum"):
        break

print("Message décodé :", decoded)