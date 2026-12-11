import cv2
import numpy as np
from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent)

# Mission 1: Rescue the Message
img = 255 - cv2.imread('noisy_message.png', 0)
clean = 255 - cv2.imread('clean_reference.png', 0)
k = np.ones((3, 3), np.uint8)

a = cv2.morphologyEx(img, cv2.MORPH_CLOSE, k)
a = cv2.morphologyEx(a, cv2.MORPH_OPEN, k)
b = cv2.morphologyEx(img, cv2.MORPH_OPEN, k)
b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, k)

print('Close-Open:', np.sum(a != clean))
print('Open-Close:', np.sum(b != clean))
print('Kernel:', k)
cv2.imwrite('message.png', 255 - a)

# Closing first fills holes and repairs letters.
# Opening then removes noise from the repaired image.

# Mission 2: Coins and Aliens
img = cv2.imread('lecture_coins_aliens.png', 0)
_, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
y, x = np.ogrid[-13:14, -13:14]
k = (x*x + y*y <= 169).astype(np.uint8)
coins = cv2.morphologyEx(img, cv2.MORPH_OPEN, k)
print('Coins:', cv2.connectedComponents(coins)[0] - 1)

key = -np.ones((20, 20), np.int8)
key[7:13, 1:19] = 1
key[1:19, 7:13] = 1
hits = cv2.morphologyEx(img // 255, cv2.MORPH_HITMISS, key)
print('Aliens:', np.count_nonzero(hits))
cv2.imwrite('coins.png', 255 - coins)
cv2.imwrite('aliens.png', hits * 255)
