import cv2
import numpy as np
from matplotlib import pyplot as plt

def load_images(path_A, path_B):
    imgA = cv2.imread(path_A)
    imgB = cv2.imread(path_B)
    
    imgA = cv2.cvtColor(imgA, cv2.COLOR_BGR2RGB)
    imgB = cv2.cvtColor(imgB, cv2.COLOR_BGR2RGB)
    
    imgB = cv2.resize(imgB, (imgA.shape[1], imgA.shape[0]))
    
    A = imgA.astype(np.float32) / 255.0
    B = imgB.astype(np.float32) / 255.0
    return A, B

def blend_color_dodge(A, B):
    epsilon = 1e-8
    return np.where(B >= 1.0, 1.0, np.minimum(1.0, B / (1.0 - A + epsilon)))

def blend_color_burn(A, B):
    epsilon = 1e-8
    return np.where(B <= 0.0, 0.0, np.maximum(0.0, 1.0 - (1.0 - B) / (A + epsilon)))

def blend_darken(A, B):
    return np.minimum(A, B)

def blend_difference(A, B):
    return np.abs(A - B)

A, B = load_images("lion.jpg", "sunrise.jpg")

res_dodge = np.clip(blend_color_dodge(A, B) * 255.0, 0, 255).astype(np.uint8)
res_burn = np.clip(blend_color_burn(A, B) * 255.0, 0, 255).astype(np.uint8)
res_darken = np.clip(blend_darken(A, B) * 255.0, 0, 255).astype(np.uint8)
res_difference = np.clip(blend_difference(A, B) * 255.0, 0, 255).astype(np.uint8)

fig, axs = plt.subplots(2, 2, figsize=(10, 10))

axs[0, 0].imshow(res_dodge)
axs[0, 0].set_title("Izgaismosana (Color Dodge)")
axs[0, 0].axis('off')

axs[0, 1].imshow(res_burn)
axs[0, 1].set_title("Apdedzinasana (Color Burn)")
axs[0, 1].axis('off')

axs[1, 0].imshow(res_darken)
axs[1, 0].set_title("Tumsinasana (Darken)")
axs[1, 0].axis('off')

axs[1, 1].imshow(res_difference)
axs[1, 1].set_title("Atskiribu analize (Difference)")
axs[1, 1].axis('off')

plt.tight_layout()
plt.show()