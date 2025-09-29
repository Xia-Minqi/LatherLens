# When Mouse hover on image, show LAB value of the pixel.

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Cursor

def display_lab_value(event, image, lab_image, ax):
    if event.inaxes is not ax:
        return
    x, y = int(event.xdata), int(event.ydata)
    if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
        l, a, b = lab_image[y, x]
        ax.set_title(f'LAB: ({l:.2f}, {a:.2f}, {b:.2f})')
        plt.draw()

def main(image_path):

    image = cv2.imread(image_path)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    fig, ax = plt.subplots()
    ax.imshow(rgb_image)
    ax.set_title('Move mouse to see LAB values')
    fig.canvas.mpl_connect('motion_notify_event', lambda event: display_lab_value(event, image, lab_image, ax))
    plt.show()

if __name__ == '__main__':
    image_path = '../sensory/nice.png'
    main(image_path)
