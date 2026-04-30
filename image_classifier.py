from matplotlib import pyplot as plt
import urllib.request  # Fix: explicitly import urllib.request
import math
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python.components import processors
from mediapipe.tasks.python import vision

# ── Matplotlib style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': False,
    'axes.spines.bottom': False,
    'xtick.labelbottom': False,
    'xtick.bottom': False,
    'ytick.labelleft': False,
    'ytick.left': False,
    'xtick.labeltop': False,
    'xtick.top': False,
    'ytick.labelright': False,
    'ytick.right': False
})


# ── Display helpers ───────────────────────────────────────────────────────────
def display_one_image(image, title, subplot, titlesize=16):
    """Displays one image along with the predicted category name and score."""
    plt.subplot(*subplot)
    plt.imshow(image)
    if len(title) > 0:
        plt.title(title, fontsize=int(titlesize), color='black',
                  fontdict={'verticalalignment': 'center'},
                  pad=int(titlesize / 1.5))
    return (subplot[0], subplot[1], subplot[2] + 1)


def display_batch_of_images(images, predictions):
    """Displays a batch of images with the classifications."""
    images = [image.numpy_view() for image in images]

    rows = int(math.sqrt(len(images)))
    cols = len(images) // rows

    FIGSIZE = 13.0
    SPACING = 0.1
    subplot = (rows, cols, 1)
    if rows < cols:
        plt.figure(figsize=(FIGSIZE, FIGSIZE / cols * rows))
    else:
        plt.figure(figsize=(FIGSIZE / rows * cols, FIGSIZE))

    for i, (image, prediction) in enumerate(zip(images[:rows * cols], predictions[:rows * cols])):
        dynamic_titlesize = FIGSIZE * SPACING / max(rows, cols) * 40 + 3
        subplot = display_one_image(image, prediction, subplot, titlesize=dynamic_titlesize)

    plt.tight_layout()
    plt.subplots_adjust(wspace=SPACING, hspace=SPACING)
    plt.show()


# ── Fix: local-friendly image preview (replaces cv2_imshow from Colab) ────────
DESIRED_HEIGHT = 480
DESIRED_WIDTH = 480

def resize_and_show(image, window_name="Image"):
    h, w = image.shape[:2]
    if h < w:
        img = cv2.resize(image, (DESIRED_WIDTH, math.floor(h / (w / DESIRED_WIDTH))))
    else:
        img = cv2.resize(image, (math.floor(w / (h / DESIRED_HEIGHT)), DESIRED_HEIGHT))
    cv2.imshow(window_name, img)
    cv2.waitKey(2000)        # ← auto-closes after 2 seconds
    cv2.destroyAllWindows()


# ── Download sample images ────────────────────────────────────────────────────
IMAGE_FILENAMES = ['burger.jpg', 'cat.jpg']

for name in IMAGE_FILENAMES:
    url = f'https://storage.googleapis.com/mediapipe-tasks/image_classifier/{name}'
    print(f"Downloading {name}...")
    urllib.request.urlretrieve(url, name)

# Preview the images.
images_cv = {name: cv2.imread(name) for name in IMAGE_FILENAMES}
for name, image in images_cv.items():
    print(name)
    resize_and_show(image, window_name=name)


# ── Download the TFLite model if not already present ─────────────────────────
import os
MODEL_NAME = 'classifier.tflite'
if not os.path.exists(MODEL_NAME):
    print(f"Downloading {MODEL_NAME}...")
    urllib.request.urlretrieve(
        'https://storage.googleapis.com/mediapipe-models/image_classifier/'
        'efficientnet_lite0/float32/1/efficientnet_lite0.tflite',
        MODEL_NAME
    )


# ── Run the classifier ────────────────────────────────────────────────────────
base_options = python.BaseOptions(model_asset_path=MODEL_NAME)
options = vision.ImageClassifierOptions(base_options=base_options, max_results=4)
classifier = vision.ImageClassifier.create_from_options(options)

images = []
predictions = []
for image_name in IMAGE_FILENAMES:
    image = mp.Image.create_from_file(image_name)
    classification_result = classifier.classify(image)

    images.append(image)
    top_category = classification_result.classifications[0].categories[0]
    predictions.append(f"{top_category.category_name} ({top_category.score:.2f})")

display_batch_of_images(images, predictions)
