import cv2
import numpy as np
import os
from PIL import Image

path = "dataset"

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
ids = []

for image in os.listdir(path):

    img_path = os.path.join(path,image)

    img = Image.open(img_path).convert('L')
    imgNp = np.array(img,'uint8')

    id = int(image.split(".")[1])

    faces.append(imgNp)
    ids.append(id)

recognizer.train(faces,np.array(ids))

recognizer.save("trainer/trainer.yml")

print("Training Completed")