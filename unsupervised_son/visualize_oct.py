import os
import cv2
path = "/Users/luisreyes/Sonify/SonifyOCT/data_sample_full/08_08_23/f_i2"


# Show oct images as video in order


for file in sorted(os.listdir(path)):
    if file.endswith(".jpg") or file.endswith(".png"):
        file_path = os.path.join(path, file)
        img = cv2.imread(file_path)
        # img = cv2.resize(img, (128, 128))
        img = cv2.resize(img, (224, 224))
        cv2.imshow("OCT Video", img)
        cv2.waitKey(100)  # Wait for 100 ms between frames