import glob
from PIL import Image
import cv2
import os

path = "data sample/08_08_23/f_i1"
video_name = 'video.avi'    

files = glob.glob(path + "/*.jpg")

# Display files as video
# for file in files:
#     print(file)
#     img = Image.open(file)
#     img.show()

frame = cv2.imread(files[0])
height, width, layers = frame.shape

video = cv2.VideoWriter(video_name, 0, 1, (width,height))

for image in files:
    video.write(cv2.imread(image))

cv2.destroyAllWindows()
video.release()