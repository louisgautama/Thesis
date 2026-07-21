import cv2
import os

# Folder containing images
image_folder = 'deadend'

# Output video file
output_video = 'deadend.mp4'

# Get all image filenames from the folder, sorted by name
images = sorted([img for img in os.listdir(image_folder) if img.endswith(('png', 'jpg', 'jpeg'))])

# Check if there are images in the folder
if not images:
    print("No images found in the folder.")
    exit()

# Read the first image to get the size (assuming all images are the same size)
first_image = cv2.imread(os.path.join(image_folder, images[0]))
height, width, layers = first_image.shape

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for .mp4
video = cv2.VideoWriter(output_video, fourcc, 20, (width, height))  # 30 FPS

# Loop through images and write them to the video
for image in images:
    img_path = os.path.join(image_folder, image)
    frame = cv2.imread(img_path)
    video.write(frame)

# Release the video writer
video.release()

print(f"Video saved as {output_video}")
