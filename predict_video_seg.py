import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt

model = YOLO("last.pt")
video_path = "./raw_video/new3N.mp4"
cap = cv2.VideoCapture(video_path)

# with open('log.txt', 'w') as file:
#     pass

# Record settings
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('mask.mp4', fourcc, fps, (frame_width, frame_height))

window_name = "Arm"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 960, 540)

def mask(image, allpoints):
    height, width = image.shape[:2]
    
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    
    for points in allpoints:
        points[:, 0] = points[:, 0] * width
        points[:, 1] = points[:, 1] * height
        points = points.astype(np.int32)

        cv2.fillPoly(mask, [points], 255)
    
    masked_image = cv2.bitwise_and(image, image, mask=mask)
    return masked_image

def process_image(frame, mask):   
    image = mask
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    adaptive_thresh = cv2.adaptiveThreshold(
        gray_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 2)

    mask_black = cv2.inRange(image, np.array([0, 0, 0]), np.array([0, 0, 0]))
    adaptive_thresh[mask_black == 255] = 0

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(adaptive_thresh, connectivity=8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    new = adaptive_thresh.copy()
    new = cv2.morphologyEx(new, cv2.MORPH_CLOSE, kernel)
    new = cv2.morphologyEx(new, cv2.MORPH_CLOSE, kernel)
    new = cv2.morphologyEx(new, cv2.MORPH_OPEN, kernel)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    new = cv2.morphologyEx(new, cv2.MORPH_CLOSE, kernel)
    new = cv2.morphologyEx(new, cv2.MORPH_OPEN, kernel)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    new = cv2.morphologyEx(new, cv2.MORPH_CLOSE, kernel)
    new = cv2.morphologyEx(new, cv2.MORPH_OPEN, kernel)

    white_area_new = np.sum(new == 255)
    non_black_area_image = np.sum(mask_black == 0)
    white_ratio = white_area_new / non_black_area_image
    
    contours, _ = cv2.findContours(new, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    frame_with_contours = frame.copy()
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 2000:
            cv2.drawContours(frame_with_contours, [contour], -1, (0, 255, 0), 2)  # 绿色轮廓

    print(f"Big bubble area ratio: {white_ratio:.4f}")

    # fig, ax = plt.subplots(1, 3, sharex=True, sharey=True)
    # ax[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    # ax[0].set_title('OI')
    # ax[1].imshow(adaptive_thresh, cmap='gray')
    # ax[1].set_title('ATI')
    # ax[2].imshow(new, cmap='gray')
    # ax[2].set_title('OPEN')
    #plt.show()

    return white_ratio, frame_with_contours

def CILLAB(raw, image):
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    L, A, B = cv2.split(lab_image)
    bright_non_yellow_mask = (L > 90) & (B < 136)
    foam = np.zeros_like(image)
    foam[bright_non_yellow_mask] = image[bright_non_yellow_mask]

    # kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    # foam = cv2.erode(foam, kernel, iterations=1)

    green_overlay = np.zeros_like(image)
    green_overlay[:, :] = [0, 255, 0] 

    non_black_mask = np.any(foam != [0, 0, 0], axis=-1)

    output = raw.copy()

    alpha = 0.1
    output[non_black_mask] = cv2.addWeighted(raw[non_black_mask], 1 - alpha, green_overlay[non_black_mask], alpha, 0)

    return output


frame_num = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
        
    frame_num += 1
    print(frame_num)
    allpoints = []
    
    results = model(frame, conf=0.7)[0]
    flag = 0
    classid = results.boxes.cls
    
    for i in range(len(classid)):
    
        if classid[i] == 0:
            allpoints.append(results.masks.xyn[i])

    masked = mask(frame, allpoints)
    
    # cv2.imshow("YOLOv8 Inference", masked)
    # cv2.imwrite(f'{frame_num}.jpg', masked)
    # ratio, result = process_image(frame, masked)
    result = CILLAB(frame, masked)
    # cv2.imshow("Arm", result)
    # cv2.imwrite(f"{frame_num}.jpg", result)
    # with open('log.txt', 'a') as file:
    #     file.write(f'{frame_num}   {ratio}')
    out.write(result)
    flag = 1   
    print('------------------------------')
    
    if flag == 0:
        annotated_frame = results.plot()
        cv2.imshow("Arm", frame)
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    
cap.release()
out.release()
cv2.destroyAllWindows()