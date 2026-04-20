import cv2 as cv
import numpy as np
import time

cap = cv.VideoCapture(1)
if not cap.isOpened():
    print("error: failed to open camera")
    exit()
start_time = time.clock_gettime(time.CLOCK_MONOTONIC)
rec_size = 30
line_height = 32
line_start = 32
light_threshhold = 240
max_value = 255
while True:
    current_time = time.clock_gettime(time.CLOCK_MONOTONIC) - start_time
    time_text = f"{current_time:.2f} sec"

    #get frame
    ret, frame = cap.read()
    if not ret:
        print("error: failed to read frame")
        break

    #add grayscale, blur it and flip it horizontally
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    gray_flip = cv.flip(gray, 1)
    frame_flip = cv.flip(frame,1)
    blurred = cv.GaussianBlur(gray_flip, (9,9),1000)

    #filter only lightest spots, find contours and add time to the frame
    _, thresh = cv.threshold(blurred, light_threshhold, max_value, cv.THRESH_TOZERO)
    contours, hierarchy = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    font = cv.FONT_HERSHEY_SIMPLEX
    cv.putText(frame_flip,time_text,(line_start,line_height), font, 1,(max_value,max_value,max_value),2,cv.LINE_AA)

    #show square around biggest contour and find the vector from screen center to light source
    if len(contours) > 0:
        largest_contour = max(contours, key=cv.contourArea)
        M = cv.moments(largest_contour)
        if M["m00"] > 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            rect = cv.rectangle(frame_flip, (cX+rec_size, cY+rec_size), (cX-rec_size,cY-rec_size),(max_value,0,0) )
            off_target_x = cX-frame_flip.shape[1]/2
            off_target_y = cY-frame_flip.shape[0]/2 
            off_target_str_x = f"{off_target_x:.2f} px"
            off_target_str_y = f"{off_target_y:.2f} px"
            cv.putText(frame_flip,off_target_str_x,(line_start,2*line_height), font, 1,(max_value,max_value,max_value),2,cv.LINE_AA)
            cv.putText(frame_flip,off_target_str_y,(line_start,3*line_height), font, 1,(max_value,max_value,max_value),2,cv.LINE_AA)

    cv.imshow('frame', frame_flip)
    if (cv.waitKey(1) == ord('q')):
        break

cap.release()
cv.destroyAllWindows