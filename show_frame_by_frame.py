import numpy as np
import cv2
import os,sys

if sys.argv[1]=='-h' or sys.argv[1]=='--help':
    print("""
    Show video frame by frame. 
    "-" and "=" are used for one frame backward and forward.
    "[" and "]" are used for ten frames backward and forward.

    Usage: %s video_name [-nolabel] [-rescale float] [-rotate int]
    """%sys.argv[0])
    sys.exit()

if "-nolabel" in sys.argv:
    isLabel = False
else:
    isLabel = True

scale = 1.0
rotate = 0
if '-rescale' in sys.argv:
    i = sys.argv.index('-rescale')
    scale = float(sys.argv[i+1])
if '-rotate' in sys.argv:
    i = sys.argv.index('-rotate')
    rotate = int(sys.argv[i+1])


cap = cv2.VideoCapture(sys.argv[1])
length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
print("""
        Use "-", "+" for one frame change, "[", "]" for 10 frames change.
""")
print('total frames:', length)
print('FPS:', fps)

ret, frame = cap.read()
print(frame.shape, frame.dtype)
new_shape = (int(frame.shape[1]*scale), int(frame.shape[0]*scale))
frame = cv2.resize(frame, new_shape)
if rotate>0:
    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
elif rotate<0:
    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
## for labeling frame index
if isLabel:
    x, y = 50, 50 # position of text
    font = cv2.FONT_HERSHEY_SIMPLEX
    fontscale = 1
    fontcolor = (255, 255, 255)
    fontcolor1 = (0, 0, 0)

    cv2.putText(frame,"Frame: 1/%d"%length, (x,y), font, fontscale, fontcolor)
    cv2.putText(frame,"Frame: 1/%d"%length, (x,y+25), font, fontscale, fontcolor1)

cv2.imshow(sys.argv[1], frame)


iframe_num = ''
index = 0
old_index = 0
isQuit = False
while(1):

    key = cv2.waitKey(0)
    if key==27:
        break
    while key!=27 and (key not in [ord('q'), ord('='), ord('-'), ord('['), ord(']'), ord('s'), ord('g')]):
        if key>=0:
            iframe_num += chr(key)
        key = cv2.waitKey(100)

        """ In case the window was closed by clicking the "x" button """
        if cv2.getWindowProperty(sys.argv[1], cv2.WND_PROP_VISIBLE)<1:
            print(iframe_num, isQuit)
            isQuit = True
            break

    if isQuit: break
    if key == ord('q'):
        break

    if key == ord('s'):
        print('Save snapshot')
        iframe_num = ''
        cv2.imwrite('snapshot.png', frame)
        continue


    if key == ord('='):
        iframe_num = ''
        if index<length-1:
            index += 1
        else:
            continue
    elif key==ord('-'):
        iframe_num = ''
        if index>0:
            index -= 1
        else:
            continue
    elif key==ord('['):
        iframe_num = ''
        index -= 10
        if index<1:
            index = 0
    elif key==ord(']'):
        iframe_num = ''
        index += 10
        if index>length-1:
            index = length-1
    elif key==ord('g'):
        try:
            iframe = int(iframe_num)
            if iframe>=length:
                iframe = 0
            index = iframe
            iframe_num = ''
        except:
            pass

    if old_index==index:
        continue 

    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ret, frame = cap.read()
    frame = cv2.resize(frame, new_shape)
    if rotate>0:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rotate<0:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if isLabel:
        cv2.putText(frame,
                    "Frame: %d/%d"%(index+1, length), 
                    (x,y), font, fontscale, fontcolor)
        cv2.putText(frame,
                    "Frame: %d/%d"%(index+1, length), 
                    (x,y+25), font, fontscale, fontcolor1)

    cv2.imshow(sys.argv[1], frame)
    old_index = index

cap.release()
cv2.destroyAllWindows()
