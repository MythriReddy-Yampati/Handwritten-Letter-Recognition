import cv2
import numpy as np
from tensorflow.keras.models import load_model

print("Loading trained model...")

model = load_model("models/handwritten_letter_model.h5")

canvas = np.ones((280,280),dtype="uint8")*255

drawing=False

def draw(event,x,y,flags,param):

    global drawing

    if event==cv2.EVENT_LBUTTONDOWN:
        drawing=True

    elif event==cv2.EVENT_MOUSEMOVE:
        if drawing:
            cv2.circle(canvas,(x,y),8,(0,0,0),-1)

    elif event==cv2.EVENT_LBUTTONUP:
        drawing=False


cv2.namedWindow("Draw Letter")
cv2.setMouseCallback("Draw Letter",draw)


def preprocess(img):

    img=cv2.bitwise_not(img)

    _,img=cv2.threshold(img,100,255,cv2.THRESH_BINARY)

    coords=cv2.findNonZero(img)

    if coords is None:
        return None

    x,y,w,h=cv2.boundingRect(coords)

    img=img[y:y+h,x:x+w]

    size=max(w,h)

    square=np.zeros((size,size),dtype="uint8")

    y_offset=(size-h)//2
    x_offset=(size-w)//2

    square[y_offset:y_offset+h,x_offset:x_offset+w]=img

    img=cv2.resize(square,(28,28))

    img=img/255.0

    img=img.reshape(1,28,28,1)

    return img


while True:

    cv2.imshow("Draw Letter",canvas)

    key=cv2.waitKey(1)&0xFF

    if key==ord("p"):

        img=preprocess(canvas)

        if img is None:
            print("Nothing drawn")
            continue

        prediction=model.predict(img)

        letter=chr(np.argmax(prediction)+65)

        print("Predicted Letter:",letter)

    elif key==ord("c"):
        canvas[:]=255

    elif key==ord("q"):
        break


cv2.destroyAllWindows()