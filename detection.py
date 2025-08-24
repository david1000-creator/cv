import cv2
import matplotlib.pyplot as plt
img = cv2.imread("picture_detection.jpg")


img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
plt.subplot(1, 1, 1)
plt.imshow(img_rgb)
# plt.show(/)
path = 'haarcascade_frontalcatface_extended.xml'
catface_data = cv2.CascadeClassifier(cv2.data.haarcascades +path)
righteye_data = cv2.CascadeClassifier(cv2.data.haarcascades +'haarcascade_righteye_2splits.xml')
lefteye_data = cv2.CascadeClassifier(cv2.data.haarcascades +'haarcascade_lefteye_2splits.xml')
face_data = cv2.CascadeClassifier(cv2.data.haarcascades +'haarcascade_frontalface_alt2.xml')
result1 = catface_data.detectMultiScale(img_gray, minSize=(20, 20) )
result2 = righteye_data.detectMultiScale(img_gray, minSize=(20, 20) )[0]
result3 = lefteye_data.detectMultiScale(img_gray, minSize=(20, 20) )[0]
result4 = face_data.detectMultiScale(img_gray, minSize=(20, 20) )[0]
print(result1)
print(result2)
print(result3)
print(result4)
resized_image = cv2.resize(img_rgb, None, fx=0.5, fy =0.5)
x, y, w, h = result2
cv2.rectangle(resized_image, (x*0.5, y*0.5), ((x+w)*0.5, (y+h)*0.5), (0, 0, 255), 5)
# cv2.circle(img_rgb,(80,80), 55,(0,255,0), -1)
# cv2.rectangle(resized_image,(result2[0], result2[1]),(result2[2], result2[3]),(0,255,255),15)
# cv2.circle(resized_image,(result2[0], result2[1]), result2[2],(0,255,255),-1)
cv2.imshow('image', resized_image)
cv2.waitKey(0)
cv2.destroyAllWindows()