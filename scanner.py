import cv2
import numpy

image = cv2.imread("expl/photo.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
mask = result[1]

result = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = result[0]
biggest = max(contours, key=cv2.contourArea)

length = cv2.arcLength(biggest, True)
corners = cv2.approxPolyDP(biggest, 0.02 * length, True)

if len(corners) != 4:
    print("Не знайдено 4 кути")
    exit()

points = []
for corner in corners:
    points.append(corner[0])

def get_y(point):
    return point[1]

def get_x(point):
    return point[0]

points.sort(key=get_y)
top = points[0:2]
bottom = points[2:4]
top.sort(key=get_x)
bottom.sort(key=get_x)

old_points = numpy.float32([top[0], top[1], bottom[1], bottom[0]])
new_points = numpy.float32([[0, 0], [600, 0], [600, 850], [0, 850]])

matrix = cv2.getPerspectiveTransform(old_points, new_points)
scan = cv2.warpPerspective(image, matrix, (600, 850))
cv2.imwrite("scan.png", scan)