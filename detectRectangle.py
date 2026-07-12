import numpy as np
import cv2


class detectRectangle:
    def __init__(self,image_path):

        image = cv2.imread(image_path)
        if image is None:
            print("Resim yüklenemedi.")
            exit()

        self.img = image

        self.original_image = image.copy()

        self.gray_image =  cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        blur = cv2.GaussianBlur(self.gray_image, (9, 9), 0)

        thresh = cv2.adaptiveThreshold(blur,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,11,2)

        kernel = np.ones((3,3),np.uint8)

        dilated = cv2.dilate(thresh,kernel,iterations=1)

        contours , _ = cv2.findContours(dilated,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

        self.contours = sorted(contours, key=cv2.contourArea, reverse=True)

        self.largest_quadrilateral = None
        self.max_area = 0


    def getImage(self):
        return self.img
    def getOriginalImage(self):
        return self.original_image
    def getGrayImage(self):
        return self.gray_image
    def getBlur(self):
        return self.blur
    def getthresh(self):
        return self.thresh
    def getKernel(self):
        return self.kernel
    def getDilated(self):
        return self.dilated
    def getContours(self):
        return self.contours

    def view_image(self,image):
        cv2.imshow('image',image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def detectIzgara(self):
        for contour in self.contours:
            area = cv2.contourArea(contour)

            if area < 5000:
                continue

            perimeter = cv2.arcLength(contour, True)

            approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)

            if len(approx) == 4 and area > self.max_area:
                self.largest_quadrilateral = approx
                self.max_area = area

        if self.largest_quadrilateral is  None:
            print("Izgara bulunamadı.")
            print("Bu Görselde İşlem Yapılamaz")
            return False


    def straightenIzgara(self):
        if self.largest_quadrilateral is None:
            print("Izgara bulunamadı.")
            print("Bu Görselde İşlem Yapılamaz")
            return False
            # exit()
        else:
            pts = self.largest_quadrilateral.reshape(4,2)
            wrapped_image = self.four_point_transform(self.original_image,pts)
            wrapped_gray = cv2.cvtColor(wrapped_image, cv2.COLOR_BGR2GRAY)
            wrapped_mask = cv2.adaptiveThreshold(wrapped_gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,11,2)
            return wrapped_mask


    def four_point_transform(self,image, pts):
        rect = self.order_points(pts)
        (tl, tr, br, bl) = rect

        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))

        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))

        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]], dtype="float32")

        M = cv2.getPerspectiveTransform(rect, dst)

        warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

        return warped

    def order_points(self,pts):
        rect = np.zeros((4, 2), dtype="float32")

        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]

        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]

        return rect




# image_path = "preproccess/images/image80.jpg"
#
# myImage = detectRectangle(image_path)
# myImage.detectIzgara()

# myImage.view_image(myImage.straightenIzgara())

# print(myImage.getImage())
# print(myImage.getOriginalImage())
# myImage.view_image(myImage.getGrayImage())
# myImage.view_image(myImage.getBlur())
# myImage.view_image(myImage.getthresh())
# myImage.view_image(myImage.getKernel())
# myImage.view_image(myImage.getDilated())
# print(myImage.view_image(myImage.getContours()))
# myImage.detectIzgara()
# myImage.view_image(myImage.straightenIzgara())
