import numpy as np
import cv2 as cv
import glob

CHECKERBOARD = (6, 9)
SQUARE_SIZE = 27 # 27 mm

def get_corners(i, image, checkerboard_size, plot = False):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        # Define the criteria for the cornerSubPix algorithm:
        # - cv.TERM_CRITERIA_EPS: Stop the algorithm when the specified accuracy is reached.
        # - cv.TERM_CRITERIA_MAX_ITER: Stop the algorithm after the specified number of iterations.
        # - Max iterations: 30
        # - Accuracy: 0.001
        criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        # Find the chess board corners
        ret, corners = cv.findChessboardCorners(gray, checkerboard_size, cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_NORMALIZE_IMAGE)
        # If found, add object points, image points
        if ret == True:
            # Refine the corner positions
            # Arguments:
            # - gray: Input image
            # - corners: Initial positions of the input corners
            # - winSize: Half of the side length of the search window
            # - zeroZone: Half of the size of the dead region in the middle of the search zone over which the summation in the formula below is not done
            # - criteria: Criteria for termination of the iterative process of corner refinement
            corners2 = cv.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
            if plot:
                # Draw and display the corners
                cv.drawChessboardCorners(image, checkerboard_size, corners2, ret)
                cv.imwrite(f'output/calibration/corners_{i}.jpeg', image)
                cv.imshow(f'corners_{i}', cv.resize(image, None, fx=0.5, fy=0.5))
                cv.waitKey(0)
            
            corners2 = corners2.reshape(-1,2)
            
            return corners2
        return None

# 3D points on the board
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2) * SQUARE_SIZE
objpoints, imgpoints = [], [] # Object points: 3D, Image points: 2D
image_size = None

files = glob.glob("images/calibration/*.jpeg")
for i, file in enumerate(files):
    img = cv.imread(file)
    if image_size is None:
        image_size = (img.shape[1], img.shape[0])   # (width, height)

    corners = get_corners(i, img, CHECKERBOARD, True)
    if corners is None:
        print(f"Failed to find corners in image {i}. Skipping this image.")
        continue

    objpoints.append(objp)
    imgpoints.append(corners.astype(np.float32))

rms, K, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, image_size, None, None, flags=cv.CALIB_FIX_K3)

print("RMS error:", rms)
print("K =\n", K)
print("dist =", dist.ravel())
print("image_size =", image_size)

for i in range(len(objpoints)):
    proj, _ = cv.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
    err = cv.norm(imgpoints[i].reshape(-1, 1, 2), proj, cv.NORM_L2) / np.sqrt(len(proj))
    print(f"image {i}: {err:.3f} px")

np.savez("calib.npz", K=K, dist=dist, size=np.array(image_size))