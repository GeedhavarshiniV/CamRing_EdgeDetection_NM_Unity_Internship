import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ==============================
# STEP 1: Load Image
# ==============================

image_path = "camring.jpg"
img = cv2.imread(image_path)

if img is None:
    print("Error: Image not found.")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Blur to reduce noise
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# ==============================
# STEP 2: Edge Detection
# ==============================

edges = cv2.Canny(blur, 50, 150)

plt.figure()
plt.imshow(edges, cmap='gray')
plt.title("Detected Edges")
plt.show()

# ==============================
# STEP 3: Detect Center
# ==============================

contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Take largest contour (outer boundary)
largest_contour = max(contours, key=cv2.contourArea)

# Fit enclosing circle
(xc, yc), outer_radius_est = cv2.minEnclosingCircle(largest_contour)
xc, yc = int(xc), int(yc)

# Draw detected center
center_img = img.copy()
cv2.circle(center_img, (xc, yc), 5, (0, 0, 255), -1)

plt.figure()
plt.imshow(cv2.cvtColor(center_img, cv2.COLOR_BGR2RGB))
plt.title("Detected Center")
plt.show()

# ==============================
# STEP 4: Extract Edge Points
# ==============================

ys, xs = np.where(edges > 0)

# ==============================
# STEP 5: Convert to Polar Coordinates
# ==============================

r = np.sqrt((xs - xc)**2 + (ys - yc)**2)
theta = np.degrees(np.arctan2(ys - yc, xs - xc))

# Convert negative angles to 0–360
theta[theta < 0] += 360

# ==============================
# STEP 6: Thickness Calculation (1° interval)
# ==============================

thickness_data = []

for angle in range(0, 360):
    mask = (theta >= angle) & (theta < angle + 1)
    radii = r[mask]

    if len(radii) > 0:
        r_inner = np.min(radii)
        r_outer = np.max(radii)
        thickness = r_outer - r_inner

        thickness_data.append([angle, r_inner, r_outer, thickness])

# Convert to DataFrame
df = pd.DataFrame(thickness_data, columns=["Angle", "Inner_Radius", "Outer_Radius", "Thickness"])

# Save results
df.to_csv("cam_ring_analysis.csv", index=False)

print("Analysis saved as cam_ring_analysis.csv")

# ==============================
# STEP 7: Plot Thickness Variation
# ==============================

plt.figure()
plt.plot(df["Angle"], df["Thickness"])
plt.xlabel("Angle (degrees)")
plt.ylabel("Thickness (pixels)")
plt.title("Thickness Variation Around Cam Ring")
plt.grid(True)
plt.show()

# ==============================
# STEP 8: Visualize Sample Radial Lines
# ==============================

visual_img = img.copy()

for angle in range(0, 360, 30):  # draw every 30 degrees for clarity
    row = df[df["Angle"] == angle]
    if not row.empty:
        r_inner = row["Inner_Radius"].values[0]
        r_outer = row["Outer_Radius"].values[0]

        x_inner = int(xc + r_inner * np.cos(np.radians(angle)))
        y_inner = int(yc + r_inner * np.sin(np.radians(angle)))

        x_outer = int(xc + r_outer * np.cos(np.radians(angle)))
        y_outer = int(yc + r_outer * np.sin(np.radians(angle)))

        cv2.line(visual_img, (x_inner, y_inner), (x_outer, y_outer), (0, 255, 0), 2)

print("Minimum Thickness:", df["Thickness"].min())
print("Maximum Thickness:", df["Thickness"].max())
print("Average Thickness:", df["Thickness"].mean())
print("Standard Deviation:", df["Thickness"].std())

plt.figure()
plt.imshow(cv2.cvtColor(visual_img, cv2.COLOR_BGR2RGB))
plt.title("Measured Thickness Visualization")
plt.show()