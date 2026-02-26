import slideio
from tqdm import tqdm
from grid_estimator import *
from labelme_interface import *
import subprocess
import os

# SLIDE_FILE = "Yap1\TMA1326 YAP1 1-300FLEXhigh CSBOOST 8-25-2022.scn"
# SLIDE_FILE = "Yap1\TMA1327 YAP1 1-300FLEXhigh CSBOOST 8-25-2022.scn"
# SLIDE_FILE = "Yap1\TMA1328 YAP1 1-300FLEXhigh CSBOOST 8-25-2022.scn"
# SLIDE_FILE = "Yap1\TMA1524 YAP1 1-300FLEXhigh CSBOOST 8-25-2022.scn"
# SLIDE_FILE = "Yap1\TMA1525 YAP1 1-300FLEXhigh CSBOOST 8-25-2022.scn"

# SLIDE_FILE = "RELA-Prostate Cancer  TMA\TMA1326-RelA 9-1-2022.scn"

# SLIDE_FILE = "RELA-Prostate Cancer  TMA\TMA1327-RelA 9-1-2022.scn"
# SLIDE_FILE = "RELA-Prostate Cancer  TMA\TMA1524-RelA 9-1-2022.scn"
# SLIDE_FILE = "RELA-Prostate Cancer  TMA\TMA1325-RelA 9-1-2022.scn"
# SLIDE_FILE = "RELA-Prostate Cancer  TMA\TMA1525-RelA 9-1-2022.scn"


# SLIDE_FILE = r"CancerTissueData\NPM1-TMA_REVEAL DECLOKER_12052022.scn"
SLIDE_FILE = r"CancerTissueData\Dwead-PC TMA YAP1-IHC.scn"
OUTPUT_PATH = "out"

OPEN_LABELME = True
OVERWRITE_LABELME = True
READ_LABELME = True

# original
C_SIZE = 211
PATCH_SIZE_COEF = 1.
SCALE = 16
P2 = 6
P1 = 5
SIGMA = 0.5

# C_SIZE = 107 # 105
# PATCH_SIZE_COEF = 1.
# SCALE = 8
# P2 = 5.5
# P1 = 40
# SIGMA = 1.5

print("Loading slide file")
slide = slideio.open_slide(path=SLIDE_FILE,)

print("Loading low res image")
scene = slide.get_scene(0)
image = scene.read_block()
src_img = image
print("Done reading image")

high_res_scene = slide.get_scene(1)

image = cv2.bitwise_not(image)

filtered_circles, gray_blurred = hough_circle_detect(image, C_SIZE, SCALE, p2=P2, p1=P1, sigma=SIGMA)

print(f"{len(filtered_circles)=}")

for _ in range(100):
    filtered_circles = neighbor_filter(filtered_circles, 1.25, 2)

print(f"{len(filtered_circles)=}")

filtered_circles = discard_non_local_grid(filtered_circles, 10, 0.7)

print(f"{len(filtered_circles)=}")

refilled = iter_local_infill(filtered_circles, close_mul=1.75)

all_circles = np.vstack((filtered_circles, refilled))

if OVERWRITE_LABELME:
    export_to_labelme(src_img, all_circles[:, :2], C_SIZE)
if OPEN_LABELME:
    print("opening labelme")
    subprocess.run(["python3", "-m", "labelme", "tmp.json"])
if READ_LABELME:
    all_circles = import_from_labelme("tmp.json")

grid_vals = iter_fill_grid_coords(all_circles, 0.5, 0.75)
print(f"{len(grid_vals)=}")
if np.any(grid_vals == -1):
    print(f"There was an issue numbering the samples")
    exit()

patch_size = C_SIZE * PATCH_SIZE_COEF

patches = []

for (x, y), (nx, ny) in zip(all_circles, grid_vals):
    cv2.rectangle(image, (int(x-patch_size), int(y-patch_size)), (int(x+patch_size), int(y+patch_size)), (255, 255, 0), 10)
for (x, y), (nx, ny) in zip(all_circles, grid_vals):
    cv2.putText(image, f"{nx=}, {ny=}", (int(x) -int(C_SIZE)+10, int(y) -int(C_SIZE)), cv2.FONT_HERSHEY_PLAIN, 2, (255,255,255), 3)

for (x, y), (nx, ny) in zip(all_circles, grid_vals):
    patches.append((x-patch_size, y-patch_size))

cv2.imwrite(f"prev.png", cv2.bitwise_not(image))
os.startfile(f"prev.png", "open")

input("Press Enter to Continue")

print(f"Reading patches")
size_x, size_y = convert_length(patch_size*2, patch_size*2, scene, high_res_scene)

for (x, y), (nx, ny) in tqdm(list(zip(patches, grid_vals))):
    print(f"{nx=}, {ny=}")
    high_res_x, high_res_y = convert_coords(x, y, scene, high_res_scene)
    patch_image = high_res_scene.read_block((int(high_res_x), int(high_res_y), int(size_x), int(size_y)))
    cv2.imwrite(f"{OUTPUT_PATH}/{nx}_{ny}.png", patch_image)