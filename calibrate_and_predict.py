import os
import random
from pathlib import Path
import json
from argparse import ArgumentParser

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import pandas as pd

import joblib
import scipy.stats as stats

import calendar
import time
import win32com.client

import copy

def sample_files_from_folder(folder_path, sample_size=10):
    try:
        # List all files in the directory
        files = os.listdir(folder_path)
        
        # Filter out directories, keep only files
        files = [file for file in files if os.path.isfile(os.path.join(folder_path, file))]
        
        # If there are fewer files than the sample size, adjust the sample size
        sample_size = min(sample_size, len(files))
        
        # Randomly sample files from the list
        sampled_files = random.sample(files, sample_size)
        
        return sampled_files
    except Exception as e:
        print(f"An error occurred: {e}")
        return []

def to_cannonical_form(path):
    path_ob = Path(path)
    return f"{path_ob.parts[1]}_{path_ob.parts[3]}.lnk"

def sample_to_path(sample_name):
    if " YAP1_" in sample_name:
        run, img = sample_name.split(" YAP1_")
        return f"./runs/{run} YAP1/out/{img}.png"
    elif "-RelA_" in sample_name:
        run, img = sample_name.split("-RelA_")
        return f"./runs/{run}-RelA/out/{img}.png"
    elif "-NPM1_" in sample_name:
        run, img = sample_name.split("-NPM1_")
        return f"./runs/{run}-NPM1/out/{img}.png"
    
def resolve_symlink(path):
    shell = win32com.client.Dispatch("WScript.Shell")
    shortcut = shell.CreateShortCut(str(path))
    return Path(shortcut.Targetpath)

parser = ArgumentParser()
parser.add_argument("--high", dest="high_src", help="high expression folder to sample from", required=True, type=str)
parser.add_argument("--low", dest="low_src", help="low expression folder to sample from", required=True, type=str)
parser.add_argument("--out", dest="out", help="path to write generated output file", required=False, default=None, type=str)
parser.add_argument("--num", dest="num", help="number of items to sample from each folder", required=True, default=10, type=int)

parser.add_argument("--njob", dest="njob", help="number of workers to use during calibration and measurement", required=False, default=8, type=int)

parser.add_argument("--res", dest="res", help="grid search resolution", required=True, type=int)

parser.add_argument("--threshmode", dest="thresh_mode", help="grid thresh mode", required=False, type=int, default=0)
# possible: 0,1,2,3

parser.add_argument("--aggmode", dest="agg_mode", help="grid agg mode", required=False, type=str, default="median")
# possible: median, mean

parser.add_argument("--satlb", dest="satlb", help="upper saturation bound", required=True, type=int)
parser.add_argument("--satub", dest="satub", help="lower saturation bound", required=False, type=int, default=255)
parser.add_argument("--huelb", dest="huelb", help="lower hue bound", required=True, type=int)
parser.add_argument("--hueub", dest="hueub", help="upper hue bound", required=False, type=int, default=255)

parser.add_argument("--rad", dest="radius", help="crop radius", required=False, type=int, default=7_000)

parser.add_argument("--invalid", dest="invalid_path", help="path to invalid file", required=False, type=str, default=None)

args = parser.parse_args()

print(f"{args=}")

out_path = args.out or f"{int(calendar.timegm(time.gmtime()))}.json"

if args.invalid_path is None:
    invalid_samples = []
else:
    with open(args.invalid_path) as invf:
        invalid_samples = json.load(invf)

print(f"Loaded invalid sample list {invalid_samples=}")

print(f"Result file will be stored at {out_path=}")
print(f"[1/3] Sampling")

num = args.num
folder_path_high = args.high_src
high = list(map(lambda x: x.removesuffix(".png.lnk"), sample_files_from_folder(folder_path_high, num)))

folder_path_low = args.low_src
low = list(map(lambda x: x.removesuffix(".png.lnk"), sample_files_from_folder(folder_path_low, num)))

print(f"Selected: \n\t{num=}\n\t{high=}\n\t{low=}")

print(f"[2/3] Calibrating")

img_path_lows = [Path(x) for x in list(map(sample_to_path, low))]
img_path_highs = [Path(x) for x in list(map(sample_to_path, high))]
print("Reading images...")
cell_image_lows = [cv2.imread(str(x.absolute())) for x in img_path_lows]
cell_image_highs = [cv2.imread(str(x.absolute())) for x in img_path_highs]

print("Doing image conversions...")
img_gray_lows = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in cell_image_lows]
img_gray_highs = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in cell_image_highs]

img_hsv_lows = [cv2.cvtColor(x, cv2.COLOR_BGR2HSV) for x in cell_image_lows]
img_hsv_highs = [cv2.cvtColor(x, cv2.COLOR_BGR2HSV) for x in cell_image_highs]

radius = args.radius

print("Generating masks...")
cmask_low = np.zeros_like(img_hsv_lows[0])
cmask_low = cv2.circle(cmask_low, (cmask_low.shape[1]//2, cmask_low.shape[0]//2), 7000, 1, -1)

cmask_high = np.zeros_like(img_hsv_highs[0])
cmask_high = cv2.circle(cmask_high, (cmask_high.shape[1]//2, cmask_high.shape[0]//2), 7000, 1, -1)

agg_mode = args.agg_mode
thresh_mode = args.thresh_mode

def score(hue_upper_cut, sat_lower_cut):
    if thresh_mode == 0:
        lower = np.array([hue_upper_cut, sat_lower_cut, 0])
        upper = np.array([255, 255, 255])
    elif thresh_mode == 1:
        lower = np.array([0, sat_lower_cut, 0])
        upper = np.array([hue_upper_cut, 255, 255])
    elif thresh_mode == 2:
        lower = np.array([0, 0, 0])
        upper = np.array([hue_upper_cut, sat_lower_cut, 255])
    elif thresh_mode == 3:
        lower = np.array([hue_upper_cut, 0, 0])
        upper = np.array([255, sat_lower_cut, 255])
    else:
        raise ValueError("incorrect thresh mode")
    
    low_mbs = []

    for hsv_img, gray_img in zip(img_hsv_lows, img_gray_lows):
        mask_low = cv2.inRange(hsv_img, lower, upper)
        low_mbs.append(gray_img[(mask_low > 0) & (cmask_low[:, :, 0] > 0)].mean())
    
    high_mbs = []

    for hsv_img, gray_img in zip(img_hsv_highs, img_gray_highs):
        mask_low = cv2.inRange(hsv_img, lower, upper)
        high_mbs.append(gray_img[(mask_low > 0) & (cmask_low[:, :, 0] > 0)].mean())

    if agg_mode == "mean":
        return np.array(low_mbs).mean()-np.array(high_mbs).mean()
    elif agg_mode == "median":
        return np.median(np.array(low_mbs))-np.median(np.array(high_mbs))
    else:
        raise ValueError("incorrect agg mode")

num_workers = args.njob
huelb = args.huelb
hueub = args.hueub
satlb = args.satlb
satub = args.satub
res = args.res

hue_cuts = []
sat_cuts = []
diffs = []
print("Testing cuts...")

queue = []

for hue_upper_cut in tqdm(range(huelb, hueub, res)):
    for sat_lower_cut in range(satlb, satub, res):
        queue.append((hue_upper_cut, sat_lower_cut))

print(f"{len(queue)=}")

results = joblib.Parallel(n_jobs=num_workers, verbose=14)(joblib.delayed(score)(h,s) for h,s in queue)

for (hue_upper_cut, sat_lower_cut), diff in zip(queue, results):
    hue_cuts.append(hue_upper_cut)
    sat_cuts.append(sat_lower_cut)
    diffs.append(diff)
    print(f"{hue_upper_cut=}, {sat_lower_cut=}, {diff=}")

df = pd.DataFrame({"hue_cut": hue_cuts, "sat_cut": sat_cuts, "diffs": diffs})
h, s, diff = df[df["diffs"] == df["diffs"].max()].values[0]
h, s = int(h), int(s)

print(f"FIT: {(h, s, diff)=}")

if diff < 0:
    print("Warning diff does not seperate data well!")

print(f"[3/3] Measure and compare")

if thresh_mode == 0:
    lower = np.array([h, s, 0])
    upper = np.array([255, 255, 255])
elif thresh_mode == 1:
    lower = np.array([0, s, 0])
    upper = np.array([h, 255, 255])
elif thresh_mode == 2:
    lower = np.array([0, 0, 0])
    upper = np.array([h, s, 255])
elif thresh_mode == 3:
    lower = np.array([h, 0, 0])
    upper = np.array([255, s, 255])
else:
    raise ValueError("incorrect thresh mode")

def m_hueb(img_path):
    cell_image = cv2.imread(str(img_path.absolute()))

    img_gray = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY)

    # HSV
    img_hsv = cv2.cvtColor(cell_image, cv2.COLOR_BGR2HSV)

    cmask = np.zeros_like(img_hsv)
    cmask = cv2.circle(cmask, (cmask.shape[1]//2,img_hsv.shape[0]//2), radius, 1, -1)

    mask = cv2.inRange(img_hsv, lower, upper)

    avg_brown_brightness = img_gray[(mask > 0) & (cmask[:, :, 0] > 0)].mean()
    return avg_brown_brightness

# for lows
job_queue = []
for img_path in tqdm(list(map(resolve_symlink, Path(folder_path_low).glob("*.lnk")))):
    job_queue.append(img_path)

print(f"{len(job_queue)=}")

results = joblib.Parallel(n_jobs=num_workers, verbose=14)(joblib.delayed(m_hueb)(job) for job in job_queue)

img_data_lows = {}
for img_path, avg_brown_brightness in zip(job_queue, results):
    key = f"{img_path.parent.parent.stem}_{img_path.stem}"
    img_data_lows[key] = avg_brown_brightness

# for highs
job_queue = []
for img_path in tqdm(list(map(resolve_symlink, Path(folder_path_high).glob("*.lnk")))):
    job_queue.append(img_path)

print(f"{len(job_queue)=}")

results = joblib.Parallel(n_jobs=num_workers, verbose=14)(joblib.delayed(m_hueb)(job) for job in job_queue)

img_data_highs = {}
for img_path, avg_brown_brightness in zip(job_queue, results):
    key = f"{img_path.parent.parent.stem}_{img_path.stem}"
    img_data_highs[key] = avg_brown_brightness

img_data_lows_calc = copy.deepcopy(img_data_lows)
img_data_highs_calc = copy.deepcopy(img_data_highs)

for sample_to_remove in invalid_samples:
    img_data_lows_calc.pop(sample_to_remove, None)
    img_data_highs_calc.pop(sample_to_remove, None)

for sample_to_remove in low:
    img_data_lows_calc.pop(sample_to_remove, None)
    img_data_highs_calc.pop(sample_to_remove, None)

for sample_to_remove in high:
    img_data_lows_calc.pop(sample_to_remove, None)
    img_data_highs_calc.pop(sample_to_remove, None)

low_vals = np.array(list(img_data_lows_calc.values()))
high_vals = np.array(list(img_data_highs_calc.values()))

samples_mean_diff = np.mean(low_vals) - np.mean(high_vals)
samples_median_diff = np.median(low_vals) - np.median(high_vals)

test_res = stats.ttest_ind(255-low_vals, 255-high_vals)

p_val = test_res.pvalue

print(f"{samples_mean_diff=}")
print(f"{samples_median_diff=}")
print(f"{p_val=}")

with open(out_path, "w") as fout:
    json.dump({"high": high, 
               "low": low, 
               "src_high": folder_path_high, 
               "src_low": folder_path_low,

               "invalid_samples": invalid_samples,

               "num_workers": num_workers,
               "huelb": num_workers,
               "hueub": hueub,
               "satlb": satlb,
               "satub": satub,
               "res": res,
               "radius": radius,

               "agg_mode": agg_mode,
               "thresh_mode": thresh_mode,
               
               "h": h,
               "s": s,
               "diff": diff,

               "measured_data": {
                   "img_data_lows": img_data_lows,
                   "img_data_highs": img_data_highs,
               },

               "samples_mean_diff": samples_mean_diff,
               "samples_median_diff": samples_median_diff,
               "samples_p_val": p_val,
               }, fout)