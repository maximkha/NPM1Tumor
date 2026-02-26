import numpy as np
import scipy
import cv2
from scipy import optimize
from itertools import product, combinations
import matplotlib.pyplot as plt
from scipy import spatial
from tqdm import tqdm
import math

# https://stackoverflow.com/questions/11144513/cartesian-product-of-x-and-y-array-points-into-single-array-of-2d-points
def cartesian_product(*arrays):
    la = len(arrays)
    dtype = np.result_type(*arrays)
    arr = np.empty([len(a) for a in arrays] + [la], dtype=dtype)
    for i, a in enumerate(np.ix_(*arrays)):
        arr[...,i] = a
    return arr.reshape(-1, la)

## these are traditional signal processing approaches for finding grid period and offset
## they assume that the grid is not skewed and is mostly aligned to the x, y grid, which could not be the case
## we later estimate the off axis elements of the transformation matrix using the optimization based method below

def centered_mod(x, y):
    return np.mod(x + y/2, y) -y/2

def safe_bound(x, y, max_x, max_y):
    return np.clip(np.round(x).astype(int), 0, max_x), np.clip(np.round(y).astype(int), 0, max_y)

def find_axis_peaks(data, peak_prominence):
    sorted_axis_data = np.sort(data)
    peaks, _ = scipy.signal.find_peaks(np.diff(sorted_axis_data), prominence=peak_prominence)

    peak_bounds = sorted_axis_data[peaks]
    bound_diffs = np.roll(peak_bounds, 0) - np.roll(peak_bounds, 1)
    print(f"{bound_diffs=}")

    bound_diffs = bound_diffs[1:]
    return np.median(bound_diffs)

def generate_param_estimate(data, peak):
    x_axis_est_period = find_axis_peaks(data[:, 0], peak)
    y_axis_est_period = find_axis_peaks(data[:, 1], peak)

    if math.isnan(x_axis_est_period) and not math.isnan(y_axis_est_period):
        x_axis_est_period = y_axis_est_period
    elif math.isnan(y_axis_est_period) and not math.isnan(x_axis_est_period):
        y_axis_est_period = x_axis_est_period

    axis_periods = np.array([x_axis_est_period, y_axis_est_period])

    estimated_offsets = np.median(centered_mod(data, axis_periods), axis=0)

    return 2*np.pi*np.array([1/axis_periods[0], 0., 0., 1/axis_periods[1]] + (-estimated_offsets/axis_periods).tolist())

## these are matrix periodic transformations for estimating the grid transformation
def transform_pts(pts, tr_11, tr_12, tr_21, tr_22, x_off, y_off):
    transform = np.array([[tr_11, tr_12], [tr_21, tr_22]])
    offset = np.array([[x_off, y_off]]).T
    new_points = transform @ pts.T + offset
    cos_x, cos_y = np.cos(new_points)
    point_score = cos_x + cos_y
    return point_score

def grid_cost(pts, tr_11, tr_12, tr_21, tr_22, x_off, y_off):
    point_score = transform_pts(pts, tr_11, tr_12, tr_21, tr_22, x_off, y_off)
    point_score_error = (point_score -2.)**2
    return np.median(point_score_error)

def get_grid_cost(data):
    return lambda params: grid_cost(data, tr_11=params[0], tr_12=params[1], tr_21=params[2], tr_22=params[3], x_off=params[4], y_off=params[5])

def hough_circle_detect(image, dot_size, scale=8, p1=40, p2=15, sigma=1.0):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # gray = cv2.medianBlur(gray, dot_size)
    gray = cv2.GaussianBlur(gray, (dot_size, dot_size), sigmaX=sigma, sigmaY=sigma)
    orig_gray = gray
    new_width = int(gray.shape[1] / scale)
    new_height = int(gray.shape[0] / scale)

    gray = cv2.medianBlur(gray, dot_size)
    gray = cv2.resize(gray, (new_width, new_height))

    circles =  cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=2*dot_size//scale, param1=p1, param2=p2, minRadius=(dot_size//scale)//2, maxRadius=dot_size//scale)

    if circles is not None:
        circles = np.round(circles[0, :]*scale).astype("int")
        circles[:, 2] = dot_size
        return circles, orig_gray
    return np.array([]), orig_gray

def neighbor_filter(circles, radius_coef, n=1):
    filtered_circles = []
    tree = spatial.KDTree(circles[:, :2])
    grid_spacing = approx_grid_spacing(circles[:, :2])

    for circle, neighbors in zip(circles, tree.query_ball_point(circles[:, :2], radius_coef*grid_spacing)):
        if len(neighbors) > n: filtered_circles.append(circle)
    return np.array(filtered_circles)

def get_closest_n(x, y, grid_mat):
    cos_args = np.array(grid_mat[:4]).reshape(2, 2) @ np.array([x, y]) + grid_mat[4:]
    grid_pos = cos_args / (2*np.pi)
    return grid_pos

def grab_circle(point, tree, circles, pointsize, tol=0.5, return_coord=True):
    neighbors = tree.query_ball_point([point], pointsize)
    if len(neighbors) == 0: return None
    # neighbor = neighbors[0]
    d, neighbor = tree.query([point], k=1)
    if d[0] / pointsize > tol: return None

    if not return_coord: return neighbor[0]
    return circles[neighbor[0]]

def local_circle_points(center, circles, tree, grid_spacing, tol, return_coord = True):
    top_left = grab_circle(center + np.array([-grid_spacing, grid_spacing]), tree, circles, grid_spacing, tol, return_coord)
    top_mid = grab_circle(center + np.array([0, grid_spacing]), tree, circles, grid_spacing, tol, return_coord)
    top_right = grab_circle(center + np.array([grid_spacing, grid_spacing]), tree, circles, grid_spacing, tol, return_coord)

    mid_left = grab_circle(center + np.array([-grid_spacing, 0]), tree, circles, grid_spacing, tol, return_coord)
    mid_right = grab_circle(center + np.array([grid_spacing, 0]), tree, circles, grid_spacing, tol, return_coord)

    bot_left = grab_circle(center + np.array([-grid_spacing, -grid_spacing]), tree, circles, grid_spacing, tol, return_coord)
    bot_mid = grab_circle(center + np.array([0, -grid_spacing]), tree, circles, grid_spacing, tol, return_coord)
    bot_right = grab_circle(center + np.array([grid_spacing, -grid_spacing]), tree, circles, grid_spacing, tol, return_coord)

    return top_left, top_mid, top_right, mid_left, mid_right, bot_left, bot_mid, bot_right

def fill_in_circle(center, circles, tree, grid_spacing, tol=0.5, min_support=1):
    top_left, top_mid, top_right, mid_left, mid_right, bot_left, bot_mid, bot_right = local_circle_points(center, circles, tree, grid_spacing, tol)

    mid_pairs = [(top_left, bot_right), (top_mid, bot_mid), (mid_left, mid_right), (top_right, bot_left)]
    
    # first pair takes x, second takes y
    rangle_pairs = [(top_mid, mid_left), (top_mid, mid_right), (bot_mid, mid_left), (bot_mid, mid_right)]

    point_estimates = []
    for point_a, point_b in mid_pairs:
        if point_a is None: continue
        if point_b is None: continue
        point_estimates.append(np.mean([point_a, point_b], axis=0))

    for point_a, point_b in rangle_pairs:
        if point_a is None: continue
        if point_b is None: continue
        point_estimates.append(np.array([point_a[0], point_b[1], (point_a[2]+point_b[2])/2.]))

    if len(point_estimates) == 0: return None, 0
    if len(point_estimates) < min_support: return None, len(point_estimates)
    return np.mean(point_estimates, axis=0), len(point_estimates)

def approx_grid_spacing(points):
    ds = scipy.spatial.distance.cdist(points, points)
    ds[ds == 0] = np.inf
    # estimate the grid spacing as if it were aligned to x, y and same scale on x, y axes
    grid_spacing = np.median(np.min(ds, axis=0))
    return grid_spacing

def local_grid_infill_step(circles, tol=0.5, min_support=1, close_mul=1.5):
    grid_spacing = approx_grid_spacing(circles[:, :2])

    # first construct a kd tree we can query
    original_tree = spatial.KDTree(circles[:, :2])
    avg_point_size = np.mean(circles[:, 2])

    offsets = np.array([(x, y) for x in range(-1, 1 +1) for y in range(-1, 1 +1)])
    offsets = offsets[np.any(offsets != 0, axis=1)]
    offsets = offsets.astype(float)
    offsets *= grid_spacing

    new_pts = []
    new_pt_scores = []

    new_point_kd = None

    for point in circles:
        offset_points = point[:2] + offsets
        offset_neighbors = original_tree.query_ball_point(offset_points, avg_point_size*close_mul)

        for offset_point, neighbors in zip(offset_points, offset_neighbors):
            if len(neighbors) == 0:
                if new_point_kd is not None and len(new_point_kd.query_ball_point([offset_point], grid_spacing*close_mul)[0]) > 0:
                    continue

                res, score = fill_in_circle(offset_point, circles, original_tree, grid_spacing, tol, min_support)

                if res is not None:
                    new_pts.append(res)
                    new_pt_scores.append(score)
                    new_point_kd = spatial.KDTree(np.array(new_pts)[:, :2])
    
    return new_pts, new_pt_scores

def iter_local_infill(circles, max_iter=100, tol=0.28, min_support=1, close_mul=1.5, slow=True):
    new_circles = []
    current_circles = list(circles)
    for _ in tqdm(range(max_iter)):
        generated_circles, scores = local_grid_infill_step(np.array(current_circles), tol, min_support, close_mul)
        if slow:
            if len(generated_circles) == 0: break
            generated_circles = [generated_circles[np.argmax(scores)]]
        
        current_circles.extend(generated_circles)
        new_circles.extend(generated_circles)

        if len(generated_circles) == 0: break
    return new_circles

def iter_discard_non_local_grid(circles, tol=0.28, min_support=1):
    tree = spatial.KDTree(circles[:, :2])
    grid_spacing = approx_grid_spacing(circles[:, :2])

    new_circles = []
    for circle in circles:
        # relative_points = local_circle_points(point, circles, tree, grid_spacing, tol)
        res, score = fill_in_circle(circle[:2], circles, tree, grid_spacing, tol, min_support)
        if res is not None:
            new_circles.append(circle)
    
    return np.array(new_circles)

def discard_non_local_grid(circles, max_iter=100, tol=0.28, min_support=1):
    current_circles = circles
    prev_circle_count = len(current_circles)
    for _ in tqdm(range(max_iter)):
        current_circles = iter_discard_non_local_grid(current_circles, tol, min_support)
        new_circle_count = len(current_circles)
        if new_circle_count == prev_circle_count: break
        prev_circle_count = new_circle_count
    return current_circles

def iter_fill_grid_coords(circles, row_trav_tol=0.28, col_trav_tol=0.75):
    tree = spatial.KDTree(circles[:, :2])
    grid_spacing = approx_grid_spacing(circles[:, :2])
    ds = scipy.spatial.distance.cdist(np.array([[0., 0.]]), circles)[0]
    top_left_circle = circles[np.argmin(ds)]

    circle_grid_points = np.zeros((len(circles), 2)).astype(int)
    circle_grid_points[:, :] = -1

    current_row = top_left_circle
    row_idx = 0
    while True:
        current_circle = current_row
        col_idx = 0
        while True:
            # technically we don't have to requery to find the point, but whatever
            circle_idx = grab_circle(current_circle[:2], tree, circles, grid_spacing, 0.1, False)
            if circle_idx is None: raise ValueError("this should never happen.")

            circle_grid_points[circle_idx, 0] = row_idx
            circle_grid_points[circle_idx, 1] = col_idx

            _, _, _, _, mid_right, _, _, _ = local_circle_points(current_circle[:2], circles, tree, grid_spacing, col_trav_tol)
            if mid_right is not None:
                col_idx += 1
                current_circle = mid_right
            else:
                break

        _, top_mid, _, _, _, _, _, _ = local_circle_points(current_row[:2], circles, tree, grid_spacing, row_trav_tol)
        if top_mid is not None:
            current_row = top_mid
            row_idx += 1
        else:
            break
    
    return circle_grid_points

def convert_coords(x, y, orig_scene, target_scene):
    x_mul, y_mul = orig_scene.resolution[0] / target_scene.resolution[0], orig_scene.resolution[1] / target_scene.resolution[1]
    x_bias, y_bias = (target_scene.origin[0] / x_mul - orig_scene.origin[0]) * x_mul, (target_scene.origin[1] / y_mul - orig_scene.origin[1]) * y_mul

    return (x_mul*x-x_bias, y_mul*y-y_bias)

def convert_length(x_length, y_length, orig_scene, target_scene):
    x_mul, y_mul = orig_scene.resolution[0] / target_scene.resolution[0], orig_scene.resolution[1] / target_scene.resolution[1]

    return (x_mul*x_length, y_mul*y_length)