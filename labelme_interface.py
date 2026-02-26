import codecs, io, PIL
import json
import cv2
import numpy as np

def encodeImageForJson(image):
    img_pil = PIL.Image.fromarray(image, mode='RGB')
    f = io.BytesIO()
    img_pil.save(f, format='PNG')
    data = f.getvalue()
    encData = codecs.encode(data, 'base64').decode()
    encData = encData.replace('\n', '')
    return encData

def generate_shapes_from_points(points, r):
    shapes = []
    for point in points:
        x, y = point
        shapes.append({"label": "circle", "points":[[x, y], [x, y+r]], "group_id": None, "description": "", "shape_type": "circle", "flags": {}, "mask": None})
    return shapes

def export_to_labelme(src_img, circles, radius, output_path="tmp.json", res=8): 
    print("encoding img")
    encoded = encodeImageForJson(cv2.resize(src_img, (src_img.shape[1]//res, src_img.shape[0]//res)))
    print("writing")
    with open(output_path, "w") as f:
        h, w, *_ = src_img.shape
        json.dump({"version": "5.4.1", "flags": {}, "shapes":generate_shapes_from_points(circles[:, :2]/res, radius/res), "imageData": encoded, "imagePath": "none.png", "imageHeight": h//res, "imageWidth": w//res}, f)

def import_from_labelme(file_path, res=8):
    with open(file_path, "r") as f:
        data = json.load(f)
    
    circles = []
    for shape in data["shapes"]:
        circles.append(shape["points"][0])
    
    return np.array(circles) * res