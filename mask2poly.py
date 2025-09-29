# Automated generation of YOLO input file from labelme mask file

# import labelme.ai._utils as ut
# from labelme.logger import logger
from PIL import Image, ImageDraw
import numpy as np
import json
import shutil
import labelme
import skimage
import imgviz
import base64
import io
import cv2
import os
import random
from labelme2seg import convert_label_json

class mask2polygon:
    
    def __init__(self, path, filename):
        
        self.path = path
        self.filename = filename
        self.jsn = path + '/' + filename + '.json'
        self.img = path + '/' + filename + '.png'
        self.poly = []

        with open(self.jsn) as f:
            data = json.load(f)
            
        self.height = data["imageHeight"]
        self.width = data["imageWidth"]           
            
        for shape in data["shapes"]:

            points_origin = shape["points"]
            self.imageData = data["imageData"]
            #print(shape["points"])
            (xmin, ymin), (xmax, ymax) = np.array(shape["points"], dtype=np.int32)
            self.bbox = [ymin, xmin, ymax, xmax]
            self.mask = labelme.utils.img_b64_to_arr(shape["mask"])
            
            points = self.compute_polygon_from_mask(self.mask)
            new = {
                    "label": shape["label"],
                    "points": points.tolist(),
                    "group_id": None,
                    "description": "",
                    "shape_type": "polygon",
                    "flags": {},
                    "mask": None
                }
            self.poly.append(new)
            
        #print(self.poly)
        #self.visualize(self.poly)
        
        self.writejson(self.poly)
        

    def _get_contour_length(self, contour):
        contour_start = contour
        contour_end = np.r_[contour[1:], contour[0:1]]
        return np.linalg.norm(contour_end - contour_start, axis=1).sum()

    def compute_polygon_from_mask(self, mask):
        contours = skimage.measure.find_contours(np.pad(mask, pad_width=1))
        if len(contours) == 0:
            # logger.warning("No contour found, so returning empty polygon.")
            return np.empty((0, 2), dtype=np.float32)

        contour = max(contours, key=self._get_contour_length)
        POLYGON_APPROX_TOLERANCE = 0.0005
        polygon = skimage.measure.approximate_polygon(
            coords=contour,
            tolerance=np.ptp(contour, axis=0).max() * POLYGON_APPROX_TOLERANCE,
        )
        polygon = np.clip(polygon, (0, 0), (mask.shape[0] - 1, mask.shape[1] - 1))
        polygon = polygon[:-1]  # drop last point that is duplicate of first point
        polygon = polygon + self.bbox[:2]  # plus offset
        final_poly = polygon[:, ::-1]  # yx -> xy
        
        return final_poly 


    def visualize(self, final_poly):
        print(final_poly)
        img_pil = Image.open(self.img)
        width, height = img_pil.size
        new_image = Image.new("RGBA", (width, height), (255, 255, 255, 0))
        draw = ImageDraw.Draw(new_image)

        final_poly = final_poly[0]['points']
        draw.polygon([tuple(point) for point in final_poly], fill=(255, 70, 70, 200))  # 50% transparent

        for point in final_poly:
            draw.ellipse([(point[0]-5, point[1]-5), (point[0]+5, point[1]+5)], fill=(0, 0, 255, 128))
            
        result = Image.alpha_composite(img_pil.convert('RGBA'), new_image)
        result.save("contour.png")  
        return
    
    def writejson(self, poly):
        
        data = {
            "version": "5.5.0",
            "flags": {},
            "shapes": self.poly,            
            "imagePath": '"' + self.img + '"',
            "imageData": self.imageData,
            "imageHeight": self.height,
            "imageWidth": self.width
        }
        
        
        backup_dir = self.path + '/backup/'
        if not os.path.exists(backup_dir):
            os.makedirs(backup_dir)
        shutil.move(self.jsn, backup_dir)

        with open(self.jsn, 'w') as json_file:
            json.dump(data, json_file, indent=4)
    
    

if __name__ == "__main__":
    

    cur_dir = os.getcwd()
    maskdir = os.path.join(os.getcwd(), 'no change')
    val_ratio = 0.2
    
    # Build datasets dir
    base_dir = 'datasets'
    sub_dirs = [
        'images/train',
        'images/val',
        'labels/train',
        'labels/val'
    ]
    if os.path.exists(base_dir):
        shutil.rmtree(base_dir)

    for sub_dir in sub_dirs:
        path = os.path.join(base_dir, sub_dir)
        os.makedirs(path, exist_ok=True)
    
    
    sets = [d for d in os.listdir(maskdir) if os.path.isdir(os.path.join(maskdir, d))]
    
    for dataset in sets:
        pwd = os.path.join(maskdir, dataset)
        files = os.listdir(pwd)
        json_list = []
        for file in files:
            if file.endswith('json'):
                filename = file[:-5]
                json_list.append(filename)
                mask2polygon(pwd, filename)
                #print(filename)
            
        convert_label_json(pwd, pwd,'arm')
        
        random.shuffle(json_list)
        count = len(json_list)
        split_point = int(count * val_ratio)
        #print(json_list)


        for i in range(count):
            t = json_list[i]
            image = pwd + '/' + t + '.png'
            label = pwd + '/' + t + '.txt'
            
            if i <= split_point:        # Val
                target_image = os.path.join(cur_dir, base_dir + '/' + sub_dirs[1])
                target_label = os.path.join(cur_dir, base_dir + '/' + sub_dirs[3])

            else:                       # Train
                target_image = os.path.join(cur_dir, base_dir + '/' + sub_dirs[0])
                target_label = os.path.join(cur_dir, base_dir + '/' + sub_dirs[2])                

            shutil.copy(image, target_image)
            shutil.copy(label, target_label)
        

            
                
    
