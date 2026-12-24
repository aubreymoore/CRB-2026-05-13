import sys
sys.path.insert(1, '/home/aubrey/crbdd/src') # directory containing roadside.py
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True" # prevents running out of GPU memory
import logging
import sqlite3
import cv2
import exif
import numpy as np
from icecream import ic
from roadside import run_sam3_semantic_predictor
from amutils import dict_from_toml, setup_logging
from tree_shape_tools import run_tree_shape_classifier_pipeline, classify_tree_shapes
from np2sqlite import array2blob, blob2array
import pandas as pd
from shapely import wkt
from efd_find_cuts import efd_find_cuts, generate_palm_with_cuts, EFDvcuts


def already_in_db(db_path: str, table_name: str, column_name: str, search_value) -> bool:
    """
    Returns True if search_value is in column_name table_name in db_path. False otherwise.
    """
    # Prevent SQL injection by verifying table and column names are alphanumeric/underscores
    if not (table_name.replace('_', '').isalnum() and column_name.replace('_', '').isalnum()):
        raise ValueError("Invalid table or column name format.")
        
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    try:
        # Check if the table is completely empty
        cursor.execute(f"SELECT 1 FROM {table_name} LIMIT 1")
        if cursor.fetchone() is None:
            return False  # Table is empty
            
        # Check if the specific value exists in the target column
        cursor.execute(f"SELECT 1 FROM {table_name} WHERE {column_name} = ? LIMIT 1", (search_value,))
        search_value_found = cursor.fetchone() is not None
        return search_value_found  # True id search vaue was found; False otherwise
   
    finally:
        cursor.close()
        conn.close()


# def already_in_db(conn, image_path):
#     cursor = conn.cursor()
#     cursor.execute(f"SELECT 1 FROM trees WHERE image_path = '{image_path}'")
#     return cursor.fetchone()[0]

######################################

def add_image_to_db(conn, image_path, results_cpu):
    """Add image metadata and EXIF location data to the database."""
    image_height = results_cpu[0].orig_shape[0]
    image_width = results_cpu[0].orig_shape[1]
    image_cursor = conn.execute(
        "INSERT INTO images (image_path, image_width, image_height) VALUES (?, ?, ?)", 
        (image_path, image_width, image_height)
    )
    image_id = image_cursor.lastrowid
    conn.commit()
    
    with open(image_path, 'rb') as f:
        imgx = exif.Image(f)
        if imgx.has_exif:
            # timestamp
            timestamp = imgx.datetime
                
            # latitude
            d, m, s = imgx.gps_latitude
            latitude = d + m/60 + s/3600   
            if imgx.gps_latitude_ref == 'S':
                latitude = -latitude              

            # longitude
            d, m, s = imgx.gps_longitude
            longitude = d + m/60 + s/3600   
            if imgx.gps_longitude_ref == 'W':
                longitude = -longitude
            longitude

            wkt = f'POINT ({longitude} {latitude})'
            
            conn.execute(
                "UPDATE images SET timestamp = ?, location = GeomFromText(?, 4326) WHERE image_path = ?",
                (timestamp, wkt, image_path)
            )
            conn.commit()
            
############################################3            

def add_trees_to_db(conn, image_path, results_cpu):
    """Add tree detection results to the database."""
        
    # Get the image_id for the current image_path
    cursor = conn.execute(f"SELECT image_id FROM images WHERE image_path = '{image_path}'")
    image_id = cursor.fetchone()[0]
    ic(image_id)
            
    # add records to trees table
    ################
    boxes = results_cpu[0].boxes
    conf_list = boxes.conf.cpu().numpy().tolist()
    class_list = boxes.cls.cpu().numpy().tolist()
    # tree_contour_list = cpu_results[0].masks.xy

    try:
        mask_tensor = results_cpu[0].masks.data
    except AttributeError:
        log.error("The results object does not have the expected 'masks' attribute. Ensure that the model is configured to output masks.")
        return

    # Convert PyTorch Tensor to NumPy array
    binary_masks = (mask_tensor.cpu().numpy() * 255).astype(np.uint8)

    for i, binary_mask in enumerate(binary_masks):
        
        # Find clean, isolated contours
        # RETR_EXTERNAL ignores internal holes and fragment hierarchies completely
        # CHAIN_APPROX_SIMPLE implements lossless compression by removing coordinates on straight lines
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tree_contour = max(contours, key=cv2.contourArea)
        if len(tree_contour) == 0:
            continue
        
        # convert tree_contour to int32 numpy array
        tree_contour = tree_contour.astype(np.int32)
        tree_contour = np.squeeze(tree_contour)

        # Check if the last coordinate matches the first
        # tree_contour[0] is first point [x, y], tree_contour[-1] is last point [x, y]
        if not np.array_equal(tree_contour[0], tree_contour[-1]):
            # Append the first point to the end to close the loop
            tree_contour = np.vstack([tree_contour, tree_contour[0]])  
                                        
        # convert tree_contour from np.int32 to WKT   
        coord_str = ', '.join([f'{coord[0]} {coord[1]}' for coord in tree_contour])
        wkt = f"POLYGON (({coord_str}))"
        
        # 4. Insert into the database
        
        # class_id = class_list[i]
        confidence = conf_list[i]
        conn.execute(
            "INSERT INTO trees (image_id, confidence, tree_poly) VALUES (?, ?, GeomFromText(?, 0))", 
            (image_id, confidence, wkt)
        )
        conn.commit()
        
def find_cuts(tree_id):
    # Get the tree polygon from the database
    
    sql = f"SELECT image_height, image_width, AsText(tree_poly) FROM images, trees WHERE images.image_id = trees.image_id AND tree_id={tree_id}"
    cursor = conn.execute(sql)
    image_height, image_width, tree_poly_wkt = cursor.fetchone()

    poly = wkt.loads(tree_poly_wkt)
    exterior_coords = np.array(poly.exterior.coords, dtype=np.int32)
    exterior_coords = np.abs(exterior_coords)  # Ensure all coordinates are positive
    ic(exterior_coords)
    
    original_contour = exterior_coords
    original_mask = np.zeros((image_height, image_width), dtype=np.uint8)
    original_mask = cv2.fillPoly(original_mask, [original_contour], 1)

    results = efd_find_cuts(
        original_contour = original_contour,
        original_mask = original_mask,
        order=14, 
        ksize=(3, 3), 
        iterations=1) 
    ic(results)
    

# NEW TREE SHAPE CLASSIFIER STUFF

def parse_wkt_exterior_coords(wkt_string: str) -> np.ndarray:
    """Extract exterior (x, y) coordinates from a WKT POLYGON string."""
    geom = wkt.loads(wkt_string)
    if not isinstance(geom, Polygon) or geom.is_empty:
        raise ValueError("Input WKT must be a non-empty POLYGON.")
    coords = np.asarray(geom.exterior.coords, dtype=np.float64)
    # Remove duplicate closing point if present
    if len(coords) > 1 and np.allclose(coords[0], coords[-1]):
        coords = coords[:-1]
    if len(coords) < 3:
        raise ValueError("Polygon must have at least 3 distinct vertices.")
    return coords


def resample_polygon_uniformly(coords: np.ndarray, num_points: int = 128) -> np.ndarray:
    """Resample closed polygon boundary into `num_points` evenly spaced by arc length."""
    closed = np.vstack([coords, coords[0]])
    line = LineString(closed)
    total_length = line.length
    if total_length == 0.0:
        raise ValueError("Polygon has zero perimeter.")
    distances = np.linspace(0.0, total_length, num_points, endpoint=False)
    resampled = np.array([line.interpolate(d).coords[0] for d in distances], dtype=np.float64)
    return resampled



def compute_fourier_descriptors(
    wkt_string: str,
    num_points: int = 128,
    num_harmonics: int = 12,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute a feature vector invariant to translation, scale, rotation, and mirror reflection.

    Uses positive (+k) and negative (-k) Fourier coefficients of centered complex boundary points:
      - Translation invariance: centroid subtraction
      - Rotation invariance: magnitudes |c_k| and |c_{-k}|
      - Mirror invariance: symmetric combinations (|c_k| + |c_{-k}|) and |c_k| * |c_{-k}|
      - Scale invariance: L2 normalization of the descriptor vector
    """
    coords = parse_wkt_exterior_coords(wkt_string)
    pts = resample_polygon_uniformly(coords, num_points=num_points)

    # Translation invariance: center at centroid
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    z = centered[:, 0] + 1j * centered[:, 1]

    # Discrete Fourier Transform (unshifted index k in [0, num_points - 1])
    fft_vals = np.fft.fft(z)

    features = []
    for k in range(1, num_harmonics + 1):
        mag_pos = np.abs(fft_vals[k])
        mag_neg = np.abs(fft_vals[-k])
        # Mirror-invariant symmetric features for harmonic k
        features.append(mag_pos + mag_neg)
        features.append(mag_pos * mag_neg)

    vec = np.asarray(features, dtype=np.float64)

    # Scale invariance: normalize by L2 norm
    norm = np.linalg.norm(vec)
    if norm < eps:
        raise ValueError("Descriptor norm is near zero; polygon may be degenerate.")
    return vec / norm

# Usage example

from shapely import Polygon, LineString

wkt_string = 'POLYGON((1013 -829, 1011 -831, 1011 -832, 1010 -833, 1009 -833, 1008 -834, 1006 -834, 1003 -831, 1001 -831, 1000 -830, 999 -831, 999 -833, 1000 -834, 1000 -835, 1002 -837, 1002 -839, 1003 -840, 1003 -846, 1002 -847, 999 -847, 998 -848, 996 -848, 995 -849, 995 -855, 996 -856, 996 -857, 999 -860, 999 -861, 1004 -866, 1004 -867, 1005 -868, 1004 -869, 1004 -870, 1005 -871, 1005 -873, 1003 -875, 1001 -873, 1001 -872, 1000 -872, 997 -869, 997 -868, 994 -865, 993 -865, 990 -862, 989 -862, 986 -859, 985 -859, 984 -858, 983 -858, 982 -857, 978 -857, 978 -859, 980 -861, 981 -861, 982 -862, 982 -863, 983 -863, 988 -868, 989 -868, 990 -869, 990 -870, 991 -871, 989 -873, 984 -873, 983 -872, 982 -872, 981 -873, 979 -873, 974 -878, 973 -878, 972 -879, 971 -879, 970 -880, 968 -880, 966 -882, 965 -882, 963 -884, 963 -885, 965 -887, 967 -887, 968 -888, 969 -888, 970 -889, 972 -889, 973 -890, 974 -890, 975 -891, 977 -891, 978 -892, 980 -892, 981 -893, 982 -893, 983 -894, 984 -894, 985 -895, 1000 -895, 1001 -896, 999 -898, 995 -898, 994 -899, 993 -899, 992 -900, 991 -900, 990 -901, 989 -901, 988 -902, 987 -902, 985 -904, 985 -905, 983 -907, 983 -908, 980 -911, 979 -911, 978 -912, 975 -912, 969 -918, 969 -919, 968 -920, 968 -921, 967 -922, 967 -928, 968 -929, 968 -930, 973 -930, 975 -928, 976 -928, 982 -922, 982 -921, 984 -919, 984 -918, 985 -917, 986 -917, 987 -916, 988 -916, 989 -915, 990 -915, 992 -913, 993 -913, 995 -911, 998 -911, 999 -912, 999 -919, 998 -920, 998 -923, 997 -924, 997 -927, 999 -929, 1001 -929, 1002 -928, 1004 -928, 1005 -929, 1005 -930, 1006 -931, 1006 -933, 1010 -937, 1016 -937, 1017 -936, 1018 -937, 1018 -953, 1017 -954, 1017 -974, 1020 -974, 1021 -973, 1021 -972, 1022 -971, 1022 -970, 1021 -969, 1022 -968, 1022 -953, 1023 -952, 1023 -940, 1024 -939, 1024 -934, 1023 -933, 1023 -924, 1024 -923, 1024 -919, 1025 -918, 1025 -917, 1026 -916, 1026 -915, 1027 -914, 1027 -908, 1028 -907, 1033 -907, 1034 -908, 1036 -908, 1037 -909, 1038 -909, 1039 -908, 1039 -905, 1038 -904, 1038 -903, 1037 -902, 1037 -901, 1036 -900, 1036 -899, 1035 -898, 1035 -895, 1037 -893, 1038 -893, 1038 -892, 1040 -890, 1040 -889, 1039 -888, 1035 -888, 1034 -887, 1032 -887, 1029 -884, 1029 -880, 1028 -879, 1028 -874, 1029 -873, 1029 -866, 1027 -864, 1026 -864, 1025 -863, 1025 -842, 1024 -841, 1024 -840, 1022 -840, 1021 -839, 1018 -839, 1016 -837, 1016 -836, 1015 -835, 1015 -831, 1013 -829))'
# ic(wkt_string)

descriptors = compute_fourier_descriptors(wkt_string=wkt_string)
ic(descriptors)
ic(len(descriptors))

sys.exit()
##########
    

######
# MAIN
######

# setup logger

log = setup_logging(log_filename='august.log')
log.setLevel(logging.DEBUG)
log.info('###########################################################################')

# sys.exit()

# Route icecream output through your logger's debug method
ic.configureOutput(outputFunction=log.debug)

log.info('reading config.toml')
config = dict_from_toml('config.toml')
log.debug(ic.format(config))

log.info('reading configsql.toml')
configsql = dict_from_toml('configsql.toml')

# sys.exit()

db_path = config['database']['db_path']
log.info(f'initializing database {db_path}')
# ic(config['database']['delete_db'])
if config['database']['delete_db']:
    log.info(f'recreating {db_path}')
    if os.path.exists(db_path):
        os.remove(db_path)
        
##########
    
conn = sqlite3.connect(db_path)   
conn.enable_load_extension(True)
conn.load_extension('mod_spatialite')
conn.execute("SELECT InitSpatialMetaData(1);")

log.info('creating cluster2class table')
df = pd.read_csv(config['trees']['csv_path'])
df.to_sql("cluster2class", conn, if_exists="replace", index=False)

log.info('creating damage_cluster2class table')
df = pd.read_csv(config['damage']['csv_path'])
df.to_sql("damage_cluster2class", conn, if_exists="replace", index=False)

log.info('running default_schema.sql')
conn.executescript(configsql['default_schema_sql'])
conn.commit()

# sys.exit()     
##########

# conn.executescript(configsql['create_v_tree_poly_view_sql'])
# conn.commit()

conn.executescript(configsql['create_v_camera_movement_sql'])
conn.commit()




# log.info('creating cluster2class table')
# df = pd.read_csv(config['trees']['csv_path'])
# df.to_sql("cluster2class", conn, if_exists="replace", index=False)

# # Check db tables
# cursor = conn.cursor()
# cursor.execute("SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%';")
# db_tables = cursor.fetchall()
# ic(db_tables)

log.info('detecting coconut palms in images')

log.info('### STEP 1: GET INPUT IMAGE LIST')
image_paths = config['images']['image_paths']
text_prompts = ["coconut palm tree"]

log.info('### STEP 2: RUN SAM3 SEMANTIC PREDICTOR ON IMAGES AND ADD RESULTS TO DATABASE')
for image_path in image_paths:
    if already_in_db(db_path, 'images', 'image_path', image_path):
        log.info(f'{image_path} already in database; continuing')
        continue
    if not os.path.exists(image_path):
        log.info(f'{image_path} not found; continuing')
        continue
    results_cpu = run_sam3_semantic_predictor(image_path, text_prompts)
    add_image_to_db(conn, image_path, results_cpu)
    add_trees_to_db(conn, image_path, results_cpu)
    
    ## Postprocessing steps for current image
    
    # get image_id
    cursor = conn.cursor()
    cursor.execute(f'SELECT image_id from images where image_path = "{image_path}"')
    image_id = cursor.fetchone()[0]
    ic(image_id)
    
    # flip ys in tree contours so they overlay images
    conn.execute(f'UPDATE trees SET tree_poly = ATM_Transform(tree_poly, ATM_CreateScale(1, -1)) WHERE image_id = {image_id}')
    
    template = configsql['tree_edge_proximity_sql']
    sql = template.format(image_id=image_id)
    conn.executescript(sql)

# sys.exit()     
##########

# log.info('### STEP 3: RUN POSTPROCESSING SQL')
# conn.executescript(configsql['postprocessing_sql'])
# conn.commit()

# sys.exit()
##########

log.info('### STEP 4: CLASSIFY TREE SHAPES')

# # classify tree shapes using this filter:     additional_filters='AND confidence>0.4 AND tree_touches_edge=0 AND pixel_count > 400'
# classify_tree_shapes(db_path, model_path=config['trees']['model_path'])

# # log.info('running tree shape classifier pipeline')
# # run_tree_shape_classifier_pipeline(db_path, csv_path=config['trees']['csv_path'])

# # log.info('update trees.tree_class based on clustering results')
# with open('tree_class_lookup.sql', 'r') as file:
#     sql_script = file.read()
# conn.executescript(sql_script)
# conn.commit() 


# NEW STUFF

# print('loading "best_tree_shape_model.joblib"')
# loaded_model = joblib.load("best_tree_shape_model.joblib")
# predictions = loaded_model.predict(X_test)
# ic('predictions from loaded model', predictions)
# ic('number of predictions with result=1', np.sum(predictions))


log.info('### STEP 5: Find cuts')

find_cuts(tree_id=1)  # Example call to find cuts for a specific tree_id

log.info('### STEP 6: Classify cuts')

sys.exit()
####################################################################

# log.info('populate damage.damage_poly')

# conn.execute(configsql['create_v_tree_poly_view_sql'])





# tree_id = tree_cursor.lastrowid 
# ic(tree_id)
# defect_contours = calc_defect_contours(image_height, image_width, tree_contour, config['order'], config['minpixels'])  
# for defect_contour in defect_contours: 
#     defect_contour = np.squeeze(defect_contour)         
#     # convert defect_contour from np.int32 to WKT 
#     coord_str = ', '.join([f'{coord[0]} {coord[1]}' for coord in defect_contour])
#     wkt = f"POLYGON (({coord_str}))"
#     conn.execute(
#         'INSERT INTO damage (image_id, tree_id, damage_poly) VALUES (?, ?, GeomFromText(?, 0))', 
#         (image_id, tree_id, wkt)    
#     ) 

conn.commit() 
conn.close()

########################################################################
  
log.info('FINISHED')

