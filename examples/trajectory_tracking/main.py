from blend_my_bot import ModelImporter
import bpy
import numpy as np
import pickle

# if scipy is not installed on your system, you can install it with:
# pip install scipy
from scipy.spatial.transform import Rotation
import scipy.io
import hdf5storage

# using resolve_robotics_uri_py to load the robot and its meshes
# if resolve_robotics_uri_py is not installed on your system, you can install it with:
# pip install resolve-robotics-uri-py
# or mamba install -c conda-forge resolve-robotics-uri-py

# if when you run the script you are not able to resolve the path to the robot,
# activate the conda environment from a terminal outside vscode
# and on open vscode from that terminal with the command: code .
import resolve_robotics_uri_py

def get_data_series(mat_file, field_path):
    """
    Retrieves the data and timestamps for a given field path.
    :param field_path: A string representing the path to the data series
                        (e.g., "joints_state.positions").
    :return: A tuple (data_array, timestamps_array) or (None, None) if not found.
    :raises: ValueError if the path is invalid or the target is not a data series.
    """
    if not isinstance(field_path, str) or not field_path:
        raise ValueError("field_path must be a non-empty string.")

    parts = field_path.split('.')
    print(parts)
    current_level = mat_file["robot_logger_device"]

    for i, part in enumerate(parts):
        if not isinstance(current_level, dict):
            # This can happen if a path component refers to a simple value (e.g. string, number)
            # or a numpy array that is not a struct (dict-like).
            # Or if RobotLoggerPython's _description_field_name or _yarp_robot_name_field was part of the path.
            raise ValueError(f"Path component '{part}' in '{field_path}' is not a struct (dictionary) "
                             f"at level {' -> '.join(parts[:i])}. Current level type: {type(current_level)}")

        if part not in current_level:
            raise ValueError(f"Field or substruct '{part}' not found in path '{'.'.join(parts[:i+1])}'. "
                             f"Available fields: {list(current_level.keys())}")
        
        current_level = current_level[part]
        
        # Handle cases where MATLAB struct arrays (Nx1 or 1xN) are loaded as NumPy object arrays
        # where each element is a dict. We typically expect scalar structs (1x1) to be loaded as dicts.
        # If it's an array of structs, and we expect a single struct, we might need to pick one.
        # However, RobotLoggerPython creates scalar structs for data series.
        # If current_level becomes a 1x1 structured array, extract the scalar struct.
        if isinstance(current_level, np.ndarray) and current_level.shape == (1,1) and current_level.dtype.fields is not None:
            current_level = current_level[0,0]


    # After traversing, current_level should be the data series substruct
    if isinstance(current_level, dict) and "data" in current_level and "timestamps" in current_level:
        data = current_level["data"]
        timestamps = current_level["timestamps"]
        
        # Data was saved as N x 1 x M, timestamps as 1 x M.
        # Let's squeeze the data to be N x M for easier use, or 1 x M if N=1.
        if isinstance(data, np.ndarray) and data.ndim == 3 and data.shape[1] == 1:
            data = np.squeeze(data, axis=1)
        
        return data, timestamps
    else:
        raise ValueError(f"Field '{field_path}' does not appear to be a valid data series "
                         f"substruct. Expected 'data' and 'timestamps' keys. "
                         f"Found keys: {list(current_level.keys()) if isinstance(current_level, dict) else type(current_level)}")

def create_frame_by_frame_trajectory(trajectory_points, object_name="CoM_Trajectory", thickness=0.02, color=(1, 0, 0, 1), roughness=1.0):
    """
    Creates a trajectory that is rebuilt at every frame to ensure perfect sync.
    At frame 'k', the curve will consist of the first 'k+1' trajectory points.

    Args:
        trajectory_points (list or np.array): A list of 3D coordinates (x, y, z).
        object_name (str): The name for the new trajectory object in Blender.
        thickness (float): The thickness of the rendered trajectory curve.
    """
    if not trajectory_points.all():
        print("Trajectory data is empty. No curve created.")
        return
    # Check if an object with this name already exists and delete it
    if object_name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[object_name], do_unlink=True)

    num_points = len(trajectory_points)

    # --- 1. Create the Curve Object Once ---
    # Create a curve object with the maximum number of points it will ever need.
    curve_data = bpy.data.curves.new(object_name, type='CURVE')
    curve_data.dimensions = '3D'
    spline = curve_data.splines.new('POLY')

    # Add all the points to the spline at once.
    spline.points.add(num_points - 1)

    # Create the object and link it to the scene
    curve_obj = bpy.data.objects.new(object_name, curve_data)
    bpy.context.collection.objects.link(curve_obj)

    # --- Set visual properties ---
    curve_obj.data.bevel_depth = thickness
    curve_obj.data.bevel_resolution = 4

    # --- 2. Animate by Deforming the Curve at Every Frame ---
    # This loop is where the magic happens.
    for k in range(num_points):
        # The position of the last point that should be visible at this frame.
        last_visible_point_co = (*trajectory_points[k], 1)

        # Iterate through every point in our spline's geometry.
        for i, point in enumerate(spline.points):
            if i <= k:
                # If this point should be visible, set it to its actual trajectory position.
                point.co = (*trajectory_points[i], 1)
            else:
                # If this point is in the "future", hide it by moving it to the
                # same location as the last visible point.
                point.co = last_visible_point_co

            # CRITICAL: We insert a keyframe for the position (`co`) of *each point*
            # at the current animation frame `k`.
            point.keyframe_insert(data_path='co', frame=k)


    # --- 3. Optional: Create a material for the trajectory color ---
    mat = bpy.data.materials.new(name=f"{object_name}_Material")
    mat.use_nodes = True
    principled_bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if principled_bsdf:
        principled_bsdf.inputs['Base Color'].default_value = color
        principled_bsdf.inputs['Roughness'].default_value = roughness
    curve_obj.data.materials.append(mat)

def create_animated_point(points_over_time, object_name="CoM_Marker", size=0.05, color=(0.1, 0.8, 0.1, 1.0)):
    """
    Creates a single sphere object that moves along a given trajectory.
    At frame 'k', the center of the sphere will be at 'points_over_time[k]'.

    Args:
        points_over_time (list or np.array): The sequence of 3D coordinates.
        object_name (str): The name for the new marker object in Blender.
        size (float): The radius of the sphere marker.
        color (tuple): The RGBA color for the marker.
    """
    # Check if an object with this name already exists and delete it
    if object_name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[object_name], do_unlink=True)
    # --- 1. Create the Sphere Object Once ---
    # We use the first point from the trajectory for the initial location.
    # The parameter is now named 'points_over_time' to avoid name conflicts.
    bpy.ops.mesh.primitive_ico_sphere_add(radius=size, subdivisions=3, location=points_over_time[0])
    point_obj = bpy.context.active_object
    point_obj.name = object_name
    bpy.ops.object.shade_smooth()

    # --- 2. Create and Assign a Material ---
    mat = bpy.data.materials.new(name=f"{object_name}_Material")
    mat.use_nodes = True
    principled_bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if principled_bsdf:
        principled_bsdf.inputs['Base Color'].default_value = color
    point_obj.data.materials.append(mat)

    # --- 3. Animate the Object's Location ---
    print(f"Animating point marker '{object_name}'...")
    for k, position in enumerate(points_over_time):
        point_obj.location = position
        point_obj.keyframe_insert(data_path='location', frame=k)

    print("Point marker animation complete.")
    return point_obj

mat_file_vs_path = "/path/to/math/file1.mat"
data = scipy.io.loadmat(mat_file_vs_path)

joints_pos = data['joints_pos_meas']
base_orientation = data['base_orientation']
base_position = data['base_position']
com_position_vs = data['CoMPosition']
thrust_vs = data['estimated_thrust']

mat_file_df_path = "/path/to/math/file2.mat"

data_vs = hdf5storage.loadmat(mat_file_df_path)
joints_pos_df, _ = get_data_series(data_vs, "joints_state.positions")
base_position_df, _ = get_data_series(data_vs, "base_state.position")
base_orientation_df, _ = get_data_series(data_vs, "base_state.orientation")
com_position_df, _ = get_data_series(data_vs, "CoM_position")
com_pos_des, _ = get_data_series(data_vs, "CoM_position_desired")
estimated_thrust, _ = get_data_series(data_vs, "estimated_thrust")

# get the path to the robot urdf
urdf_path = str(
    resolve_robotics_uri_py.resolve_robotics_uri(
        "package://iRonCub-Mk3/iRonCub/robots/iRonCub-Mk3/model.urdf"
    )
)

# set the list of joints that we want to move in the animation
joints_list = [
    "torso_pitch",
    "torso_roll",
    "torso_yaw",
    "l_shoulder_pitch",
    "l_shoulder_roll",
    "l_shoulder_yaw",
    "l_elbow",
    "r_shoulder_pitch",
    "r_shoulder_roll",
    "r_shoulder_yaw",
    "r_elbow",
    "l_hip_pitch",
    "l_hip_roll",
    "l_hip_yaw",
    "l_knee",
    "l_ankle_pitch",
    "l_ankle_roll",
    "r_hip_pitch",
    "r_hip_roll",
    "r_hip_yaw",
    "r_knee",
    "r_ankle_pitch",
    "r_ankle_roll",
]

# set the name of the model
# this is useful to identify the meshes of the robot in blender
# and possibly load more than one robot in the same scene
model_name = "iCub"
model_name_2 = "iCub2"

# build the model of the robot
model = ModelImporter.build_model(model_name, urdf_path, joints_list, "chest")
model2 = ModelImporter.build_model(model_name_2, urdf_path, joints_list, "chest")

# load the robot configuration evolution from a pickle file
pickle_path = "/home/dgorbani/software/blend-my-bot/examples/jumping/jumping.pickle"
with open(pickle_path, "rb") as f:
    data = pickle.load(f)

# set the length of the animation
bpy.context.scene.render.fps_base = 20.0
# set the number of frames of the animation
bpy.context.scene.render.fps = 500
# set when the animation starts
bpy.context.scene.frame_start = 0
# set when the animation ends
bpy.context.scene.frame_end = 500

# in blender the effective frame rate is fps/fps_base


# start the animation
emission_strength = 1.50
idx_df = 3000
idx_vs = 6200
thrusts_df = {
    "l_arm_jet_turbine": estimated_thrust[0, idx_df],
    "r_arm_jet_turbine": estimated_thrust[1, idx_df],
    "chest_l_jet_turbine": estimated_thrust[2, idx_df],
    "chest_r_jet_turbine": estimated_thrust[3, idx_df],
    }
model2.add_cylinders_to_frames(thrusts_df, "df", emission_strength=emission_strength)
thrusts_vs = {
    "l_arm_jet_turbine": thrust_vs[idx_vs, 0],
    "r_arm_jet_turbine": thrust_vs[idx_vs, 1],
    "chest_l_jet_turbine": thrust_vs[idx_vs, 2],
    "chest_r_jet_turbine": thrust_vs[idx_vs, 3],
    }
model.add_cylinders_to_frames(thrusts_vs, "vs", emission_strength=emission_strength)
model.set_transparency(0.35)

com_position_df = com_position_df[:, 3004:5016:4].T
create_frame_by_frame_trajectory(com_position_df, object_name="Robot_CoM_Path_df", thickness=0.003, color=(0.243, 0.745, 0.745, 1))

com_pos_des = com_pos_des[:, 3008:5016:4].T
create_animated_point(com_pos_des, object_name="CoM_position_des", size=0.04)

com_position_vs = com_position_vs[6208:10216:8, :]
print(com_position_vs.shape)
create_frame_by_frame_trajectory(com_position_vs, object_name="Robot_CoM_Path_vs", thickness=0.003, color=(0.906, 0.443, 0.0, 1))

for k in range(500):
    # get the joint positions at the current knot
    # s = data["joint_pos"][:, k]
    # get the base pose at the current knot
    # in this particular test we stored position and orientation in quaternions
    # but the update method of the model accepts a homogeneous transformation
    # p = data["position"][:, k]
    # p2 = np.copy(p)
    # p2[1] = p2[1] + 2
    #q = data["orientation"][:, k]
    #w_H_b = np.eye(4)
    #w_H_b[:3, 3] = p
    #w_H_b[:3, :3] = Rotation.from_quat(q).as_matrix()
    idx_vs = k * 8 + 6200
    
    s = joints_pos[idx_vs, :]
    # get the base pose at the current knot
    # in this particular test we stored position and orientation in quaternions
    # but the update method of the model accepts a homogeneous transformation
    p = base_position[idx_vs, :]
    rpy = base_orientation[idx_vs, :]
    w_H_b = np.eye(4)
    w_H_b[:3, 3] = p
    w_H_b[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    
    idx_df = k * 4 + 3000
    s_df = joints_pos_df[:, idx_df]
    # get the base pose at the current knot
    # in this particular test we stored position and orientation in quaternions
    # but the update method of the model accepts a homogeneous transformation
    p_df = base_position_df[:, idx_df]
    rpy_df = base_orientation_df[:, idx_df]
    w_H_b_df = np.eye(4)
    w_H_b_df[:3, 3] = p_df
    w_H_b_df[:3, :3] = Rotation.from_euler("xyz", rpy_df).as_matrix()
    thrusts_df = {
    "df_l_arm_jet_turbine_Cylinder": estimated_thrust[0, idx_df]/600,
    "df_r_arm_jet_turbine_Cylinder": estimated_thrust[1, idx_df]/600,
    "df_chest_l_jet_turbine_Cylinder": estimated_thrust[2, idx_df]/600,
    "df_chest_r_jet_turbine_Cylinder": estimated_thrust[3, idx_df]/600,}
    model2.set_cylinder_lengths(thrusts_df)
    
    thrusts_vs = {
    "l_arm_jet_turbine": thrust_vs[idx_vs, 0],
    "r_arm_jet_turbine": thrust_vs[idx_vs, 1],
    "chest_l_jet_turbine": thrust_vs[idx_vs, 2],
    "chest_r_jet_turbine": thrust_vs[idx_vs, 3],
    }
    model.set_cylinder_lengths(thrusts_vs)
    
    # update the model
    # the update method inserts also keyframes of the meshes for the animation
    model.update(w_H_b, s)
    #model.add_trajectory(com_position_df[:, 3000:k* 4+ 3000:4].T, "com_traj_df")
    
    model2.update(w_H_b_df, s_df)
    # set the current frame
    bpy.context.scene.frame_set(k)
