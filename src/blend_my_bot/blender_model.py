from dataclasses import dataclass
from typing import Dict

import bpy
import idyntree.bindings as idyntree
import numpy as np

from blend_my_bot import Link


@dataclass
class BlenderModel:
    """Class containing the model of the robot in blender"""

    name: str
    links: Dict[str, Link]
    kindyn: idyntree.KinDynComputations
    model_geometry: idyntree.Model
    
    def __post_init__(self):
        self.zero_base_velocity = np.zeros(6)
        self.zero_joint_velocity = np.zeros(self.kindyn.getNrOfDegreesOfFreedom())
        self.zero_gravity = np.zeros(3)
        # Dictionary to track attached cylinders and their frames
        self.attached_cylinders = {}

    def update(self, w_H_b: np.ndarray, s: np.ndarray) -> None:
        """Update the model in blender with the given state

        Args:
            w_H_b (np.ndarray): Homogeneous transformation from world to base
            s (np.ndarray): Joint positions
        """

        self._set_robot_state(w_H_b, s)
        for link in self.links.values():
            w_H_l = self.kindyn.getWorldTransform(link.name)
            l_H_g = link.link_H_geometry
            w_H_g = w_H_l * l_H_g
            link.mesh.location = w_H_g.getPosition().toNumPy().flatten()
            link.mesh.rotation_quaternion = w_H_g.getRotation().asQuaternion().toNumPy()
            link.mesh.keyframe_insert(data_path="location", index=-1)
            link.mesh.keyframe_insert(data_path="rotation_quaternion", index=-1)
            
            # Update any attached cylinders to this link
            if link.name in self.attached_cylinders:
                # Create a copy of the list to iterate over, allowing safe removal from the original
                for cyl_obj in list(self.attached_cylinders[link.name]):
                    # Check if the object has been removed from Blender
                    if cyl_obj.name not in bpy.data.objects:
                        # If so, remove it from our tracking list and continue
                        self.attached_cylinders[link.name].remove(cyl_obj)
                        continue

                    # The cylinder's length is its dimension along its local Z-axis
                    length = cyl_obj.dimensions.z

                    # Get the frame's current transform
                    frame_rotation_matrix = w_H_l.getRotation().toNumPy()
                    frame_position = w_H_l.getPosition().toNumPy().flatten()
                    
                    # Get the Z-axis direction of the frame in world coordinates
                    z_axis_world = frame_rotation_matrix[:, 2]
                    
                    # Calculate the offset to place the cylinder's base at the frame's origin
                    offset = z_axis_world * (length / 2.0)
                    
                    # Set the final position and rotation
                    cyl_obj.location = frame_position + offset
                    cyl_obj.rotation_quaternion = w_H_l.getRotation().asQuaternion().toNumPy()
                    cyl_obj.keyframe_insert(data_path="location", index=-1)
                    cyl_obj.keyframe_insert(data_path="rotation_quaternion", index=-1)

    def _set_robot_state(self, w_H_b, s):
        """Set the robot state in the kindyn model

        Args:
            w_H_b (np.ndarray): Homogeneous transformation from world to base
            s (np.ndarray): Joint positions
        """

        self.kindyn.setRobotState(
            w_H_b,
            s,
            self.zero_base_velocity,
            self.zero_joint_velocity,
            self.zero_gravity,
        )
    
    def _set_object_transparency(self, obj: bpy.types.Object, alpha: float):
        """Set the transparency of a single object.
        If the object has no material, a new grey material is created and assigned.

        Args:
            obj (bpy.types.Object): The object to make transparent.
            alpha (float): Transparency value between 0 and 1.
        """
        # If there are no material slots, add one using the data API.
        if not obj.material_slots:
            obj.data.materials.append(None)

        for material_slot in obj.material_slots:
            material = material_slot.material
            if not material:
                # Create a new material and assign it to the slot.
                material = bpy.data.materials.new(name=f"{obj.name}_DefaultGrey")
                material_slot.material = material
                material.use_nodes = True
                # Set its color to grey
                principled_bsdf = material.node_tree.nodes.get("Principled BSDF")
                if principled_bsdf:
                    principled_bsdf.inputs['Base Color'].default_value = (0.5, 0.5, 0.5, 1.0)

            material.use_nodes = True
            material.blend_method = "BLEND"
            if "Principled BSDF" in material.node_tree.nodes:
                principled_bsdf = material.node_tree.nodes["Principled BSDF"]
                principled_bsdf.inputs["Alpha"].default_value = alpha

    def set_transparency(self, alpha: float):
        """Set the transparency of the model and attached cylinders.
        If an object has no material, a new grey material is created and assigned.

        Args:
            alpha (float): Transparency value between 0 and 1
        """
        for link in self.links.values():
            self._set_object_transparency(link.mesh, alpha)

        for cylinders in self.attached_cylinders.values():
            for cylinder_obj in cylinders:
                if cylinder_obj.name in bpy.data.objects:
                    self._set_object_transparency(cylinder_obj, alpha)

    def add_trajectory(self, points: np.ndarray, name: str, color: tuple = (1.0, 0.0, 0.0, 1.0), bevel_depth: float = 0.01):
        """
        Adds or updates a trajectory in the scene as a curve.
        If called at each frame, it updates the trajectory points for animation.

        Args:
            points (np.ndarray): An (N, 3) array of 3D points for the trajectory.
            name (str): The name for the new or existing trajectory object in Blender.
            color (tuple, optional): The RGBA color for the trajectory. Defaults to red.
            bevel_depth (float, optional): The thickness of the trajectory curve. Defaults to 0.01.
        """
        # Check if an object with this name already exists
        if name in bpy.data.objects:
            curve_obj = bpy.data.objects[name]
            curve_data = curve_obj.data
            # To update the number of points, we have to clear the splines and create a new one
            while curve_data.splines:
                curve_data.splines.remove(curve_data.splines[0])
            spline = curve_data.splines.new('POLY')
        else:
            # Create a new curve
            curve_data = bpy.data.curves.new(name, type='CURVE')
            curve_data.dimensions = '3D'
            curve_data.fill_mode = 'FULL'
            curve_data.bevel_depth = bevel_depth

            # Create a new spline
            spline = curve_data.splines.new('POLY')

            # Create a new object with the curve
            curve_obj = bpy.data.objects.new(name, curve_data)

            # Link the object to the scene
            bpy.context.collection.objects.link(curve_obj)

            # Create a material for the curve
            mat = bpy.data.materials.new(name=f"{name}_Material")
            mat.use_nodes = True
            
            # Clear default nodes
            for node in mat.node_tree.nodes:
                mat.node_tree.nodes.remove(node)

            # Add an emission shader
            emission_node = mat.node_tree.nodes.new(type='ShaderNodeEmission')
            emission_node.inputs['Color'].default_value = color
            emission_node.location = (0, 0)

            output_node = mat.node_tree.nodes.new(type='ShaderNodeOutputMaterial')
            output_node.location = (200, 0)

            # Link shader to output
            mat.node_tree.links.new(emission_node.outputs['Emission'], output_node.inputs['Surface'])

            # Assign material to the curve object
            if curve_obj.data.materials:
                curve_obj.data.materials[0] = mat
            else:
                curve_obj.data.materials.append(mat)

        # Update points
        num_new_points = len(points)
        if num_new_points == 0:
            return curve_obj

        spline.points.add(num_new_points - 1)
        
        for i, point in enumerate(points):
            spline.points[i].co = (point[0], point[1], point[2], 1)
            spline.points[i].keyframe_insert(data_path="co", index=-1)

        return curve_obj

    def add_point(self, point: np.ndarray, name: str, color: tuple = (0.0, 0.0, 1.0, 1.0), radius: float = 0.05):
        """
        Adds a point to the scene as a sphere.

        Args:
            point (np.ndarray): A (3,) array representing the 3D position of the point.
            name (str): The name for the new sphere object in Blender.
            color (tuple, optional): The RGBA color for the sphere. Defaults to blue.
            radius (float, optional): The radius of the sphere. Defaults to 0.05.
        """
        # Check if an object with this name already exists and delete it
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

        # Create a new sphere
        bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=point)
        sphere_obj = bpy.context.active_object
        sphere_obj.name = name

        # Create a material for the sphere
        mat = bpy.data.materials.new(name=f"{name}_Material")
        mat.use_nodes = True
        
        # Get the Principled BSDF shader node
        principled_bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if principled_bsdf:
            principled_bsdf.inputs['Base Color'].default_value = color

        # Assign material to the sphere object
        if sphere_obj.data.materials:
            sphere_obj.data.materials[0] = mat
        else:
            sphere_obj.data.materials.append(mat)

        return sphere_obj

    def add_cylinders_to_frames(self, frame_names: dict, prefix: str, radius: float = 0.02, color: tuple = (1.0, 0.0, 0.0, 1.0), emission_strength: float = 0.0):
        """
        Adds cylinders aligned with the Z axis of the specified frames.

        Args:
            frame_names (dict): A dictionary mapping frame names to their corresponding lengths.
            radius (float, optional): The radius of the cylinders. Defaults to 0.02.
            color (tuple, optional): The RGBA color for the cylinders. Defaults to red.
        """
        for frame_name, length in frame_names.items():
            self.add_cylinder_to_frame(frame_name, length / 600, f"{prefix}_{frame_name}_Cylinder", radius, color, emission_strength)

    def add_cylinder_to_frame(self, frame_name: str, length: float, name: str, 
                              radius: float = 0.02, color: tuple = (1.0, 0.0, 0.0, 1.0), emission_strength: float = 0.0):
        """
        Adds a cylinder aligned with the Z axis of the specified frame.
        The base of the cylinder is positioned at the origin of the frame,
        and the cylinder extends along the positive Z axis of the frame.

        Args:
            frame_name (str): The name of the frame to attach the cylinder to.
            length (float): The length of the cylinder along the Z axis.
            name (str): The name for the new cylinder object in Blender.
            radius (float, optional): The radius of the cylinder. Defaults to 0.02.
            color (tuple, optional): The RGBA color for the cylinder. Defaults to green.

        Returns:
            bpy.types.Object: The created cylinder object.
        """
        # Check if the frame exists
        if frame_name not in self.links:
            raise ValueError(f"Frame '{frame_name}' not found in the model.")

        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
            
        # Create a cylinder
        # Note: By default, Blender creates cylinders along the Z axis
        bpy.ops.mesh.primitive_cylinder_add(
            radius=radius, 
            depth=length, 
            location=(0, 0, 0), # Offset by half length to align bottom with frame origin
            vertices=32
        )
        cylinder_obj = bpy.context.active_object
        cylinder_obj.name = name
        cylinder_obj.rotation_mode = 'QUATERNION'
        
        # Create a material for the cylinder
        mat = bpy.data.materials.new(name=f"{name}_Material")
        mat.use_nodes = True
        
        # Get the Principled BSDF shader node
        principled_bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if principled_bsdf:
            principled_bsdf.inputs['Base Color'].default_value = color
            if emission_strength > 0.0:
                principled_bsdf.inputs['Emission Color'].default_value = color
                principled_bsdf.inputs['Emission Strength'].default_value = emission_strength
        
        # Assign material to the cylinder
        if cylinder_obj.data.materials:
            cylinder_obj.data.materials[0] = mat
        else:
            cylinder_obj.data.materials.append(mat)
        
        # Get the world transformation of the specified frame
        w_H_frame = self.kindyn.getWorldTransform(frame_name)
        
        # The cylinder's origin is at its center. To place its base at the frame's origin,
        # we need to offset the cylinder's location from the frame's origin
        # by half its length along the frame's Z-axis.
        frame_rotation_matrix = w_H_frame.getRotation().toNumPy()
        frame_position = w_H_frame.getPosition().toNumPy().flatten()
        
        # Get the Z-axis direction of the frame in world coordinates (3rd column of rotation matrix)
        z_axis_world = frame_rotation_matrix[:, 2]
        
        # Calculate the offset for the cylinder's center
        offset = z_axis_world * (length / 2)
        
        # Set the final position and rotation of the cylinder object
        cylinder_obj.location = frame_position + offset
        cylinder_obj.rotation_quaternion = w_H_frame.getRotation().asQuaternion().toNumPy()

        # Insert keyframes if needed
        cylinder_obj.keyframe_insert(data_path="location", index=-1)
        cylinder_obj.keyframe_insert(data_path="rotation_quaternion", index=-1)
        
        # Add to attached cylinders dictionary for tracking during updates
        if frame_name not in self.attached_cylinders:
            self.attached_cylinders[frame_name] = []
        self.attached_cylinders[frame_name].append(cylinder_obj)
        
        return cylinder_obj

    def remove_cylinder(self, cylinder_obj: bpy.types.Object):
        """
        Removes a cylinder previously attached to a frame.

        Args:
            cylinder_obj (bpy.types.Object): The cylinder object to remove.
        """
        # Search for the cylinder in our attached_cylinders dictionary
        for frame_name, cylinders in self.attached_cylinders.items():
            if cylinder_obj in cylinders:
                cylinders.remove(cylinder_obj)
                # Clean up the entry if no cylinders left
                if not cylinders:
                    del self.attached_cylinders[frame_name]
                break
        
        # Remove the object from Blender
        bpy.data.objects.remove(cylinder_obj, do_unlink=True)
        
    def remove_all_cylinders(self):
        """
        Removes all cylinders that have been attached to frames.
        """
        # Gather all cylinders to remove
        all_cylinders = []
        for cylinders in self.attached_cylinders.values():
            all_cylinders.extend(cylinders)
        
        # Remove each cylinder
        for cylinder in all_cylinders:
            bpy.data.objects.remove(cylinder, do_unlink=True)
        
        # Clear the dictionary
        self.attached_cylinders.clear()
        self.attached_cylinders.clear()
    
    def set_cylinder_lengths(self, lengths: Dict[str, float]):
        """
        Updates the length of specified cylinders frame by frame.

        This method adjusts the scale of the cylinder object along its local Z-axis
        to match the desired length. It also inserts a keyframe for the scale.
        The main `update` method will handle repositioning the cylinder correctly
        based on its new length.

        Args:
            lengths (Dict[str, float]): A dictionary mapping cylinder names to their new lengths.
        """
        for name, new_length in lengths.items():
            if name in bpy.data.objects:
                cyl_obj = bpy.data.objects[name]

                # The cylinder's default orientation has its length along the Z-axis.
                # We change the length by scaling it along this axis.
                # We need to account for the current scale to set the dimension correctly.
                if cyl_obj.dimensions.z > 1e-6: # Avoid division by zero
                    original_length = cyl_obj.dimensions.z / cyl_obj.scale.z
                    
                    # Calculate the new scale factor required to achieve the new_length
                    cyl_obj.scale.z = new_length / original_length
                    
                    # Insert a keyframe for the scale to animate the change
                    cyl_obj.keyframe_insert(data_path="scale", index=-1)
