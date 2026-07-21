import math

import numpy as np

# X, Y, Z-axis vectors
X_VEC = np.array([1, 0, 0])
Y_VEC = np.array([0, 1, 0])
Z_VEC = np.array([0, 0, 1])


def gen_rot_matrix(axis, angle):
    """
    Rotation matrix for a counterclockwise rotation around a given axis
    The angle should be in radians
    """

    axis = axis / math.sqrt(np.dot(axis, axis))
    a = math.cos(angle / 2.0)
    b, c, d = -axis * math.sin(angle / 2.0)

    return np.array(
        [
            [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
            [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
            [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - b * b - c * c],
        ]
    )


def intersect_circle_segs(point, radius, segs):
    """
    Test if a circle intersects with any wall segments
    """

    # Ignore Y coordinate
    px, _, pz = point
    point = np.array([px, 0, pz])

    a = segs[:, 0, :]
    b = segs[:, 1, :]
    ab = b - a
    ap = point - a

    dotAPAB = np.sum(ap * ab, axis=1)
    dotABAB = np.sum(ab * ab, axis=1)

    proj_dist = dotAPAB / dotABAB
    proj_dist = np.clip(proj_dist, 0, 1)
    proj_dist = np.expand_dims(proj_dist, axis=1)

    # Compute the closest point on the segment
    c = a + proj_dist * ab

    # Check if any distances are within the radius
    dist = np.linalg.norm(c - point, axis=1)
    dist_lt_rad = np.less(dist, radius)

    if np.any(dist_lt_rad):
        return True

    # No intersection
    return None

def intersect_agent_segs(point, radius, segs):
    """
    Test if a agent near any wall segments
    """

    # Ignore Y coordinate
    px, _, pz = point
    point = np.array([px, 0, pz])

    a = segs[:, 0, :]
    b = segs[:, 1, :]
    ab = b - a
    ap = point - a

    dotAPAB = np.sum(ap * ab, axis=1)
    dotABAB = np.sum(ab * ab, axis=1)

    proj_dist = dotAPAB / dotABAB
    proj_dist = np.clip(proj_dist, 0, 1)
    proj_dist = np.expand_dims(proj_dist, axis=1)

    # Compute the closest point on the segment
    c = a + proj_dist * ab

    # Check if any distances are within the radius
    dist = np.linalg.norm(c - point, axis=1)
    dist_lt_rad = np.less(dist, radius+0.17)
    if np.any(dist_lt_rad):
        return True
    
def proximity_sensor(point, direction, segs, max_distance):
    """
    Sensor to detect proximity to wall segments directly in front, left, and right of the agent.

    :param point: The 3D position of the agent.
    :param direction: The 3D direction the agent is facing (normalized vector).
    :param segs: Wall segments (Nx2x3 array, where each segment is defined by two 3D points).
    :param max_distance: Maximum detection distance for the sensor.
    :return: Distances to the nearest wall segment in front, left, and right of the agent, or None if no segment intersects.
    """

    # Ignore Y coordinate for 2D proximity checking
    px, _, pz = point
    point_2d = np.array([px, pz])

    # Agent's forward direction in 2D (ignore Y component)
    forward_vec_2d = np.array([direction[0], direction[2]])

    # Rotate forward vector 90 degrees to get left and right directions
    left_vec_2d = np.array([-forward_vec_2d[1], forward_vec_2d[0]])  # 90 degrees counterclockwise
    right_vec_2d = np.array([forward_vec_2d[1], -forward_vec_2d[0]])  # 90 degrees clockwise

    # Function to compute ray-line segment intersection
    def compute_intersection(ray_vec_2d):
        nearest_distance = None
        for i in range(len(segs)):
            seg_a = segs[i, 0, [0, 2]]  # Start point of segment (x, z)
            seg_b = segs[i, 1, [0, 2]]  # End point of segment (x, z)
            seg_dir = seg_b - seg_a

            # Ray-line segment intersection: Solve for t and u
            det = seg_dir[1] * ray_vec_2d[0] - seg_dir[0] * ray_vec_2d[1]
            if abs(det) < 1e-6:  # Parallel or too close to parallel, skip
                continue

            # Solve the linear system
            diff = seg_a - point_2d
            t = (diff[0] * ray_vec_2d[1] - diff[1] * ray_vec_2d[0]) / det
            u = (diff[0] * seg_dir[1] - diff[1] * seg_dir[0]) / det

            # Check if the intersection is within the segment and within max_distance
            if 0 <= t <= 1 and 0 <= u <= max_distance:
                if nearest_distance is None or u < nearest_distance:
                    nearest_distance = u

        return nearest_distance

    # Compute distances for front, left, and right directions
    front_distance = compute_intersection(forward_vec_2d)
    left_distance = compute_intersection(left_vec_2d)
    right_distance = compute_intersection(right_vec_2d)

    return front_distance, left_distance, right_distance
