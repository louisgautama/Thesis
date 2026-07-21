import math
from ctypes import POINTER
from enum import IntEnum
from typing import Optional, Tuple
import matplotlib.pyplot as plt
import os
import cv2
import numpy as np
from PIL import Image
import random

import gymnasium as gym
import numpy as np
import pyglet
from gymnasium import spaces
from gymnasium.core import ObsType
from pyglet.gl import (
    GL_AMBIENT,
    GL_AMBIENT_AND_DIFFUSE,
    GL_ANY_SAMPLES_PASSED,
    GL_COLOR_BUFFER_BIT,
    GL_COLOR_MATERIAL,
    GL_COMPILE,
    GL_CULL_FACE,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_DIFFUSE,
    GL_FRAMEBUFFER,
    GL_FRONT_AND_BACK,
    GL_LIGHT0,
    GL_LIGHTING,
    GL_MODELVIEW,
    GL_POLYGON,
    GL_POSITION,
    GL_PROJECTION,
    GL_QUADS,
    GL_QUERY_RESULT,
    GL_SMOOTH,
    GL_TEXTURE_2D,
    GLfloat,
    GLubyte,
    GLuint,
    glBegin,
    glBeginQuery,
    glBindFramebuffer,
    glCallList,
    glClear,
    glClearColor,
    glClearDepth,
    glColor3f,
    glColorMaterial,
    glDeleteLists,
    glDeleteQueries,
    glDisable,
    glEnable,
    glEnd,
    glEndList,
    glEndQuery,
    glFlush,
    glGenQueries,
    glGetQueryObjectuiv,
    glLightfv,
    glLoadIdentity,
    glLoadMatrixf,
    glMatrixMode,
    glNewList,
    glNormal3f,
    glOrtho,
    glShadeModel,
    glTexCoord2f,
    gluLookAt,
    gluPerspective,
    glVertex3f,
)

from miniworld.entity import Agent, Entity
from miniworld.math import Y_VEC, intersect_circle_segs, proximity_sensor
from miniworld.opengl import FrameBuffer, Texture, drawBox
from miniworld.params import DEFAULT_PARAMS

# Default wall height for room
DEFAULT_WALL_HEIGHT = 2.74

# Texture size/density in texels/meter
TEX_DENSITY = 512

import torch
import torch.nn as nn

def gen_texcs_wall(tex, min_x, min_y, width, height):
    """
    Generate texture coordinates for a wall quad
    """

    xc = TEX_DENSITY / tex.width
    yc = TEX_DENSITY / tex.height

    min_u = min_x * xc
    max_u = (min_x + width) * xc
    min_v = min_y * yc
    max_v = (min_y + height) * yc

    return np.array(
        [
            [min_u, min_v],
            [min_u, max_v],
            [max_u, max_v],
            [max_u, min_v],
        ],
        dtype=np.float32,
    )


def gen_texcs_floor(tex, poss):
    """
    Generate texture coordinates for the floor or ceiling
    This is done by mapping x,z positions directly to texture
    coordinates
    """

    texc_mul = np.array(
        [TEX_DENSITY / tex.width, TEX_DENSITY / tex.height], dtype=float
    )

    coords = np.stack([poss[:, 0], poss[:, 2]], axis=1) * texc_mul

    return coords


class Room:
    """
    Represent an individual room and its contents
    """

    def __init__(
        self,
        outline,
        wall_height=DEFAULT_WALL_HEIGHT,
        floor_tex="floor_tiles_bw",
        wall_tex="concrete",
        ceil_tex="concrete_tiles",
        no_ceiling=False,
    ):
        # The outlien should have shape Nx2
        assert len(outline.shape) == 2
        assert outline.shape[1] == 2
        assert outline.shape[0] >= 3

        # Add a Y coordinate to the outline points
        outline = np.insert(outline, 1, 0, axis=1)

        # Number of outline vertices / walls
        self.num_walls = outline.shape[0]

        # List of 2D points forming the outline of the room
        # Shape is Nx3
        self.outline = outline

        # Compute the min and max x, z extents
        self.min_x = self.outline[:, 0].min()
        self.max_x = self.outline[:, 0].max()
        self.min_z = self.outline[:, 2].min()
        self.max_z = self.outline[:, 2].max()

        # Compute midpoint coordinates
        self.mid_x = (self.max_x + self.min_x) / 2
        self.mid_z = (self.max_z + self.min_z) / 2

        # Compute approximate surface area
        self.area = (self.max_x - self.min_x) * (self.max_z - self.min_z)

        # Compute room edge directions and normals
        # Compute edge vectors (p1 - p0)
        # For the first point, p0 is the last
        # For the last point, p0 is p_n-1
        next_pts = np.concatenate(
            [self.outline[1:], np.expand_dims(self.outline[0], axis=0)], axis=0
        )
        self.edge_dirs = next_pts - self.outline
        self.edge_dirs = (self.edge_dirs.T / np.linalg.norm(self.edge_dirs, axis=1)).T
        self.edge_norms = -np.cross(self.edge_dirs, Y_VEC)
        self.edge_norms = (
            self.edge_norms.T / np.linalg.norm(self.edge_norms, axis=1)
        ).T

        # Height of the room walls
        self.wall_height = wall_height

        # No ceiling flag
        self.no_ceiling = no_ceiling

        # Texture names
        self.wall_tex_name = wall_tex
        self.floor_tex_name = floor_tex
        self.ceil_tex_name = ceil_tex

        # Lists of portals, indexed by wall/edge index
        self.portals = [[] for i in range(self.num_walls)]

        # List of neighbor rooms
        # Same length as list of portals
        self.neighbors = []

    def add_portal(
        self,
        edge,
        start_pos=None,
        end_pos=None,
        min_x=None,
        max_x=None,
        min_z=None,
        max_z=None,
        min_y=0,
        max_y=None,
    ):
        """
        Create a new portal/opening in a wall of this room
        """

        if max_y is None:
            max_y = self.wall_height

        assert edge <= self.num_walls
        assert max_y > min_y

        # Get the edge points, compute the direction vector
        e_p0 = self.outline[edge]
        e_p1 = self.outline[(edge + 1) % self.num_walls]
        e_len = np.linalg.norm(e_p1 - e_p0)
        e_dir = (e_p1 - e_p0) / e_len
        x0, _, z0 = e_p0
        x1, _, z1 = e_p1
        dx, _, dz = e_dir

        # If the portal extents are specified by x coordinates
        if min_x is not None:
            assert min_z is None and max_z is None
            assert start_pos is None and end_pos is None
            assert x0 != x1

            m0 = (min_x - x0) / dx
            m1 = (max_x - x0) / dx

            if m1 < m0:
                m0, m1 = m1, m0

            start_pos, end_pos = m0, m1

        # If the portal extents are specified by z coordinates
        elif min_z is not None:
            assert min_x is None and max_x is None
            assert start_pos is None and end_pos is None
            assert z0 != z1

            m0 = (min_z - z0) / dz
            m1 = (max_z - z0) / dz

            if m1 < m0:
                m0, m1 = m1, m0

            start_pos, end_pos = m0, m1

        else:
            assert min_x is None and max_x is None
            assert min_z is None and max_z is None

        assert end_pos > start_pos
        assert start_pos >= 0, "portal outside of wall extents"
        assert end_pos <= e_len, "portal outside of wall extents"

        self.portals[edge].append(
            {"start_pos": start_pos, "end_pos": end_pos, "min_y": min_y, "max_y": max_y}
        )

        # Sort the portals by start position
        self.portals[edge].sort(key=lambda e: e["start_pos"])

        return start_pos, end_pos

    def point_inside(self, p):
        """
        Test if a point is inside the room
        """

        # Vector from edge start to test point
        ap = p - self.outline

        # Compute the dot products of normals to AP vectors
        dotNAP = np.sum(self.edge_norms * ap, axis=1)

        # The point is inside if all the dot products are greater than zero
        return np.all(np.greater(dotNAP, 0))

    def _gen_static_data(self, params, rng):
        """
        Generate polygons and static data for this room
        Needed for rendering and collision detection
        Note: the wall polygons are quads, but the floor and
              ceiling can be arbitrary n-gons
        """

        # Load the textures and do texture randomization
        self.wall_tex = Texture.get(self.wall_tex_name, rng)
        self.floor_tex = Texture.get(self.floor_tex_name, rng)
        self.ceil_tex = Texture.get(self.ceil_tex_name, rng)

        # Generate the floor vertices
        self.floor_verts = self.outline
        self.floor_texcs = gen_texcs_floor(self.floor_tex, self.floor_verts)

        # Generate the ceiling vertices
        # Flip the ceiling vertex order because of backface culling
        self.ceil_verts = np.flip(self.outline, axis=0) + self.wall_height * Y_VEC
        self.ceil_texcs = gen_texcs_floor(self.ceil_tex, self.ceil_verts)

        self.wall_verts = []
        self.wall_norms = []
        self.wall_texcs = []
        self.wall_segs = []

        def gen_seg_poly(edge_p0, side_vec, seg_start, seg_end, min_y, max_y):
            if seg_end == seg_start:
                return

            if min_y == max_y:
                return

            s_p0 = edge_p0 + seg_start * side_vec
            s_p1 = edge_p0 + seg_end * side_vec

            # If this polygon starts at ground level, add a collidable segment
            if min_y == 0:
                self.wall_segs.append(np.array([s_p1, s_p0]))

            # Generate the vertices
            # Vertices are listed in counter-clockwise order
            self.wall_verts.append(s_p0 + min_y * Y_VEC)
            self.wall_verts.append(s_p0 + max_y * Y_VEC)
            self.wall_verts.append(s_p1 + max_y * Y_VEC)
            self.wall_verts.append(s_p1 + min_y * Y_VEC)

            # Compute the normal for the polygon
            normal = np.cross(s_p1 - s_p0, Y_VEC)
            normal = -normal / np.linalg.norm(normal)
            for i in range(4):
                self.wall_norms.append(normal)

            # Generate the texture coordinates
            texcs = gen_texcs_wall(
                self.wall_tex, seg_start, min_y, seg_end - seg_start, max_y - min_y
            )
            self.wall_texcs.append(texcs)

        # For each wall
        for wall_idx in range(self.num_walls):
            edge_p0 = self.outline[wall_idx, :]
            edge_p1 = self.outline[(wall_idx + 1) % self.num_walls, :]
            wall_width = np.linalg.norm(edge_p1 - edge_p0)
            side_vec = (edge_p1 - edge_p0) / wall_width

            if len(self.portals[wall_idx]) > 0:
                seg_end = self.portals[wall_idx][0]["start_pos"]
            else:
                seg_end = wall_width

            # Generate the first polygon (going up to the first portal)
            gen_seg_poly(edge_p0, side_vec, 0, seg_end, 0, self.wall_height)

            # For each portal in this wall
            for portal_idx, portal in enumerate(self.portals[wall_idx]):
                portal = self.portals[wall_idx][portal_idx]
                start_pos = portal["start_pos"]
                end_pos = portal["end_pos"]
                min_y = portal["min_y"]
                max_y = portal["max_y"]

                # Generate the bottom polygon
                gen_seg_poly(edge_p0, side_vec, start_pos, end_pos, 0, min_y)

                # Generate the top polygon
                gen_seg_poly(
                    edge_p0, side_vec, start_pos, end_pos, max_y, self.wall_height
                )

                if portal_idx < len(self.portals[wall_idx]) - 1:
                    next_portal = self.portals[wall_idx][portal_idx + 1]
                    next_portal_start = next_portal["start_pos"]
                else:
                    next_portal_start = wall_width

                # Generate the polygon going up to the next portal
                gen_seg_poly(
                    edge_p0, side_vec, end_pos, next_portal_start, 0, self.wall_height
                )

        self.wall_verts = np.array(self.wall_verts)
        self.wall_norms = np.array(self.wall_norms)

        if len(self.wall_segs) > 0:
            self.wall_segs = np.array(self.wall_segs)
        else:
            self.wall_segs = np.array([]).reshape(0, 2, 3)

        if len(self.wall_texcs) > 0:
            self.wall_texcs = np.concatenate(self.wall_texcs)
        else:
            self.wall_texcs = np.array([]).reshape(0, 2)

    def _render(self):
        """
        Render the static elements of the room
        """

        glColor3f(1, 1, 1)

        # Draw the floor
        self.floor_tex.bind()
        glBegin(GL_POLYGON)
        glNormal3f(0, 1, 0)
        for i in range(self.floor_verts.shape[0]):
            glTexCoord2f(*self.floor_texcs[i, :])
            glVertex3f(*self.floor_verts[i, :])
        glEnd()

        # Draw the ceiling
        if not self.no_ceiling:
            self.ceil_tex.bind()
            glBegin(GL_POLYGON)
            glNormal3f(0, -1, 0)
            for i in range(self.ceil_verts.shape[0]):
                glTexCoord2f(*self.ceil_texcs[i, :])
                glVertex3f(*self.ceil_verts[i, :])
            glEnd()

        # Draw the walls
        self.wall_tex.bind()
        glBegin(GL_QUADS)
        for i in range(self.wall_verts.shape[0]):
            glNormal3f(*self.wall_norms[i, :])
            glTexCoord2f(*self.wall_texcs[i, :])
            glVertex3f(*self.wall_verts[i, :])
        glEnd()


class MiniWorldEnv(gym.Env):
    """
    Base class for MiniWorld environments. Implements the procedural
    world generation and simulation logic.
    """

    metadata = {
        "render.modes": ["human", "rgb_array"],
        "video.frames_per_second": 30,
        "render_modes": ["human", "rgb_array"],
        "render_fps": 30,
    }

    # Enumeration of possible actions
    class Actions(IntEnum):
        # Turn left or right by a small amount
        turn_left = 0
        turn_right = 1

        # Move forward or back by a small amount
        move_forward = 2
        move_back = 3

        # Pick up or drop an object being carried
        pickup = 4
        drop = 5

        # Toggle/activate an object
        toggle = 6

        # Done completing task
        done = 7

    def __init__(
        self,
        max_episode_steps: int = 1500,
        obs_width: int = 160,
        obs_height: int = 120,
        window_width: int = 800,
        window_height: int = 600,
        params=DEFAULT_PARAMS,
        domain_rand: bool = False,
        render_mode: Optional[str] = None,
        view: str = "agent",
    ):
        self.frame_count = 0
        # Action enumeration for this environment
        self.actions = MiniWorldEnv.Actions

        # Actions are discrete integer values
        self.action_space = spaces.Discrete(len(self.actions))
        
        self.bugTurn = False

        low1 = np.array(
            [
                0,  # agent position x
                0,  # agent position y
                0,  # angle
                0,  # number of area left
                0,  # column position of agent
                0,  # row position of agent
                0,  # number of step taken in area
            ],
            dtype=np.float32,
        )

        high1 = np.array(
            [
                36.5,
                36.5,
                360,
                36,
                5,
                5,
                1500,
            ],
            dtype=np.float32,
        )

        low2 = np.array(
            [
                0,0,0,0,0,0,
                0,0,0,0,0,0,
                0,0,0,0,0,0,
                0,0,0,0,0,0,
                0,0,0,0,0,0,
                0,0,0,0,0,0
            ],
            dtype=np.float32,
        )

        high2 = np.array(
            [
                1,1,1,1,1,1,
                1,1,1,1,1,1,
                1,1,1,1,1,1,
                1,1,1,1,1,1,
                1,1,1,1,1,1,
                1,1,1,1,1,1
            ],
            dtype=np.float32,
        )

        low3 = np.array(
            [
                0,  # front wall distance
                0,  # left wall distance
                0,  # right wall distance
            ],
            dtype=np.float32,
        )

        high3 = np.array(
            [
                36,
                36,
                36,
            ],
            dtype=np.float32,
        )

        low4 = np.zeros(75, dtype=np.float32)
        high4 = np.ones(75, dtype=np.float32)

        # Observations are RGB images with pixels in [0, 255]

        #MLP Policy
        # self.observation_space =  spaces.Box(low1, high1, dtype=np.float32)

        #CNN Policy
        # self.observation_space = spaces.Box(low=0, high=255, shape=(240, obs_width, 3), dtype=np.uint8)
        
        # Multi Input Policy
        self.observation_space = spaces.Dict({
            'image': spaces.Box(low=0, high=255, shape=(obs_height, obs_width, 3), dtype=np.uint8), 
            'image_top': spaces.Box(low=0, high=255, shape=(obs_height, obs_width, 3), dtype=np.uint8), 
            # 'image_depth': spaces.Box(low=0, high=255, shape=(obs_height, obs_width, 1), dtype=np.float32),
            # 'past': spaces.Box(low=0, high=255, shape=(360, obs_width, 3), dtype=np.uint8), 
            'float_input': spaces.Box(low1, high1, dtype=np.float32),
            'proximity': spaces.Box(low3, high3, dtype=np.float32),
            'agent_position': spaces.Box(low2, high2, dtype=np.float32),
            'explored_map': spaces.Box(low2, high2, dtype=np.float32),        
            # 'pastMetric': spaces.Box(low4, high4, dtype=np.float32),
        })

        self.reward_range = (-math.inf, math.inf)

        # Maximum number of steps per episode
        self.max_episode_steps = max_episode_steps

        # Simulation parameters, used for domain randomization
        self.params = params

        # Domain randomization enable/disable flag
        self.domain_rand = domain_rand

        # Window for displaying the environment to humans
        self.window = None

        # Invisible window to render into (shadow OpenGL context)
        self.shadow_window = pyglet.window.Window(width=1, height=1, visible=False)

        # Enable depth testing and backface culling
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_CULL_FACE)

        # Frame buffer used to render observations
        self.obs_fb = FrameBuffer(obs_width, obs_height, 8)

        # Frame buffer used for human visualization
        self.vis_fb = FrameBuffer(window_width, window_height, 16)

        # Set rendering mode
        self.render_mode = "human"

        # Set view type
        assert view in ["agent", "top"]
        self.view = view

        # Compute the observation display size
        self.obs_disp_width = 256
        self.obs_disp_height = obs_height * (self.obs_disp_width / obs_width)

        # For displaying text
        self.text_label = pyglet.text.Label(
            font_name="Arial",
            font_size=14,
            multiline=True,
            width=400,
            x=window_width + 5,
            y=window_height - (self.obs_disp_height + 19),
        )

        # Initialize the state
        self.reset()

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[ObsType, dict]:
        """
        Reset the simulation at the start of a new episode
        This also randomizes many environment parameters (domain randomization)
        """
        super().reset(seed=seed)

        self.frame_dir = "frames_DQN_seed42"
        os.makedirs(self.frame_dir, exist_ok=True)

        # Step count since episode start
        self.step_count = 0

        # Create the agent
        self.agent = Agent()

        # List of entities contained
        self.entities = []

        # List of rooms in the world
        self.rooms = []
        self.a = []
        self.b = []
        self.c = []
        self.d = []
        self.outl = []
        self.paired = []
        self.bug_found1 = False
        self.bug_found2 = False
        self.bug_found3 = False

        # Wall segments for collision detection
        # Shape is (N, 2, 3)
        self.wall_segs = []

        # Generate the world
        self._gen_world()

        self.list_action=[]
        self.last_pos = []
        self.curr_pos = []

        self.bug1Get = []
        self.bug2Get = []
        self.temp = []
        self.bug_list = []
        self.agent_position = [0,0,0,0,0,0,
                           0,0,0,0,0,0,
                           0,0,0,0,0,0,
                           0,0,0,0,0,0,
                           0,0,0,0,0,0,
                           0,0,0,0,0,0]
        
        self.explored_map = [0,0,0,0,0,0,
                           0,0,0,0,0,0,
                           0,0,0,0,0,0,
                           0,0,0,0,0,0,
                           0,0,0,0,0,0,
                           0,0,0,0,0,0]
        
        self.pastMetric = [0] * 75
        
        self.prev_pair = [0,0,0]
        self.pair =  [0,0,0]
        self.prev_pair = self.check_loc()
        self.ar = self.check_loc()

        # Generate all possible (x, y) pairs in the given range
        possible_coords = [(x, y) for x in range(2, 5) for y in range(2, 5)]

        # Randomly choose 3 unique pairs
        area_coords = random.sample(possible_coords, 3)

        # Assign to variables
        (self.area_x1, self.area_y1), (self.area_x2, self.area_y2), (self.area_x3, self.area_y3) = area_coords
        # print(self.area_x, self.area_y)

        self.visited_area = []
        # self.obsMlp_list = []
        # self.obsCnn_list = []
        if self.ar != None:
            self.visited_area.append([self.ar[0],self.ar[1],0])
        area=self.check_loc()
        if area == None:
            area=[0,0,0]

        # Check if domain randomization is enabled or not
        rand = self.np_random if self.domain_rand else None

        # Randomize elements of the world (domain randomization)
        self.params.sample_many(
            rand, self, ["sky_color", "light_pos", "light_color", "light_ambient"]
        )

        # Get the max forward step distance
        self.max_forward_step = self.params.get_max("forward_step")

        # Randomize parameters of the entities
        for ent in self.entities:
            ent.randomize(self.params, rand)

        # Compute the min and max x, z extents of the whole floorplan
        self.min_x = min(r.min_x for r in self.rooms)
        self.max_x = max(r.max_x for r in self.rooms)
        self.min_z = min(r.min_z for r in self.rooms)
        self.max_z = max(r.max_z for r in self.rooms)

        self.last_pos = (self.agent.pos[0], self.agent.pos[2])

        # Generate static data
        if len(self.wall_segs) == 0:
            self._gen_static_data()

        # Pre-compile static parts of the environment into a display list
        self._render_static()

        # #Past Images
        # white_image = np.full((120, 160, 3), 255, dtype=np.uint8)
        # self.past = [white_image, white_image, white_image]
        # # self.pastfront = [white_image, white_image, white_image]
        # past_stacked = np.vstack((self.past[0], self.past[1], self.past[2]))
        # past_stacked2 = np.vstack((self.pastfront[0], self.pastfront[1], self.pastfront[2]))
        # past_stacked = np.hstack((past_stacked2, past_stacked1))


        # CNN Policy
        # obs = self.render_top_view()

        # # Multi Input Policy
        front, right, left = 0,0,0
        self.angle =int(self.agent.dir * 180 / math.pi) % 360
        self.flo1 = (self.agent.pos[0],self.agent.pos[2], float(self.angle),
            (36-len(self.visited_area)), area[0], area[1], area[2])
        self.flo2 = (front, right, left)

        #MLP Policy
        # obs = np.array(self.flo1, dtype=np.float32)

        # im1 = self.render_obs()
        # im2 = self.render_top_view()
        # obs = np.vstack((im1, im2))

        # obs = self.render_top_view()


        obs = {
            'image': self.render_obs(),
            'image_top': self.render_top_view(),
            # # 'image_depth': self.render_depth(),
            # 'past': past_stacked,
            'float_input': np.array(self.flo1, dtype=np.float32),
            'proximity': np.array(self.flo2, dtype=np.float32),
            'agent_position': np.array(self.agent_position, dtype=np.float32),
            'explored_map': np.array(self.explored_map, dtype=np.float32),
            # 'pastMetric': np.array(self.pastMetric, dtype=np.float32),
        }
        

        # Return first observation
        return obs, {}
    
    def check_loc(self):
        self.room_size = 3
        self.gap_size = 0.30
         # For each row
        
        for j in range(8):
            row = []
            # For each column
            for i in range(8):
                min_x = i * (self.room_size + self.gap_size)
                max_x = min_x + self.room_size + self.gap_size
                min_z = j * (self.room_size + self.gap_size)
                max_z = min_z + self.room_size + self.gap_size
                if min_x != None and max_x != None and min_z != None and max_z != None and self.pair != None and self.prev_pair != None:
                    if min_x < self.agent.pos[0] < max_x and min_z < self.agent.pos[2] < max_z:
                        self.pair[0] = i
                        self.pair[1] = j
                        # print(self.pair)
                        # print(self.prev_pair)
                        self.prev_pair[0] = i
                        self.prev_pair[1] = j
                        return self.pair

    def _get_carry_pos(self, agent_pos, ent):
        """
        Compute the position at which to place an object being carried
        """

        dist = self.agent.radius + ent.radius + self.max_forward_step
        pos = agent_pos + self.agent.dir_vec * 1.05 * dist

        # Adjust the Y-position so the object is visible while being carried
        y_pos = max(self.agent.cam_height - ent.height - 0.3, 0)
        pos = pos + Y_VEC * y_pos

        return pos

    def move_agent(self, fwd_dist, fwd_drift):
        """
        Move the agent forward
        """

        next_pos = (
            self.agent.pos
            + self.agent.dir_vec * fwd_dist
            + self.agent.right_vec * fwd_drift
        )

        if self.intersect(self.agent, next_pos, self.agent.radius):
            return False

        carrying = self.agent.carrying
        if carrying:
            next_carrying_pos = self._get_carry_pos(next_pos, carrying)

            if self.intersect(carrying, next_carrying_pos, carrying.radius):
                return False

            carrying.pos = next_carrying_pos

        self.agent.pos = next_pos

        return True

    def turn_agent(self, turn_angle):
        """
        Turn the agent left or right
        """

        turn_angle *= math.pi / 180
        orig_dir = self.agent.dir

        self.agent.dir += turn_angle

        carrying = self.agent.carrying
        if carrying:
            pos = self._get_carry_pos(self.agent.pos, carrying)

            if self.intersect(carrying, pos, carrying.radius):
                self.agent.dir = orig_dir
                return False

            carrying.pos = pos
            carrying.dir = self.agent.dir

        return True

    def step(self, action):
        """
        Perform one action and update the simulation
        """

        self.step_count += 1
        reward = 0
        area = self.check_loc()
        
        self.temp = []
        is_there = False
        wall_segments = self.wall_segs

        # Use the proximity sensor to detect the nearest wall in front of the agent
        front, right, left = proximity_sensor(self.agent.pos, self.agent.cam_dir, self.wall_segs, max_distance=16)
        if front == None:
            front = 0
        if left == None:
            left = 0
        if right == None:
            right = 0

        # if front < 0.6:
        #     reward -= 0.02
        # if left < 0.6:
        #     reward -= 0.02
        # if right < 0.6:
        #     reward -= 0.02
            
        for inv_area in self.visited_area:
            if area != None and inv_area[:2] == area[:2]:
                is_there = True
                self.temp = inv_area
            else:
                self.temp = inv_area
        # If enter new area, give reward
        if area != None and is_there == False:
            self.visited_area.append([area[0],area[1],0])
            self.temp = area
            reward+=(len(self.visited_area)*1)

        # else if stay in same area
        else:
            for inv_area in self.visited_area:

                # increase nunmber of steps taken in the area 
                if area != None and inv_area[:2] == area[:2]:
                    inv_area[2]+=1
                    reward+=0
                    self.temp = inv_area
                    
                    # if number of steps in a area exceeds 40, penalize
                    if inv_area[2] > 12:
                        reward -= 0.5
                        self.temp = inv_area
        rand = self.np_random if self.domain_rand else None
        fwd_step = self.params.sample(rand, "forward_step")+1.5
        fwd_drift = self.params.sample(rand, "forward_drift")
        turn_step = self.params.sample(rand, "turn_step")+75

        if action == self.actions.move_forward:
            if (abs(18.9-self.agent.pos[0]) < 1.65 or abs(0-self.agent.pos[0]) < 1.65 or abs(18.9-self.agent.pos[2]) < 1.65 or abs(0-self.agent.pos[2]) < 1.65) and front <= fwd_step:

                self.move_agent(0, fwd_drift)
            # if front <= fwd_step:
            #     self.move_agent(0, fwd_drift)
            else:
                self.move_agent(fwd_step, fwd_drift)

        elif action == self.actions.move_back:
            self.move_agent(-fwd_step, fwd_drift)

        elif action == self.actions.turn_left:
            self.turn_agent(turn_step)

        elif action == self.actions.turn_right:
            self.turn_agent(-turn_step)

        # Pick up an object
        elif action == self.actions.pickup:
            # Position at which we will test for an intersection
            test_pos = self.agent.pos + self.agent.dir_vec * 1.5 * self.agent.radius
            ent = self.intersect(self.agent, test_pos, 1.2 * self.agent.radius)
            if not self.agent.carrying:
                if isinstance(ent, Entity):
                    if not ent.is_static:
                        self.agent.carrying = ent

        # Drop an object being carried
        elif action == self.actions.drop:
            if self.agent.carrying:
                self.agent.carrying.pos[1] = 0
                self.agent.carrying = None

        # If we are carrying an object, update its position as we move
        if self.agent.carrying:
            ent_pos = self._get_carry_pos(self.agent.pos, self.agent.carrying)
            self.agent.carrying.pos = ent_pos
            self.agent.carrying.dir = self.agent.dir

        # print(area[0], area[1], self.area_x, self.area_y)
        if self.bugTurn == True:
            print("Bug Turn")
        # if self.bug_found1 == False:
        #     if area[0] == self.area_x1 and area[1] == self.area_y1:
        #         reward += 20
        #         X = 0.5 * self.room_size
        #         Z = 0.5 * self.room_size
        #         self.place_entity(self.agent, pos=np.array([X, 0, Z]), dir=0)
        #         self.bug_list.append('Bug_1')
        #         # self.explored_map = [0,0,0,0,0,
        #         #     0,0,0,0,0,
        #         #     0,0,0,0,0,
        #         #     0,0,0,0,0,
        #         #     0,0,0,0,0]
        #         # self.visited_area.clear()
        #         # reward = 0
        #         self.bug_found1 = True
        
        # if self.bug_found2 == False:
        #     if area[0] == self.area_x2 and area[1] == self.area_y2:
        #         reward += 20
        #         X = 0.5 * self.room_size
        #         Z = 0.5 * self.room_size
        #         self.place_entity(self.agent, pos=np.array([X, 0, Z]), dir=0)
        #         self.bug_list.append('Bug_2')
        #         # self.explored_map = [0,0,0,0,0,
        #         #     0,0,0,0,0,
        #         #     0,0,0,0,0,
        #         #     0,0,0,0,0,
        #         #     0,0,0,0,0]
        #         # self.visited_area.clear()
        #         # reward = 0
        #         self.bug_found2 = True

        # if self.bug_found3 == False:
        #     if area[0] == self.area_x3 and area[1] == self.area_y3:
        #         reward += 20
        #         X = 0.5 * self.room_size
        #         Z = 0.5 * self.room_size
        #         self.place_entity(self.agent, pos=np.array([X, 0, Z]), dir=0)
        #         self.bug_list.append('Bug_3')
        #         # self.explored_map = [0,0,0,0,0,
        #         #     0,0,0,0,0,
        #         #     0,0,0,0,0,
        #         #     0,0,0,0,0,
        #         #     0,0,0,0,0]
        #         # self.visited_area.clear()
        #         # reward = 0
        #         self.bug_found3 = True

        # self.agent_position = [0,0,0,0,0,
        #                    0,0,0,0,0,
        #                    0,0,0,0,0,
        #                    0,0,0,0,0,
        #                    0,0,0,0,0]
        # area_now = int(area[1]*5 + area[0])
        # self.agent_position[area_now] = 1
        # self.explored_map[area_now] = 1

        # Generate the current camera image
            
        # CNN Policy
        # obs = self.render_top_view()

        # Multi Input Policy
        self.angle =int(self.agent.dir * 180 / math.pi) % 360
        self.angle =int(self.agent.dir * 180 / math.pi) % 360
        self.flo1 = (self.agent.pos[0],self.agent.pos[2], float(self.angle),
            (36-len(self.visited_area)), area[0], area[1], self.temp[2])
        self.flo2 = (front, right, left)

        #MLP Policy
        # obs = np.array(self.flo1, dtype=np.float32)

        # # Past Images
        # if self.step_count % 20 == 0:
        #     self.past.append(self.render_top_view())
        #     self.past.pop(0)
        #     for i in self.explored_map:
        #         self.pastMetric.append(i)
        #     for _ in range(25):
        #         self.pastMetric.pop(0)
            
            # self.pastfront.append(self.render_obs())
            # self.pastfront.pop(0)

        # past = np.vstack((self.past[0], self.past[1], self.past[2]))
        # pastfront = np.vstack((self.pastfront[0], self.pastfront[1], self.pastfront[2]))
        # past = np.hstack((pasttop, pastfront))

        # for i in self.explored_map:
        #     self.pastMetric.append(i)
        # for _ in range(25):
        #     self.pastMetric.pop(0)
        # print(self.pastMetric)
        # print(len(self.pastMetric))

        obs = {
            'image': self.render_obs(),
            'image_top': self.render_top_view(),
            # # 'image_depth': self.render_depth(),
            # 'past': past,
            'float_input': np.array(self.flo1, dtype=np.float32),
            'proximity': np.array(self.flo2, dtype=np.float32),
            'agent_position': np.array(self.agent_position, dtype=np.float32),
            'explored_map': np.array(self.explored_map, dtype=np.float32),
            # 'pastMetric': np.array(self.pastMetric, dtype=np.float32),
        }
        # self.obsMlp_list.append(np.array(self.flo1, dtype=np.float32)[0])
        # self.obsCnn_list.append(np.copy(self.render_top_view()))

        # im1 = self.render_obs()
        # im2 = self.render_top_view()
        # obs = np.vstack((im1, im2))
        
        # obs = self.render_top_view()
        # print(self.obsMlp_list)
        # print(len(self.obsMlp_list))

        self.list_action.append(self.actions(action).name)
        self.curr_pos = (self.agent.pos[0], self.agent.pos[2])

        if self.step_count % 4 == 0:
            # if self.last_pos == self.curr_pos:
            x1 = self.last_pos[0]
            y1 = self.last_pos[1]
            x2 = self.curr_pos[0]
            y2 = self.curr_pos[1]
            
            distance = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            self.last_pos = self.curr_pos

            if distance <= 0.1:
                reward -= 0.5

            # if distance >= 0.5:
            #     reward += 0.01
        # if len(self.list_action)>=4:
        #     self.list_action.pop(0)

        # If the maximum time step count is reached
        if self.step_count >= self.max_episode_steps:
            termination = False
            truncation = True
            # if self.bugTurn == False:
            #     self.bugTurn = True
            # else:
            #     self.bugTurn = False
            ## Curiosity Module
            # if truncation or termination:
            #     # self.obsMlp_list = np.array(self.obsMlp_list)
            #     # self.obsMlp_list = self.obsMlp_list.reshape((self.obsMlp_list.shape[0], -1))
            #     # obs_mean = np.mean(self.obsMlp_list, axis=0)
            #     # scoreMlp =  np.mean(np.sqrt(np.sum((self.obsMlp_list - obs_mean) * (self.obsMlp_list -obs_mean), axis=1)))
            #     # scoreMlp = scoreMlp*25

            #     self.obsCnn_list = np.array(self.obsCnn_list)
            #     self.obsCnn_list = self.obsCnn_list.reshape((self.obsCnn_list.shape[0], -1))
            #     obs_mean = np.mean(self.obsCnn_list, axis=0)
            #     scoreCnn =  np.mean(np.sqrt(np.sum((self.obsCnn_list - obs_mean) * (self.obsCnn_list -obs_mean), axis=1)))
            #     scoreCnn = scoreCnn*0.016

            #     # intrinsicReward = scoreMlp + scoreCnn

            #     # print("intMlp: " + str(scoreMlp))
            #     print("intCnn: " + str(scoreCnn))
            #     # print("int: " + str(intrinsicReward))
            #     reward += scoreCnn

            # print("Time out!")
            # print(self.visited_area)
            print(len(self.visited_area))
            return obs, reward, termination, truncation, {}
        
        termination = False
        truncation = False

        #Generate Image
        # img_top_view = self.render_top_view(self.vis_fb)
        # img_front_view = self.render_obs(self.vis_fb)

        # combined_frame = np.hstack((img_top_view, img_front_view))
        # img_path = os.path.join(self.frame_dir, f"frame_{self.frame_count:04d}.png")
        # Image.fromarray(combined_frame).save(img_path)
        # self.frame_count += 1
        # print(f"Saved: {img_path}")

        # if truncation == True:
        #     self.frame_count = 0

        return obs, reward, termination, truncation, {}

    def add_rect_room(self, min_x, max_x, min_z, max_z, **kwargs):
        """
        Create a rectangular room
        """

        # 2D outline coordinates of the room,
        # listed in counter-clockwise order when viewed from the top
        outline = np.array(
            [
                # East wall
                [max_x, max_z],
                # North wall
                [max_x, min_z],
                # West wall
                [min_x, min_z],
                # South wall
                [min_x, max_z],
            ]
        )

        return self.add_room(outline=outline, **kwargs)

    def add_room(self, **kwargs):
        """
        Create a new room
        """

        assert (
            len(self.wall_segs) == 0
        ), "cannot add rooms after static data is generated"

        room = Room(**kwargs)
        self.rooms.append(room)

        return room

    def connect_rooms(
        self, room_a, room_b, min_x=None, max_x=None, min_z=None, max_z=None, max_y=None
    ):
        """
        Connect two rooms along facing edges
        """

        def find_facing_edges():
            for idx_a in range(room_a.num_walls):
                norm_a = room_a.edge_norms[idx_a]

                for idx_b in range(room_b.num_walls):
                    norm_b = room_b.edge_norms[idx_b]

                    # Reject edges that are not facing each other
                    if np.dot(norm_a, norm_b) > -0.9:
                        continue

                    dir = room_b.outline[idx_b] - room_a.outline[idx_a]

                    # Reject edges that are not touching
                    if np.dot(norm_a, dir) > 0.05:
                        continue

                    return idx_a, idx_b

            return None, None

        idx_a, idx_b = find_facing_edges()
        assert idx_a is not None, "matching edges not found in connect_rooms"

        start_a, end_a = room_a.add_portal(
            edge=idx_a, min_x=min_x, max_x=max_x, min_z=min_z, max_z=max_z, max_y=max_y
        )

        start_b, end_b = room_b.add_portal(
            edge=idx_b, min_x=min_x, max_x=max_x, min_z=min_z, max_z=max_z, max_y=max_y
        )

        a = room_a.outline[idx_a] + room_a.edge_dirs[idx_a] * start_a
        b = room_a.outline[idx_a] + room_a.edge_dirs[idx_a] * end_a
        c = room_b.outline[idx_b] + room_b.edge_dirs[idx_b] * start_b
        d = room_b.outline[idx_b] + room_b.edge_dirs[idx_b] * end_b

        # print(a,b,c,d)


        # If the portals are directly connected, stop
        if np.linalg.norm(a - d) < 0.001:
            return

        len_a = np.linalg.norm(b - a)
        len_b = np.linalg.norm(d - c)

        # Room outline points must be specified in counter-clockwise order
        outline = np.stack([c, b, a, d])
        for i in outline:
            self.outl.append(i)
        paired_arrays = [self.outl[i:i + 2] for i in range(0, len(self.outl), 2)]

        self.paired = paired_arrays
        # print(self.outl)
        outline = np.stack([outline[:, 0], outline[:, 2]], axis=1)
        
        max_y = max_y if max_y is not None else room_a.wall_height

        room = Room(
            outline,
            wall_height=max_y,
            wall_tex=room_a.wall_tex_name,
            floor_tex=room_a.floor_tex_name,
            ceil_tex=room_a.ceil_tex_name,
            no_ceiling=room_a.no_ceiling,
        )

        self.rooms.append(room)
        self.a.append(a)
        self.b.append(b)
        self.c.append(c)
        self.d.append(d)

        room.add_portal(1, start_pos=0, end_pos=len_a)
        room.add_portal(3, start_pos=0, end_pos=len_b)

    def place_entity(
        self,
        ent,
        room=None,
        pos=None,
        dir=None,
        min_x=None,
        max_x=None,
        min_z=None,
        max_z=None,
    ):
        """
        Place an entity/object in the world.
        Find a position that doesn't intersect with any other object.
        """

        assert len(self.rooms) > 0, "create rooms before calling place_entity"
        assert ent.radius is not None, "entity must have physical size defined"

        # Generate collision detection data
        if len(self.wall_segs) == 0:
            self._gen_static_data()

        # If an exact position if specified
        if pos is not None:
            ent.dir = (
                dir if dir is not None else self.np_random.uniform(-math.pi, math.pi)
            )
            ent.pos = pos
            self.entities.append(ent)
            return ent

        # Keep retrying until we find a suitable position
        while True:
            # Pick a room, sample rooms proportionally to floor surface area
            r = (
                room
                if room
                else list(self.rooms)[
                    self.np_random.choice(len(list(self.rooms)), p=self.room_probs)
                ]
            )

            # Choose a random point within the square bounding box of the room
            lx = r.min_x if min_x is None else min_x
            hx = r.max_x if max_x is None else max_x
            lz = r.min_z if min_z is None else min_z
            hz = r.max_z if max_z is None else max_z
            pos = self.np_random.uniform(
                low=[lx - ent.radius, 0, lz - ent.radius],
                high=[hx + ent.radius, 0, hz + ent.radius],
            )

            # Make sure the position is within the room's outline
            if not r.point_inside(pos):
                continue

            # Make sure the position doesn't intersect with any walls
            if self.intersect(ent, pos, ent.radius):
                continue

            # Pick a direction
            d = dir if dir is not None else self.np_random.uniform(-math.pi, math.pi)

            ent.pos = pos
            ent.dir = d
            break

        self.entities.append(ent)

        return ent

    def place_agent(
        self,
        room=None,
        pos=None,
        dir=None,
        min_x=None,
        max_x=None,
        min_z=None,
        max_z=None,
    ):
        """
        Place the agent in the environment at a random position
        and orientation
        """

        return self.place_entity(
            self.agent,
            room=room,
            pos=pos,
            dir=dir,
            min_x=min_x,
            max_x=max_x,
            min_z=min_z,
            max_z=max_z,
        )

    def intersect(self, ent, pos, radius):
        """
        Check if an entity intersects with the world
        """

        # Ignore the Y position
        px, _, pz = pos
        pos = np.array([px, 0, pz])

        # Check for intersection with walls
        if intersect_circle_segs(pos, radius, self.wall_segs):
            return True

        # Check for entity intersection
        for ent2 in self.entities:
            # Entities can't intersect with themselves
            if ent2 is ent:
                continue

            px, _, pz = ent2.pos
            pos2 = np.array([px, 0, pz])

            d = np.linalg.norm(pos2 - pos)
            if d < radius + ent2.radius:
                return ent2

        return None

    def near(self, ent0, ent1=None):
        """
        Test if the two entities are near each other.
        Used for "go to" or "put next" type tasks
        """

        if ent1 is None:
            ent1 = self.agent

        dist = np.linalg.norm(ent0.pos - ent1.pos)
        return dist < ent0.radius + ent1.radius + 1.1 * self.max_forward_step

    def _load_tex(self, tex_name):
        """
        Load a texture, with or without domain randomization
        """

        rand = (
            self.np_random if self.params.sample(self.np_random, "tex_rand") else None
        )
        return Texture.get(tex_name, rand)

    def _gen_static_data(self):
        """
        Generate static data needed for rendering and collision detection
        """

        # Generate the static data for each room
        for room in self.rooms:
            room._gen_static_data(
                self.params, self.np_random if self.domain_rand else None
            )

        # Concatenate the wall segments
        self.wall_segs = np.concatenate([r.wall_segs for r in self.rooms])
        # print(self.wall_segs)
        # print(self.paired)
        # print(len(self.paired))
        # wall_segs_2d = self.wall_segs.reshape(-1, 3)
        # new_wall_segs = []
        # for i in self.wall_segs:
        #     for j in i:
        # def arrays_equal(a, b):
        #     return np.array_equal(a, b)
        # for i in self.paired:
        #     for index, pair in enumerate(self.wall_segs):
        #         if (arrays_equal(pair[0], i[0]) and arrays_equal(pair[1], i[1])) or \
        #         (arrays_equal(pair[0], i[1]) and arrays_equal(pair[1], i[0])):
        #             print(f"Found the target pair at index: {index}")
        #             self.wall_segs = np.delete(self.wall_segs, index, axis=0)
        #             print(len(self.wall_segs))
        #             break
        # print(self.wall_segs)
        # print(len(self.wall_segs))
            # print(len(wall_segs_2d))
            # print(i)
            # print(self.wall_segs)
            # matches = np.where(np.all(self.wall_segs == i, axis=2))[0]
            # print(matches)
        # #     wall_segs_2d = np.delete(wall_segs_2d, matches, axis=0)
        # print(wall_segs_2d)
        # print(len(wall_segs_2d))
        # for j in self.b:
        #     matches = np.where(np.all(wall_segs_2d == j, axis=1))[0][0]
        #     wall_segs_2d = np.delete(wall_segs_2d, matches, axis=0)
        # for k in self.c:
        #     matches = np.where(np.all(wall_segs_2d == k, axis=1))[0][0]
        #     wall_segs_2d = np.delete(wall_segs_2d, matches, axis=0)
        # for l in self.d:
        #     matches = np.where(np.all(wall_segs_2d == l, axis=1))[0][0]
        #     wall_segs_2d = np.delete(wall_segs_2d, matches, axis=0)
        #     print(len(wall_segs_2d))
        #     print(wall_segs_2d)
        # self.wall_segs = wall_segs_2d.reshape(-1, 2, 3)
        # print(self.wall_segs)


        # Room selection probabilities
        self.room_probs = np.array([r.area for r in self.rooms], dtype=float)
        self.room_probs /= np.sum(self.room_probs)

    def _gen_world(self):
        """
        Generate the world. Derived classes must implement this method.
        """

        raise NotImplementedError

    def _reward(self):
        """
        Default sparse reward computation
        """
        # return 24
        # return 1.0 - 0.2 * (self.step_count / self.max_episode_steps)
        # return 9.0 - 0.9 * (self.step_count / self.max_episode_steps)  # Reward for S3
        # return 15.0 - 1.5 * (self.step_count / self.max_episode_steps)  # Reward for S4
        return 50.0 * ((600-self.step_count) / self.max_episode_steps)  # Reward for S5

    def _render_static(self):
        """
        Render the static elements of the scene into a display list.
        Called once at the beginning of each episode.
        """

        # TODO: manage this automatically
        # glIsList
        glDeleteLists(1, 1)
        glNewList(1, GL_COMPILE)

        # Light position
        glLightfv(GL_LIGHT0, GL_POSITION, (GLfloat * 4)(*self.light_pos + [1]))

        # Background/minimum light level
        glLightfv(GL_LIGHT0, GL_AMBIENT, (GLfloat * 4)(*self.light_ambient))

        # Diffuse light color
        glLightfv(GL_LIGHT0, GL_DIFFUSE, (GLfloat * 4)(*self.light_color))

        # glLightf(GL_LIGHT0, GL_SPOT_CUTOFF, 180)
        # glLightf(GL_LIGHT0, GL_SPOT_EXPONENT, 0)
        # glLightf(GL_LIGHT0, GL_CONSTANT_ATTENUATION, 0)
        # glLightf(GL_LIGHT0, GL_LINEAR_ATTENUATION, 0)
        # glLightf(GL_LIGHT0, GL_QUADRATIC_ATTENUATION, 0)

        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)

        glShadeModel(GL_SMOOTH)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

        # Render the rooms
        glEnable(GL_TEXTURE_2D)
        for room in self.rooms:
            room._render()

        # Render the static entities
        for ent in self.entities:
            if ent.is_static:
                ent.render()

        glEndList()

    def _render_world(self, frame_buffer, render_agent):
        """
        Render the world from a given camera position into a frame buffer,
        and produce a numpy image array as output.
        """

        # Call the display list for the static parts of the environment
        glCallList(1)

        # TODO: keep the non-static entities in a different list for efficiency?
        # Render the non-static entities
        for ent in self.entities:
            if not ent.is_static and ent is not self.agent:
                ent.render()
                # ent.draw_bound()

        if render_agent:
            self.agent.render(self.wall_segs)

        # Resolve the rendered image into a numpy array
        img = frame_buffer.resolve()

        return img
    
    def show(self):
        print(self.visited_area)

    def render_top_view(self, frame_buffer=None, render_agent=True, return_scale=False):
        """
        Render a top view of the whole map (from above)
        """

        if frame_buffer is None:
            frame_buffer = self.obs_fb

        # Switch to the default OpenGL context
        # This is necessary on Linux Nvidia drivers
        self.shadow_window.switch_to()

        # Bind the frame buffer before rendering into it
        frame_buffer.bind()

        # Clear the color and depth buffers
        glClearColor(*self.sky_color, 1.0)
        glClearDepth(1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # Scene extents to render
        min_x = self.min_x - 1
        max_x = self.max_x + 1
        min_z = self.min_z - 1
        max_z = self.max_z + 1

        width = max_x - min_x
        height = max_z - min_z
        aspect = width / height
        fb_aspect = frame_buffer.width / frame_buffer.height

        # Adjust the aspect extents to match the frame buffer aspect
        if aspect > fb_aspect:
            # Want to add to denom, add to height
            new_h = width / fb_aspect
            h_diff = new_h - height
            min_z -= h_diff / 2
            max_z += h_diff / 2
        elif aspect < fb_aspect:
            # Want to add to num, add to width
            new_w = height * fb_aspect
            w_diff = new_w - width
            min_x -= w_diff / 2
            max_x += w_diff / 2

        # Set the projection matrix
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glOrtho(min_x, max_x, -max_z, -min_z, -100, 100.0)

        # Setup the camera
        # Y maps to +Z, Z maps to +Y
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        m = [
            1,
            0,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            -1,
            0,
            0,
            0,
            0,
            0,
            1,
        ]
        glLoadMatrixf((GLfloat * len(m))(*m))

        loop = self.visited_area
        area = self.check_loc()
        for i in loop:
            min_x = i[0] * (self.room_size + self.gap_size)
            max_x = min_x + self.room_size

            min_z = i[1] * (self.room_size + self.gap_size)
            max_z = min_z + self.room_size

            fixed_y = 0.01
            p0 = [max_x, fixed_y, max_z]  # Top-right
            p1 = [min_x, fixed_y, max_z]  # Top-left
            p2 = [min_x, fixed_y, min_z]  # Bottom-left
            p3 = [max_x, fixed_y, min_z]  # Bottom-right

            glColor3f(1, 1, 0)
            glBegin(GL_QUADS)
            glVertex3f(*p1)  # Top-left
            glVertex3f(*p0)  # Top-right
            glVertex3f(*p3)  # Bottom-right
            glVertex3f(*p2)  # Bottom-left
            glEnd()
        
        min_x = area[0] * (self.room_size + self.gap_size)
        max_x = min_x + self.room_size

        min_z = area[1] * (self.room_size + self.gap_size)
        max_z = min_z + self.room_size

        fixed_y = 0.02
        p0 = [max_x, fixed_y, max_z]  # Top-right
        p1 = [min_x, fixed_y, max_z]  # Top-left
        p2 = [min_x, fixed_y, min_z]  # Bottom-left
        p3 = [max_x, fixed_y, min_z]  # Bottom-right

        glColor3f(0, 1, 0)
        glBegin(GL_QUADS)
        glVertex3f(*p1)  # Top-left
        glVertex3f(*p0)  # Top-right
        glVertex3f(*p3)  # Bottom-right
        glVertex3f(*p2)  # Bottom-left
        glEnd()

        if return_scale:
            x_scale = frame_buffer.width / (max_x - min_x)
            z_scale = frame_buffer.height / (max_z - min_z)

            scale = {
                "x_scale": x_scale,
                "z_scale": z_scale,
                "x_offset": int(0 - min_x * x_scale),
                "z_offset": int(0 - min_z * z_scale),
            }

            return self._render_world(frame_buffer, render_agent=render_agent), scale
        else:
            return self._render_world(frame_buffer, render_agent=render_agent)

    def render_obs(self, frame_buffer=None):
        """
        Render an observation from the point of view of the agent
        """

        if frame_buffer is None:
            frame_buffer = self.obs_fb

        # Switch to the default OpenGL context
        # This is necessary on Linux Nvidia drivers
        self.shadow_window.switch_to()

        # Bind the frame buffer before rendering into it
        frame_buffer.bind()

        # Clear the color and depth buffers
        glClearColor(*self.sky_color, 1.0)
        glClearDepth(1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # Set the projection matrix
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(
            self.agent.cam_fov_y,
            frame_buffer.width / float(frame_buffer.height),
            0.04,
            100.0,
        )

        # Setup the camera
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(
            # Eye position
            *self.agent.cam_pos,
            # Target
            *(self.agent.cam_pos + self.agent.cam_dir),
            # Up vector
            0,
            1.0,
            0.0,
        )

        return self._render_world(frame_buffer, render_agent=False)

    def render_depth(self, frame_buffer=None):
        """
        Produce a depth map
        Values are floating-point, map shape is (H,W,1)
        Distances are in meters from the observer
        """

        if frame_buffer is None:
            frame_buffer = self.obs_fb

        # Render the world
        self.render_obs(frame_buffer)

        return frame_buffer.get_depth_map(0.04, 100.0)

    def get_visible_ents(self):
        """
        Get a list of visible entities.
        Uses OpenGL occlusion queries to approximate visibility.
        :return: set of objects visible to the agent
        """

        # Allocate the occlusion query ids
        num_ents = len(self.entities)
        query_ids = (GLuint * num_ents)()
        glGenQueries(num_ents, query_ids)

        # Switch to the default OpenGL context
        # This is necessary on Linux Nvidia drivers
        self.shadow_window.switch_to()

        # Use the small observation frame buffer
        frame_buffer = self.obs_fb

        # Bind the frame buffer before rendering into it
        frame_buffer.bind()

        # Clear the color and depth buffers
        glClearColor(*self.sky_color, 1.0)
        glClearDepth(1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # Set the projection matrix
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(
            self.agent.cam_fov_y,
            frame_buffer.width / float(frame_buffer.height),
            0.04,
            100.0,
        )

        # Setup the cameravisible objects
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(
            # Eye position
            *self.agent.cam_pos,
            # Target
            *(self.agent.cam_pos + self.agent.cam_dir),
            # Up vector
            0,
            1.0,
            0.0,
        )

        # Render the rooms, without texturing
        glDisable(GL_TEXTURE_2D)
        for room in self.rooms:
            room._render()

        # For each entity
        for ent_idx, ent in enumerate(self.entities):
            if ent is self.agent:
                continue

            glBeginQuery(GL_ANY_SAMPLES_PASSED, query_ids[ent_idx])
            pos = ent.pos

            # glColor3f(1, 0, 0)
            drawBox(
                x_min=pos[0] - 0.1,
                x_max=pos[0] + 0.1,
                y_min=pos[1],
                y_max=pos[1] + 0.2,
                z_min=pos[2] - 0.1,
                z_max=pos[2] + 0.1,
            )

            glEndQuery(GL_ANY_SAMPLES_PASSED)

        vis_objs = set()

        # Get query results
        for ent_idx, ent in enumerate(self.entities):
            if ent is self.agent:
                continue

            visible = (GLuint * 1)(1)
            glGetQueryObjectuiv(query_ids[ent_idx], GL_QUERY_RESULT, visible)

            if visible[0] != 0:
                vis_objs.add(ent)

        # Free the occlusion query ids
        glDeleteQueries(1, query_ids)

        # img = frame_buffer.resolve()
        # return img

        return vis_objs

    def close(self):
        if self.window:
            self.window.close()
        return

    def render(self):
        """
        Render the environment for human viewing
        """

        if self.render_mode is None:
            gym.logger.warn(
                "You are calling render method without specifying any render mode. "
                "You can specify the render_mode at initialization, "
                f'e.g. gym("{self.spec.id}", render_mode="rgb_array")'
            )
            return

        # Render the human-view image
        if self.view == "agent":
            # img = self.render_obs(self.vis_fb)
            img = self.render_top_view(self.vis_fb)
        else:
            img = self.render_top_view(self.vis_fb)
        img_width = img.shape[1]
        img_height = img.shape[0]

        if self.render_mode == "rgb_array":
            return img

        # Render the agent's view
        obs = self.render_obs()
        obs_width = obs.shape[1]
        obs_height = obs.shape[0]

        window_width = img_width + self.obs_disp_width
        window_height = img_height

        if self.window is None:
            config = pyglet.gl.Config(double_buffer=True)
            self.window = pyglet.window.Window(
                width=window_width, height=window_height, resizable=False, config=config
            )

        self.window.clear()
        self.window.switch_to()

        # Bind the default frame buffer
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

        # Clear the color and depth buffers
        glClearColor(0, 0, 0, 1.0)
        glClearDepth(1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # Setup orghogonal projection
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glOrtho(0, window_width, 0, window_height, 0, 10)

        # Draw the human render to the rendering window
        img_flip = np.ascontiguousarray(np.flip(img, axis=0))
        img_data = pyglet.image.ImageData(
            img_width,
            img_height,
            "RGB",
            img_flip.ctypes.data_as(POINTER(GLubyte)),
            pitch=img_width * 3,
        )
        img_data.blit(0, 0, 0, width=img_width, height=img_height)

        # Draw the observation
        obs = np.ascontiguousarray(np.flip(obs, axis=0))
        obs_data = pyglet.image.ImageData(
            obs_width,
            obs_height,
            "RGB",
            obs.ctypes.data_as(POINTER(GLubyte)),
            pitch=obs_width * 3,
        )
        obs_data.blit(
            img_width,
            img_height - self.obs_disp_height,
            0,
            width=self.obs_disp_width,
            height=self.obs_disp_height,
        )

        # Draw the text label in the window
        self.text_label.text = "pos: (%.2f, %.2f, %.2f)\nangle: %d\nsteps: %d" % (
            *self.agent.pos,
            int(self.agent.dir * 180 / math.pi) % 360,
            self.step_count,
        )
        self.text_label.draw()

        # Force execution of queued commands
        glFlush()

        # If we are not running the Pyglet event loop,
        # we have to manually flip the buffers and dispatch events
        if self.render_mode == "human":
            self.window.flip()
            self.window.dispatch_events()

            return

        return img
