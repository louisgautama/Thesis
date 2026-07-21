from gymnasium import spaces, utils
import numpy as np
from miniworld.entity import Box
from miniworld.miniworld import MiniWorldEnv
from miniworld.params import DEFAULT_PARAMS
from miniworld.math import Y_VEC, intersect_circle_segs, intersect_agent_segs


class Maze(MiniWorldEnv, utils.EzPickle):
    """
    ## Description

    Maze environment in which the agent has to reach a red box. There are a
    few variants of the `Maze` environment. The `MazeS2` environment gives
    you a 2x2 maze and the `MazeS3` environment gives you a 3x3 maze. The
    `MazeS3Fast` also gives you a 2x2 maze, but the turning and moving motion
    per action is larger.

    ## Action Space

    | Num | Action                      |
    |-----|-----------------------------|
    | 0   | turn left                   |
    | 1   | turn right                  |
    | 2   | move forward                |

    ## Observation Space

    The observation space is an `ndarray` with shape `(obs_height, obs_width, 3)`
    representing a RGB image of what the agents sees.

    ## Rewards:

    +(1 - 0.2 * (step_count / max_episode_steps)) when red box reached and zero otherwise.

    ## Arguments

    ```python
    env = gym.make("MiniWorld-Maze-v0")
    # or
    env = gym.make("MiniWorld-MazeS2-v0")
    # or
    env = gym.make("MiniWorld-MazeS3-v0")
    # or
    env = gym.make("MiniWorld-MazeS3Fast-v0")
    ```

    """

    def __init__(
        self, num_rows=5, num_cols=5, room_size=3, max_episode_steps= 600, **kwargs
    ):
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.room_size = room_size
        self.gap_size = 0.3
        self.boxlist=[]
        self.bug_list=[]

        MiniWorldEnv.__init__(
            self,
            max_episode_steps=max_episode_steps or num_rows * num_cols * 24,
            **kwargs,
        )
        utils.EzPickle.__init__(
            self,
            num_rows=num_rows,
            num_cols=num_cols,
            room_size=room_size,
            max_episode_steps=max_episode_steps,
            **kwargs,
        )

        # Allow only the movement actions
        self.action_space = spaces.Discrete(self.actions.move_forward + 1)

    def _gen_world(self):
        rows = []

        # For each row
        for j in range(self.num_rows):
            row = []

            # For each column
            for i in range(self.num_cols):
                min_x = i * (self.room_size + self.gap_size)
                max_x = min_x + self.room_size

                min_z = j * (self.room_size + self.gap_size)
                max_z = min_z + self.room_size

                room = self.add_rect_room(
                    min_x=min_x,
                    max_x=max_x,
                    min_z=min_z,
                    max_z=max_z,
                    wall_tex="brick_wall",
                    floor_tex='rock'
                )
                row.append(room)

            rows.append(row)

        visited = set()

        def visit(i, j):
            """
            Recursive backtracking maze construction algorithm
            https://stackoverflow.com/questions/38502
            """

            room = rows[j][i]

            visited.add(room)

            # Reorder the neighbors to visit in a random order
            orders = [(0, 1), (0, -1), (-1, 0), (1, 0)]
            assert 4 <= len(orders)
            neighbors = []

            while len(neighbors) < 4:
                elem = orders[self.np_random.choice(len(orders))]
                orders.remove(elem)
                neighbors.append(elem)

            # For each possible neighbor
            for dj, di in neighbors:
                ni = i + di
                nj = j + dj

                if nj < 0 or nj >= self.num_rows:
                    continue
                if ni < 0 or ni >= self.num_cols:
                    continue

                neighbor = rows[nj][ni]

                if neighbor in visited:
                    continue

                if di == 0:
                    self.connect_rooms(
                        room, neighbor, min_x=room.min_x, max_x=room.max_x
                    )
                elif dj == 0:
                    self.connect_rooms(
                        room, neighbor, min_z=room.min_z, max_z=room.max_z
                    )

                visit(ni, nj)

        # Generate the maze starting from the top-left corner
        visit(0, 0)

        # X = (self.num_cols - 0.5) * self.room_size + (self.num_cols - 1) * self.gap_size
        # Z = (self.num_rows - 0.5) * self.room_size + (self.num_rows - 1) * self.gap_size
        # self.box = self.place_entity(Box(color='red'), pos=np.array([X, 0, Z]))
        # self.box = self.place_entity(Box(color="red"))
        # self.boxlist = [self.box]

        # not_in_area = False
        # while not_in_area == False:
        #     for j in range(8):
        #         row = []
        #         for i in range(8):
        #             min_x = i * (self.room_size + self.gap_size)
        #             max_x = min_x + self.room_size + self.gap_size
        #             min_z = j * (self.room_size + self.gap_size)
        #             max_z = min_z + self.room_size + self.gap_size
        #             if min_x != None and max_x != None and min_z != None and max_z != None:
        #                 if min_x < self.box.pos[0] < max_x and min_z < self.box.pos[2] < max_z:
        #                     if i == 0 and j == 1:
        #                         for i in self.boxlist:
        #                             self.entities.remove(i)
        #                             self.boxlist.remove(i)
        #                             i = None
        #                         self.box = self.place_entity(Box(color='red'))
        #                         self.boxlist.append(self.box)
        #                     elif i == 1 and j == 0:
        #                         for i in self.boxlist:
        #                             self.entities.remove(i)
        #                             self.boxlist.remove(i)
        #                             i = None
        #                         self.box = self.place_entity(Box(color='red'))
        #                         self.boxlist.append(self.box)
        #                     elif i == 1 and j == 1:
        #                         for i in self.boxlist:
        #                             self.entities.remove(i)
        #                             self.boxlist.remove(i)
        #                             i = None
        #                         self.box = self.place_entity(Box(color='red'))
        #                         self.boxlist.append(self.box)
        #                     else:
        #                         not_in_area = True

        # Maze S5 bugs
        # self.box1 = self.place_entity(Box(color='red'), pos=np.array([X-14, 0, Z-9.8]))
        # self.box2 = self.place_entity(Box(color='red'), pos=np.array([X-9.5, 0, Z-14]))
        # self.boxlist = [self.box]

        # # #Maze S3 Bugs
        # self.box1 = self.place_entity(Box(color='red'), pos=np.array([X-7.2, 0, Z-3.7]))
        # self.box2 = self.place_entity(Box(color='red'), pos=np.array([X-3.7, 0, Z-7.2]))                        
        # self.box3 = self.place_entity(Box(color='red'), pos=np.array([X-12, 0, Z-6]))
        # self.bug_list=[]

        X = 0.5 * self.room_size
        Z = 0.5 * self.room_size
        self.place_entity(self.agent, pos=np.array([X, 0, Z]), dir=0)


    def step(self, action):
        try:
            obs, reward, termination, truncation, info = super().step(action)
        #     if intersect_agent_segs(self.agent.pos, self.agent.radius, self.wall_segs):
        #         reward -= 0.05
        #         # termination = True
        #         # truncation = False
        #     if self.step_count >= self.max_episode_steps:
        #         print(self.bug_list)

        #     # if self.near(self.box):
        #     #     reward += 15
        #     #     termination = True
        #     #     obs['float_input'][-1:] = 1
        #     #     print("Got the box!!!")
        #     #     print(self.bug_list)
        #     #     print(self.visited_area)

        #     if self.near(self.box1):
        #         X = 0.5 * self.room_size
        #         Z = 0.5 * self.room_size
        #         self.place_entity(self.agent, pos=np.array([X, 0, Z]), dir=0)
        #         if 'Bug_1' not in self.bug_list:
        #             self.bug1Get.append('Bug_1')
        #             area = self.check_loc()
        #             for inv_area in self.visited_area:
        #                 if inv_area[:2] == area[:2]:
        #                     inv_area[2]+=0
        #                     temp = inv_area[2]
        #             obs['float_input'][-1] = temp
        #             reward += 20
        #             self.bug_list.append('Bug_1')
        #             obs['float_input'][-4] = 2-len(self.bug_list)
        #             return obs, reward, termination, truncation, info
        #         else:
        #             reward -= 4
        #             area = self.check_loc()
        #             for inv_area in self.visited_area:
        #                 if inv_area[:2] == area[:2]:
        #                     inv_area[2]+=0
        #                     temp = inv_area[2]
        #             obs['float_input'][-1] = temp
        #         print("Crashed")
        #         return obs, reward, termination, truncation, info
            
        #     if self.near(self.box2):
        #         X = 0.5 * self.room_size
        #         Z = 0.5 * self.room_size
        #         self.place_entity(self.agent, pos=np.array([X, 0, Z]), dir=0)
        #         if 'Bug_2' not in self.bug_list:
        #             self.bug2Get.append('Bug_2')
        #             area = self.check_loc()
        #             for inv_area in self.visited_area:
        #                 if inv_area[:2] == area[:2]:
        #                     inv_area[2]+=0
        #                     temp = inv_area[2]
        #             obs['float_input'][-1] = temp
        #             reward += 20
        #             self.bug_list.append('Bug_2')
        #             obs['float_input'][-4] = 2-len(self.bug_list)
        #             return obs, reward, termination, truncation, info
        #         else:
        #             reward -= 4
        #             area = self.check_loc()
        #             for inv_area in self.visited_area:
        #                 if inv_area[:2] == area[:2]:
        #                     inv_area[2]+=0
        #                     temp = inv_area[2]
        #             obs['float_input'][-1] = temp
        #         print("Crashed")
        #         return obs, reward, termination, truncation, info
            
        #     # if self.near(self.box3):
        #     #     if 'Bug_3' not in self.bug_list:
        #     #         reward += 12
        #     #         self.bug_list.append('Bug_3')
        #     #         return obs, reward, termination, truncation, info
        #     #     else:
        #     #         reward -= 1.5
        #     #     X = 0.5 * self.room_size
        #     #     Z = 0.5 * self.room_size
        #     #     self.place_entity(self.agent, pos=np.array([X, 0, Z]), dir=0)
        #     #     raise RuntimeError("Crashed")
                    

            # for i in self.boxlist:
            #     if self.near(i):
            #         X = 0.5 * self.room_size
            #         Z = 0.5 * self.room_size
            #         self.place_entity(self.agent, pos=np.array([X, 0, Z]), dir=0)
            #         self.bug_list.append('Bug_1')
            #         self.entities.remove(i)
            #         self.boxlist.remove(i)
            #         self.visited_area.clear()
            #         # print(self.visited_area)
            #         i = None
            #         obs['float_input'][-1:] = 1
            #         reward = 0
            #         reward += 20
                    # print("Got the box!!!")
                    # print(self.bug_list)
                    # print(self.visited_area)
                # termination = True
            # if truncation == True:
            #     print(self.bug_list)

            if (25-len(self.visited_area)) == 0:
                termination = True
                ## Curiosity Module
                # if truncation or termination:
                #     # self.obsMlp_list = np.array(self.obsMlp_list)
                #     # self.obsMlp_list = self.obsMlp_list.reshape((self.obsMlp_list.shape[0], -1))
                #     # obs_mean = np.mean(self.obsMlp_list, axis=0)
                #     # scoreMlp =  np.mean(np.sqrt(np.sum((self.obsMlp_list - obs_mean) * (self.obsMlp_list -obs_mean), axis=1)))
                #     # scoreMlp = scoreMlp*12.5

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

                reward += 50.0 * ((self.max_episode_steps-self.step_count)/self.max_episode_steps)
                print(len(self.visited_area))
                # print(len(self.visited_area))
                # print(self.visited_area)
                # print(self.bug_list)
                # if self.bugTurn == False:
                #     self.bugTurn = True
                # else:
                #     self.bugTurn = False
                return obs, reward, termination, truncation, {}
                
        except RuntimeError as e:
            print(e)

        return obs, reward, termination, truncation, {}


class MazeS2(MiniWorldEnv, utils.EzPickle):
    def __init__(
        self, num_rows=5, num_cols=5, room_size=3, max_episode_steps=1500, **kwargs
    ):
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.room_size = room_size
        self.gap_size = 0.3
        self.boxlist=[]
        self.bug_list=[]

        MiniWorldEnv.__init__(
            self,
            max_episode_steps=max_episode_steps or num_rows * num_cols * 24,
            **kwargs,
        )
        utils.EzPickle.__init__(
            self,
            num_rows=num_rows,
            num_cols=num_cols,
            room_size=room_size,
            max_episode_steps=max_episode_steps,
            **kwargs,
        )

        # Allow only the movement actions
        self.action_space = spaces.Discrete(self.actions.move_forward + 1)

    def _gen_world(self):
        rows = []

        # For each row
        for j in range(self.num_rows):
            row = []

            # For each column
            for i in range(self.num_cols):
                min_x = i * (self.room_size + self.gap_size)
                max_x = min_x + self.room_size

                min_z = j * (self.room_size + self.gap_size)
                max_z = min_z + self.room_size

                room = self.add_rect_room(
                    min_x=min_x,
                    max_x=max_x,
                    min_z=min_z,
                    max_z=max_z,
                    wall_tex="brick_wall",
                    floor_tex='rock'
                )
                row.append(room)

            rows.append(row)

        visited = set()

        def visit(i, j):
            """
            Recursive backtracking maze construction algorithm
            https://stackoverflow.com/questions/38502
            """

            room = rows[j][i]

            visited.add(room)

            # Reorder the neighbors to visit in a random order
            orders = [(0, 1), (0, -1), (-1, 0), (1, 0)]
            assert 4 <= len(orders)
            neighbors = []

            while len(neighbors) < 4:
                elem = orders[self.np_random.choice(len(orders))]
                orders.remove(elem)
                neighbors.append(elem)

            # For each possible neighbor
            for dj, di in neighbors:
                ni = i + di
                nj = j + dj

                if nj < 0 or nj >= self.num_rows:
                    continue
                if ni < 0 or ni >= self.num_cols:
                    continue

                neighbor = rows[nj][ni]

                if neighbor in visited:
                    continue

                if di == 0:
                    self.connect_rooms(
                        room, neighbor, min_x=room.min_x, max_x=room.max_x
                    )
                elif dj == 0:
                    self.connect_rooms(
                        room, neighbor, min_z=room.min_z, max_z=room.max_z
                    )

                visit(ni, nj)

        # Generate the maze starting from the top-left corner
        visit(0, 0)

        X = (self.num_cols - 0.5) * self.room_size + (self.num_cols - 1) * self.gap_size
        Z = (self.num_rows - 0.5) * self.room_size + (self.num_rows - 1) * self.gap_size
        # self.box = self.place_entity(Box(color='red'), pos=np.array([X, 0, Z]))
        # self.box = self.place_entity(Box(color="red"))
        # self.boxlist = [self.box]

        # not_in_area = False
        # while not_in_area == False:
        #     for j in range(8):
        #         row = []
        #         for i in range(8):
        #             min_x = i * (self.room_size + self.gap_size)
        #             max_x = min_x + self.room_size + self.gap_size
        #             min_z = j * (self.room_size + self.gap_size)
        #             max_z = min_z + self.room_size + self.gap_size
        #             if min_x != None and max_x != None and min_z != None and max_z != None:
        #                 if min_x < self.box.pos[0] < max_x and min_z < self.box.pos[2] < max_z:
        #                     if i == 0 and j == 1:
        #                         for i in self.boxlist:
        #                             self.entities.remove(i)
        #                             self.boxlist.remove(i)
        #                             i = None
        #                         self.box = self.place_entity(Box(color='red'))
        #                         self.boxlist.append(self.box)
        #                     elif i == 1 and j == 0:
        #                         for i in self.boxlist:
        #                             self.entities.remove(i)
        #                             self.boxlist.remove(i)
        #                             i = None
        #                         self.box = self.place_entity(Box(color='red'))
        #                         self.boxlist.append(self.box)
        #                     elif i == 1 and j == 1:
        #                         for i in self.boxlist:
        #                             self.entities.remove(i)
        #                             self.boxlist.remove(i)
        #                             i = None
        #                         self.box = self.place_entity(Box(color='red'))
        #                         self.boxlist.append(self.box)
        #                     else:
        #                         not_in_area = True

        #Maze S5 bugs
        # self.box1 = self.place_entity(Box(color='red'), pos=np.array([X-13.4, 0, Z-9.8]))
        # self.box2 = self.place_entity(Box(color='red'), pos=np.array([X-9.5, 0, Z-13.4]))

        # # #Maze S3 Bugs
        # self.box1 = self.place_entity(Box(color='red'), pos=np.array([X-7.2, 0, Z-3.7]))
        # self.box2 = self.place_entity(Box(color='red'), pos=np.array([X-3.7, 0, Z-7.2]))                        
        # self.box3 = self.place_entity(Box(color='red'), pos=np.array([X-12, 0, Z-6]))
        self.bug_list=[]

        X = 0.5 * self.room_size
        Z = 0.5 * self.room_size
        self.place_entity(self.agent, pos=np.array([X-1, 0, Z-1]), dir=0)


    def step(self, action):
        try:
            obs, reward, termination, truncation, info = super().step(action)
            # if intersect_agent_segs(self.agent.pos, self.agent.radius, self.wall_segs):
            #     reward -= 0.05
            #     # termination = True
            #     # truncation = False
            # if self.step_count >= self.max_episode_steps:
                # print(self.bug_list)

            # if self.near(self.box):
            #     reward += 15
            #     termination = True
            #     obs['float_input'][-1:] = 1
            #     print("Got the box!!!")
            #     print(self.bug_list)
            #     print(self.visited_area)

            # if self.near(self.box1):
            #     X = 0.5 * self.room_size
            #     Z = 0.5 * self.room_size
            #     self.place_entity(self.agent, pos=np.array([X, 0, Z]), dir=0)
            #     if 'Bug_1' not in self.bug_list:
            #         self.bug1Get.append('Bug_1')
            #         area = self.check_loc()
            #         for inv_area in self.visited_area:
            #             if inv_area[:2] == area[:2]:
            #                 inv_area[2]+=0
            #                 temp = inv_area[2]
            #         obs['float_input'][-1] = temp
            #         reward += 20
            #         self.bug_list.append('Bug_1')
            #         obs['float_input'][-4] = 2-len(self.bug_list)
            #         return obs, reward, termination, truncation, info
            #     else:
            #         reward -= 4
            #         area = self.check_loc()
            #         for inv_area in self.visited_area:
            #             if inv_area[:2] == area[:2]:
            #                 inv_area[2]+=0
            #                 temp = inv_area[2]
            #         obs['float_input'][-1] = temp
            #     print("Crashed")
            #     return obs, reward, termination, truncation, info
            
            # if self.near(self.box2):
            #     X = 0.5 * self.room_size
            #     Z = 0.5 * self.room_size
            #     self.place_entity(self.agent, pos=np.array([X, 0, Z]), dir=0)
            #     if 'Bug_2' not in self.bug_list:
            #         self.bug2Get.append('Bug_2')
            #         area = self.check_loc()
            #         for inv_area in self.visited_area:
            #             if inv_area[:2] == area[:2]:
            #                 inv_area[2]+=0
            #                 temp = inv_area[2]
            #         obs['float_input'][-1] = temp
            #         reward += 20
            #         self.bug_list.append('Bug_2')
            #         obs['float_input'][-4] = 2-len(self.bug_list)
            #         return obs, reward, termination, truncation, info
            #     else:
            #         reward -= 4
            #         area = self.check_loc()
            #         for inv_area in self.visited_area:
            #             if inv_area[:2] == area[:2]:
            #                 inv_area[2]+=0
            #                 temp = inv_area[2]
            #         obs['float_input'][-1] = temp
            #     print("Crashed")
            #     return obs, reward, termination, truncation, info
            
            # if self.near(self.box3):
            #     if 'Bug_3' not in self.bug_list:
            #         reward += 12
            #         self.bug_list.append('Bug_3')
            #         return obs, reward, termination, truncation, info
            #     else:
            #         reward -= 1.5
            #     X = 0.5 * self.room_size
            #     Z = 0.5 * self.room_size
            #     self.place_entity(self.agent, pos=np.array([X, 0, Z]), dir=0)
            #     raise RuntimeError("Crashed")
                    

            # for i in self.boxlist:
            #     if self.near(i):
            #         self.entities.remove(i)
            #         self.boxlist.remove(i)
            #         i = None
            #         obs['float_input'][-1:] = 1
            #         reward += 15
            #         print("Got the box!!!")
                    # print(self.bug_list)
                    # print(self.visited_area)
                # termination = True
            # if truncation == True:
            #     print(self.bug_list)

            # if (25-len(self.visited_area)) == 0:
            #     termination = True
            #     ## Curiosity Module
            #     # if truncation or termination:
            #     #     # self.obsMlp_list = np.array(self.obsMlp_list)
            #     #     # self.obsMlp_list = self.obsMlp_list.reshape((self.obsMlp_list.shape[0], -1))
            #     #     # obs_mean = np.mean(self.obsMlp_list, axis=0)
            #     #     # scoreMlp =  np.mean(np.sqrt(np.sum((self.obsMlp_list - obs_mean) * (self.obsMlp_list -obs_mean), axis=1)))
            #     #     # scoreMlp = scoreMlp*12.5

            #     #     self.obsCnn_list = np.array(self.obsCnn_list)
            #     #     self.obsCnn_list = self.obsCnn_list.reshape((self.obsCnn_list.shape[0], -1))
            #     #     obs_mean = np.mean(self.obsCnn_list, axis=0)
            #     #     scoreCnn =  np.mean(np.sqrt(np.sum((self.obsCnn_list - obs_mean) * (self.obsCnn_list -obs_mean), axis=1)))
            #     #     scoreCnn = scoreCnn*0.016

            #     #     # intrinsicReward = scoreMlp + scoreCnn

            #     #     # print("intMlp: " + str(scoreMlp))
            #     #     print("intCnn: " + str(scoreCnn))
            #     #     # print("int: " + str(intrinsicReward))
            #     #     reward += scoreCnn

            #     # reward += self._reward()
            #     print("Explored all area!!!")
            #     print(len(self.visited_area))
            #     # print(self.bug_list)
            #     return obs, reward, termination, truncation, {}
                
        except RuntimeError as e:
            print(e)

        return obs, reward, termination, truncation, {}


class MazeS3(Maze):
    def __init__(self, num_rows=3, num_cols=3, **kwargs):
        Maze.__init__(self, num_rows=num_rows, num_cols=num_cols, **kwargs)


# Parameters for larger movement steps, fast stepping
default_params = DEFAULT_PARAMS.no_random()
default_params.set("forward_step", 0.7)
default_params.set("turn_step", 45)


class MazeS3Fast(Maze):
    def __init__(
        self,
        num_rows=3,
        num_cols=3,
        max_episode_steps=300,
        params=default_params,
        domain_rand=False,
        **kwargs,
    ):
        Maze.__init__(
            self,
            num_rows=num_rows,
            num_cols=num_cols,
            max_episode_steps=max_episode_steps,
            params=params,
            domain_rand=domain_rand,
            **kwargs,
        )
