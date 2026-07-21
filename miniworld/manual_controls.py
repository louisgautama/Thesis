import math
import numpy as np
import pyglet
from pyglet.window import key
import matplotlib.pyplot as plt
import time

class ManualControl:
    def __init__(self, env, no_time_limit, domain_rand):
        self.env = env

        if no_time_limit:
            self.env.max_episode_steps = math.inf
        if domain_rand:
            self.env.domain_rand = True

        self.observation = []
        self.actions = []
        self.episode_count = 0

    def run(self):
        print("============")
        print("Instructions")
        print("============")
        print("move: arrow keys\npickup: P\ndrop: D\ndone: ENTER\nquit: ESC")
        print("============")
        
        try:
            self.env.reset()

            # Create the display window
            self.env.render()

            env = self.env

            @env.unwrapped.window.event
            def on_key_press(symbol, modifiers):
                """
                This handler processes keyboard commands that
                control the simulation
                """

                if symbol == key.BACKSPACE or symbol == key.SLASH:
                    print("RESET")
                    self.env.reset()
                    self.env.render()
                    return

                if symbol == key.ESCAPE:
                    self.env.close()

                if symbol == key.UP:
                    self.step(self.env.actions.move_forward)
                elif symbol == key.DOWN:
                    self.step(self.env.actions.move_back)
                elif symbol == key.LEFT:
                    self.step(self.env.actions.turn_left)
                elif symbol == key.RIGHT:
                    self.step(self.env.actions.turn_right)
                elif symbol == key.PAGEUP or symbol == key.P:
                    self.step(self.env.actions.pickup)
                elif symbol == key.PAGEDOWN or symbol == key.D:
                    self.step(self.env.actions.drop)
                elif symbol == key.ENTER:
                    self.step(self.env.actions.done)

            @env.unwrapped.window.event
            def on_key_release(symbol, modifiers):
                pass

            @env.unwrapped.window.event
            def on_draw():
                self.env.render()

            @env.unwrapped.window.event
            def on_close():
                pyglet.app.exit()

        except RuntimeError as e:
            print(f"Game crashed: {e}")
            time.sleep(1)  # Brief pause before restarting
            print("Restarting the game...")

        # Enter main event loop
        pyglet.app.run()

        self.env.close()

    def flatten_observation(self, obs):
        return np.concatenate([obs['image'].flatten(), obs['image_top'].flatten(), obs['float_input'].flatten()])

    def step(self, action):
        print(
            "step {}/{}: {}".format(
                self.env.step_count + 1,
                self.env.max_episode_steps,
                self.env.actions(action).name,
            )
        )

        obs, reward, termination, truncation, info = self.env.step(action)
        flattened_obs = self.flatten_observation(obs)
        self.observation.append(flattened_obs)
        self.actions.append(action)
        print(obs['float_input'])
        # plt.imshow(obs['image_top'])
        # plt.axis('off')  # Hide axes
        # plt.show()
        print(reward)
        if reward > 0:
            print(f"reward={reward:.2f}")
        if termination or truncation:
            self.episode_count+=1
            print("done!")
            self.env.reset()
            if self.episode_count == 1:
                np.savez('human_data.npz', observations=self.observation, actions=self.actions)

        self.env.render()
