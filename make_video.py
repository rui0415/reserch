from minestudio.simulator import MinecraftSim
from minestudio.simulator.callbacks import SummonMobsCallback, RewardsCallback
import matplotlib.pyplot as plt
import torch as th
import torch.nn.functional as F

from tqdm import tqdm

import numpy as np
import rich
#rich.print = print
from openai import OpenAI
import base64
import io
import json
from PIL import Image, ImageDraw, ImageFont
from moviepy import ImageSequenceClip

from high_resolution.MineRLConditionalAgent import MineRLConditionalAgent
from high_resolution.utils.mineclip_agent_env_utils import load_mineclip_wconfig
from high_resolution.data.text_alignment.vae import load_vae_model
from high_resolution.config import PRIOR_INFO, DEVICE
import argparse
import cv2

import logging
logging.basicConfig(level=logging.WARNING)
logging.getLogger().setLevel(logging.ERROR)

class MinecraftVideoGenerator:
    def __init__(self, args):
        self.args = args
        self.mineclip = load_mineclip_wconfig()
        self.prior = load_vae_model(PRIOR_INFO)
        print("PRIOR_INFO:", PRIOR_INFO)
        self.agent = MineRLConditionalAgent(env=None, device=DEVICE, resolution=args.resolution)
        self.agent_untrained = MineRLConditionalAgent(env=None, device=DEVICE, resolution=(128, 128))
        if args.trained_path is not None:
            print("Loading trained agent weights from:", args.trained_path)
            self.agent  = self.load_weights(self.agent, args.trained_path, DEVICE)
        else:
            print("defaulting to action_path for trained agent weights.")
            self.agent  = self.load_weights(self.agent, args.action_path, DEVICE)
        self.agent_untrained  = self.load_weights(self.agent_untrained, args.action_path, DEVICE)
        if args.cnn_path is not None:
            print("Loading CNN weights from:", args.cnn_path)
            self.agent.policy.net.img_process = self.load_cnn_weights(self.agent.policy.net.img_process, args.cnn_path, DEVICE)
        self.agent.reset(cond_scale=args.cond_scale)
        self.agent_untrained.reset(cond_scale=args.cond_scale)

        # goalを"/"で分割してリスト化
        self.goal_text = [goal.strip() for goal in args.goal.split("/")]
        # 各goalに対して埋め込みを取得してリストに保存
        self.goal_embeds = [self.get_prior_embed(goal.strip()) for goal in self.goal_text]

    def sim_reset(self, resolution, seed):
        inventory = json.loads(self.args.inventory) if self.args.inventory else {0: {'type': 'wooden_axe', 'quantity': 1}}

        sim = MinecraftSim(
            action_type="env",
            obs_size=(resolution[0], resolution[1]),
            seed=seed,
            inventory=inventory,
            callbacks=[
                #SummonMobsCallback([
                #    {'name': 'cow', 'number': 10, 'range_x': [-5, 5], 'range_z': [-5, 5]},
                #    {'name': 'sheep', 'number': 10, 'range_x': [-9, 9], 'range_z': [-5, 5]}
                #    ]),
                #RewardsCallback([
                #    {
                #    'event': 'kill_entity',
                #    'objects': ['cow', 'sheep'],
                #    'reward': 1.0,
                #    'identity': 'kill sheep or cow',
                #    'max_reward_times': 5,
                #    }
                #    ])
            ]
        )
        obs, info = sim.reset()
        return sim, obs, info

    def load_weights(self, policy: th.nn.Module, path: str, device: th.device) -> th.nn.Module:
        """Load model weights from a path, avoiding shape mismatches."""

        state_dict = th.load(path, map_location=device)
        state_dict = {k.replace("module.policy.", ""): v for k, v in state_dict.items()}

        model_state_dict = policy.policy.state_dict()

        matched_weights = {}
        unmatched_weights = {}

        for k, v in state_dict.items():
            # キーが存在し、かつシェイプが一致する場合
            if k in model_state_dict and v.shape == model_state_dict[k].shape:
                matched_weights[k] = v
            else:
                unmatched_weights[k] = v

        # ログ出力の改善
        print(f"Matched: {len(matched_weights)} layers")
        print(f"Unmatched/Skipped: {len(unmatched_weights)} layers")

        for k, v in unmatched_weights.items():
            if k in model_state_dict:
                # キーはあるがシェイプが違う場合 (今回のFC層など)
                current_shape = model_state_dict[k].shape
                print(f" - Shape mismatch: {k} | Loaded: {v.shape} vs Current: {current_shape}")
            #else:
            #    # キー自体が現在のモデルにない場合
            #    print(f" - Extra key ignored: {k}")

        policy.policy.load_state_dict(matched_weights, strict=False)

        return policy

    def load_cnn_weights(self, policy: th.nn.Module, path: str, device: th.device) -> th.nn.Module:
        """Load model weights from a path, avoiding shape mismatches."""

        state_dict = th.load(path, map_location=device)
        state_dict = {k.replace("net.img_process.", ""): v for k, v in state_dict.items()}

        model_state_dict = policy.state_dict()
        matched_weights = {}
        #matched_weights = policy.state_dict()
        unmatched_weights = {}

        for k, v in state_dict.items():
            # キーが存在し、かつシェイプが一致する場合

            if k in model_state_dict and v.shape == model_state_dict[k].shape:
                matched_weights[k] = v
            else:
                unmatched_weights[k] = v

        # ログ出力の改善
        print(f"Matched: {len(matched_weights)} layers")
        print(f"Unmatched/Skipped: {len(unmatched_weights)} layers")

        for k, v in unmatched_weights.items():
            if k in model_state_dict:
                # キーはあるがシェイプが違う場合 (今回のFC層など)
                current_shape = model_state_dict[k].shape
                print(f" - Shape mismatch: {k} | Loaded: {v.shape} vs Current: {current_shape}")
            #else:
            #    # キー自体が現在のモデルにない場合
            #    print(f" - Extra key ignored: {k}")

        policy.load_state_dict(matched_weights, strict=False)

        return policy

    def get_prior_embed(self, text):
        text_embed = self.mineclip.encode_text(text).detach().cpu().numpy()
        with th.no_grad():
            text_prompt_embed = self.prior(th.tensor(text_embed).float().to(DEVICE)).float().cpu().detach().numpy()
        return text_prompt_embed

    def send_planner(self, prompt: str, image: np.ndarray) -> str:
        client = OpenAI(
            api_key="EMPTY",
            base_url=self.args.API_URL_VLM,
            timeout=3600
        )
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="PNG")
        base64_image = base64.b64encode(buffer.getvalue()).decode('utf-8')
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image}"
                        }
                    },
                    {
                        "type": "text",
                        "text": f"{prompt}"
                    }
                ]
            }
        ]

        response = client.chat.completions.create(
            model=self.args.llm_path,
            messages=messages,
            max_tokens=2048
        )
        return response.choices[0].message.content

    def make_video(self, frames, suffix="trained"):
        frames_copy = [f for f in frames if f is not None and isinstance(f, np.ndarray)]
        clip = ImageSequenceClip(frames_copy, fps=20)
        file_name = self.args.goal.replace(" ", "_").replace(",", "").replace("/", "-")
        clip.write_videofile(f"video/{file_name}_{suffix}.mp4", codec="libx264")

    def agent_output(self, sim, obs, info, agent):
        frames = []
        img_vec = []
        img_vec_untrained = []
        switch_timing = self.args.max_steps // len(self.goal_embeds)
        result = {}
        agent.reset(cond_scale=self.args.cond_scale)
        print("Starting trained agent simulation...")
        for i in tqdm(range(self.args.max_steps)):
            minerl_obs = {"pov": obs["image"]}
            with th.no_grad():
                # 100ステップごとに新しいゴールの埋め込みを取得
                if i % switch_timing == 0 and i // switch_timing < len(self.goal_embeds):
                    print(f"Step {i}: Using goal - {self.goal_text[i // switch_timing]}")
                    goal_embed = self.goal_embeds[i // switch_timing]
                action = agent.get_action(minerl_obs, goal_embed)
                if self.args.is_comparison:
                    vec = agent.policy.net.img_process(th.tensor(minerl_obs["pov"]).unsqueeze(0).unsqueeze(0).float().to(DEVICE)/255.0)
                    x = cv2.resize(minerl_obs["pov"], (128, 128))
                    vec_untrained = self.agent_untrained.policy.net.img_process(th.tensor(x).unsqueeze(0).unsqueeze(0).float().to(DEVICE)/255.0)
                    img_vec.append(vec.cpu().numpy())
                    img_vec_untrained.append(vec_untrained.cpu().numpy())

            obs, reward, terminated, truncated, info = sim.step(action)
            if info["equipped_items"]["mainhand"]["type"] in result:
                result[info["equipped_items"]["mainhand"]["type"]] += 1
            else:
                result[info["equipped_items"]["mainhand"]["type"]] = 1

            img = Image.fromarray(info["pov"])
            draw = ImageDraw.Draw(img)
            font = ImageFont.load_default()
            draw.text((10, 10), f"Step: {i}", fill="white", font=font)
            frames.append(np.array(img))
        final_info = info

        cos_sim = F.cosine_similarity(th.tensor(img_vec[0].flatten()), th.tensor(img_vec_untrained[0].flatten()), dim=0).item()

        return frames, cos_sim, result, final_info

    def run_simulation(self):
        for seed in range(5):
            print(f"Running simulation with seed {seed}...")
            sim, obs, info = self.sim_reset(resolution=self.args.resolution, seed=seed)
            frames, cos_sim_trained, result, info = self.agent_output(sim, obs, info, self.agent)
            trained_inventory = {}
            for i in range(36):
                key = info["inventory"][i]["type"]
                value = info["inventory"][i]["quantity"]
                if key != "none":
                    trained_inventory[key] = value
            sim.close()
            if not self.args.is_comparison:
                self.make_video(frames)
                continue

            sim, obs, info = self.sim_reset(resolution=(128, 128), seed=seed)
            frames_untrained, cos_sim_untrained, result_untrained, info = self.agent_output(sim, obs, info, self.agent_untrained)
            untrained_inventory = {}
            for i in range(36):
                key = info["inventory"][i]["type"]
                value = info["inventory"][i]["quantity"]
                if key != "none":
                    untrained_inventory[key] = value

            print("Initial obs Cosine Similarity (trained):", cos_sim_trained)
            print("Initial obs Cosine Similarity (untrained):", cos_sim_untrained)
            print("Simulation finished.")

            print("Generating videos...")
            self.make_video(frames, suffix=f"trained{seed}")
            self.make_video(frames_untrained, suffix=f"untrained{seed}")

            with open("result.log", "a") as f:
                f.write(f"Seed: {seed}\n")
                f.write(f"Step: {self.args.max_steps}\n")
                f.write(f"Goal: {self.args.goal}\n")
                f.write(f"Trained: {result}\n")
                f.write(f"Untrained: {result_untrained}\n")
                f.write(f"cos_sim trained: {cos_sim_trained}\n")
                f.write(f"cos_sim untrained: {cos_sim_untrained}\n")
                f.write(f"inventory trained: {trained_inventory}\n")
                f.write(f"inventory untrained: {untrained_inventory}\n")
                f.write("\n")

            sim.close()

def main():
    parser = argparse.ArgumentParser(description="Generate Minecraft video using agent.")
    parser.add_argument('--goal', type=str, default='collect wood', help='The goal for the agent.')
    parser.add_argument('--llm_path', type=str, default='Qwen/Qwen3-VL-8B-Instruct', help='Path to the VLM model.')
    parser.add_argument('--action_path', type=str, default=None, help='Path to the agent model weights.')
    parser.add_argument('--trained_path', type=str, default=None, help='Path to the trained agent model weights.')
    parser.add_argument('--cnn_path', type=str, default=None, help='Path to the CNN model weights.')
    parser.add_argument('--API_URL_VLM', type=str, default='http://192.168.1.101:8000/v1', help='API URL for VLM.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for simulation.')
    parser.add_argument('--inventory', type=str, default='{"0": {"type": "wooden_axe", "quantity": 1}}', help='Inventory as JSON string.')
    parser.add_argument('--cond_scale', type=float, default=4.0, help='Condition scale for agent.')
    parser.add_argument('--max_steps', type=int, default=500, help='Maximum steps for simulation.')
    parser.add_argument('--resolution', type=str, default='128x128', help='Resolution for the simulation.')
    parser.add_argument('--is_comparison', type=lambda x: x.lower() in ('true', '1', 'yes', 'on'), default=True, help='Whether to run comparison with untrained agent.')
    args = parser.parse_args()

    width, height = map(int, args.resolution.split('x'))
    args.resolution = (width, height)

    generator = MinecraftVideoGenerator(args)
    generator.run_simulation()

if __name__ == "__main__":
    main()
