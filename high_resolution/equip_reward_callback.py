"""
装備アイテムに基づく報酬コールバック

特定のアイテムを手に持った時に報酬を与えるカスタムコールバック
"""

import numpy as np
from minestudio.simulator.callbacks import MinecraftCallback


class EquipItemRewardCallback(MinecraftCallback):
    """
    特定のアイテムを装備（手に持った）時に報酬を与えるコールバック

    Args:
        target_items: 報酬対象のアイテム名リスト（例: ['wooden_axe', 'iron_axe']）
        reward: 装備時に与える報酬（デフォルト: 1.0）
        one_time_only: 一度だけ報酬を与えるかどうか（デフォルト: True）
    """

    def __init__(
        self,
        target_items: list,
        reward: float = 1.0,
        one_time_only: bool = True
    ):
        super().__init__()
        self.target_items = target_items
        self.reward_value = reward
        self.one_time_only = one_time_only
        self.already_rewarded = False
        self.prev_equipped_item = None

    def __repr__(self):
        return f"EquipItemRewardCallback(items={self.target_items}, reward={self.reward_value})"

    def after_reset(self, sim, obs, info):
        """リセット時に状態をクリア"""
        self.already_rewarded = False
        self.prev_equipped_item = None
        return obs, info

    def after_step(self, sim, obs, reward, terminated, truncated, info):
        """
        ステップ後に装備アイテムをチェックして報酬を追加

        infoから現在の装備アイテムを取得し、対象アイテムを装備した場合に報酬を与える
        """
        equip_reward = 0.0

        # 一度だけ報酬を与えるモードで既に報酬を与えた場合はスキップ
        if self.one_time_only and self.already_rewarded:
            return obs, reward, terminated, truncated, info

        # 現在装備中のアイテムを取得
        # infoの構造: hotbar内のmainhandまたはcurrentItemを確認
        current_item = self._get_equipped_item(info)

        # 対象アイテムを装備した場合
        if current_item is not None:
            for target in self.target_items:
                # 完全一致または部分一致でチェック
                if current_item == target or target in current_item:
                    # 前回と異なるアイテムを装備した場合、または初回装備の場合
                    if self.prev_equipped_item != current_item:
                        equip_reward = self.reward_value
                        self.already_rewarded = True
                        print(f"[EquipReward] Equipped {current_item}, reward: {equip_reward}")
                    break

        self.prev_equipped_item = current_item

        # 報酬を追加
        return obs, reward + equip_reward, terminated, truncated, info

    def _get_equipped_item(self, info):
        """
        infoから現在装備中のアイテムを取得

        MineStudio/MineRLのinfo構造: info["equipped_items"]["mainhand"]["type"]
        """
        # MineStudio標準の構造: info["equipped_items"]["mainhand"]["type"]
        if 'equipped_items' in info:
            equipped = info['equipped_items']
            if isinstance(equipped, dict) and 'mainhand' in equipped:
                mainhand = equipped['mainhand']
                if isinstance(mainhand, dict) and 'type' in mainhand:
                    return mainhand['type']

        return None


class HoldingItemRewardCallback(MinecraftCallback):
    """
    特定のアイテムを手に持っている間、継続的に報酬を与えるコールバック

    Args:
        target_items: 報酬対象のアイテム名リスト
        reward_per_step: ステップごとに与える報酬
    """

    def __init__(
        self,
        target_items: list,
        reward_per_step: float = 0.01
    ):
        super().__init__()
        self.target_items = target_items
        self.reward_per_step = reward_per_step

    def after_reset(self, sim, obs, info):
        return obs, info

    def after_step(self, sim, obs, reward, terminated, truncated, info):
        """手に持っている間、報酬を追加"""
        holding_reward = 0.0

        current_item = self._get_equipped_item(info)

        if current_item is not None:
            for target in self.target_items:
                # 完全一致または部分一致でチェック
                if current_item == target or target in current_item:
                    holding_reward = self.reward_per_step
                    break

        return obs, reward + holding_reward, terminated, truncated, info

    def _get_equipped_item(self, info):
        """infoから現在装備中のアイテムを取得"""
        # MineStudio標準の構造: info["equipped_items"]["mainhand"]["type"]
        if 'equipped_items' in info:
            equipped = info['equipped_items']
            if isinstance(equipped, dict) and 'mainhand' in equipped:
                mainhand = equipped['mainhand']
                if isinstance(mainhand, dict) and 'type' in mainhand:
                    return mainhand['type']

        return None
