"""
MineStudio互換のポリシーラッパー

このモジュールは、既存のMineRLConditionalAgentをMineStudioのオンライントレーニング
に対応させるためのラッパークラスを提供します。

MineStudioのMinePolicy抽象クラスのインターフェースを実装し、
- forward() メソッド
- initial_state() メソッド
- get_action() メソッド
- merge_input(), merge_state(), split_state(), split_action() メソッド（バッチ処理用）
を提供します。
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from einops import rearrange

from high_resolution.embed_conditioned_policy import MinecraftAgentPolicy
from high_resolution.VPT.agent import (
    resize_image, CameraHierarchicalMapping, ActionTransformer,
    ACTION_TRANSFORMER_KWARGS, POLICY_KWARGS, PI_HEAD_KWARGS
)
from high_resolution.VPT.lib.tree_util import tree_map


class MineStudioSteveOnePolicy(nn.Module):
    """
    MineStudio互換のSTEVE-1スタイルポリシー

    このクラスはMineStudioのオンライントレーニングパイプラインで使用できる
    インターフェースを提供します。

    入力観測に'mineclip_embed'キーが含まれている必要があります。
    テキスト条件からMineCLIP埋め込みへの変換は、コールバックで行われることを想定しています。
    """

    def __init__(
        self,
        policy_kwargs: dict = None,
        pi_head_kwargs: dict = None,
        resolution: Tuple[int, int] = (256, 144),
        mineclip_embed_dim: int = 512,
        device: str = "cuda"
    ):
        super().__init__()

        self.resolution = resolution
        self.mineclip_embed_dim = mineclip_embed_dim
        self._device = torch.device(device) if isinstance(device, str) else device

        # アクションマッピング
        self.action_mapper = CameraHierarchicalMapping(n_camera_bins=11)
        action_space = self.action_mapper.get_action_space_update()

        # ポリシーネットワークの初期化
        if policy_kwargs is None:
            policy_kwargs = POLICY_KWARGS.copy()
        if pi_head_kwargs is None:
            pi_head_kwargs = PI_HEAD_KWARGS.copy()

        # 解像度に合わせてimg_shapeを設定
        policy_kwargs['img_shape'] = [resolution[0], resolution[1], 3]

        from gym3.types import DictType
        action_space_dict = DictType(**action_space)

        self.policy = MinecraftAgentPolicy(
            action_space=action_space_dict,
            policy_kwargs=policy_kwargs,
            pi_head_kwargs=pi_head_kwargs
        )

        self.action_transformer = ActionTransformer(**ACTION_TRANSFORMER_KWARGS)

        # 初期状態のキャッシュ
        self._cached_init_states = {}

    @property
    def value_head(self):
        """MineStudioのPPOTrainerが参照するvalue_head"""
        return self.policy.value_head

    @property
    def pi_head(self):
        """MineStudioのPPOTrainerが参照するpi_head"""
        return self.policy.pi_head

    @property
    def device(self) -> torch.device:
        return self._device

    def to(self, device):
        """デバイスへの移動"""
        self._device = torch.device(device) if isinstance(device, str) else device
        return super().to(device)

    def initial_state(self, batch_size: Optional[int] = None) -> List[torch.Tensor]:
        """
        初期リカレント状態を返す

        Args:
            batch_size: バッチサイズ。Noneの場合は1

        Returns:
            初期状態のリスト（LSTMの場合はh,cのペア）
        """
        if batch_size is None:
            batch_size = 1

        if batch_size not in self._cached_init_states:
            state = self.policy.initial_state(batch_size)
            # Keep on CPU to avoid pickling issues
            if state is not None:
                state = [s.cpu() if isinstance(s, torch.Tensor) else s for s in state]
                # DEBUG: Check device
                for i, s in enumerate(state):
                    if isinstance(s, torch.Tensor):
                        print(f"[DEBUG] initial_state[{i}] device: {s.device}")
            self._cached_init_states[batch_size] = state

        return self._cached_init_states[batch_size]

    def forward(
        self,
        input: Dict[str, Any],
        state_in: Optional[List[torch.Tensor]] = None,
        **kwargs
    ) -> Tuple[Dict[str, torch.Tensor], List[torch.Tensor]]:
        """
        MineStudio互換のforwardメソッド

        Args:
            input: 観測辞書。'image' (B, T, H, W, C) と 'mineclip_embed' (B, T, D) を含む
            state_in: 入力リカレント状態

        Returns:
            latents: {'pi_logits': Dict, 'vpred': Tensor}
            state_out: 更新されたリカレント状態
        """
        # 画像を取得
        image = input.get("image", input.get("img"))
        if image is None:
            raise ValueError("Input must contain 'image' or 'img' key")

        B, T = image.shape[:2]

        # 状態の初期化
        if state_in is None:
            state_in = self.initial_state(B)
        else:
            # Ensure state_in is on the correct device
            state_in = tree_map(lambda x: x.to(self.device) if isinstance(x, torch.Tensor) else x, state_in)

        # 観測を内部フォーマットに変換
        # MineStudio: (B, T, H, W, C) -> 内部: (B, T, H, W, C)
        obs = {
            "img": image.to(self.device),
        }

        # MineCLIP埋め込みを取得
        mineclip_embed = input.get("mineclip_embed")
        if mineclip_embed is not None:
            obs["mineclip_embed"] = mineclip_embed.to(self.device)
        else:
            # デフォルトでゼロ埋め込みを使用（条件なし）
            obs["mineclip_embed"] = torch.zeros(B, T, self.mineclip_embed_dim, device=self.device)

        # first フラグ（エピソード境界）
        first = torch.tensor([[False]], device=self.device).repeat(B, T)

        # ポリシーのforward
        (pi_logits, vpred, _), state_out = self.policy(obs, first, state_in)

        # 結果をMineStudio形式に変換
        latents = {
            'pi_logits': pi_logits,
            'vpred': vpred,
        }

        # Move outputs to CPU to avoid pickling CUDA tensors
        latents = tree_map(lambda x: x.cpu() if isinstance(x, torch.Tensor) else x, latents)
        state_out = tree_map(lambda x: x.cpu() if isinstance(x, torch.Tensor) else x, state_out)

        # DEBUG: Check device
        if np.random.random() < 0.01:  # Print occasionally to avoid spam
            def _debug_print_device(x, name):
                if isinstance(x, torch.Tensor):
                    print(f"[DEBUG] forward {name} device: {x.device}")
                return x
            tree_map(lambda x: _debug_print_device(x, "latents"), latents)
            tree_map(lambda x: _debug_print_device(x, "state_out"), state_out)

        return latents, state_out

    @torch.inference_mode()
    def get_action(
        self,
        input: Dict[str, Any],
        state_in: Optional[List[torch.Tensor]],
        deterministic: bool = False,
        input_shape: str = "BT*",
        **kwargs
    ) -> Tuple[Dict[str, torch.Tensor], List[torch.Tensor]]:
        """
        MineStudio互換のget_actionメソッド

        Args:
            input: 観測辞書
            state_in: 入力リカレント状態
            deterministic: 決定論的サンプリングかどうか
            input_shape: "*"（単一）または"BT*"（バッチ）

        Returns:
            action: {'camera': Tensor, 'buttons': Tensor}
            state_out: 更新された状態
        """
        # 画像を取得
        image = input.get("image", input.get("img", input.get("pov")))
        if image is None:
            raise ValueError("Input must contain 'image', 'img', or 'pov' key")

        # numpy配列の場合はtensorに変換
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image)

        # 入力形状に応じた処理
        # MineStudio形式: (B, T, H, W, C) - height, width, channels
        if input_shape == "*":
            # 単一サンプル: (H, W, C) -> (1, 1, H, W, C)
            if image.dim() == 3:
                image = image.unsqueeze(0).unsqueeze(0)
            elif image.dim() == 4:
                # (T, H, W, C) -> (1, T, H, W, C)
                image = image.unsqueeze(0)
        elif input_shape == "B*":
            # バッチのみ: (B, H, W, C) -> (B, 1, H, W, C)
            if image.dim() == 4:
                image = image.unsqueeze(1)
        # BT*: そのまま (B, T, H, W, C)

        B, T = image.shape[:2]

        # 状態の初期化
        if state_in is None:
            state_in = self.initial_state(B)
        else:
            # Ensure state_in is on the correct device
            state_in = tree_map(lambda x: x.to(self.device) if isinstance(x, torch.Tensor) else x, state_in)

        # MineCLIP埋め込みの処理
        mineclip_embed = input.get("mineclip_embed")
        if mineclip_embed is not None:
            if isinstance(mineclip_embed, np.ndarray):
                mineclip_embed = torch.from_numpy(mineclip_embed)
            # 形状を揃える (B, T, D)
            if mineclip_embed.dim() == 1:
                # (D,) -> (1, 1, D)
                mineclip_embed = mineclip_embed.unsqueeze(0).unsqueeze(0)
            elif mineclip_embed.dim() == 2:
                # (B, D) -> (B, 1, D)
                mineclip_embed = mineclip_embed.unsqueeze(1)
            # Tが一致しない場合は拡張
            if mineclip_embed.shape[1] != T:
                mineclip_embed = mineclip_embed.expand(B, T, -1)
        else:
            mineclip_embed = torch.zeros(B, T, self.mineclip_embed_dim, device=self.device)

        # 観測を構築（actメソッドが使用する形式: T次元なし）
        # actメソッドは内部でunsqueezeするので、T次元を除去
        obs = {
            "img": image[:, 0].to(self.device),  # (B, H, W, C)
            "mineclip_embed": mineclip_embed[:, 0].to(self.device)  # (B, D)
        }

        # first フラグ (B,)
        first = torch.tensor([False], device=self.device).repeat(B)

        # アクションを取得
        action, state_out, result = self.policy.act(
            obs, first, state_in,
            stochastic=not deterministic,
            return_pd=False
        )

        # アクションをMineStudio形式に変換
        # 内部形式: バッチ化されたindex
        # MineStudio形式: {'camera': (B,), 'buttons': (B,)}
        ms_action = {
            'camera': action['camera'].cpu(),
            'buttons': action['buttons'].cpu(),
        }

        # Move state_out to CPU to avoid pickling CUDA tensors
        state_out = tree_map(lambda x: x.cpu() if isinstance(x, torch.Tensor) else x, state_out)

        # DEBUG: Check device of state_out
        def _debug_print_device(x):
            if isinstance(x, torch.Tensor):
                print(f"[DEBUG] get_action state_out device: {x.device}")
            return x
        tree_map(_debug_print_device, state_out)

        return ms_action, state_out

    def merge_input(self, inputs: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        複数の入力をバッチにマージ

        Args:
            inputs: 観測辞書のリスト

        Returns:
            バッチ化された観測辞書
        """
        # 画像をスタック
        images = []
        embeds = []

        for inp in inputs:
            img = inp.get("image", inp.get("img", inp.get("pov")))
            if isinstance(img, np.ndarray):
                img = torch.from_numpy(img)
            # (H, W, C) -> (1, H, W, C)
            if img.dim() == 3:
                img = img.unsqueeze(0)
            images.append(img)

            embed = inp.get("mineclip_embed")
            if embed is not None:
                if isinstance(embed, np.ndarray):
                    embed = torch.from_numpy(embed)
                if embed.dim() == 1:
                    embed = embed.unsqueeze(0)
                embeds.append(embed)
            else:
                embeds.append(torch.zeros(1, self.mineclip_embed_dim))

        # バッチにスタック
        batch_image = torch.stack([img.squeeze(0) for img in images], dim=0).unsqueeze(1)  # (B, 1, H, W, C)
        batch_embed = torch.stack([e.squeeze(0) for e in embeds], dim=0).unsqueeze(1)  # (B, 1, D)

        return {
            "image": batch_image.to(self.device),
            "mineclip_embed": batch_embed.to(self.device)
        }

    def _merge_state_recursive(self, items):
        """
        状態のツリー構造を再帰的にマージする

        Args:
            items: 同じ構造を持つ状態のリスト

        Returns:
            マージされた状態（同じ構造）
        """
        if items is None or len(items) == 0:
            return None

        # 全てNoneの場合
        if all(item is None for item in items):
            return None

        # 最初の非Noneアイテムを参照として使用
        first_non_none = next((item for item in items if item is not None), None)
        if first_non_none is None:
            return None

        # テンソルの場合はバッチ次元でcat
        if isinstance(first_non_none, torch.Tensor):
            tensors = []
            for item in items:
                if item is None:
                    # Noneの場合はゼロテンソルで置き換え
                    tensors.append(torch.zeros_like(first_non_none))
                else:
                    tensors.append(item)
            return torch.cat(tensors, dim=0).to(self.device)

        # タプルの場合は各要素を再帰的にマージ
        if isinstance(first_non_none, tuple):
            merged = []
            for i in range(len(first_non_none)):
                sub_items = []
                for item in items:
                    if item is None:
                        sub_items.append(None)
                    else:
                        sub_items.append(item[i])
                merged.append(self._merge_state_recursive(sub_items))
            return tuple(merged)

        # リストの場合も同様
        if isinstance(first_non_none, list):
            merged = []
            for i in range(len(first_non_none)):
                sub_items = []
                for item in items:
                    if item is None:
                        sub_items.append(None)
                    else:
                        sub_items.append(item[i])
                merged.append(self._merge_state_recursive(sub_items))
            return merged

        # その他の型（Noneなど）はそのまま返す
        return first_non_none

    def merge_state(self, states) -> Optional[Any]:
        """
        複数のリカレント状態をバッチにマージ

        Args:
            states: 状態のリスト（各状態はネストされたタプル/リスト/テンソル）

        Returns:
            バッチ化された状態
        """
        if states is None or len(states) == 0:
            return None
        if all(s is None for s in states):
            return None

        return self._merge_state_recursive(states)

    def _split_state_recursive(self, state, split_num: int):
        """
        状態のツリー構造を再帰的に分割する

        Args:
            state: バッチ化された状態
            split_num: 分割数

        Returns:
            分割された状態のリスト
        """
        if state is None:
            return [None] * split_num

        # テンソルの場合はバッチ次元で分割
        if isinstance(state, torch.Tensor):
            return [state[i:i+1] for i in range(split_num)]

        # タプルの場合は各要素を再帰的に分割
        if isinstance(state, tuple):
            split_elements = [self._split_state_recursive(elem, split_num) for elem in state]
            # 転置して各分割にタプルを作成
            result = []
            for i in range(split_num):
                result.append(tuple(elem[i] for elem in split_elements))
            return result

        # リストの場合も同様
        if isinstance(state, list):
            split_elements = [self._split_state_recursive(elem, split_num) for elem in state]
            result = []
            for i in range(split_num):
                result.append([elem[i] for elem in split_elements])
            return result

        # その他の型は全ての分割に同じ値を返す
        return [state] * split_num

    def split_state(
        self,
        states,
        split_num: int
    ) -> Optional[List]:
        """
        バッチ状態を個別の状態に分割

        Args:
            states: バッチ化された状態（ネストされたタプル/リスト/テンソル）
            split_num: 分割数

        Returns:
            個別の状態のリスト
        """
        if states is None:
            return [None] * split_num

        return self._split_state_recursive(states, split_num)

    def split_action(
        self,
        action: Dict[str, torch.Tensor],
        split_num: int
    ) -> List[Dict[str, torch.Tensor]]:
        """
        バッチアクションを個別のアクションに分割

        Args:
            action: バッチ化されたアクション辞書
            split_num: 分割数

        Returns:
            個別のアクション辞書のリスト
        """
        result = []
        for i in range(split_num):
            individual_action = {
                #k: v[i:i+1] if v.dim() > 0 else v
                k: v[i].cpu().numpy() if isinstance(v, torch.Tensor) else v[i]
                for k, v in action.items()
            }
            result.append(individual_action)
        return result

    def load_weights(self, path: str, device: Optional[torch.device] = None):
        """
        重みをロード

        Args:
            path: 重みファイルのパス
            device: ロード先デバイス
        """
        if device is None:
            device = self.device

        state_dict = torch.load(path, map_location=device)

        # "module.policy." プレフィックスを削除
        state_dict = {k.replace("module.policy.", ""): v for k, v in state_dict.items()}

        # シェイプが一致するもののみロード
        model_state_dict = self.policy.state_dict()
        matched = {}

        for k, v in state_dict.items():
            if k in model_state_dict and v.shape == model_state_dict[k].shape:
                matched[k] = v

        self.policy.load_state_dict(matched, strict=False)
        print(f"Loaded {len(matched)}/{len(model_state_dict)} layers from {path}")

    def load_cnn_weights(self, path: str, device: Optional[torch.device] = None):
        """
        CNNの重みをロード

        Args:
            path: CNNの重みファイルのパス
            device: ロード先デバイス
        """
        if device is None:
            device = self.device

        state_dict = torch.load(path, map_location=device)
        state_dict = {k.replace("net.img_process.", ""): v for k, v in state_dict.items()}

        model_state_dict = self.policy.net.img_process.state_dict()
        matched = {}

        for k, v in state_dict.items():
            if k in model_state_dict and v.shape == model_state_dict[k].shape:
                matched[k] = v

        self.policy.net.img_process.load_state_dict(matched, strict=False)
        print(f"Loaded {len(matched)}/{len(model_state_dict)} CNN layers from {path}")


def create_minestudio_policy(
    action_path: str,
    trained_path: Optional[str] = None,
    cnn_path: Optional[str] = None,
    resolution: Tuple[int, int] = (256, 144),
    device: str = "cuda"
) -> MineStudioSteveOnePolicy:
    """
    MineStudio互換ポリシーのファクトリ関数

    Args:
        action_path: ベースの重みファイルパス
        trained_path: 学習済み重みファイルパス（オプション）
        cnn_path: CNN重みファイルパス（オプション）
        resolution: 画像解像度 (width, height)
        device: デバイス

    Returns:
        MineStudioSteveOnePolicy インスタンス
    """
    policy = MineStudioSteveOnePolicy(resolution=resolution, device=device)
    policy = policy.to(device)

    # 重みをロード
    if trained_path is not None:
        print(f"Loading trained weights from: {trained_path}")
        policy.load_weights(trained_path)
    else:
        print(f"Loading base weights from: {action_path}")
        policy.load_weights(action_path)

    if cnn_path is not None:
        print(f"Loading CNN weights from: {cnn_path}")
        policy.load_cnn_weights(cnn_path)

    return policy
