"""
MineCLIP埋め込みを生成するコールバック

このコールバックは、テキスト条件をMineCLIP埋め込みベクトルに変換し、
観測に追加します。MineStudioのオンライントレーニングで使用されます。
"""

import os
import torch
import numpy as np
from minestudio.simulator.callbacks import MinecraftCallback

# MineCLIPとVAEのインポート
from steve1.mineclip_code.load_mineclip import load as load_mineclip
from steve1.data.text_alignment.vae import load_vae_model

# ベースディレクトリ（絶対パス）
BASE_DIR = "/root/minestudio"

# MineCLIP設定（絶対パス）
MINECLIP_CONFIG = {
    'arch': "vit_base_p16_fz.v2.t2",
    'hidden_dim': 512,
    'image_feature_dim': 512,
    'mlp_adapter_spec': 'v0-2.t0',
    'pool_type': "attn.d2.nh8.glusw",
    'resolution': [160, 256],
    'ckpt': {
        'path': os.path.join(BASE_DIR, "data/weights/mineclip/attn.pth"),
        'checksum': 'b5ece9198337cfd117a3bfbd921e56da'
    }
}


class MineCLIPEmbedCallback(MinecraftCallback):
    """
    テキスト条件からMineCLIP埋め込みを生成するコールバック

    このコールバックは以下の処理を行います:
    1. テキスト条件をMineCLIPで512次元ベクトルに変換
    2. VAE（Prior）で条件付けされた埋め込みに変換
    3. 観測に'mineclip_embed'キーとして追加

    Args:
        text: テキスト条件（例: "kill cow", "mine wood"）
        prior_info: VAEモデルの設定辞書
        device: 計算デバイス
        use_prior: Priorモデルを使用するかどうか（デフォルト: True）
    """

    def __init__(
        self,
        text: str,
        prior_info: dict = None,
        device: str = "cuda",
        use_prior: bool = True
    ):
        self.text = text
        self.device = device
        self.use_prior = use_prior

        # MineCLIPモデルをロード
        print(f"Loading MineCLIP model...")
        self.mineclip = load_mineclip(MINECLIP_CONFIG, device=device)
        self.mineclip.eval()

        # VAE/Priorモデルをロード（オプション）
        self.prior = None
        if use_prior and prior_info is not None:
            print(f"Loading Prior/VAE model from: {prior_info['model_path']}")
            self.prior = load_vae_model(prior_info)
            self.prior.eval()

        # 初期埋め込みを計算
        self._cached_embed = None
        self._update_embedding(text)

    def __repr__(self):
        return f"MineCLIPEmbedCallback(text='{self.text}')"

    def _update_embedding(self, text: str):
        """テキストから埋め込みを計算してキャッシュ"""
        with torch.no_grad():
            # MineCLIPでテキストを埋め込み
            text_embed = self.mineclip.encode_text(text)

            if self.prior is not None:
                # VAEで条件付けされた埋め込みに変換
                embed = self.prior(text_embed.float())
            else:
                embed = text_embed

            self._cached_embed = embed.cpu().numpy()

    def set_text(self, text: str):
        """テキスト条件を更新"""
        if text != self.text:
            self.text = text
            self._update_embedding(text)

    def _add_embed_to_obs(self, obs):
        """観測にmineclip_embedを追加"""
        if obs is not None:
            obs["mineclip_embed"] = self._cached_embed.copy()
        return obs

    def before_reset(self, sim, reset_flag):
        """リセット前（フラグ確認）"""
        return reset_flag

    def after_reset(self, sim, obs, info):
        """リセット後に埋め込みを観測に追加"""
        obs = self._add_embed_to_obs(obs)
        return obs, info

    def before_step(self, sim, action):
        """ステップ前"""
        return action

    def after_step(self, sim, obs, reward, terminated, truncated, info):
        """ステップ後に埋め込みを観測に追加"""
        obs = self._add_embed_to_obs(obs)
        return obs, reward, terminated, truncated, info


class DynamicMineCLIPEmbedCallback(MinecraftCallback):
    """
    動的にテキスト条件を変更できるMineCLIP埋め込みコールバック

    観測の'condition'キーからテキストを読み取り、
    動的に埋め込みを生成します。

    Args:
        default_text: デフォルトのテキスト条件
        prior_info: VAEモデルの設定辞書
        device: 計算デバイス
        use_prior: Priorモデルを使用するかどうか
        cache_embeddings: 埋め込みをキャッシュするかどうか
    """

    def __init__(
        self,
        default_text: str = "explore",
        prior_info: dict = None,
        device: str = "cuda",
        use_prior: bool = True,
        cache_embeddings: bool = True
    ):
        self.default_text = default_text
        self.device = device
        self.use_prior = use_prior
        self.cache_embeddings = cache_embeddings

        # 埋め込みキャッシュ
        self._embed_cache = {}

        # MineCLIPモデルをロード
        print(f"Loading MineCLIP model...")
        self.mineclip = load_mineclip(MINECLIP_CONFIG, device=device)
        self.mineclip.eval()

        # VAE/Priorモデルをロード
        self.prior = None
        if use_prior and prior_info is not None:
            print(f"Loading Prior/VAE model from: {prior_info['model_path']}")
            self.prior = load_vae_model(prior_info)
            self.prior.eval()

        # デフォルト埋め込みを計算
        self._compute_embedding(default_text)

    def _compute_embedding(self, text: str) -> np.ndarray:
        """テキストから埋め込みを計算"""
        # キャッシュをチェック
        if self.cache_embeddings and text in self._embed_cache:
            return self._embed_cache[text]

        with torch.no_grad():
            # MineCLIPでテキストを埋め込み
            text_embed = self.mineclip.encode_text(text)

            if self.prior is not None:
                # VAEで条件付けされた埋め込みに変換
                embed = self.prior(text_embed.float())
            else:
                embed = text_embed

            embed_np = embed.cpu().numpy()

        # キャッシュに保存
        if self.cache_embeddings:
            self._embed_cache[text] = embed_np

        return embed_np

    def _get_text_from_obs(self, obs) -> str:
        """観測からテキスト条件を取得"""
        condition = obs.get("condition")
        if condition is not None:
            if isinstance(condition, dict):
                return condition.get("text", self.default_text)
            elif isinstance(condition, str):
                return condition
        return self.default_text

    def after_reset(self, sim, obs, info):
        """リセット後に埋め込みを観測に追加"""
        text = self._get_text_from_obs(obs)
        obs["mineclip_embed"] = self._compute_embedding(text).copy()
        return obs, info

    def after_step(self, sim, obs, reward, terminated, truncated, info):
        """ステップ後に埋め込みを観測に追加"""
        text = self._get_text_from_obs(obs)
        obs["mineclip_embed"] = self._compute_embedding(text).copy()
        return obs, reward, terminated, truncated, info


def create_mineclip_callback(
    text: str,
    use_prior: bool = True,
    device: str = "cuda"
) -> MineCLIPEmbedCallback:
    """
    MineCLIP埋め込みコールバックのファクトリ関数

    Args:
        text: テキスト条件
        use_prior: Priorモデルを使用するかどうか
        device: 計算デバイス

    Returns:
        MineCLIPEmbedCallback インスタンス
    """
    # Prior設定
    prior_info = {
        'mineclip_dim': 512,
        'latent_dim': 512,
        'hidden_dim': 512,
        'model_path': 'data/weights/steve1/steve1_prior.pt',
    }

    return MineCLIPEmbedCallback(
        text=text,
        prior_info=prior_info if use_prior else None,
        device=device,
        use_prior=use_prior
    )
