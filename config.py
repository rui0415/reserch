import os
import torch as th
from minestudio.simulator import MinecraftSim
from minestudio.simulator.callbacks import (
    SummonMobsCallback,
    MaskActionsCallback,
    RewardsCallback,
    CommandsCallback,
    JudgeResetCallback,
    FastResetCallback,
)

# MineStudio互換のポリシーとコールバックをインポート
from high_resolution.minestudio_policy_wrapper import MineStudioSteveOnePolicy
from high_resolution.mineclip_callback import MineCLIPEmbedCallback
from high_resolution.equip_reward_callback import EquipItemRewardCallback

BASE_DIR = "/root/minestudio"

DEVICE = th.device("cuda" if th.cuda.is_available() else "cpu")

# 重みファイルのパス（絶対パス）
ACTION_PATH = os.path.join(BASE_DIR, "data/weights/steve1/steve1.weights")
TRAINED_PATH = None  # 学習済み重みを使用する場合はパスを指定
CNN_PATH = os.path.join(BASE_DIR, "data/weights/trained/trained_cnn_best_256_144.weights")

# ポリシーの設定
RESOLUTION = (256, 144)  # (width, height)

# タスクの設定
TASK_TEXT = "equip a wooden axe, collect wood"  # テキスト条件

# Prior/VAE設定（絶対パス）
PRIOR_INFO = {
    'mineclip_dim': 512,
    'latent_dim': 512,
    'hidden_dim': 512,
    'model_path': os.path.join(BASE_DIR, 'data/weights/steve1/steve1_prior.pt'),
}


# ========================================
# ポリシージェネレータ
# ========================================

def policy_generator():
    """
    MineStudio互換のポリシーを生成

    Returns:
        MineStudioSteveOnePolicy: MineStudioのオンライントレーニングで使用可能なポリシー
    """
    print("=" * 50)
    print("Creating MineStudio-compatible policy...")
    print(f"  Resolution: {RESOLUTION}")
    print(f"  Device: {DEVICE}")
    print("=" * 50)

    # ポリシーを作成
    policy = MineStudioSteveOnePolicy(
        resolution=RESOLUTION,
        device=str(DEVICE)
    )
    policy = policy.to(DEVICE)

    # 重みをロード
    if TRAINED_PATH is not None:
        print(f"Loading trained weights from: {TRAINED_PATH}")
        policy.load_weights(TRAINED_PATH)
    else:
        print(f"Loading base weights from: {ACTION_PATH}")
        policy.load_weights(ACTION_PATH)

    # CNN重みをロード（オプション）
    if CNN_PATH is not None:
        print(f"Loading CNN weights from: {CNN_PATH}")
        policy.load_cnn_weights(CNN_PATH)

    print("Policy created successfully!")
    return policy

def env_generator():
    """
    MineStudio環境を生成

    MineCLIP埋め込みコールバックを含む環境を作成します。
    観測には'mineclip_embed'キーが含まれ、ポリシーで使用されます。

    Returns:
        MinecraftSim: MineStudio環境インスタンス
    """
    print("=" * 50)
    print("Creating Minecraft environment...")
    print(f"  Task: {TASK_TEXT}")
    print("=" * 50)

    # MineCLIP埋め込みコールバックを作成
    mineclip_callback = MineCLIPEmbedCallback(
        text=TASK_TEXT,
        prior_info=PRIOR_INFO,
        device=str(DEVICE),
        use_prior=True
    )

    sim = MinecraftSim(
        obs_size=RESOLUTION,  # 観測画像サイズ
        preferred_spawn_biome="forest",  # 木が多い森林バイオーム
        action_type="agent",  # エージェントアクション形式
        timestep_limit=1000,
        callbacks=[
            # タスク固有のコールバック
            #SummonMobsCallback([{
            #    'name': 'cow',
            #    'number': 10,
            #    'range_x': [-5, 5],
            #    'range_z': [-5, 5]
            #}]),
            MaskActionsCallback(inventory=0),
            # 木の斧を手に持ったら報酬
            EquipItemRewardCallback(
                target_items=['wooden_axe'],
                reward=1.0,
                one_time_only=True  # 最初に持ち替えた時のみ報酬
            ),
            RewardsCallback([{
                'event': 'pickup',
                'objects': ['log'],
                'reward': 1.0,
                'identity': 'collect_log',
                'max_reward_times': 64,
            }]),
            CommandsCallback(commands=[
                '/replaceitem entity @p slot.hotbar.0 minecraft:apple 1',
                '/replaceitem entity @p slot.hotbar.1 minecraft:wooden_pickaxe 1',
                '/replaceitem entity @p slot.hotbar.2 minecraft:wooden_axe 1',
            ]),
            FastResetCallback(
                biomes=['forest'],  # 森林バイオーム
                random_tp_range=1000,
            ),
            JudgeResetCallback(600),  # 600ステップ後にリセット

            # MineCLIP埋め込みを観測に追加（重要: 最後に配置して全ての観測処理後に実行）
            mineclip_callback,
        ]
    )

    print("Environment created successfully!")
    return sim

online_dict = {
    "trainer_name": "PPOTrainer",
    "detach_rollout_manager": True,

    # ========================================
    # Rollout設定
    # ========================================
    "rollout_config": {
        # ワーカー設定
        "num_rollout_workers": 1,  # ロールアウトワーカー数（GPU数に合わせて2に増加）
        "num_gpus_per_worker": 0.8,  # ワーカーあたりのGPU数（各ワーカーに1GPU割り当て）
        "num_cpus_per_worker": 16,  # ワーカーあたりのCPU数（リソース豊富なので増加）

        # フラグメント設定
        "fragment_length": 256,  # フラグメント長
        "to_send_queue_size": 6,  # 送信キューサイズ

        # ワーカー設定
        "worker_config": {
            "num_envs": 20,  # 並列環境数
            "batch_size": 1, # 推論バッチサイズ
            "restart_interval": 3600,  # 再起動間隔（秒）
            "video_fps": 20,
            "video_output_dir": "output/videos",
        },

        # リプレイバッファ設定
        "replay_buffer_config": {
            "max_chunks": 4800,
            "max_reuse": 2,
            "max_staleness": 2,
            "fragments_per_report": 40,
            "fragments_per_chunk": 1,
            "database_config": {
                "path": "output/replay_buffer_cache",
                "num_shards": 8,
            },
        },

        "episode_statistics_config": {},
    },

    # ========================================
    # トレーニング設定
    # ========================================
    "train_config": {
        # ワーカー設定
        "num_workers": 1,  # トレーニングワーカー数（ロールアウトワーカー数に合わせて2に増加）
        "num_gpus_per_worker": 1.0,  # ワーカーあたりのGPU数（各ワーカーに1GPU割り当て）

        # イテレーション設定
        "num_iterations": 500,  # 総イテレーション数
        "vf_warmup": 0,  # 価値関数ウォームアップ

        # オプティマイザ設定
        "learning_rate": 0.00002,
        "anneal_lr_linearly": False,
        "weight_decay": 0.04,
        "adam_eps": 1e-8,

        # バッチ設定
        "batch_size_per_gpu": 1,
        "batches_per_iteration": 200,
        "gradient_accumulation": 10,
        "epochs_per_iteration": 1,
        "context_length": 64,

        # PPO設定
        "discount": 0.999,
        "gae_lambda": 0.95,
        "ppo_clip": 0.2,
        "clip_vloss": False,
        "max_grad_norm": 5,
        "zero_initial_vf": True,
        "ppo_policy_coef": 1.0,
        "ppo_vf_coef": 0.5,

        # 正則化設定
        "kl_divergence_coef_rho": 0.2,
        "entropy_bonus_coef": 0.0,
        "coef_rho_decay": 0.9995,
        "log_ratio_range": 50,

        # 正規化設定
        "normalize_advantage_full_batch": True,
        "use_normalized_vf": True,

        # データローダー設定
        "num_readers": 4,
        "num_cpus_per_reader": 0.1,
        "num_gpus_per_reader": 0.05,
        "prefetch_batches": 2,

        # チェックポイント設定
        "save_interval": 10,
        "keep_interval": 40,
        "record_video_interval": 2,

        # 再開設定
        "enable_ref_update": False,
        "resume": None,
        "resume_optimizer": True,
        "save_path": "output"
    },

    # ========================================
    # ロガー設定
    # ========================================
    "logger_config": {
        "project": "minestudio_online",
        "name": "steve1_collect_log"
    },
}
