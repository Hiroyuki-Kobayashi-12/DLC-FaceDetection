# Cell 6 Optimizer Create
# ============================================================
#
# このセルの役割:
#
#   Configで選択されたOptimizerを作成し、
#   後続の学習セルへ渡します。
#
# Optimizerはモデル固有にせず、
# どのモデルでも使用できる汎用部品として定義します。
#
# 現在実装しているOptimizer:
#
#   - AdamW
#   - Adam
#   - SGD
#
# Optimizerの役割:
#
#   Lossの勾配をもとに、モデルのパラメータを
#   どの方向へどれだけ更新するかを決める部品です。
#   学習率（LEARNING_RATE）が1回の更新の大きさを決めます。
#
# 各Optimizerの特徴:
#
#   AdamW:
#     パラメータごとに更新量を自動調整するAdamに、
#     重み減衰（weight decay）を正しく組み込んだ方式です。
#     現在の標準設定です。
#   Adam:
#     AdamWの元になった方式です。
#     重み減衰の効き方がAdamWと異なります。
#   SGD:
#     勾配の方向へ素直に進む方式です。
#     Momentumで過去の更新方向を少し引き継ぎます。
#     学習率の調整がAdam系よりシビアです。
#
# weight decayは、パラメータが大きくなりすぎないよう
# 少しずつ0へ引き戻す正則化です。過学習を抑える働きがあります。
#
# この実装では全パラメータに同じ学習率を使います。
# backboneとheadで学習率を分けるような設定は行いません。
#
# Configから受け取る定数:
#
#   OPTIMIZER_NAME
#   LEARNING_RATE
#   WEIGHT_DECAY
#   SGD_MOMENTUM
#
# 前のセルから受け取る変数:
#
#   model
#
# 後続セルへ渡す変数:
#
#   optimizer
#   OPTIMIZER_METADATA
#
# ============================================================


import torch


# ============================================================
# AdamW
# ============================================================

def create_adamw_optimizer(model):
    """モデルの全パラメータへAdamWを設定します。"""
    return torch.optim.AdamW(
        params=model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


# ============================================================
# Adam
# ============================================================

def create_adam_optimizer(model):
    """モデルの学習対象パラメータへAdamを設定します。"""
    return torch.optim.Adam(
        params=model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


# ============================================================
# SGD
# ============================================================

def create_sgd_optimizer(model):
    """モデルの学習対象パラメータへMomentum付きSGDを設定します。"""
    return torch.optim.SGD(
        params=model.parameters(),
        lr=LEARNING_RATE,
        momentum=SGD_MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )


# ============================================================
# Optimizer Select
# ============================================================

if OPTIMIZER_NAME == "AdamW":
    optimizer = create_adamw_optimizer(
        model=model
    )

if OPTIMIZER_NAME == "Adam":
    optimizer = create_adam_optimizer(
        model=model
    )

if OPTIMIZER_NAME == "SGD":
    optimizer = create_sgd_optimizer(
        model=model
    )
                    

# ============================================================
# Output
# ============================================================

OPTIMIZER_METADATA = {
    "optimizer_name": OPTIMIZER_NAME,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "sgd_momentum": SGD_MOMENTUM,
}
